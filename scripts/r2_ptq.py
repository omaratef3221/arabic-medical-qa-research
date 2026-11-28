"""
Revision R2, Task 5: 4-bit post-training quantization of the best fine-tuned
checkpoints (bitsandbytes NF4, GPTQ, AWQ) with identical measurement settings.

Per source checkpoint (see common.R2_PTQ_SOURCES):
  1. stage   copy / merge the fine-tuned weights onto node-local scratch as a
             plain bf16 Hugging Face checkpoint (LoRA adapters are merged)
  2. bf16    evaluate it on ONE GPU -> run `{source}_ptq-bf16`; this must
             reproduce the July predictions of the source run before anything
             is quantized, and gives the bf16 memory / speed baseline
  3. nf4 / gptq4 / awq4
             quantize -> save to scratch -> measure size -> reload ->
             verify the weights are packed -> evaluate all 4,761 questions ->
             log to W&B -> delete
Every variant runs in its own worker process on a single GPU with the same
evaluation batch size, so peak memory and questions/second are comparable.

Calibration data: 256 samples, fixed seed, from the Stage-2 TRAINING split
only, after removing every row whose question also appears in the test set;
zero overlap with test and validation is asserted and the ids are logged.

Usage:
  python scripts/r2_ptq.py --dry-run
  python scripts/r2_ptq.py [--sources qwen,jais] [--variants bf16,nf4,gptq4,awq4]
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
from common import (  # noqa: E402
    PROJECT_ROOT, OUTPUTS_DIR, PREDICTIONS_DIR, R2_TAG, fetch_wandb_runs,
    r2_run_status, r2_scratch, hf_cache_dirname, short_name_for,
)

VARIANTS = ["bf16", "nf4", "gptq4", "awq4"]
QUANT_LABEL = {"bf16": "none", "nf4": "nf4-4bit", "gptq4": "gptq-4bit", "awq4": "awq-4bit"}
CALIBRATION_SAMPLES = 256
CALIBRATION_SEED = 0
CALIBRATION_MAX_LEN = 512
MERGE_MIN_AGREEMENT = 0.98     # merged bf16 model vs July predictions of the source run
MERGE_MAX_ACC_DIFF = 0.005
EVAL_BATCH_SIZE = 16
HOME_HF_HUB = os.path.expanduser("~/.cache/huggingface/hub")
SOURCE_KEYS = {"qwen": 0, "jais": 1}   # index into common.R2_PTQ_SOURCES; "fanar" = Jais fallback


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def ptq_root() -> str:
    return os.path.join(r2_scratch(), "ptq")


def bf16_dir(source_run: str) -> str:
    return os.path.join(ptq_root(), source_run, "bf16")


def variant_dir(source_run: str, variant: str) -> str:
    return os.path.join(ptq_root(), source_run, variant)


def du_gb(path: str) -> float:
    out = subprocess.run(["du", "-sb", path], capture_output=True, text=True, check=True)
    return int(out.stdout.split()[0]) / 1e9


def resolve_source(key: str) -> dict:
    if key == "fanar":
        return dict(common.R2_PTQ_SOURCES[1]["fallback"], role="Arabic-centric (fallback for Jais-2)")
    return common.R2_PTQ_SOURCES[SOURCE_KEYS[key]]


# ---------------------------------------------------------------------------
# Calibration data (training split only, no test / validation question)
# ---------------------------------------------------------------------------

def calibration_samples(n: int = CALIBRATION_SAMPLES, seed: int = CALIBRATION_SEED):
    """Returns (texts, train_question_ids)."""
    from data.read_data import load_medarabench
    from data.clean_data import clean_medarabench
    from data.leakage import apply_overlap_policy, keys_of
    from utils.prompt_template import format_medarabench_sample

    data_dir = os.path.join(PROJECT_ROOT, "Files/datasets/")
    train_all = clean_medarabench(load_medarabench(split="train", data_dir=data_dir))
    test = clean_medarabench(load_medarabench(split="test", data_dir=data_dir))
    split = train_all.train_test_split(test_size=0.05, seed=42)   # the Stage-2 split of every run
    train, val = split["train"], split["test"]

    # Strictest filter: drop every training row that shares even the question
    # stem with a test question.
    pool, _ = apply_overlap_policy(train, test, "drop", "calibration pool", level="stem")
    idx = sorted(random.Random(seed).sample(range(len(pool)), n))
    chosen = pool.select(idx)

    for level in ("full", "stem"):
        test_keys = set(keys_of(test, level))
        assert not (set(keys_of(chosen, level)) & test_keys), \
            f"calibration sample overlaps the test set (key={level})"
    val_keys = set(keys_of(val, "full"))
    assert not (set(keys_of(chosen, "full")) & val_keys), "calibration sample overlaps validation"
    val_ids = {int(q) for q in val["question_id"]}
    ids = [int(q) for q in chosen["question_id"]]
    assert not (set(ids) & val_ids), "calibration question_ids overlap the validation split"

    texts = [format_medarabench_sample(chosen[i], include_answer=True) for i in range(len(chosen))]
    return texts, ids


# ---------------------------------------------------------------------------
# Staging the fine-tuned weights on scratch (sources are only ever read)
# ---------------------------------------------------------------------------

def stage_base_model(model: str):
    name = hf_cache_dirname(model)
    src, dst = os.path.join(HOME_HF_HUB, name), os.path.join(r2_scratch(), "hf", "hub", name)
    if os.path.isdir(src) and not os.path.isdir(dst):
        print(f"[stage] copying the cached base model {model} to scratch")
        subprocess.run(["cp", "-a", src, dst], check=True)


def stage_source(src: dict):
    """Materialise the source run as a plain bf16 HF checkpoint on scratch."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from utils.get_model import _from_pretrained_kwargs, set_load_options
    from utils.model_registry import get_spec

    target = bf16_dir(src["source_run"])
    if os.path.isfile(os.path.join(target, "config.json")):
        print(f"[stage] {target} already present")
        return target
    ckpt = common.resolve_checkpoint_dir(src["source_run"], "stage2")
    if ckpt is None:
        raise RuntimeError(f"STOP: no Stage-2 checkpoint for {src['source_run']} under {OUTPUTS_DIR}")
    os.makedirs(target, exist_ok=True)
    spec = get_spec(src["model"])
    set_load_options(max_memory=None, load_in_8bit=False)
    if os.path.isfile(os.path.join(ckpt, "adapter_config.json")):
        from peft import PeftModel
        stage_base_model(src["model"])
        print(f"[stage] merging LoRA adapter {ckpt} into the bf16 base {src['model']}")
        base = AutoModelForCausalLM.from_pretrained(src["model"], **_from_pretrained_kwargs(src["model"], False))
        merged = PeftModel.from_pretrained(base, ckpt).merge_and_unload()
        merged.save_pretrained(target)
        AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True).save_pretrained(target)
        del merged, base
        torch.cuda.empty_cache()
    else:
        print(f"[stage] copying full checkpoint {ckpt} to scratch (intermediate checkpoints excluded)")
        subprocess.run(["rsync", "-a", "--exclude", "checkpoint-*", "--exclude", "runs",
                        ckpt.rstrip("/") + "/", target + "/"], check=True)
    print(f"[stage] bf16 checkpoint ready: {target} ({du_gb(target):.1f} GB, "
          f"trust_remote_code={spec.trust_remote_code})")
    return target


# ---------------------------------------------------------------------------
# Quantizers. Each returns the directory of the saved quantized model.
# ---------------------------------------------------------------------------

def quantize_nf4(src: dict, out_dir: str) -> str:
    """bitsandbytes NF4 4-bit + double quantization (same config as QLoRA)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from utils.get_model import _nf4_config
    from utils.model_registry import get_spec
    spec = get_spec(src["model"])
    kwargs = {"device_map": {"": 0}, "quantization_config": _nf4_config(),
              "trust_remote_code": spec.trust_remote_code}
    if spec.attn_implementation:
        kwargs["attn_implementation"] = spec.attn_implementation
    model = AutoModelForCausalLM.from_pretrained(bf16_dir(src["source_run"]), **kwargs)
    model.save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(bf16_dir(src["source_run"]), trust_remote_code=True).save_pretrained(out_dir)
    del model
    torch.cuda.empty_cache()
    return out_dir


def _calibration_texts(src: dict) -> list:
    """The 256 calibration prompts, truncated to CALIBRATION_MAX_LEN tokens."""
    from transformers import AutoTokenizer
    texts, _ = calibration_samples()
    tok = AutoTokenizer.from_pretrained(bf16_dir(src["source_run"]), trust_remote_code=True)
    out = []
    for t in texts:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        out.append(t if len(ids) <= CALIBRATION_MAX_LEN
                   else tok.decode(ids[:CALIBRATION_MAX_LEN], skip_special_tokens=True))
    return out


def _gptqmodel_backend(kind: str):
    """Pure-PyTorch packed kernels of GPT-QModel (no compiled kernel needed)."""
    from gptqmodel import BACKEND
    names = {"gptq": ["GPTQ_TORCH", "TORCH"], "awq": ["AWQ_TORCH", "TORCH_AWQ"]}[kind]
    for name in names:
        if hasattr(BACKEND, name):
            return getattr(BACKEND, name)
    return BACKEND.AUTO


def _quantize_with_gptqmodel(src: dict, out_dir: str, kind: str) -> str:
    """
    GPTQ or AWQ, 4-bit, group size 128, through GPT-QModel (the library the
    Transformers docs point to now that AutoGPTQ and AutoAWQ are retired).
    GPTQ: symmetric (library default). AWQ: asymmetric (library example).
    Models are loaded in fp16 for quantization, as the library recommends
    (its AWQ kernels do not support bf16).
    """
    import torch
    import gptqmodel
    from gptqmodel import GPTQModel
    from utils import wandb_logger
    from utils.model_registry import get_spec

    if kind == "gptq":
        try:
            from gptqmodel.quantization import GPTQConfig as _Cfg
        except ImportError:
            from gptqmodel import QuantizeConfig as _Cfg
        qcfg = _Cfg(bits=4, group_size=128)
    else:
        from gptqmodel.quantization import AWQConfig
        qcfg = AWQConfig(bits=4, group_size=128, sym=False)
    backend = _gptqmodel_backend(kind)
    texts = _calibration_texts(src)
    wandb_logger.update_config({
        "ptq_tool": f"gptqmodel=={gptqmodel.__version__}", "ptq_method": kind, "ptq_bits": 4,
        "ptq_group_size": 128, "ptq_sym": kind == "gptq", "ptq_backend": str(backend),
        "ptq_load_dtype": "float16", "ptq_calibration_max_len": CALIBRATION_MAX_LEN,
        "ptq_quantize_config": str(qcfg)[:1500],
    })
    spec = get_spec(src["model"])
    load_kwargs = {"device": "cuda:0", "dtype": torch.float16}
    if spec.attn_implementation:
        load_kwargs["attn_implementation"] = spec.attn_implementation
    try:
        model = GPTQModel.load(bf16_dir(src["source_run"]), qcfg, **load_kwargs)
    except TypeError:
        load_kwargs.pop("attn_implementation", None)
        model = GPTQModel.load(bf16_dir(src["source_run"]), qcfg, **load_kwargs)
    try:
        from gptqmodel import CalibrationConfig          # gptqmodel >= 7.11.2
        model.quantize(CalibrationConfig(dataset=texts, batch_size=1), backend=backend)
    except ImportError:
        model.quantize(texts, batch_size=1)               # older releases
    model.save(out_dir)
    del model
    torch.cuda.empty_cache()
    return out_dir


def quantize_gptq(src: dict, out_dir: str) -> str:
    return _quantize_with_gptqmodel(src, out_dir, "gptq")


def quantize_awq(src: dict, out_dir: str) -> str:
    return _quantize_with_gptqmodel(src, out_dir, "awq")


QUANTIZERS = {"nf4": quantize_nf4, "gptq4": quantize_gptq, "awq4": quantize_awq}


# ---------------------------------------------------------------------------
# Loading a variant for evaluation + packed-weight verification
# ---------------------------------------------------------------------------

def load_variant(src: dict, variant: str, model_dir: str):
    """Returns (model, tokenizer, packed_info) on a single GPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from utils.model_registry import get_spec, configure_tokenizer
    spec = get_spec(src["model"])
    tokenizer = configure_tokenizer(
        AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True), spec)
    kwargs = {"device_map": {"": 0}, "trust_remote_code": spec.trust_remote_code}
    if spec.attn_implementation:
        kwargs["attn_implementation"] = spec.attn_implementation
    if variant == "bf16":
        kwargs["dtype"] = torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(model_dir, **kwargs)
    elif variant == "nf4":
        model = AutoModelForCausalLM.from_pretrained(model_dir, **kwargs)
    else:
        # GPT-QModel keeps the weights packed between forwards and dequantizes
        # per forward only; the wrapped HF model is what we evaluate.
        from gptqmodel import GPTQModel
        backend = _gptqmodel_backend("gptq" if variant == "gptq4" else "awq")
        wrapper = GPTQModel.load(model_dir, device="cuda:0", backend=backend)
        model = getattr(wrapper, "model", wrapper)
    return model, tokenizer, packed_weight_report(model, variant)


def packed_weight_report(model, variant: str) -> dict:
    """Module classes and weight dtypes of the linear layers, to prove that
    inference runs on packed 4-bit weights and not on a decompressed copy."""
    import torch
    classes, dtypes, dense_big = {}, {}, 0
    for name, mod in model.named_modules():
        cls = mod.__class__.__name__
        if "Linear" in cls or "Quant" in cls:
            classes[cls] = classes.get(cls, 0) + 1
    for name, p in list(model.named_parameters()) + list(model.named_buffers()):
        key = str(p.dtype).replace("torch.", "")
        dtypes[key] = dtypes.get(key, 0) + p.numel()
        if p.dtype in (torch.float16, torch.bfloat16, torch.float32) and p.dim() == 2 \
                and p.numel() > 4_000_000 and "embed" not in name and "lm_head" not in name:
            dense_big += 1
    quant_layers = sum(n for c, n in classes.items() if c != "Linear")
    return {"linear_classes": classes, "elements_by_dtype": dtypes,
            "dense_float_matrices_over_4M": dense_big, "quantized_layers": quant_layers,
            "packed": variant == "bf16" or (dense_big == 0 and quant_layers > 0)}


# ---------------------------------------------------------------------------
# Worker: one variant of one source, in its own process on one GPU
# ---------------------------------------------------------------------------

def worker(source_key: str, variant: str, attempt: int):
    import torch
    import pandas as pd
    from utils import wandb_logger, run_cost
    from utils.model_registry import get_spec
    from evaluation.evaluate import run_evaluation

    src = resolve_source(source_key)
    run_name = f"{src['source_run']}_ptq-{variant}"
    watch = run_cost.Stopwatch()
    wandb_logger.init_run(
        project=common.WANDB_PROJECT, run_name=run_name,
        config={"model": src["model"], "source_run": src["source_run"], "ptq_variant": variant,
                "quantization": QUANT_LABEL[variant], "train_precision": "bf16",
                "inference_precision": "bf16" if variant == "bf16" else QUANT_LABEL[variant],
                "stage1_method": "none", "stage2_method": "ptq",
                "eval_batch_size": EVAL_BATCH_SIZE, "single_gpu": True, "attempt": attempt,
                "calibration_samples": CALIBRATION_SAMPLES if variant in ("gptq4", "awq4") else 0,
                "calibration_seed": CALIBRATION_SEED, "env_name": run_cost.env_name(),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                **{f"pkg_{k}": v for k, v in run_cost.package_versions().items()}},
        tags=[R2_TAG, "ptq", f"ptq-{variant}", src["model"].split("/")[-1]],
        notes=f"Post-training quantization: {src['source_run']} -> {variant}",
    )
    model_dir = bf16_dir(src["source_run"]) if variant == "bf16" else variant_dir(src["source_run"], variant)
    out_dir = os.path.join(r2_scratch(), "outputs", run_name)
    pred_dir = os.path.join(r2_scratch(), "predictions")
    summary = {}
    try:
        if variant != "bf16":
            shutil.rmtree(model_dir, ignore_errors=True)
            os.makedirs(model_dir, exist_ok=True)
            if variant in ("gptq4", "awq4"):
                _, calib_ids = calibration_samples()
                wandb_logger.update_config({"calibration_train_question_ids": calib_ids})
            t0 = time.time()
            QUANTIZERS[variant](src, model_dir)
            summary["ptq/quantization_wall_time_s"] = round(time.time() - t0, 1)
            torch.cuda.empty_cache()
        summary["ptq/model_size_gb"] = round(du_gb(model_dir), 3)

        run_cost.reset_gpu_peaks()
        t0 = time.time()
        model, tokenizer, packed = load_variant(src, variant, model_dir)
        summary["ptq/load_time_s"] = round(time.time() - t0, 1)
        summary["ptq/packed_weights_verified"] = bool(packed["packed"])
        summary["ptq/runtime"] = "transformers"
        wandb_logger.update_config({"packed_weight_report": json.dumps(packed)})
        print(f"Packed-weight report ({variant}): {packed}")
        if not packed["packed"]:
            raise RuntimeError(f"{variant}: weights are NOT packed after loading "
                               f"({packed['dense_float_matrices_over_4M']} dense float matrices).")
        summary["ptq/weights_mem_gib"] = round(torch.cuda.max_memory_allocated(0) / 1024 ** 3, 3)

        results = run_evaluation(
            model=model, tokenizer=tokenizer, output_dir=os.path.join(out_dir, "eval"),
            batch_size=EVAL_BATCH_SIZE, run_name=run_name, predictions_dir=pred_dir,
            model_spec=get_spec(src["model"]), strict_test_set=True, log_predictions_to_wandb=True)
        ext = results["extended"]
        summary["ptq/peak_inference_mem_gib"] = round(torch.cuda.max_memory_allocated(0) / 1024 ** 3, 3)
        summary["ptq/questions_per_second"] = round(ext["questions_per_second"], 3)

        # Agreement with the July predictions of the bf16 source run
        ref_path = os.path.join(PREDICTIONS_DIR, f"{src['source_run']}.parquet")
        new = pd.read_parquet(results["predictions_parquet"])
        if os.path.isfile(ref_path):
            ref = pd.read_parquet(ref_path)
            assert list(ref["question_id"]) == list(new["question_id"])
            agreement = float((ref["pred_label"].to_numpy() == new["pred_label"].to_numpy()).mean())
            ref_acc = float((ref["gold_label"] == ref["pred_label"]).mean())
            summary["ptq/agreement_with_source_run"] = round(agreement, 5)
            summary["ptq/source_run_accuracy"] = ref_acc
            summary["ptq/accuracy_delta_vs_source"] = results["accuracy"] - ref_acc
            if variant == "bf16" and (agreement < MERGE_MIN_AGREEMENT
                                      or abs(results["accuracy"] - ref_acc) > MERGE_MAX_ACC_DIFF):
                raise RuntimeError(
                    f"STOP: the bf16 checkpoint on scratch does not reproduce {src['source_run']} "
                    f"(agreement {agreement:.4f}, accuracy {results['accuracy']:.4f} vs {ref_acc:.4f}).")
        wall = watch.seconds()
        summary.update({"cost/wall_time_s": round(wall, 1), "cost/n_gpus": 1,
                        "cost/gpu_hours": round(wall / 3600, 4), "cost/node_hours": round(wall / 3600, 4),
                        "cost/eval_peak_mem_gib_total": summary["ptq/peak_inference_mem_gib"],
                        "cost/peak_mem_gib_total": summary["ptq/peak_inference_mem_gib"],
                        "r2/complete": True})
        wandb_logger.update_summary(summary)
        print(f"PTQ RESULT {run_name}: acc={results['accuracy']:.4f} f1={results['macro_f1']:.4f} "
              f"{json.dumps(summary)}")
        wandb_logger.finish_run()
    except Exception as e:
        traceback.print_exc()
        wandb_logger.update_summary({**summary, "ptq/error": f"{type(e).__name__}: {str(e)[:500]}",
                                     "ptq/attempt": attempt, "r2/complete": False})
        import wandb
        wandb.finish(exit_code=1)
        raise
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)
        for ext_ in (".parquet", ".csv"):
            p = os.path.join(pred_dir, run_name + ext_)
            if os.path.isfile(p):
                os.remove(p)
        if variant != "bf16":
            shutil.rmtree(model_dir, ignore_errors=True)   # quantize, evaluate, log, delete


# ---------------------------------------------------------------------------
# Environment equivalence: the quantization env must reproduce the published
# env before any number from it is trusted.
# ---------------------------------------------------------------------------

EQUIVALENCE_RUN = "revision-r2-env-equivalence"
EQUIVALENCE_REFERENCE = "qwen2.5-7b-instruct_s1-none_s2-none"
EQUIVALENCE_QUESTIONS = 500
EQUIVALENCE_MIN_AGREEMENT = 0.99


def equivalence_check():
    """Zero-shot Qwen2.5-7B on the first 500 test questions in THIS env vs the
    stored July predictions. Logged to W&B; < 99% identical predictions = stop."""
    import pandas as pd
    from utils import wandb_logger, run_cost
    from utils.get_model import load_model_and_tokenizer, set_load_options
    from utils.model_registry import get_spec
    from evaluation.evaluate import run_evaluation

    wandb_logger.init_run(
        project=common.WANDB_PROJECT, run_name=EQUIVALENCE_RUN,
        config={"reference_run": EQUIVALENCE_REFERENCE, "questions": EQUIVALENCE_QUESTIONS,
                "env_name": run_cost.env_name(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                **{f"pkg_{k}": v for k, v in run_cost.package_versions().items()}},
        tags=[R2_TAG, "env-equivalence"],
        notes="Environment equivalence check for the quantization env")
    stage_base_model(common.QWEN)
    set_load_options(max_memory=None, load_in_8bit=False)
    model, tokenizer = load_model_and_tokenizer(common.QWEN, method="full")
    out_dir = os.path.join(r2_scratch(), "outputs", EQUIVALENCE_RUN)
    try:
        run_evaluation(model=model, tokenizer=tokenizer, output_dir=os.path.join(out_dir, "eval"),
                       batch_size=EVAL_BATCH_SIZE, max_samples=EQUIVALENCE_QUESTIONS,
                       run_name=EQUIVALENCE_RUN, predictions_dir=os.path.join(out_dir, "pred"),
                       model_spec=get_spec(common.QWEN), log_to_wandb=False)
        new = pd.read_parquet(os.path.join(out_dir, "pred", f"{EQUIVALENCE_RUN}.parquet"))
        ref = pd.read_parquet(os.path.join(PREDICTIONS_DIR, f"{EQUIVALENCE_REFERENCE}.parquet")).head(len(new))
        assert list(ref["question_id"]) == list(new["question_id"])
        agreement = float((ref["pred_label"].to_numpy() == new["pred_label"].to_numpy()).mean())
        logit_cols = [f"logit_{l}" for l in "ABCDE"]
        max_logit_diff = float((ref[logit_cols].to_numpy() - new[logit_cols].to_numpy()).__abs__().max())
        ok = agreement >= EQUIVALENCE_MIN_AGREEMENT
        wandb_logger.update_summary({
            "equivalence/agreement": agreement, "equivalence/questions": int(len(new)),
            "equivalence/max_abs_logit_diff": max_logit_diff,
            "equivalence/accuracy_this_env": float((new["gold_label"] == new["pred_label"]).mean()),
            "equivalence/accuracy_reference": float((ref["gold_label"] == ref["pred_label"]).mean()),
            "equivalence/passed": ok})
        print(f"ENV EQUIVALENCE: {agreement:.4f} identical predictions on {len(new)} questions "
              f"(max |logit diff| {max_logit_diff:.3f}) -> {'PASS' if ok else 'FAIL'}")
        wandb_logger.finish_run()
        if not ok:
            sys.exit(3)
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


def worker_python() -> str:
    """Interpreter of the quantization env (a venv on scratch built by the
    SLURM wrapper); variant workers run there, staging runs in medical_llm."""
    return os.environ.get("R2_PTQ_PYTHON") or sys.executable


def tool_supports(model_type: str) -> bool:
    code = ("from gptqmodel.models.auto import MODEL_MAP; import sys; "
            f"sys.exit(0 if {model_type!r} in MODEL_MAP else 1)")
    return subprocess.run([worker_python(), "-c", code], capture_output=True).returncode == 0


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run_worker(source_key: str, variant: str, attempt: int) -> int:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", R2_ENV_NAME="medical_llm_r2 (venv on scratch)")
    cmd = [worker_python(), os.path.abspath(__file__), "--worker",
           "--source", source_key, "--variant", variant, "--attempt", str(attempt)]
    print(f"\n{'=' * 70}\n{source_key} / {variant} (attempt {attempt})\n{'=' * 70}")
    return subprocess.run(cmd, cwd=PROJECT_ROOT, env=env).returncode


def drive_source(source_key: str, variants: list, failures: list) -> bool:
    """Returns False when the source had to be abandoned (bf16 reference failed)."""
    src = resolve_source(source_key)
    names = {v: f"{src['source_run']}_ptq-{v}" for v in variants}
    if all(r2_run_status(n)[0] for n in names.values()):
        for n in names.values():
            print(f"SKIP (exists): {n}")
        return True
    try:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
        rc = subprocess.run([sys.executable, os.path.abspath(__file__), "--stage-only",
                             "--source", source_key], cwd=PROJECT_ROOT, env=env).returncode
        if rc != 0:
            failures.append(f"{source_key}: staging failed")
            return False
        for variant in variants:
            if r2_run_status(names[variant])[0]:
                print(f"SKIP (exists): {names[variant]}")
                continue
            ok = False
            for attempt in (1, 2):
                rc = run_worker(source_key, variant, attempt)
                logged = False
                for _ in range(21 if rc == 0 else 1):     # W&B API lag after a finished run
                    fetch_wandb_runs(force=True)
                    logged = r2_run_status(names[variant])[0]
                    if logged or rc != 0:
                        break
                    time.sleep(20)
                if rc == 0 and logged:
                    ok = True
                    break
                print(f"{names[variant]}: attempt {attempt} failed (exit {rc})")
                if variant == "bf16":
                    break   # a failed bf16 reference is a hard stop, not a retry
            if not ok:
                failures.append(f"{names[variant]} (failed{' twice - combination dropped' if variant != 'bf16' else ''})")
                if variant == "bf16":
                    return False
        return True
    finally:
        shutil.rmtree(os.path.join(ptq_root(), src["source_run"]), ignore_errors=True)
        shutil.rmtree(os.path.join(r2_scratch(), "hf", "hub", hf_cache_dirname(src["model"])),
                      ignore_errors=True)
        print(f"[cleanup] removed scratch copies for {src['source_run']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--sources", default="qwen,jais")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--stage-only", action="store_true")
    parser.add_argument("--equivalence", action="store_true")
    parser.add_argument("--source", default=None)
    parser.add_argument("--variant", default=None)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()

    if args.worker:
        worker(args.source, args.variant, args.attempt)
        return
    if args.stage_only:
        stage_source(resolve_source(args.source))
        return
    if args.equivalence:
        equivalence_check()
        return

    variants = [v for v in args.variants.split(",") if v]
    sources = [s for s in args.sources.split(",") if s]
    if args.dry_run:
        texts, ids = calibration_samples()
        print(f"Calibration: {len(texts)} training-split samples (seed {CALIBRATION_SEED}), zero overlap "
              f"with test and validation asserted; first ids {ids[:8]}")
        for key in sources:
            src = resolve_source(key)
            print(f"SOURCE {key}: {src['source_run']} ({src['kind']}) -> variants {variants}")
        return

    failures: list = []
    # 1) the quantization env must reproduce the published env
    done = fetch_wandb_runs().get(EQUIVALENCE_RUN)
    if not (done and done["state"] == "finished"):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", R2_ENV_NAME="medical_llm_r2 (venv on scratch)")
        rc = subprocess.run([worker_python(), os.path.abspath(__file__), "--equivalence"],
                            cwd=PROJECT_ROOT, env=env).returncode
        shutil.rmtree(os.path.join(r2_scratch(), "hf", "hub", hf_cache_dirname(common.QWEN)),
                      ignore_errors=True)
        if rc != 0:
            sys.exit(f"STOP: environment equivalence check failed (exit {rc}).")
    # 2) Jais-2 is the first choice for the Arabic-centric model, but only if
    #    the quantization tool has a model definition for it
    if "jais" in sources and not tool_supports("jais2"):
        print("GPT-QModel has no model definition for Jais-2 (model_type 'jais2'): "
              "using Fanar-1-9B as the Arabic-centric model instead (documented deviation).")
        sources = ["fanar" if s == "jais" else s for s in sources]
    for i, key in enumerate(sources):
        drive_source(key, variants, failures)
        if i == 0 and failures:
            print("Reliability gate: failures on the first model (see below); the second model "
                  "still runs, failed combinations are dropped and reported.")
    print(f"\nPTQ SUMMARY: {len(failures)} failure(s)")
    for f in failures:
        print(f"  FAILED: {f}")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
