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

Tools. The compute nodes run Amazon Linux 2 (glibc 2.26), for which PyTorch
2.6.0 is the newest release with wheels. Current GPT-QModel (>= 4.0, torch >=
2.7/2.8) and llm-compressor (torch >= 2.9) therefore cannot be installed. The
newest tool versions that run on torch 2.6.0 are used instead, in a throw-away
venv on scratch (see slurm/revision_r2.sh):
  GPTQ  gptqmodel 2.2.0, pure-PyTorch kernel (TorchQuantLinear, packed weights)
  AWQ   autoawq 0.2.9 (GEMM format, packed weights, Triton dequantisation)
All four variants of a model are evaluated in that same venv.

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


SELFTEST_SOURCE = {"model": "Qwen/Qwen2.5-0.5B-Instruct", "source_run": "selftest_qwen2.5-0.5b",
                   "kind": "tiny public model, toolchain self-test only", "role": "self-test"}


def resolve_source(key: str) -> dict:
    if key == "selftest":
        return SELFTEST_SOURCE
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


TOKENIZER_PATTERNS = ["tokenizer*", "special_tokens_map.json", "vocab*", "merges.txt",
                      "added_tokens.json", "chat_template*", "*.model"]


def copy_base_tokenizer(model: str, target: str):
    """
    Put the ORIGINAL tokenizer files of the base model next to the staged
    weights. Fine-tuning never changed the tokenizer, and the copies written
    by transformers 5.x during training cannot be read by the transformers
    4.51 of the quantization env (tokenizer_config schema changed).
    """
    from huggingface_hub import snapshot_download
    import fnmatch
    snap = snapshot_download(repo_id=model, allow_patterns=TOKENIZER_PATTERNS)
    copied = []
    for name in sorted(os.listdir(snap)):
        srcp = os.path.join(snap, name)
        # The snapshot folder can also contain the base model's weights and
        # config (same file names as the fine-tuned checkpoint!) - copy
        # tokenizer files only, never anything else.
        if os.path.isfile(srcp) and any(fnmatch.fnmatch(name, pat) for pat in TOKENIZER_PATTERNS):
            shutil.copyfile(srcp, os.path.join(target, name))
            copied.append(name)
    forbidden = [n for n in copied if n.endswith((".safetensors", ".bin")) or n in ("config.json", "generation_config.json")]
    assert not forbidden, f"refusing to overwrite model files with base-model files: {forbidden}"
    if not any(n.startswith("tokenizer") for n in copied):
        raise RuntimeError(f"No tokenizer files found for {model} (got {copied})")
    print(f"[stage] base tokenizer files copied: {copied}")


# Keys that transformers 5.x renames or adds when it re-saves a config. Any
# other difference between the staged config and the base model's config is a
# real architecture difference and stops the run.
CONFIG_KEYS_REWRITTEN_BY_5X = {"_name_or_path", "dtype", "torch_dtype", "rope_parameters",
                               "rope_theta", "layer_types", "tie_word_embeddings",
                               "transformers_version", "architectures"}


def restore_base_config(model: str, target: str):
    """
    Replace the staged checkpoint's config.json with the base model's ORIGINAL
    config.json (weights are not touched).

    transformers 5.x saves `rope_parameters: {rope_theta: ...}` instead of
    `rope_theta`. The transformers 4.51 of the quantization env ignores the
    new key and silently falls back to its default (10000; Qwen2.5 uses 1e6),
    which changes the positional encoding: the merged Qwen checkpoint scored
    55.74% instead of 59.90% (job 15391, caught by the bf16 reference check).
    LoRA merging and full fine-tuning do not change the architecture, so the
    base config describes the staged weights exactly; this is asserted.
    """
    import json
    from huggingface_hub import snapshot_download
    snap = snapshot_download(repo_id=model, allow_patterns=["config.json"])
    base_path, staged_path = os.path.join(snap, "config.json"), os.path.join(target, "config.json")
    with open(base_path) as f:
        base = json.load(f)
    with open(staged_path) as f:
        staged = json.load(f)
    one_sided = sorted(k for k in set(base) ^ set(staged) if k not in CONFIG_KEYS_REWRITTEN_BY_5X)
    if one_sided:
        print(f"[stage] config keys present on one side only (5.x drops/adds defaults): "
              f"{ {k: (staged.get(k), base.get(k)) for k in one_sided} }")
    differing = sorted(k for k in set(base) & set(staged)
                       if base[k] != staged[k] and k not in CONFIG_KEYS_REWRITTEN_BY_5X)
    # Qwen2: 5.x stores sliding_window=None when use_sliding_window is false
    # (the original config keeps the unused 131072). Not an architecture change.
    if ("sliding_window" in differing and staged["sliding_window"] is None
            and not base.get("use_sliding_window", False)
            and not staged.get("use_sliding_window", False)):
        differing.remove("sliding_window")
        print(f"[stage] sliding_window: 5.x saved None for the unused value "
              f"{base['sliding_window']} (use_sliding_window is false)")
    if differing:
        raise RuntimeError(
            f"STOP: the staged checkpoint's config differs from {model} in {differing}: "
            f"{ {k: (staged.get(k), base.get(k)) for k in differing} }")
    new_theta = (staged.get("rope_parameters") or {}).get("rope_theta")
    if new_theta is not None and "rope_theta" in base:
        assert float(new_theta) == float(base["rope_theta"]), (new_theta, base["rope_theta"])
    if base.get("architectures") and staged.get("architectures"):
        assert base["architectures"] == staged["architectures"], (base["architectures"], staged["architectures"])
    shutil.copyfile(base_path, staged_path)
    print(f"[stage] config.json restored from the base model (rope_theta={base.get('rope_theta')}, "
          f"written by transformers {base.get('transformers_version')}; the 5.x copy is not "
          f"readable correctly by transformers 4.51)")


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
    if src is SELFTEST_SOURCE or src.get("role") == "self-test":
        os.makedirs(target, exist_ok=True)
        from utils.get_model import dtype_kwarg
        model = AutoModelForCausalLM.from_pretrained(src["model"], **{dtype_kwarg(): torch.bfloat16})
        model.save_pretrained(target)
        copy_base_tokenizer(src["model"], target)
        restore_base_config(src["model"], target)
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
        copy_base_tokenizer(src["model"], target)
        restore_base_config(src["model"], target)
        del merged, base
        torch.cuda.empty_cache()
    else:
        print(f"[stage] copying full checkpoint {ckpt} to scratch (intermediate checkpoints excluded)")
        subprocess.run(["rsync", "-a", "--exclude", "checkpoint-*", "--exclude", "runs",
                        ckpt.rstrip("/") + "/", target + "/"], check=True)
        stage_base_model(src["model"])
        copy_base_tokenizer(src["model"], target)
        restore_base_config(src["model"], target)
    print(f"[stage] bf16 checkpoint ready: {target} ({du_gb(target):.1f} GB, "
          f"trust_remote_code={spec.trust_remote_code})")
    return target


# ---------------------------------------------------------------------------
# Quantizers. Each returns the directory of the saved quantized model.
# ---------------------------------------------------------------------------

def copy_tokenizer_files(src_dir: str, dst_dir: str):
    import fnmatch
    for name in os.listdir(src_dir):
        if any(fnmatch.fnmatch(name, pat) for pat in TOKENIZER_PATTERNS) \
                and os.path.isfile(os.path.join(src_dir, name)):
            shutil.copyfile(os.path.join(src_dir, name), os.path.join(dst_dir, name))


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
    copy_tokenizer_files(bf16_dir(src["source_run"]), out_dir)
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


def gptq_backend():
    """Inference kernel for GPTQ. Both keep the weights packed and give
    identical predictions (self-test, 320 questions); TRITON is the
    JIT-compiled GPU kernel and about twice as fast as the pure-PyTorch TORCH
    kernel. AutoAWQ also dequantises through Triton, so both methods are
    measured on the same kind of kernel."""
    from gptqmodel import BACKEND
    return getattr(BACKEND, os.environ.get("R2_GPTQ_BACKEND", "TRITON"))


def quantize_gptq(src: dict, out_dir: str) -> str:
    """GPTQ, 4-bit, group size 128, library defaults otherwise (gptqmodel 2.2.0)."""
    import torch
    import gptqmodel
    from gptqmodel import BACKEND, GPTQModel, QuantizeConfig
    from transformers import AutoTokenizer
    from utils import wandb_logger

    qcfg = QuantizeConfig(bits=4, group_size=128)
    texts = _calibration_texts(src)
    wandb_logger.update_config({
        "ptq_tool": f"gptqmodel=={gptqmodel.__version__}", "ptq_method": "gptq", "ptq_bits": 4,
        "ptq_group_size": 128, "ptq_kernel": f"gptqmodel {gptq_backend()}",
        "ptq_calibration_max_len": CALIBRATION_MAX_LEN,
        "ptq_quantize_config": str(qcfg)[:1500]})
    tok = AutoTokenizer.from_pretrained(bf16_dir(src["source_run"]), trust_remote_code=True)
    model = GPTQModel.load(bf16_dir(src["source_run"]), qcfg)
    model.quantize(texts, batch_size=1, tokenizer=tok, backend=BACKEND.TORCH)
    model.save(out_dir)
    copy_tokenizer_files(bf16_dir(src["source_run"]), out_dir)
    del model
    torch.cuda.empty_cache()
    return out_dir


def quantize_awq(src: dict, out_dir: str) -> str:
    """AWQ, 4-bit, group size 128, zero point (asymmetric), GEMM format (autoawq 0.2.9)."""
    import torch
    import awq
    from awq import AutoAWQForCausalLM
    from transformers import AutoTokenizer
    from utils import wandb_logger

    quant_config = {"zero_point": True, "q_group_size": 128, "w_bit": 4, "version": "GEMM"}
    texts = _calibration_texts(src)
    wandb_logger.update_config({
        "ptq_tool": f"autoawq=={awq.__version__}", "ptq_method": "awq", "ptq_bits": 4,
        "ptq_group_size": 128, "ptq_kernel": "GEMM (WQLinear_GEMM, Triton dequantisation)",
        "ptq_calibration_max_len": CALIBRATION_MAX_LEN,
        "ptq_quantize_config": json.dumps(quant_config),
        "ptq_calibration_note": "AutoAWQ concatenates the calibration prompts and cuts "
                                "them into 512-token blocks"})
    tok = AutoTokenizer.from_pretrained(bf16_dir(src["source_run"]), trust_remote_code=True)
    model = AutoAWQForCausalLM.from_pretrained(
        bf16_dir(src["source_run"]), torch_dtype=torch.float16, safetensors=True,
        low_cpu_mem_usage=True, use_cache=False)
    model.quantize(tok, quant_config=quant_config, calib_data=texts,
                   max_calib_samples=len(texts), max_calib_seq_len=CALIBRATION_MAX_LEN)
    model.save_quantized(out_dir)
    copy_tokenizer_files(bf16_dir(src["source_run"]), out_dir)
    del model
    torch.cuda.empty_cache()
    return out_dir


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
    from utils.get_model import dtype_kwarg
    if variant == "bf16":
        kwargs[dtype_kwarg()] = torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(model_dir, **kwargs)
    elif variant == "nf4":
        model = AutoModelForCausalLM.from_pretrained(model_dir, **kwargs)
    elif variant == "gptq4":
        # pure-PyTorch kernel: qweight stays packed, dequantised per forward
        from gptqmodel import BACKEND, GPTQModel
        wrapper = GPTQModel.load(model_dir, device="cuda:0", backend=gptq_backend())
        model = wrapper.model
    else:
        # GEMM modules keep qweight/qzeros/scales packed; fuse_layers=False
        # keeps the plain HF module structure so logits come out as usual
        from awq import AutoAWQForCausalLM
        wrapper = AutoAWQForCausalLM.from_quantized(model_dir, fuse_layers=False, safetensors=True)
        model = wrapper.model
    if getattr(model, "device", None) is None or str(model.device) == "cpu":
        model = model.to("cuda:0")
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

def bf16_reference_memory(source_run: str):
    """Peak inference memory of the bf16 variant of the same model (W&B)."""
    try:
        import wandb
        api = wandb.Api(timeout=60)
        runs = [r for r in api.runs(f"{common.WANDB_ENTITY}/{common.WANDB_PROJECT}",
                                    filters={"display_name": f"{source_run}_ptq-bf16"})
                if r.state == "finished"]
        return runs[0].summary.get("ptq/peak_inference_mem_gib") if runs else None
    except Exception:
        return None


MEM_MEASUREMENT = ("v2: weights = allocated after loading (steady state); inference peak is "
                   "measured from a reset after loading, so it excludes loading and quantization")


def free_gpu_memory():
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def load_and_evaluate(src: dict, variant: str, model_dir: str, run_name: str, out_dir: str,
                      pred_dir: str, selftest: bool, log_wandb: bool):
    """Load one variant on GPU 0, measure its memory, evaluate it.
    Returns (summary fields, packed-weight report, evaluation results)."""
    import torch
    from utils.model_registry import get_spec
    from evaluation.evaluate import run_evaluation

    out = {}
    free_gpu_memory()                      # nothing of the quantization step may linger
    torch.cuda.reset_peak_memory_stats(0)
    t0 = time.time()
    model, tokenizer, packed = load_variant(src, variant, model_dir)
    out["ptq/load_time_s"] = round(time.time() - t0, 1)
    out["ptq/packed_weights_verified"] = bool(packed["packed"])
    out["ptq/runtime"] = "transformers"
    print(f"Packed-weight report ({variant}): {packed}")
    if not packed["packed"]:
        raise RuntimeError(f"{variant}: weights are NOT packed after loading "
                           f"({packed['dense_float_matrices_over_4M']} dense float matrices).")
    out["ptq/load_peak_mem_gib"] = round(torch.cuda.max_memory_allocated(0) / 1024 ** 3, 3)
    free_gpu_memory()
    out["ptq/weights_mem_gib"] = round(torch.cuda.memory_allocated(0) / 1024 ** 3, 3)
    torch.cuda.reset_peak_memory_stats(0)

    results = run_evaluation(
        model=model, tokenizer=tokenizer, output_dir=os.path.join(out_dir, "eval"),
        batch_size=EVAL_BATCH_SIZE, run_name=run_name, predictions_dir=pred_dir,
        model_spec=get_spec(src["model"]), strict_test_set=not selftest,
        max_samples=int(os.environ.get("R2_SELFTEST_QUESTIONS", "50")) if selftest else None,
        log_predictions_to_wandb=log_wandb,
        log_to_wandb=log_wandb)
    out["ptq/peak_inference_mem_gib"] = round(torch.cuda.max_memory_allocated(0) / 1024 ** 3, 3)
    out["ptq/questions_per_second"] = round(results["extended"]["questions_per_second"], 3)
    out["ptq/mem_measurement"] = MEM_MEASUREMENT
    return out, packed, results


def finished_ptq_run(run_name: str):
    import wandb
    api = wandb.Api(timeout=60)
    runs = [r for r in api.runs(f"{common.WANDB_ENTITY}/{common.WANDB_PROJECT}",
                                filters={"display_name": run_name}) if r.state == "finished"]
    return runs[0] if runs else None


def needs_memory_remeasure(run_name: str) -> bool:
    """
    The first PTQ job (15391) took the inference peak from a counter that also
    covered loading and, for NF4, the quantization that ran in the same
    process. Where the logged "weights" figure is not below the logged
    inference peak, the peak is a loading/quantization transient and not what
    inference needs (Fanar NF4: 12.365 GiB for a 5.2 GB model).
    """
    try:
        run = finished_ptq_run(run_name)
        if run is None or run.summary.get("ptq/mem_measurement"):
            return False
        w, p = run.summary.get("ptq/weights_mem_gib"), run.summary.get("ptq/peak_inference_mem_gib")
        return w is not None and p is not None and float(w) >= float(p) - 1e-6
    except Exception as e:
        print(f"WARNING: could not check the memory fields of {run_name}: {e}")
        return False


def remeasure_memory(source_key: str, variant: str):
    """
    Measure the memory of an already logged variant again (v2 method) and
    correct the memory fields of its finished W&B run. Nothing else in the run
    is changed: accuracy, predictions and the artifact stay as logged, and the
    re-measured model must reproduce the logged accuracy. The original values
    are kept in the summary under *_v1 keys.
    """
    src = resolve_source(source_key)
    run_name = f"{src['source_run']}_ptq-{variant}"
    run = finished_ptq_run(run_name)
    if run is None:
        raise RuntimeError(f"{run_name}: no finished W&B run to correct")
    model_dir = bf16_dir(src["source_run"]) if variant == "bf16" else variant_dir(src["source_run"], variant)
    out_dir = os.path.join(r2_scratch(), "outputs", run_name + "_remeasure")
    pred_dir = os.path.join(r2_scratch(), "predictions_remeasure")
    try:
        if variant != "bf16":
            shutil.rmtree(model_dir, ignore_errors=True)
            os.makedirs(model_dir, exist_ok=True)
            QUANTIZERS[variant](src, model_dir)
        measured, _, results = load_and_evaluate(src, variant, model_dir, run_name, out_dir,
                                                 pred_dir, selftest=False, log_wandb=False)
        logged_acc = float(run.summary.get("eval/accuracy"))
        if abs(results["accuracy"] - logged_acc) > 0.002:
            raise RuntimeError(f"{run_name}: the re-measured model scores {results['accuracy']:.4f}, "
                               f"the logged run {logged_acc:.4f} - not the same model, nothing corrected")
        update = {"ptq/weights_mem_gib_v1": run.summary.get("ptq/weights_mem_gib"),
                  "ptq/peak_inference_mem_gib_v1": run.summary.get("ptq/peak_inference_mem_gib"),
                  "ptq/mem_ratio_vs_bf16_v1": run.summary.get("ptq/mem_ratio_vs_bf16"),
                  "ptq/weights_mem_gib": measured["ptq/weights_mem_gib"],
                  "ptq/load_peak_mem_gib": measured["ptq/load_peak_mem_gib"],
                  "ptq/peak_inference_mem_gib": measured["ptq/peak_inference_mem_gib"],
                  "ptq/mem_measurement": MEM_MEASUREMENT + " (re-measured in job "
                                         f"{os.environ.get('SLURM_JOB_ID')}; accuracy reproduced: "
                                         f"{results['accuracy']:.4f})",
                  "cost/eval_peak_mem_gib_total": measured["ptq/peak_inference_mem_gib"],
                  "cost/peak_mem_gib_total": measured["ptq/peak_inference_mem_gib"]}
        ref_mem = bf16_reference_memory(src["source_run"]) if variant != "bf16" else None
        if ref_mem:
            update["ptq/mem_ratio_vs_bf16"] = round(measured["ptq/peak_inference_mem_gib"] / ref_mem, 3)
        run.summary.update(update)
        print(f"PTQ MEMORY CORRECTED {run_name}: {json.dumps(update)}")
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)
        shutil.rmtree(pred_dir, ignore_errors=True)
        if variant != "bf16":
            shutil.rmtree(model_dir, ignore_errors=True)


def worker(source_key: str, variant: str, attempt: int):
    import torch
    import pandas as pd
    from utils import wandb_logger, run_cost
    from utils.model_registry import get_spec
    from evaluation.evaluate import run_evaluation

    src = resolve_source(source_key)
    selftest = source_key == "selftest"
    run_name = f"{src['source_run']}_ptq-{variant}"
    watch = run_cost.Stopwatch()
    (wandb_logger.init_run if not selftest else (lambda **kw: None))(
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
        summary["ptq/model_size_gb"] = round(du_gb(model_dir), 3)

        measured, packed, results = load_and_evaluate(src, variant, model_dir, run_name, out_dir,
                                                      pred_dir, selftest, log_wandb=not selftest)
        wandb_logger.update_config({"packed_weight_report": json.dumps(packed)})
        summary.update(measured)
        ext = results["extended"]

        # Inference must run on the packed 4-bit weights: memory well below bf16
        if variant != "bf16" and not selftest:
            ref_mem = bf16_reference_memory(src["source_run"])
            if ref_mem:
                ratio = summary["ptq/peak_inference_mem_gib"] / ref_mem
                summary["ptq/mem_ratio_vs_bf16"] = round(ratio, 3)
                if ratio > 0.75:
                    summary["ptq/packed_weights_verified"] = False
                    raise RuntimeError(
                        f"{variant}: peak inference memory is {ratio:.0%} of bf16 - the weights "
                        f"do not stay packed during inference.")

        if selftest:
            keep = os.path.join(ptq_root(), src["source_run"], "selftest_preds")
            os.makedirs(keep, exist_ok=True)
            mine = pd.read_parquet(results["predictions_parquet"])
            mine.to_parquet(os.path.join(keep, f"{variant}.parquet"))
            ref16 = os.path.join(keep, "bf16.parquet")
            if variant != "bf16" and os.path.isfile(ref16):
                r = pd.read_parquet(ref16)
                cols = [f"logit_{l}" for l in "ABCDE"]
                print(f"SELFTEST {variant}: agreement with bf16 predictions = "
                      f"{float((r['pred_label'].to_numpy() == mine['pred_label'].to_numpy()).mean()):.3f} | "
                      f"mean |logit diff| = {float((r[cols].to_numpy() - mine[cols].to_numpy()).__abs__().mean()):.3f} | "
                      f"finite logits = {bool(mine[cols].notna().all().all())} | "
                      f"steady q/s = {ext['questions_per_second']:.2f}")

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
              f"pred_dist={[round(ext[f'pred_share_{l}'], 2) for l in 'ABCDE']} {json.dumps(summary)}")
        if not selftest:
            wandb_logger.finish_run()
    except Exception as e:
        traceback.print_exc()
        wandb_logger.update_summary({**summary, "ptq/error": f"{type(e).__name__}: {str(e)[:500]}",
                                     "ptq/attempt": attempt, "r2/complete": False})
        if not selftest:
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

def run_worker(source_key: str, variant: str, attempt: int, remeasure: bool = False) -> int:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", R2_ENV_NAME="medical_llm_r2 (venv on scratch)")
    cmd = [worker_python(), os.path.abspath(__file__), "--remeasure" if remeasure else "--worker",
           "--source", source_key, "--variant", variant, "--attempt", str(attempt)]
    label = "memory re-measurement of the logged run" if remeasure else f"attempt {attempt}"
    print(f"\n{'=' * 70}\n{source_key} / {variant} ({label})\n{'=' * 70}")
    return subprocess.run(cmd, cwd=PROJECT_ROOT, env=env).returncode


def drive_source(source_key: str, variants: list, failures: list) -> bool:
    """Returns False when the source had to be abandoned (bf16 reference failed)."""
    src = resolve_source(source_key)
    names = {v: f"{src['source_run']}_ptq-{v}" for v in variants}
    remeasure = [v for v in variants
                 if r2_run_status(names[v])[0] and needs_memory_remeasure(names[v])]
    if all(r2_run_status(n)[0] for n in names.values()) and not remeasure:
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
                if variant in remeasure:
                    if run_worker(source_key, variant, 1, remeasure=True) != 0:
                        failures.append(f"{names[variant]} (memory re-measurement failed; "
                                        f"the logged run is unchanged)")
                else:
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
    parser.add_argument("--remeasure", action="store_true",
                        help="Re-measure the memory of an already logged variant (internal).")
    parser.add_argument("--stage-only", action="store_true")
    parser.add_argument("--equivalence", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--source", default=None)
    parser.add_argument("--variant", default=None)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()

    if args.worker:
        worker(args.source, args.variant, args.attempt)
        return
    if args.remeasure:
        remeasure_memory(args.source, args.variant)
        return
    if args.stage_only:
        stage_source(resolve_source(args.source))
        return
    if args.equivalence:
        equivalence_check()
        return
    if args.selftest:
        # Toolchain check on a tiny public model: every variant end to end
        # (quantize, save, reload, packed-weight report, 50 questions), no W&B.
        src = SELFTEST_SOURCE
        stage_source(src)
        rcs = {}
        for variant in [v for v in args.variants.split(",") if v]:
            env = dict(os.environ)
            rcs[variant] = subprocess.run(
                [worker_python(), os.path.abspath(__file__), "--worker", "--source", "selftest",
                 "--variant", variant], cwd=PROJECT_ROOT, env=env).returncode
        shutil.rmtree(os.path.join(ptq_root(), src["source_run"]), ignore_errors=True)
        print(f"SELFTEST exit codes: {rcs}")
        sys.exit(0 if all(rc == 0 for rc in rcs.values()) else 1)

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
