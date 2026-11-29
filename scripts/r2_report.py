"""
Revision-R2 analysis report (no GPU). One W&B run: `revision-r2-report`
(job type `analysis`).

Inputs
  - new runs: W&B runs tagged `revision-r2`; their per-question predictions
    are downloaded from the `predictions-{run_name}` artifacts into a
    temporary directory that is deleted at the end
  - old runs: the prediction files under predictions/ (never modified)

Logged to W&B
  tables   summary, mcnemar, calibration, breakdown_classwise,
           breakdown_specialty, breakdown_level, breakdown_gold_label,
           extended_models, large_models_zeroshot, quantization, compute_cost,
           leakage_sensitivity, examples, example_predictions
  images   reliability/<model> (zero-shot / LoRA / full per model)
  artifact revision-r2-results (type results): the tables as LaTeX + the
           REVISION_R2_REPORT.md text (also stored in the run notes)

Usage
  python scripts/r2_report.py --dry-run
  python scripts/r2_report.py [--notes_file notes.md] [--preview | --no_wandb]
"""

import argparse
import glob
import os
import re
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
from common import PREDICTIONS_DIR, PROJECT_ROOT, R2_TAG, WANDB_ENTITY, WANDB_PROJECT  # noqa: E402
from utils.eval_metrics import extended_metrics  # noqa: E402
from utils.model_registry import REGISTRY  # noqa: E402
import calibration as calib  # noqa: E402
import stats as r1_stats  # noqa: E402
import breakdowns as r1_breakdowns  # noqa: E402
from make_paper_tables import sanitize_latex, check_tex_hygiene  # noqa: E402
from select_examples import select_examples  # noqa: E402

REPORT_RUN_NAME = "revision-r2-report"
NODE_PRICE_USD_PER_HOUR = 5.672   # g5.12xlarge on-demand list price, us-east-1 (assumption)
GPUS_PER_NODE = 4

# The nine 7-9B models of the extended comparison, in table order.
EXTENDED_MODELS = ["llama-3.1-8b", "jais-2-8b-chat", "fanar-1-9b-instruct",
                   "silma-9b-instruct-v1.0", "qwen2.5-7b-instruct",
                   "allam-7b-instruct-preview", "acegpt-v2-8b-chat",
                   "aya-expanse-8b", "command-r7b-arabic"]
# Llama and Jais were swept in July; the run with the SAME LoRA configuration
# the other seven models received (r=64, alpha=128, dropout 0.0, lr 2e-4) is
# `_lora_do0.0`. Their default r=16 run is reported alongside.
LORA_MATCHED_RUN = {"llama-3.1-8b": "llama-3.1-8b_s1-none_s2-lora_do0.0",
                    "jais-2-8b-chat": "jais-2-8b-chat_s1-none_s2-lora_do0.0"}
LARGE_MODELS = ["fanar-2-27b-instruct", "acegpt-v2-32b-chat"]


def pct(x) -> str:
    return "---" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * float(x):.2f}"


def fmt_ci(v, lo, hi) -> str:
    return "---" if v is None else f"{pct(v)} [{pct(lo)}, {pct(hi)}]"


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def load_old_predictions(predictions_dir: str) -> dict:
    return {os.path.splitext(os.path.basename(p))[0]: pd.read_parquet(p)
            for p in sorted(glob.glob(os.path.join(predictions_dir, "*.parquet")))}


def collect_new_runs(tmp_dir: str) -> tuple[dict, dict, list]:
    """
    Returns (predictions {run_name: df}, info {run_name: {...}}, all_r2_runs).
    Only finished runs with eval/accuracy count as results; when a name was
    attempted several times (e.g. the SILMA memory ladder) the finished one wins.
    """
    import wandb
    api = wandb.Api(timeout=120)
    path = f"{WANDB_ENTITY}/{WANDB_PROJECT}"
    listed = [r for r in api.runs(path, filters={"tags": {"$in": [R2_TAG]}})
              if r.name != REPORT_RUN_NAME]
    all_runs = [{"name": r.name, "id": r.id, "state": r.state,
                 "runtime_s": r.summary.get("_runtime") or 0.0} for r in listed]
    preds, info = {}, {}
    for stub in listed:
        if stub.state != "finished":
            continue
        run = api.run(f"{path}/{stub.id}")          # full config (list views are trimmed)
        summ = {k: v for k, v in run.summary.items()
                if isinstance(v, (int, float, str, bool)) or v is None}
        record = {"id": run.id, "url": run.url, "summary": summ, "config": dict(run.config)}
        if summ.get("equivalence/agreement") is not None:
            for entry in all_runs:
                if entry["id"] == run.id:
                    entry["equivalence"] = {
                        "agreement": summ["equivalence/agreement"],
                        "questions": summ.get("equivalence/questions"),
                        "passed": summ.get("equivalence/passed"),
                        "env": {k: v for k, v in run.config.items() if k.startswith("pkg_")},
                        "url": run.url}
            continue
        if summ.get("eval/accuracy") is None:
            if summ.get("feasibility/practical") is False:
                info[run.name] = record              # feasibility-only (impractical) run
            continue
        art_dir = os.path.join(tmp_dir, run.name)
        artifact = api.artifact(f"{path}/predictions-{run.name}:latest", type="predictions")
        artifact.download(root=art_dir)
        files = glob.glob(os.path.join(art_dir, "*.parquet"))
        if len(files) != 1:
            raise RuntimeError(f"{run.name}: expected one parquet in the artifact, got {files}")
        df = pd.read_parquet(files[0])
        from evaluation.evaluate import assert_full_test_set
        assert_full_test_set(df["question_id"])
        acc = float((df["gold_label"] == df["pred_label"]).mean())
        if abs(acc - float(summ["eval/accuracy"])) > 1e-9:
            raise RuntimeError(f"{run.name}: artifact accuracy {acc} != W&B summary "
                               f"{summ['eval/accuracy']}")
        preds[run.name] = df
        info[run.name] = record
    return preds, info, all_runs


def duplicate_question_ids() -> tuple[set, set]:
    """Test question_ids that also occur in the cleaned MedAraBench training
    data: (same stem + same option set, same stem only)."""
    from data.read_data import load_medarabench
    from data.clean_data import clean_medarabench
    from data.leakage import keys_of
    data_dir = os.path.join(PROJECT_ROOT, "Files/datasets/")
    train = clean_medarabench(load_medarabench(split="train", data_dir=data_dir))
    test = clean_medarabench(load_medarabench(split="test", data_dir=data_dir))
    ids = [int(q) for q in test["question_id"]]
    out = []
    for level in ("full", "stem"):
        train_keys = set(keys_of(train, level))
        out.append({q for q, k in zip(ids, keys_of(test, level)) if k in train_keys})
    return out[0], out[1]


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def metrics_cache(preds: dict) -> dict:
    return {name: extended_metrics(df, n_boot=1000, seed=0) for name, df in preds.items()}


def summary_table(new_preds, info, metrics) -> pd.DataFrame:
    rows = []
    for name in sorted(new_preds):
        m, s, c = metrics[name], info[name]["summary"], info[name]["config"]
        rows.append({
            "run_name": name,
            "accuracy": m["accuracy"], "acc_ci_lo": m["acc_ci_lo"], "acc_ci_hi": m["acc_ci_hi"],
            "macro_f1": m["macro_f1"], "f1_ci_lo": m["f1_ci_lo"], "f1_ci_hi": m["f1_ci_hi"],
            "ece": m["ece"], "brier": m["brier"], "nll": m["nll"], "tie_rate": m["tie_rate"],
            **{f"pred_share_{l}": m[f"pred_share_{l}"] for l in "ABCDE"},
            "train_precision": c.get("train_precision"),
            "inference_precision": c.get("inference_precision"),
            "quantization": c.get("quantization"),
            "lora_r": c.get("effective_lora_r"), "lora_alpha": c.get("effective_lora_alpha"),
            "lora_dropout": c.get("effective_lora_dropout"),
            "per_device_batch": c.get("effective_per_device_train_batch_size"),
            "grad_accum": c.get("effective_gradient_accumulation_steps"),
            "seed": c.get("effective_seed", c.get("seed")),
            "trainable_params": s.get("cost/trainable_params"),
            "wall_time_h": (s.get("cost/wall_time_s") or 0) / 3600,
            "gpu_hours": s.get("cost/gpu_hours"),
            "peak_mem_gib_total": s.get("cost/peak_mem_gib_total"),
            "env": c.get("env_name"),
            "transformers": c.get("pkg_transformers"), "torch": c.get("pkg_torch"),
            "peft": c.get("pkg_peft"), "bitsandbytes": c.get("pkg_bitsandbytes"),
            "run_note": c.get("run_note"),
            "url": info[name]["url"],
        })
    return pd.DataFrame(rows)


def mcnemar_table(all_preds: dict, new_preds: dict) -> pd.DataFrame:
    pairs = []
    for name in sorted(new_preds):
        m = re.match(r"^(?P<short>.+)_s1-none_s2-(lora|qlora)$", name)
        if m and f"{m.group('short')}_s1-none_s2-none" in all_preds:
            pairs.append(("fine-tuned vs zero-shot", name, f"{m.group('short')}_s1-none_s2-none"))
        if name == common.SILMA_FULL_RUN and "silma-9b-instruct-v1.0_s1-none_s2-lora" in all_preds:
            pairs.append(("full vs LoRA", name, "silma-9b-instruct-v1.0_s1-none_s2-lora"))
        m = re.match(r"^(?P<src>.+)_ptq-(nf4|gptq4|awq4)$", name)
        if m and m.group("src") in all_preds:
            pairs.append(("quantized vs bf16", name, m.group("src")))
    rows = []
    for kind, a, b in pairs:
        gold, pa, pb = r1_stats.align_pair(all_preds[a], all_preds[b])
        test = r1_stats.mcnemar_test(pa == gold, pb == gold)
        rows.append({"contrast": kind, "run_a": a, "run_b": b, "n": len(gold),
                     "acc_a": float((pa == gold).mean()), "acc_b": float((pb == gold).mean()),
                     "acc_delta": float((pa == gold).mean() - (pb == gold).mean()),
                     "a_right_b_wrong": test["mcnemar_b"], "a_wrong_b_right": test["mcnemar_c"],
                     "statistic": test["mcnemar_stat"], "p_value": test["mcnemar_p"],
                     "test": test["mcnemar_kind"],
                     "prediction_agreement": float((pa == pb).mean())})
    return pd.DataFrame(rows)


def leakage_table(all_preds: dict, dup_ids: set, stem_ids: set) -> pd.DataFrame:
    rows = []
    for name, df in sorted(all_preds.items()):
        correct = (df["gold_label"] == df["pred_label"]).to_numpy()
        dup = df["question_id"].isin(dup_ids).to_numpy()
        stem = df["question_id"].isin(stem_ids).to_numpy()
        clean = df[~dup]
        ci = extended_metrics(clean, n_boot=1000, seed=0)
        rows.append({"run_name": name, "acc_all": float(correct.mean()),
                     "acc_duplicated": float(correct[dup].mean()), "n_duplicated": int(dup.sum()),
                     "acc_clean": ci["accuracy"], "acc_clean_ci_lo": ci["acc_ci_lo"],
                     "acc_clean_ci_hi": ci["acc_ci_hi"], "macro_f1_clean": ci["macro_f1"],
                     "n_clean": int((~dup).sum()),
                     "acc_clean_strict": float(correct[~stem].mean()),
                     "n_clean_strict": int((~stem).sum())})
    return pd.DataFrame(rows)


def extended_models_table(all_preds, metrics, leak: pd.DataFrame) -> pd.DataFrame:
    clean = leak.set_index("run_name")["acc_clean"].to_dict()
    rows = []

    def cell(run, label, short, flag=""):
        if run not in all_preds:
            rows.append({"model": short, "setting": label, "run_name": None, "note": "not available"})
            return
        m = metrics[run]
        rows.append({"model": short, "setting": label, "run_name": run,
                     "accuracy": m["accuracy"], "acc_ci_lo": m["acc_ci_lo"], "acc_ci_hi": m["acc_ci_hi"],
                     "macro_f1": m["macro_f1"], "f1_ci_lo": m["f1_ci_lo"], "f1_ci_hi": m["f1_ci_hi"],
                     "acc_clean_subset": clean.get(run), "note": flag})

    for short in EXTENDED_MODELS:
        cell(f"{short}_s1-none_s2-none", "zero-shot", short)
        matched = LORA_MATCHED_RUN.get(short)
        if matched:
            cell(matched, "LoRA", short, "r=64/alpha=128/dropout 0.0 (sweep run, same config as the other models)")
            cell(f"{short}_s1-none_s2-lora", "LoRA (default r=16)", short, "default configuration")
        elif f"{short}_s1-none_s2-lora" in all_preds:
            cell(f"{short}_s1-none_s2-lora", "LoRA", short)
        elif f"{short}_s1-none_s2-qlora" in all_preds:
            cell(f"{short}_s1-none_s2-qlora", "QLoRA", short, "QLoRA: 4-bit base")
        else:
            cell(f"{short}_s1-none_s2-lora", "LoRA", short)
        if f"{short}_s1-none_s2-full" in all_preds:
            cell(f"{short}_s1-none_s2-full", "full", short)
        elif short == "silma-9b-instruct-v1.0" and common.SILMA_QLORA_RUN in all_preds:
            cell(common.SILMA_QLORA_RUN, "QLoRA (full FT infeasible)", short, "QLoRA: 4-bit base")
    return pd.DataFrame(rows)


def large_models_table(info, metrics) -> pd.DataFrame:
    rows = []
    for name, rec in sorted(info.items()):
        if not any(name.startswith(s + "_") for s in LARGE_MODELS):
            continue
        s, c, m = rec["summary"], rec["config"], metrics.get(name)
        rows.append({
            "run_name": name, "inference_precision": c.get("inference_precision"),
            "quantization": c.get("quantization"),
            "practical": s.get("feasibility/practical"),
            "load_time_s": s.get("feasibility/load_time_s"),
            "seconds_per_question": s.get("feasibility/seconds_per_question"),
            "projected_hours_full_test": s.get("feasibility/projected_hours_full_test"),
            "peak_mem_gib_total": s.get("cost/eval_peak_mem_gib_total",
                                        s.get("feasibility/eval_peak_mem_gib_total")),
            **{f"peak_mem_gib_gpu{i}": s.get(f"cost/eval_peak_mem_gib_gpu{i}") for i in range(4)},
            "accuracy": m and m["accuracy"], "acc_ci_lo": m and m["acc_ci_lo"],
            "acc_ci_hi": m and m["acc_ci_hi"], "macro_f1": m and m["macro_f1"],
            "f1_ci_lo": m and m["f1_ci_lo"], "f1_ci_hi": m and m["f1_ci_hi"],
            "wall_time_h": (s.get("cost/wall_time_s") or 0) / 3600, "url": rec["url"],
        })
    return pd.DataFrame(rows)


def quantization_table(all_preds, info, metrics) -> pd.DataFrame:
    rows = []
    sources = sorted({re.sub(r"_ptq-.*$", "", n) for n in info if "_ptq-" in n})
    for src in sources:
        if src in all_preds:
            m = metrics[src]
            rows.append({"source_run": src, "variant": "bf16 (July run)", "run_name": src,
                         "accuracy": m["accuracy"], "acc_ci_lo": m["acc_ci_lo"],
                         "acc_ci_hi": m["acc_ci_hi"], "macro_f1": m["macro_f1"],
                         "f1_ci_lo": m["f1_ci_lo"], "f1_ci_hi": m["f1_ci_hi"]})
        order = {"bf16": 0, "nf4": 1, "gptq4": 2, "awq4": 3}
        for name, rec in sorted(info.items(), key=lambda kv: (order.get(kv[0].split("_ptq-")[-1], 9), kv[0])):
            if not name.startswith(src + "_ptq-") or name not in all_preds:
                continue
            m, s = metrics[name], rec["summary"]
            rows.append({"source_run": src, "variant": name.split("_ptq-")[1], "run_name": name,
                         "accuracy": m["accuracy"], "acc_ci_lo": m["acc_ci_lo"],
                         "acc_ci_hi": m["acc_ci_hi"], "macro_f1": m["macro_f1"],
                         "f1_ci_lo": m["f1_ci_lo"], "f1_ci_hi": m["f1_ci_hi"],
                         "agreement_with_source_run": s.get("ptq/agreement_with_source_run"),
                         "weights_mem_gib": s.get("ptq/weights_mem_gib"),
                         "peak_inference_mem_gib": s.get("ptq/peak_inference_mem_gib"),
                         "mem_ratio_vs_bf16": s.get("ptq/mem_ratio_vs_bf16"),
                         "mem_measurement": s.get("ptq/mem_measurement",
                                                  "v1: peak counter not reset after loading "
                                                  "(upper bound of the inference peak)"),
                         "model_size_gb": s.get("ptq/model_size_gb"),
                         "questions_per_second": s.get("ptq/questions_per_second"),
                         "quantization_wall_time_s": s.get("ptq/quantization_wall_time_s"),
                         "packed_weights_verified": s.get("ptq/packed_weights_verified"),
                         "runtime": s.get("ptq/runtime"), "url": rec["url"]})
    return pd.DataFrame(rows)


def compute_cost_table(info) -> pd.DataFrame:
    rows = []
    for name, rec in sorted(info.items()):
        s = rec["summary"]
        rows.append({"run_name": name,
                     "wall_time_h": (s.get("cost/wall_time_s") or 0) / 3600,
                     "train_wall_time_h": (s.get("cost/train_wall_time_s") or 0) / 3600,
                     "eval_wall_time_h": (s.get("cost/eval_wall_time_s") or 0) / 3600,
                     "gpu_hours": s.get("cost/gpu_hours"),
                     "train_peak_mem_gib_total": s.get("cost/train_peak_mem_gib_total"),
                     "eval_peak_mem_gib_total": s.get("cost/eval_peak_mem_gib_total"),
                     **{f"train_peak_mem_gib_gpu{i}": s.get(f"cost/train_peak_mem_gib_gpu{i}")
                        for i in range(4)},
                     "trainable_params": s.get("cost/trainable_params")})
    return pd.DataFrame(rows)


def breakdown_tables(new_preds: dict) -> dict:
    out = {}
    classwise = []
    for name, df in sorted(new_preds.items()):
        rep = r1_breakdowns.classwise_report(df)
        rep.insert(0, "run_name", name)
        classwise.append(rep)
    out["breakdown_classwise"] = pd.concat(classwise, ignore_index=True) if classwise else pd.DataFrame()
    for column, order, key in [("umbrella_specialty", None, "breakdown_specialty"),
                               ("level", r1_breakdowns.LEVELS, "breakdown_level"),
                               ("gold_label", r1_breakdowns.LETTERS, "breakdown_gold_label")]:
        table = r1_breakdowns.build_breakdown_table(new_preds, column, order)
        table = table.reset_index().rename(columns={"index": "run_name"})
        table.columns = [str(c) for c in table.columns]
        out[key] = table
    return out


def reliability_figures(all_preds: dict, out_dir: str) -> dict:
    figs = {}
    shorts = sorted({spec.short_name for spec in REGISTRY.values()})
    for short in shorts:
        curves = {}
        for label, run in [("zero-shot", f"{short}_s1-none_s2-none"),
                           ("LoRA", LORA_MATCHED_RUN.get(short, f"{short}_s1-none_s2-lora")),
                           ("QLoRA", f"{short}_s1-none_s2-qlora"),
                           ("full", f"{short}_s1-none_s2-full")]:
            if run in all_preds and not (label == "QLoRA" and "LoRA" in curves):
                curves[label] = all_preds[run]
        if curves:
            path = os.path.join(out_dir, f"reliability_{short}.png")
            calib.reliability_diagram(curves, short, path)
            figs[short] = path
    return figs


# ---------------------------------------------------------------------------
# LaTeX (ASCII only, --- for dashes, \% for percent, booktabs)
# ---------------------------------------------------------------------------

def _tex(name: str) -> str:
    return str(name).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def _table(caption, label, colspec, header, body_rows, wide=False) -> str:
    env = "table*" if wide else "table"
    lines = ["% Auto-generated by scripts/r2_report.py --- do not edit by hand.",
             "% Requires \\usepackage{booktabs}.",
             f"\\begin{{{env}}}[t]", "\\centering", f"\\caption{{{caption}}}",
             f"\\label{{{label}}}", f"\\begin{{tabular}}{{{colspec}}}", "\\toprule",
             header + " \\\\", "\\midrule"]
    lines += [r + " \\\\" for r in body_rows]
    lines += ["\\bottomrule", "\\end{tabular}", f"\\end{{{env}}}", ""]
    return sanitize_latex("\n".join(lines))


def latex_tables(ext, large, quant, cost, cal, mcn) -> dict:
    tex = {}
    rows = []
    for _, r in ext.iterrows():
        if r.get("run_name") is None or pd.isna(r.get("accuracy")):
            rows.append(f"{_tex(r['model'])} & {_tex(r['setting'])} & --- & --- & ---")
            continue
        rows.append(f"{_tex(r['model'])} & {_tex(r['setting'])} & "
                    f"{fmt_ci(r['accuracy'], r['acc_ci_lo'], r['acc_ci_hi'])} & "
                    f"{fmt_ci(r['macro_f1'], r['f1_ci_lo'], r['f1_ci_hi'])} & "
                    f"{pct(r['acc_clean_subset'])}")
    tex["extended_models.tex"] = _table(
        "Extended model comparison on the cleaned MedAraBench test set (4{,}761 questions): "
        "accuracy and Macro F1 (\\%) with 95\\% bootstrap confidence intervals (1{,}000 resamples). "
        "The last column is accuracy on the test questions that do not also occur in the "
        "training data.",
        "tab:extended-models", "llccc",
        "Model & Setting & Accuracy (\\%) & Macro F1 (\\%) & Acc.\\ non-dup.\\ (\\%)", rows, wide=True)

    rows = []
    for _, r in large.iterrows():
        acc = "---" if pd.isna(r.get("accuracy")) else fmt_ci(r["accuracy"], r["acc_ci_lo"], r["acc_ci_hi"])
        f1 = "---" if pd.isna(r.get("macro_f1")) else fmt_ci(r["macro_f1"], r["f1_ci_lo"], r["f1_ci_hi"])
        mem = "---" if pd.isna(r.get("peak_mem_gib_total")) else f"{r['peak_mem_gib_total']:.1f}"
        spq = "---" if pd.isna(r.get("seconds_per_question")) else f"{r['seconds_per_question']:.2f}"
        rows.append(f"{_tex(r['run_name'])} & {_tex(r['inference_precision'])} & {acc} & {f1} & {mem} & {spq}")
    tex["large_models_zeroshot.tex"] = _table(
        "Zero-shot reference results for the large models on one 4$\\times$A10G node.",
        "tab:large-models", "llcccc",
        "Run & Precision & Accuracy (\\%) & Macro F1 (\\%) & Peak GPU mem.\\ (GiB) & s/question",
        rows, wide=True)

    rows = []
    for _, r in quant.iterrows():
        def num(key, fmt):
            v = r.get(key)
            return "---" if v is None or pd.isna(v) else fmt.format(v)
        rows.append(f"{_tex(r['source_run'])} & {_tex(r['variant'])} & "
                    f"{fmt_ci(r['accuracy'], r['acc_ci_lo'], r['acc_ci_hi'])} & "
                    f"{fmt_ci(r['macro_f1'], r['f1_ci_lo'], r['f1_ci_hi'])} & "
                    f"{num('peak_inference_mem_gib', '{:.1f}')} & {num('model_size_gb', '{:.1f}')} & "
                    f"{num('questions_per_second', '{:.1f}')}")
    tex["quantization.tex"] = _table(
        "4-bit post-training quantization of the best fine-tuned checkpoints.",
        "tab:quantization", "llccccc",
        "Source run & Variant & Accuracy (\\%) & Macro F1 (\\%) & Peak mem.\\ (GiB) & Size (GB) & Questions/s",
        rows, wide=True)

    rows = []
    for _, r in cost.iterrows():
        def num(key, fmt="{:.2f}"):
            v = r.get(key)
            return "---" if v is None or pd.isna(v) else fmt.format(v)
        tp = r.get("trainable_params")
        tp = "---" if tp is None or pd.isna(tp) else f"{int(tp):,}".replace(",", "{,}")
        rows.append(f"{_tex(r['run_name'])} & {num('wall_time_h')} & {num('gpu_hours')} & "
                    f"{num('train_peak_mem_gib_total', '{:.1f}')} & {num('eval_peak_mem_gib_total', '{:.1f}')} & {tp}")
    tex["compute_cost.tex"] = _table(
        "Compute cost of the revision runs (one g5.12xlarge node, 4$\\times$A10G 24\\,GB).",
        "tab:compute-cost", "lccccc",
        "Run & Wall time (h) & GPU-hours & Train peak mem.\\ (GiB) & Eval peak mem.\\ (GiB) & Trainable params",
        rows, wide=True)

    rows = [f"{_tex(r['run_name'])} & {pct(r['accuracy'])} & {pct(r['mean_confidence'])} & "
            f"{r['ece']:.3f} [{r['ece_ci_lo']:.3f}, {r['ece_ci_hi']:.3f}] & {r['brier']:.3f} & "
            f"{r['nll']:.3f} & {pct(r['tie_rate'])}" for _, r in cal.iterrows()]
    tex["calibration.tex"] = _table(
        "Calibration of every configuration: ECE (15 equal-width bins, 95\\% bootstrap interval), "
        "Brier score, negative log-likelihood and exact top-two tie rate.",
        "tab:calibration", "lcccccc",
        "Configuration & Acc.\\ (\\%) & Mean conf.\\ (\\%) & ECE & Brier & NLL & Ties (\\%)",
        rows, wide=True)

    rows = [f"{_tex(r['run_a'])} & {_tex(r['run_b'])} & {pct(r['acc_delta'])} & "
            f"{int(r['a_right_b_wrong'])} / {int(r['a_wrong_b_right'])} & {r['p_value']:.4g}"
            for _, r in mcn.iterrows()]
    tex["mcnemar.tex"] = _table(
        "Paired McNemar tests on accuracy for the revision contrasts.",
        "tab:r2-mcnemar", "llccc",
        "Run A & Run B & $\\Delta$Acc (\\%) & A only / B only correct & $p$", rows, wide=True)
    return tex


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def markdown_report(summary, ext, large, quant, mcn, leak, all_runs, info, notes: str,
                    ece_check: list, examples: dict, node_hours: float | None = None) -> str:
    L = ["# Revision R2 report", ""]
    L += ["## Summary of new runs", "",
          "| Run | Acc % [95% CI] | Macro-F1 % [95% CI] | ECE | Brier | NLL | Ties % | Precision | GPU-h |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        # quantized runs: the precision that matters is the one used at inference
        prec = (r["inference_precision"] if "_ptq-" in r["run_name"]
                else r["train_precision"] or r["inference_precision"])
        gh = "n/a" if r["gpu_hours"] is None or pd.isna(r["gpu_hours"]) else f"{r['gpu_hours']:.2f}"
        L.append(f"| {r['run_name']} | {fmt_ci(r['accuracy'], r['acc_ci_lo'], r['acc_ci_hi'])} | "
                 f"{fmt_ci(r['macro_f1'], r['f1_ci_lo'], r['f1_ci_hi'])} | {r['ece']:.3f} | "
                 f"{r['brier']:.3f} | {r['nll']:.3f} | {pct(r['tie_rate'])} | {prec} | {gh} |")
    L += ["", "## Extended models (nine 7-9B models)", "",
          "| Model | Setting | Acc % [95% CI] | Macro-F1 % [95% CI] | Acc % on non-duplicated questions | Note |",
          "|---|---|---|---|---|---|"]
    for _, r in ext.iterrows():
        if r.get("run_name") is None or pd.isna(r.get("accuracy")):
            L.append(f"| {r['model']} | {r['setting']} | not available | | | {r.get('note', '')} |")
        else:
            L.append(f"| {r['model']} | {r['setting']} | {fmt_ci(r['accuracy'], r['acc_ci_lo'], r['acc_ci_hi'])} | "
                     f"{fmt_ci(r['macro_f1'], r['f1_ci_lo'], r['f1_ci_hi'])} | {pct(r['acc_clean_subset'])} | {r.get('note') or ''} |")
    n_dup = int(leak["n_duplicated"].iloc[0]) if len(leak) else 0
    L += ["", "## Test questions that also occur in the training data", "",
          f"{n_dup} of the 4,761 test questions have the same question stem and the same option set "
          "as a question in the cleaned MedAraBench training data. All runs (July and revision) were "
          "trained on the same split, so they are comparable with each other; the table "
          "`leakage_sensitivity` and the last column above give every run's accuracy without those questions.", ""]
    L += ["## Large models (zero-shot)", ""]
    if len(large):
        L += ["| Run | Precision | Practical | Load s | s/question | Peak mem GiB | Acc % [95% CI] |", "|---|---|---|---|---|---|---|"]
        for _, r in large.iterrows():
            acc = "not run" if pd.isna(r.get("accuracy")) else fmt_ci(r["accuracy"], r["acc_ci_lo"], r["acc_ci_hi"])
            L.append(f"| {r['run_name']} | {r['inference_precision']} | {r['practical']} | {r['load_time_s']} | "
                     f"{r['seconds_per_question']} | {r['peak_mem_gib_total']} | {acc} |")
    else:
        L.append("No large-model run finished.")
    L += ["", "## Post-training quantization", ""]
    if len(quant):
        L += ["| Source | Variant | Acc % [95% CI] | Macro-F1 % | Same answer as bf16 % | Weights GiB | Peak mem GiB | Size GB | Questions/s | Quantization s | Packed weights verified |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in quant.iterrows():
            g = lambda k: "" if r.get(k) is None or pd.isna(r.get(k)) else r.get(k)
            agree = "" if g("agreement_with_source_run") == "" else pct(r["agreement_with_source_run"])
            L.append(f"| {r['source_run']} | {r['variant']} | {fmt_ci(r['accuracy'], r['acc_ci_lo'], r['acc_ci_hi'])} | "
                     f"{pct(r['macro_f1'])} | {agree} | {g('weights_mem_gib')} | "
                     f"{g('peak_inference_mem_gib')} | {g('model_size_gb')} | "
                     f"{g('questions_per_second')} | {g('quantization_wall_time_s')} | "
                     f"{g('packed_weights_verified')} |")
        L += ["", "Weights = GPU memory allocated after loading; peak = highest allocation during "
                  "inference on the full test set (batch 16, one A10G). Size = files on disk. "
                  "The bf16 row is the merged checkpoint evaluated in the quantization environment; "
                  "\"Same answer as bf16\" compares predictions with the July run question by question."]
    else:
        L.append("No quantization run finished.")
    L += ["", "## McNemar tests", "", "| Contrast | Run A | Run B | dAcc % | A only / B only correct | p |", "|---|---|---|---|---|---|"]
    for _, r in mcn.iterrows():
        L.append(f"| {r['contrast']} | {r['run_a']} | {r['run_b']} | {pct(r['acc_delta'])} | "
                 f"{int(r['a_right_b_wrong'])} / {int(r['a_wrong_b_right'])} | {r['p_value']:.4g} |")
    L += ["", "## Calibration implementation check", ""]
    for name, value, ref, ok in ece_check:
        shown = "missing" if value is None else f"{value:.4f}"
        L.append(f"- {name}: ECE {shown} (reference {ref}) - {'OK' if ok else 'MISMATCH'}")
    finished_h = sum((rec["summary"].get("cost/wall_time_s") or 0) for rec in info.values()) / 3600
    failed = [r for r in all_runs if r["state"] != "finished"]
    finished_names = {r["name"] for r in all_runs if r["state"] == "finished"}
    counts = {}
    for r in failed:
        counts[r["name"]] = counts.get(r["name"], 0) + 1
    failed_txt = "; ".join(
        f"{name} x{n} ({'superseded by a finished run' if name in finished_names else 'no finished run'})"
        for name, n in sorted(counts.items())) or "none"
    L += ["", "## Compute", "",
          f"- W&B runs tagged {R2_TAG}: {len(all_runs)}, of which {len(all_runs) - len(failed)} finished. "
          f"Failed attempts kept as evidence: {failed_txt}.",
          f"- Wall time logged by the finished runs: {finished_h:.2f} h."]
    if node_hours:
        L += [f"- SLURM node time of all revision jobs, including failed ones and model downloads "
              f"(sacct): {node_hours:.2f} h = {node_hours * GPUS_PER_NODE:.1f} GPU-hours on a 4-GPU node.",
              f"- Estimated cost at {NODE_PRICE_USD_PER_HOUR} USD/h (g5.12xlarge on-demand list price, "
              f"an assumption): {node_hours * NODE_PRICE_USD_PER_HOUR:.0f} USD. Node boot and idle time "
              "between jobs are not included."]
    else:
        L += [f"- Estimated cost of that time at {NODE_PRICE_USD_PER_HOUR} USD/h (g5.12xlarge on-demand "
              f"list price, an assumption): {finished_h * NODE_PRICE_USD_PER_HOUR:.0f} USD, excluding "
              "failed attempts, model downloads and node boot."]
    L += ["", "## Environment equivalence (quantization env vs published env)", ""]
    eq = [r["equivalence"] for r in all_runs if r.get("equivalence")]
    if eq:
        for e in eq:
            L.append(f"- Qwen2.5-7B zero-shot, first {e['questions']} test questions: "
                     f"{100 * e['agreement']:.2f}% identical predictions to the July run "
                     f"({'passed' if e['passed'] else 'FAILED'} the 99% requirement); "
                     f"torch {e['env'].get('pkg_torch')}, transformers {e['env'].get('pkg_transformers')}; {e['url']}")
    else:
        L.append("- No environment-equivalence run was logged (no second environment was used).")
    L += ["", "## Examples for the figure", "", f"Rule: {examples.get('rule', '')}", ""]
    for ex in examples.get("examples", []):
        L.append(f"- {ex['category']}: question_id {ex['question_id']} ({ex['n_candidates']} candidates)")
    L += ["", "## Deviations, outcomes and storage", "", notes.strip() or "(no notes supplied)", ""]
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no_wandb", action="store_true",
                        help="Offline test: old prediction files only, nothing logged.")
    parser.add_argument("--preview", action="store_true",
                        help="Read the revision-r2 runs from W&B and build everything, but "
                             "create no W&B run (use with --keep_dir to inspect the files).")
    parser.add_argument("--predictions_dir", default=PREDICTIONS_DIR)
    parser.add_argument("--notes_file", default=None,
                        help="Markdown with deviations, outcomes and the storage report.")
    parser.add_argument("--node_hours", type=float, default=None,
                        help="SLURM node time of all revision jobs (sacct), for the cost estimate.")
    parser.add_argument("--keep_dir", default=None,
                        help="Testing only: copy the generated files here before cleanup.")
    args = parser.parse_args()

    if args.dry_run:
        print(f"WOULD CREATE W&B run {WANDB_ENTITY}/{WANDB_PROJECT}/{REPORT_RUN_NAME} (job type analysis): "
              "download prediction artifacts of all revision-r2 runs to a temp dir, compute summary / "
              "mcnemar / calibration / breakdowns / extended_models / large_models_zeroshot / "
              "quantization / compute_cost / leakage_sensitivity / examples, log tables + reliability "
              "diagrams + artifact revision-r2-results, delete the temp dir.")
        return

    tmp = tempfile.mkdtemp(prefix="r2_report_")
    try:
        old_preds = load_old_predictions(args.predictions_dir)
        if args.no_wandb:
            new_preds, info, all_runs = {}, {}, []
        else:
            new_preds, info, all_runs = collect_new_runs(os.path.join(tmp, "artifacts"))
        clash = set(old_preds) & set(new_preds)
        if clash:
            raise RuntimeError(f"Run names exist both in predictions/ and as new runs: {clash}")
        all_preds = {**old_preds, **new_preds}
        print(f"Old runs: {len(old_preds)} | new runs with predictions: {len(new_preds)} | "
              f"r2-tagged W&B runs: {len(all_runs)}")

        metrics = metrics_cache(all_preds)
        dup_ids, stem_ids = duplicate_question_ids()
        ece_check = calib.check_reference(all_preds)
        if not all(ok for *_, ok in ece_check):
            raise RuntimeError(f"ECE reference check failed: {ece_check}")

        summary = summary_table(new_preds, info, metrics)
        mcn = mcnemar_table(all_preds, new_preds)
        cal = calib.calibration_table(all_preds)
        leak = leakage_table(all_preds, dup_ids, stem_ids)
        ext = extended_models_table(all_preds, metrics, leak)
        large = large_models_table(info, metrics)
        quant = quantization_table(all_preds, info, metrics)
        cost = compute_cost_table(info)
        breakdowns = breakdown_tables(new_preds) if new_preds else {}
        examples = select_examples(all_preds, seed=0)

        fig_dir = os.path.join(tmp, "figures")
        os.makedirs(fig_dir)
        figures = reliability_figures(all_preds, fig_dir)

        notes = open(args.notes_file, encoding="utf-8").read() if args.notes_file else ""
        report_md = markdown_report(summary, ext, large, quant, mcn, leak, all_runs, info,
                                    notes, ece_check, examples, node_hours=args.node_hours)

        res_dir = os.path.join(tmp, "results")
        os.makedirs(res_dir)
        for fname, text in latex_tables(ext, large, quant, cost, cal, mcn).items():
            path = os.path.join(res_dir, fname)
            with open(path, "w", encoding="ascii") as f:
                f.write(text)
            check_tex_hygiene(path)
        with open(os.path.join(res_dir, "REVISION_R2_REPORT.md"), "w", encoding="utf-8") as f:
            f.write(report_md)
        for name, table in {"summary": summary, "mcnemar": mcn, "calibration": cal,
                            "leakage_sensitivity": leak, "extended_models": ext,
                            "large_models_zeroshot": large, "quantization": quant,
                            "compute_cost": cost, **breakdowns}.items():
            table.to_csv(os.path.join(res_dir, f"{name}.csv"), index=False)

        ex_rows, ex_pred_rows = [], []
        for ex in examples["examples"]:
            if ex["question_id"] is None:
                continue
            ex_rows.append({"category": ex["category"], "question_id": ex["question_id"],
                            "question": ex["question"],
                            **{f"option_{l}": ex["options"].get(l, "") for l in "ABCDE"},
                            "gold": ex["gold"], "specialty": ex["specialty"], "level": ex["level"],
                            "n_candidates": ex["n_candidates"]})
            for run, pred in ex["predictions"].items():
                ex_pred_rows.append({"category": ex["category"], "question_id": ex["question_id"],
                                     "run_name": run, "prediction": pred, "gold": ex["gold"],
                                     "correct": pred == ex["gold"]})
        ex_table, ex_pred_table = pd.DataFrame(ex_rows), pd.DataFrame(ex_pred_rows)

        if args.keep_dir:
            shutil.copytree(res_dir, args.keep_dir, dirs_exist_ok=True)
            shutil.copytree(fig_dir, os.path.join(args.keep_dir, "figures"), dirs_exist_ok=True)

        if args.no_wandb or args.preview:
            print(report_md if args.preview else report_md[:3000])
            print(f"\n[{'preview' if args.preview else 'offline test'}] tables: "
                  f"{sorted(os.listdir(res_dir))}; figures: {len(figures)}")
            return

        import wandb
        run = wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, name=REPORT_RUN_NAME,
                         job_type="analysis", tags=[R2_TAG], dir=tmp,
                         config={"n_new_runs": len(new_preds), "n_old_runs": len(old_preds),
                                 "bootstrap_resamples": 1000, "bootstrap_seed": 0, "ece_bins": 15,
                                 "examples_rule": examples["rule"],
                                 "n_test_questions_duplicated_in_train": len(dup_ids),
                                 "n_test_questions_sharing_stem_with_train": len(stem_ids)})
        tables = {"summary": summary, "mcnemar": mcn, "calibration": cal,
                  "leakage_sensitivity": leak, "extended_models": ext,
                  "large_models_zeroshot": large, "quantization": quant, "compute_cost": cost,
                  "examples": ex_table, "example_predictions": ex_pred_table, **breakdowns}
        for name, table in tables.items():
            wandb.log({name: wandb.Table(dataframe=table.astype(object).where(table.notna(), None))})
        wandb.log({f"reliability/{short}": wandb.Image(path) for short, path in figures.items()})
        artifact = wandb.Artifact("revision-r2-results", type="results",
                                  description="Revision R2 tables (LaTeX + CSV) and report")
        artifact.add_dir(res_dir)
        wandb.log_artifact(artifact).wait()
        run.notes = report_md
        run.summary["n_new_runs"] = len(new_preds)
        run.summary["report_chars"] = len(report_md)
        url = run.url
        run.finish()
        print(f"\nReport run: {url}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"Temporary directory removed: {tmp}")


if __name__ == "__main__":
    main()
