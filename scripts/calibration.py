"""
Calibration analysis from per-question prediction files (revision R2).

For every run: accuracy, mean confidence, ECE (15 equal-width bins on the max
softmax probability over the five answer-letter logits, bin index
min(14, floor(conf * 15))), 95% bootstrap CI for ECE (1,000 resamples, seed 0),
multi-class Brier score, NLL and the exact top-two tie rate. Also draws
reliability diagrams.

Usage:
  python scripts/calibration.py                 # table for predictions/*.parquet
  python scripts/calibration.py --check         # assert the reference ECE values
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PREDICTIONS_DIR  # noqa: E402
from utils.eval_metrics import (  # noqa: E402
    ECE_BINS, bootstrap_cis, brier_score, ece_bins, ece_score, frame_arrays,
    nll_score, tie_rate,
)

# Reference values the implementation must reproduce (tolerance 0.002).
ECE_REFERENCE = {
    "jais-2-8b-chat_s1-none_s2-lora": 0.126,
    "qwen2.5-7b-instruct_s1-none_s2-none": 0.405,
    "llama-3.1-8b_s1-none_s2-full": 0.159,
    "fanar-1-9b-instruct_s1-none_s2-lora": 0.115,
}
ECE_TOLERANCE = 0.002


def calibration_row(run_name: str, df: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict:
    gold, pred, logits, probs = frame_arrays(df)
    conf = probs.max(axis=1)
    correct = gold == pred
    ci = bootstrap_cis(gold, pred, conf, n_boot=n_boot, seed=seed)
    return {
        "run_name": run_name,
        "n": int(len(gold)),
        "accuracy": float(correct.mean()),
        "mean_confidence": float(conf.mean()),
        "ece": ece_score(conf, correct),
        "ece_ci_lo": ci["ece_ci_lo"],
        "ece_ci_hi": ci["ece_ci_hi"],
        "brier": brier_score(probs, gold),
        "nll": nll_score(probs, gold),
        "tie_rate": tie_rate(logits),
    }


def calibration_table(preds: dict) -> pd.DataFrame:
    return pd.DataFrame([calibration_row(name, df) for name, df in sorted(preds.items())])


def check_reference(preds: dict) -> list:
    """Return a list of (run, value, reference, ok) for the reference runs."""
    out = []
    for name, ref in ECE_REFERENCE.items():
        if name not in preds:
            out.append((name, None, ref, False))
            continue
        gold, pred, _, probs = frame_arrays(preds[name])
        value = ece_score(probs.max(axis=1), gold == pred)
        out.append((name, value, ref, abs(value - ref) <= ECE_TOLERANCE))
    return out


def reliability_diagram(curves: dict, title: str, out_path: str):
    """
    Reliability diagram: one line per run (label -> predictions frame),
    accuracy vs mean confidence per bin, point size ~ bin population.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.size": 9})
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1, label="Perfect calibration")
    colors = ["#1f77b4", "#2ca02c", "#9467bd", "#8c564b", "#17becf"]
    for (label, df), color in zip(curves.items(), colors):
        gold, pred, _, probs = frame_arrays(df)
        conf = probs.max(axis=1)
        correct = gold == pred
        count, mean_conf, acc = ece_bins(conf, correct, ECE_BINS)
        mask = count > 0
        ece = ece_score(conf, correct)
        ax.plot(mean_conf[mask], acc[mask], marker="o", markersize=3, linewidth=1.2,
                color=color, label=f"{label} (ECE {ece:.3f})")
        ax.scatter(mean_conf[mask], acc[mask], s=8 + 120 * count[mask] / count.sum(),
                   color=color, alpha=0.25, linewidths=0)
    ax.set_xlim(0.2, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Confidence (max softmax over A-E)")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.grid(True, linewidth=0.3, alpha=0.5)
    ax.legend(loc="upper left", fontsize=7, frameon=False)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def load_dir(predictions_dir: str) -> dict:
    return {os.path.splitext(os.path.basename(p))[0]: pd.read_parquet(p)
            for p in sorted(glob.glob(os.path.join(predictions_dir, "*.parquet")))}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions_dir", default=PREDICTIONS_DIR)
    parser.add_argument("--check", action="store_true",
                        help="Assert the reference ECE values (tolerance 0.002).")
    parser.add_argument("--out_csv", default=None, help="Optional CSV path for the table.")
    args = parser.parse_args()

    preds = load_dir(args.predictions_dir)
    if not preds:
        sys.exit(f"No prediction files in {args.predictions_dir}")
    if args.check:
        bad = False
        for name, value, ref, ok in check_reference(preds):
            shown = "missing" if value is None else f"{value:.4f}"
            print(f"{'OK  ' if ok else 'FAIL'} {name}: ECE {shown} (reference {ref})")
            bad |= not ok
        sys.exit(1 if bad else 0)
    table = calibration_table(preds)
    pd.set_option("display.width", 200)
    print(table.round(4).to_string(index=False))
    if args.out_csv:
        table.to_csv(args.out_csv, index=False)


if __name__ == "__main__":
    main()
