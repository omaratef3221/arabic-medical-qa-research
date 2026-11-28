"""
Extended evaluation metrics computed from per-question answer-letter logits.

Used by evaluation/evaluate.py (every revision-R2 run logs these to W&B before
its files are deleted) and by scripts/calibration.py (the analysis report).

Definitions (fixed for the paper):
  - probabilities: softmax over the five answer-letter logits A-E
  - confidence:    max probability
  - ECE:           15 equal-width bins on confidence, bin = min(14, floor(conf*15)),
                   sum_b (n_b / n) * |acc_b - conf_b|
  - Brier:         multi-class, mean_i sum_k (p_ik - y_ik)^2
  - NLL:           mean_i -log p_i,gold
  - tie rate:      share of questions whose two largest logits are exactly equal
  - bootstrap CIs: percentile, resampling questions with replacement
"""

import numpy as np
import pandas as pd

LETTERS = ["A", "B", "C", "D", "E"]
LETTER_TO_INT = {l: i for i, l in enumerate(LETTERS)}
K = len(LETTERS)
LOGIT_COLS = [f"logit_{l}" for l in LETTERS]
ECE_BINS = 15


# ---------------------------------------------------------------------------
# Array helpers
# ---------------------------------------------------------------------------

def to_int_labels(series) -> np.ndarray:
    codes = pd.Series(series).map(LETTER_TO_INT)
    if codes.isna().any():
        bad = pd.Series(series)[codes.isna()].unique()
        raise ValueError(f"Labels outside A-E: {bad}")
    return codes.to_numpy(dtype=np.int64)


def softmax_probs(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax in float64 (numerically stable)."""
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def frame_arrays(df: pd.DataFrame):
    """Return (gold, pred, logits, probs) arrays from a predictions frame."""
    gold = to_int_labels(df["gold_label"])
    pred = to_int_labels(df["pred_label"])
    logits = df[LOGIT_COLS].to_numpy(dtype=np.float64)
    return gold, pred, logits, softmax_probs(logits)


# ---------------------------------------------------------------------------
# Classification metrics (confusion-matrix based; same maths as scripts/stats.py)
# ---------------------------------------------------------------------------

def confusion(gold: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.bincount(gold * K + pred, minlength=K * K).reshape(K, K)


def accuracy_cm(cm: np.ndarray) -> float:
    return float(np.trace(cm) / max(cm.sum(), 1))


def macro_f1_cm(cm: np.ndarray) -> float:
    """Macro F1 over the fixed label set A-E (zero_division=0)."""
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros(K), where=denom > 0)
    return float(f1.mean())


# ---------------------------------------------------------------------------
# Calibration metrics
# ---------------------------------------------------------------------------

def ece_bins(conf: np.ndarray, correct: np.ndarray, n_bins: int = ECE_BINS):
    """Per-bin (count, mean confidence, accuracy); empty bins have NaN means."""
    idx = np.minimum(n_bins - 1, np.floor(conf * n_bins).astype(np.int64))
    count = np.bincount(idx, minlength=n_bins).astype(float)
    conf_sum = np.bincount(idx, weights=conf, minlength=n_bins)
    acc_sum = np.bincount(idx, weights=correct.astype(float), minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        return count, conf_sum / count, acc_sum / count


def ece_score(conf: np.ndarray, correct: np.ndarray, n_bins: int = ECE_BINS) -> float:
    count, mean_conf, acc = ece_bins(conf, correct, n_bins)
    mask = count > 0
    return float(np.sum(count[mask] / count.sum() * np.abs(acc[mask] - mean_conf[mask])))


def brier_score(probs: np.ndarray, gold: np.ndarray) -> float:
    onehot = np.eye(K)[gold]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def nll_score(probs: np.ndarray, gold: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(gold)), gold], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def tie_rate(logits: np.ndarray) -> float:
    """Share of rows whose two largest answer logits are exactly equal."""
    top2 = np.sort(logits, axis=1)[:, -2:]
    return float(np.mean(top2[:, 0] == top2[:, 1]))


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

def bootstrap_cis(gold, pred, conf=None, n_boot: int = 1000, seed: int = 0) -> dict:
    """
    Percentile 95% CIs for accuracy and Macro F1 (and ECE when `conf` is
    given), resampling questions with replacement.
    """
    n = len(gold)
    codes = gold * K + pred
    correct = (gold == pred)
    rng = np.random.default_rng(seed)
    accs, f1s = np.empty(n_boot), np.empty(n_boot)
    eces = np.empty(n_boot) if conf is not None else None
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        cm = np.bincount(codes[idx], minlength=K * K).reshape(K, K)
        accs[i] = accuracy_cm(cm)
        f1s[i] = macro_f1_cm(cm)
        if eces is not None:
            eces[i] = ece_score(conf[idx], correct[idx])
    out = {
        "acc_ci_lo": float(np.percentile(accs, 2.5)),
        "acc_ci_hi": float(np.percentile(accs, 97.5)),
        "f1_ci_lo": float(np.percentile(f1s, 2.5)),
        "f1_ci_hi": float(np.percentile(f1s, 97.5)),
    }
    if eces is not None:
        out["ece_ci_lo"] = float(np.percentile(eces, 2.5))
        out["ece_ci_hi"] = float(np.percentile(eces, 97.5))
    return out


# ---------------------------------------------------------------------------
# One-call summary used by evaluate.py and the report
# ---------------------------------------------------------------------------

def extended_metrics(df: pd.DataFrame, n_boot: int = 1000, seed: int = 0,
                     ece_ci: bool = False) -> dict:
    """
    All per-run summary metrics from a predictions frame
    (question_id, gold_label, pred_label, logit_A..logit_E).
    """
    gold, pred, logits, probs = frame_arrays(df)
    conf = probs.max(axis=1)
    correct = (gold == pred)
    cm = confusion(gold, pred)
    out = {
        "n": int(len(gold)),
        "accuracy": accuracy_cm(cm),
        "macro_f1": macro_f1_cm(cm),
        "mean_confidence": float(conf.mean()),
        "ece": ece_score(conf, correct),
        "brier": brier_score(probs, gold),
        "nll": nll_score(probs, gold),
        "tie_rate": tie_rate(logits),
    }
    out.update(bootstrap_cis(gold, pred, conf if ece_ci else None, n_boot, seed))
    dist = np.bincount(pred, minlength=K) / max(len(pred), 1)
    for letter, share in zip(LETTERS, dist):
        out[f"pred_share_{letter}"] = float(share)
    return out
