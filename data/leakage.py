"""
Train/test overlap detection for MedAraBench.

`question_id` is numbered per split, so it cannot be used to compare the
training split with the test split. Questions are compared by content instead.

Two keys, from strict to loose:
  - "full":  normalised question stem + the sorted set of non-empty options
             (the same question with the same options, in any order)
  - "stem":  normalised question stem only (also catches reworded option lists,
             but generic stems such as "which of the following is correct?"
             match unrelated questions)

Used by train/finetuning.py (Stage-2 training data) and the PTQ calibration
sampler, so that no test question is used for training or calibration.
"""

import re
import unicodedata

OPTION_COLS = ["option_a", "option_b", "option_c", "option_d", "option_e"]
_DIACRITICS = re.compile(r"[ً-ْـ]")  # Arabic harakat + tatweel
_SPACE = re.compile(r"\s+")

POLICIES = ("allow", "error", "drop")


def normalise(text) -> str:
    s = unicodedata.normalize("NFKC", str(text))
    s = _DIACRITICS.sub("", s)
    return _SPACE.sub(" ", s).strip().lower()


def question_key(sample: dict, level: str = "full") -> str:
    stem = normalise(sample.get("question", ""))
    if level == "stem":
        return stem
    options = sorted(normalise(sample.get(c, "")) for c in OPTION_COLS
                     if str(sample.get(c, "") or "").strip())
    return stem + "||" + "|".join(options)


def keys_of(dataset, level: str = "full") -> list:
    return [question_key(dataset[i], level) for i in range(len(dataset))]


def overlap_indices(dataset, test_dataset, level: str = "full") -> list:
    """Row indices of `dataset` whose question also appears in `test_dataset`."""
    test_keys = set(keys_of(test_dataset, level))
    return [i for i, k in enumerate(keys_of(dataset, level)) if k in test_keys]


def apply_overlap_policy(dataset, test_dataset, policy: str, name: str,
                         level: str = "full"):
    """
    Enforce the test-overlap policy on a training/validation/calibration set.

    allow -> keep the data unchanged (the protocol of the published runs),
             report the count
    error -> raise if any test question is present
    drop  -> remove the overlapping rows

    Returns (dataset, n_overlap).
    """
    if policy not in POLICIES:
        raise ValueError(f"test-overlap policy must be one of {POLICIES}, got {policy!r}")
    idx = overlap_indices(dataset, test_dataset, level)
    n = len(idx)
    print(f"[test-overlap] {name}: {n:,} of {len(dataset):,} rows also appear in the "
          f"test set (key={level}, policy={policy})")
    if n == 0 or policy == "allow":
        return dataset, n
    if policy == "error":
        raise AssertionError(
            f"{n} {name} rows are test questions (key={level}). No test question "
            f"may be used for training or calibration."
        )
    drop = set(idx)
    kept = dataset.select([i for i in range(len(dataset)) if i not in drop])
    print(f"[test-overlap] {name}: dropped {n:,} rows -> {len(kept):,} remain")
    return kept, n
