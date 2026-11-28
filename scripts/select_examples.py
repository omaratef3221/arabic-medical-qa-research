"""
Pick the three test questions for the Arabic examples figure (revision R2)
by a fixed, documented rule with a fixed seed.

Model groups (canonical runs only: no seed reruns, sweeps, quantized or
reduced-precision variants):
  fine-tuned = every `{model}_s1-none_s2-{lora|qlora|full}` run
  zero-shot  = every `{model}_s1-none_s2-none` run

Categories:
  all_finetuned_correct       every fine-tuned run answers correctly
  zeroshot_miss_finetuned_hit every zero-shot run is wrong AND every
                              fine-tuned run is correct
  all_miss                    every run (zero-shot and fine-tuned) is wrong

Candidate filter (so the figure is fair and legible):
  - the question does not appear in the Stage-2 training data (stem-level
    match, see data/leakage.py) - a memorised question is not an example of
    anything
  - question <= 220 characters, every option <= 90 characters, 4 or 5 options
Selection: candidates sorted by question_id, one drawn per category with
random.Random(seed).choice, categories processed in the order above, a
question is never used twice. Arabic text is returned untouched.
"""

import os
import random
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROJECT_ROOT  # noqa: E402

CANONICAL_RE = re.compile(r"^(?P<model>.+)_s1-none_s2-(?P<s2>none|lora|qlora|full)$")
CATEGORIES = ["all_finetuned_correct", "zeroshot_miss_finetuned_hit", "all_miss"]
MAX_QUESTION_CHARS = 220
MAX_OPTION_CHARS = 90
OPTION_COLS = ["option_a", "option_b", "option_c", "option_d", "option_e"]


def split_groups(preds: dict) -> tuple[dict, dict]:
    finetuned, zeroshot = {}, {}
    for name, df in preds.items():
        m = CANONICAL_RE.match(name)
        if not m:
            continue
        (zeroshot if m.group("s2") == "none" else finetuned)[name] = df
    return finetuned, zeroshot


def load_test_questions(data_dir: str | None = None) -> pd.DataFrame:
    """The cleaned test set with question text and options (built from the
    dataset itself, so no file under predictions/ is needed)."""
    from data.read_data import load_medarabench
    from data.clean_data import clean_medarabench
    data_dir = data_dir or os.path.join(PROJECT_ROOT, "Files/datasets/")
    return clean_medarabench(load_medarabench(split="test", data_dir=data_dir)).to_pandas()


def training_stems(data_dir: str | None = None) -> set:
    from data.read_data import load_medarabench
    from data.clean_data import clean_medarabench
    from data.leakage import normalise
    data_dir = data_dir or os.path.join(PROJECT_ROOT, "Files/datasets/")
    train = clean_medarabench(load_medarabench(split="train", data_dir=data_dir)).to_pandas()
    return set(train["question"].map(normalise))


def select_examples(preds: dict, seed: int = 0, data_dir: str | None = None) -> dict:
    """Returns {"rule": str, "examples": [ {category, question_id, question,
    options, gold, predictions{run: letter}, n_candidates} ... ]}."""
    from data.leakage import normalise

    finetuned, zeroshot = split_groups(preds)
    if not finetuned or not zeroshot:
        raise ValueError("Need at least one fine-tuned and one zero-shot canonical run.")
    test = load_test_questions(data_dir)
    stems = training_stems(data_dir)

    def correct_matrix(group: dict) -> pd.DataFrame:
        cols = {}
        for name, df in group.items():
            d = df.set_index("question_id")
            cols[name] = (d["gold_label"] == d["pred_label"]).reindex(test["question_id"]).to_numpy()
        return pd.DataFrame(cols, index=test["question_id"])

    ft, zs = correct_matrix(finetuned), correct_matrix(zeroshot)
    masks = {
        "all_finetuned_correct": ft.all(axis=1),
        "zeroshot_miss_finetuned_hit": ft.all(axis=1) & (~zs).all(axis=1),
        "all_miss": (~ft).all(axis=1) & (~zs).all(axis=1),
    }

    n_options = test[OPTION_COLS].apply(lambda r: sum(bool(str(x).strip()) for x in r), axis=1)
    legible = (
        (test["question"].str.len() <= MAX_QUESTION_CHARS)
        & test[OPTION_COLS].apply(lambda r: all(len(str(x)) <= MAX_OPTION_CHARS for x in r), axis=1)
        & n_options.isin([4, 5])
        & ~test["question"].map(normalise).isin(stems)
    ).to_numpy()

    rng = random.Random(seed)
    used, examples = set(), []
    by_id = test.set_index("question_id")
    for category in CATEGORIES:
        mask = masks[category].to_numpy() & legible
        candidates = sorted(int(q) for q in test["question_id"][mask] if int(q) not in used)
        if not candidates:
            examples.append({"category": category, "question_id": None, "n_candidates": 0})
            continue
        qid = rng.choice(candidates)
        used.add(qid)
        row = by_id.loc[qid]
        predictions = {}
        for name, df in sorted({**zeroshot, **finetuned}.items()):
            predictions[name] = df.set_index("question_id")["pred_label"].get(qid)
        examples.append({
            "category": category,
            "question_id": qid,
            "n_candidates": len(candidates),
            "question": row["question"],
            "options": {c[-1].upper(): row[c] for c in OPTION_COLS if str(row[c]).strip()},
            "gold": row["answer"],
            "specialty": row.get("specialty"),
            "level": row.get("level"),
            "predictions": predictions,
        })
    rule = (f"seed={seed}; fine-tuned runs={sorted(finetuned)}; zero-shot runs={sorted(zeroshot)}; "
            f"filters: not in Stage-2 training data (stem match), question<={MAX_QUESTION_CHARS} chars, "
            f"options<={MAX_OPTION_CHARS} chars; candidates sorted by question_id, "
            f"random.Random(seed).choice per category in order {CATEGORIES}, no reuse")
    return {"rule": rule, "examples": examples}


if __name__ == "__main__":
    import glob
    import json
    from common import PREDICTIONS_DIR
    preds = {os.path.splitext(os.path.basename(p))[0]: pd.read_parquet(p)
             for p in sorted(glob.glob(os.path.join(PREDICTIONS_DIR, "*.parquet")))}
    out = select_examples(preds)
    for ex in out["examples"]:
        ex.pop("predictions", None)
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
