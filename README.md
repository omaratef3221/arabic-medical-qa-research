# LoRA vs. Full Fine-Tuning for Arabic Medical Question Answering

**Experimental codebase for the paper _LoRA vs. Full Fine-Tuning for Arabic Medical Question Answering: A Systematic Comparison Across General-Purpose and Arabic-Centric Large Language Models_.**

A two-stage fine-tuning pipeline comparing LoRA, QLoRA and full fine-tuning on Arabic medical multiple-choice QA, scored by answer-letter logits on the MedAraBench benchmark. The core study uses Llama-3.1-8B and Jais-2-8B-Chat; the revision experiments add Fanar-1-9B, SILMA-9B, Qwen2.5-7B, ALLaM-7B, AceGPT-v2-8B, Aya-Expanse-8B and Command-R7B-Arabic, two large zero-shot reference models, and 4-bit post-training quantization.

> **Where to start:** `main.py` is the single entry point for one experiment. `scripts/run_revision.py` (revision 1) and `scripts/run_revision_r2.py` (revision 2) orchestrate the experiment matrices. Every run logs to Weights & Biases; see [Revision Experiments](#revision-experiments).

---

## Table of Contents

1. [Research Overview](#research-overview)
2. [Project Structure](#project-structure)
3. [Datasets](#datasets)
4. [Data Preprocessing](#data-preprocessing)
5. [Models](#models)
6. [Two-Stage Training Pipeline](#two-stage-training-pipeline)
7. [Evaluation Protocol](#evaluation-protocol)
8. [Experiment Grid](#experiment-grid)
9. [Hyperparameters](#hyperparameters)
10. [Prompt Templates](#prompt-templates)
11. [Logging and Tracking](#logging-and-tracking)
12. [Infrastructure](#infrastructure)
13. [Usage](#usage)
14. [Revision Experiments](#revision-experiments)
15. [Test Questions That Also Occur in the Training Data](#test-questions-that-also-occur-in-the-training-data)
16. [Critical Bugs Fixed](#critical-bugs-fixed)
17. [Reproducibility](#reproducibility)

---

## Research Overview

### Research Question

*Does two-stage fine-tuning (domain adaptation followed by task-specific training) improve Arabic medical QA performance over direct task fine-tuning, and how does LoRA compare to full fine-tuning at each stage?*

### Methodology

The pipeline implements a two-stage training approach:

- **Stage 1 (Domain Adaptation):** Continual pre-training on ~110K Arabic medical QA pairs from AraMed to inject domain knowledge into the base LLM.
- **Stage 2 (Task-Specific Fine-tuning):** Supervised fine-tuning on ~17.6K cleaned multiple-choice questions from MedAraBench to align the model with the downstream MCQ format.

Each stage independently uses **LoRA** (parameter-efficient) or **full fine-tuning** (all parameters), yielding a 2x2 experimental matrix per model. Additional baselines skip Stage 1 entirely or evaluate zero-shot.

### Key Contributions

1. First systematic comparison of LoRA vs. full fine-tuning for Arabic medical LLMs across a two-stage pipeline.
2. Evaluation across two model families: an English-dominant model (Llama-3.1) and an Arabic-native model (Jais-2).
3. Log-probability evaluation protocol that eliminates generation-related confounds (decoding strategy, stopping criteria).

---

## Project Structure

```
script/
├── main.py                     # Entry point for one experiment (train and/or evaluate)
├── run.sh                      # Shell runner for the original 14 (+4 optional 70B) experiments
├── requirements.txt            # Python dependencies
├── .env                        # Credentials (WANDB_API_KEY, WANDB_PROJECT, HF_TOKEN) — not committed
│
├── configs/
│   ├── lora.yaml               # LoRA hyperparameters + training config
│   └── full_ft.yaml            # Full fine-tuning training config
│
├── data/
│   ├── read_data.py            # Dataset loading (AraMed, MedAraBench)
│   ├── clean_data.py           # MedAraBench cleaning pipeline
│   └── leakage.py              # Train/test overlap detection and policy (allow / error / drop)
│
├── train/
│   ├── adaptation.py           # Stage 1: domain adaptation on AraMed
│   └── finetuning.py           # Stage 2: task-specific fine-tuning on MedAraBench
│
├── evaluation/
│   └── evaluate.py             # Answer-letter-logit evaluation, extended metrics, prediction files
│
├── utils/
│   ├── model_registry.py       # One ModelSpec per base model + answer-token resolution
│   ├── get_model.py            # Loading (bf16 / NF4 / int8), LoRA, merging, GPU placement
│   ├── prompt_template.py      # Prompt formatting for both datasets
│   ├── metrics.py              # Accuracy, Macro F1, per-specialty metrics
│   ├── eval_metrics.py         # Bootstrap CIs, ECE, Brier, NLL, tie rate
│   ├── run_cost.py             # Wall time, GPU-hours, peak GPU memory, package versions
│   ├── wandb_logger.py         # Weights & Biases logging utilities
│   ├── hf_hub.py               # Hugging Face Hub upload utilities (optional)
│   └── env_loader.py           # .env file parser for credentials
│
├── scripts/
│   ├── common.py               # Run matrices, W&B skip logic, shared constants
│   ├── run_revision.py         # Revision-1 orchestrator (seeds, LoRA sweep, QLoRA, new models, Stage-1 diagnostics)
│   ├── run_revision_r2.py      # Revision-2 orchestrator (new models, large models, SILMA, quantization, report)
│   ├── reinfer_all.py          # Inference-only prediction dumps for existing checkpoints
│   ├── eval_stage1_checkpoints.py  # Stage-1-only evaluation + AraMed perplexity
│   ├── stats.py                # Bootstrap CIs, McNemar tests, multi-seed aggregation
│   ├── breakdowns.py           # Class-wise metrics, confusion matrices, accuracy by specialty / level
│   ├── calibration.py          # ECE / Brier / NLL table and reliability diagrams
│   ├── select_examples.py      # Fixed-rule selection of example questions
│   ├── r2_ptq.py               # 4-bit post-training quantization (NF4, GPTQ, AWQ)
│   ├── r2_report.py            # Revision-2 analysis run (tables, figures, LaTeX, report)
│   └── make_paper_tables.py    # LaTeX tables from the prediction files
│
├── slurm/
│   ├── job_single.sh           # Single-experiment SLURM submission
│   ├── job_array.sh            # Array job for the original experiments
│   ├── jobscript_4_gpu.sh      # Two specific experiments on a 4-GPU node
│   ├── revision_r1.sh          # Revision-1 orchestrator job
│   ├── revision_r2.sh          # Revision-2 orchestrator job (everything on node-local scratch)
│   └── logs/                   # SLURM stdout/stderr logs
│
├── results/                    # Generated LaTeX tables (statistics, full results, perplexity)
│
└── Files/datasets/             # Not committed
    ├── AraMed/{Train,Test}.csv         # ~110K open-ended Arabic medical QA pairs
    └── MedAraBench/{Train,Test}.csv    # 19,891 raw train / 4,959 raw test MCQs
```

Per-question prediction files (`predictions/*.parquet`) and model outputs (`outputs/`) are not committed.

---

## Datasets

### AraMed (Stage 1 — Domain Adaptation)

| Property | Value |
|----------|-------|
| **Purpose** | Domain adaptation — inject Arabic medical knowledge |
| **Format** | Open-ended QA pairs (question + free-text answer) |
| **Train size** | ~110,000 samples |
| **Language** | Arabic |
| **Source** | Arabic medical QA corpus |
| **Columns** | `question`, `answer` |

### MedAraBench (Stage 2 — Task Fine-tuning & Evaluation)

| Property | Value |
|----------|-------|
| **Purpose** | Task-specific fine-tuning and evaluation |
| **Format** | 5-choice MCQ (A/B/C/D/E) with medical specialty labels |
| **Train size (raw)** | 19,891 samples |
| **Train size (cleaned)** | 17,638 samples |
| **Test size (raw)** | 4,959 samples |
| **Test size (cleaned)** | 4,761 samples |
| **Language** | Arabic |
| **Columns** | `question`, `option_a`–`option_e`, `answer`, `specialty` |

---

## Data Preprocessing

### AraMed CSV Robustness (`data/read_data.py`)

The AraMed training CSV contains malformed quoted strings in Arabic medical text (stray quote characters causing `ParserError` at row 108,971). The loader uses a two-pass strategy:

```python
def _read_csv_robust(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path, low_memory=False)
    except pd.errors.ParserError:
        return pd.read_csv(path, engine="python", quoting=csv.QUOTE_NONE,
                           on_bad_lines="skip", encoding="utf-8",
                           encoding_errors="replace")
```

1. **First pass:** Standard C engine CSV reader.
2. **Fallback:** Python engine with `QUOTE_NONE` and `on_bad_lines="skip"` to handle malformed rows gracefully.

### MedAraBench Cleaning (`data/clean_data.py`)

The MedAraBench dataset undergoes a 5-step cleaning pipeline applied to **both train and test splits** (after the cleaning bug fix described in [Critical Bugs Fixed](#critical-bugs-fixed)):

| Step | Description | Train Removed | Test Removed |
|------|-------------|--------------|--------------|
| 1 | Normalize answer to single uppercase letter (A–E) | — | — |
| 2 | Remove multi-label answers (e.g., "A+B", "A and B") | 79 | 21 |
| 3 | Remove samples with empty question text | 1 | 1 |
| 4 | Remove samples where answer=E but `option_e` is blank | 56 | 10 |
| 5 | Deduplicate by question text (keep first) | 2,117 | 166 |
| **Total** | | **2,253** | **198** |

**Final cleaned counts:**
- **Train:** 17,638 samples (from 19,891 raw)
- **Test:** 4,761 samples (from 4,959 raw)

Both splits guarantee answer values are exclusively `['A', 'B', 'C', 'D', 'E']`.

Garbage filtered out includes: Arabic medical text in answer field (e.g., `'الجسم اللوزي'`), multi-label answers (`'A+B'`, `'C, A'`, `'D+E'`), question marks (`'?'`), out-of-range letters (`'F'`, `'V'`, `'S'`), and free-text rejections (`'None of the above'`).

### Validation Splits

| Dataset | Train/Val Split | Strategy |
|---------|-----------------|----------|
| AraMed (Stage 1) | 98% / 2% | Random split, seed=42 |
| MedAraBench (Stage 2) | 95% / 5% | Random split, seed=42 |

---

## Models

### Base Models

| Model | Parameters | Architecture | Language Focus | HuggingFace ID |
|-------|-----------|-------------|----------------|----------------|
| **Llama-3.1-8B** | 8B | LlamaForCausalLM | English-dominant, multilingual | `meta-llama/Llama-3.1-8B` |
| **Jais-2-8B-Chat** | 8B | GPT-style | Arabic-native, bilingual | `inceptionai/Jais-2-8B-Chat` |

Both models load in **bfloat16** with `device_map="auto"`.

### Model Registry (`utils/model_registry.py`)

Every base model has one `ModelSpec` recording its loading quirks. Adding a model means adding one entry.

| Short name | Hugging Face ID | Architecture | Notes |
|---|---|---|---|
| `llama-3.1-8b` | `meta-llama/Llama-3.1-8B` | Llama | base model, pad = eos |
| `jais-2-8b-chat` | `inceptionai/Jais-2-8B-Chat` | Jais-2 | gated |
| `fanar-1-9b-instruct` | `QCRI/Fanar-1-9B-Instruct` | Gemma-2 | eager attention, native pad token |
| `silma-9b-instruct-v1.0` | `silma-ai/SILMA-9B-Instruct-v1.0` | Gemma-2 | eager attention, native pad token, 256k vocabulary |
| `qwen2.5-7b-instruct` | `Qwen/Qwen2.5-7B-Instruct` | Qwen2 | |
| `allam-7b-instruct-preview` | `humain-ai/ALLaM-7B-Instruct-preview` | Llama | SentencePiece-only tokenizer (needs `sentencepiece`) |
| `acegpt-v2-8b-chat` | `FreedomIntelligence/AceGPT-v2-8B-Chat` | Llama | no chat template (not used by this protocol) |
| `aya-expanse-8b` | `CohereLabs/aya-expanse-8b` | Cohere | gated |
| `command-r7b-arabic` | `CohereLabs/c4ai-command-r7b-arabic-02-2025` | Cohere2 | gated |
| `fanar-2-27b-instruct` | `QCRI/Fanar-2-27B-Instruct` | Gemma-3 | zero-shot reference only |
| `acegpt-v2-32b-chat` | `FreedomIntelligence/AceGPT-v2-32B-Chat` | Llama | zero-shot reference only |

All models are prompted with the same plain `### Question / ### Options / ### Answer` template; chat templates are never applied.

### Model Loading (`utils/get_model.py`)

- **LoRA:** Loads base model in bf16, applies `PeftModel` with LoRA adapter via `get_peft_model()`. Calls `enable_input_require_grads()` on the base before wrapping (required for gradient checkpointing + LoRA).
- **Full:** Loads base model in bf16, sets `requires_grad=True` for all parameters.

### LoRA Configuration

```yaml
r: 16                    # rank
lora_alpha: 32            # scaling factor (alpha/r = 2)
lora_dropout: 0.05
target_modules:           # all linear projection layers
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - gate_proj
  - up_proj
  - down_proj
task_type: CAUSAL_LM
bias: none
```

**Trainable parameters:** ~0.5% of total model parameters (LoRA, ~42M of 8B) vs. 100% (full fine-tuning).

### Checkpoint Management — All 6 Stage 1 → Stage 2 Transitions

| Stage 1 | Stage 2 | Transition Logic |
|---------|---------|------------------|
| **None** | LoRA | Fresh base model + fresh LoRA adapter |
| **None** | Full | Fresh base model, all params trainable |
| **LoRA** | LoRA | Load S1 adapter, **merge_and_unload()**, apply fresh trainable LoRA on top |
| **LoRA** | Full | Load S1 adapter, **merge_and_unload()**, set all params trainable |
| **Full** | LoRA | Load full S1 checkpoint, apply fresh trainable LoRA |
| **Full** | Full | Load full S1 checkpoint, set all params trainable |

**Why merge_and_unload() is critical for LoRA→LoRA:** PEFT's `PeftModel.from_pretrained()` loads the adapter in inference mode with `requires_grad=False`. Without merging, no fresh adapter is added → grad_norm stays at 0 → no learning. See [Critical Bugs Fixed](#critical-bugs-fixed).

---

## Two-Stage Training Pipeline

### Stage 1: Domain Adaptation (`train/adaptation.py`)

**Objective:** Continual pre-training on AraMed to inject Arabic medical domain knowledge.

**Framework:** `SFTTrainer` from TRL with `SFTConfig`.

| Parameter | LoRA | Full FT |
|-----------|------|---------|
| Optimizer | AdamW 8-bit | AdamW 8-bit |
| Learning rate | 2e-4 | 2e-5 |
| LR scheduler | Cosine decay | Cosine decay |
| Warmup ratio | 3% | 3% |
| Effective batch size | 16 (8 × 2 accum.) | 16 (4 × 4 accum.) |
| Max sequence length | 512 tokens | 512 tokens |
| Precision | bfloat16 | bfloat16 |
| Gradient checkpointing | Enabled | Enabled |
| Epochs | 1 | 1 |

**Why 1 epoch for Stage 1:** With ~110K samples, a single epoch provides sufficient domain exposure. Multiple epochs risk overfitting to AraMed's QA format. Follows continual pre-training practice in LLaMA-2 and BioMedLM.

**Sequence length justification:** AraMed has p99=~450 tokens. The 512-token limit truncates only ~1% of samples.

### Stage 2: Task-Specific Fine-tuning (`train/finetuning.py`)

**Objective:** Supervised fine-tuning on MedAraBench MCQ to align the model with the 5-choice answer format.

| Parameter | LoRA | Full FT |
|-----------|------|---------|
| Optimizer | AdamW 8-bit | AdamW 8-bit |
| Learning rate | 2e-4 | 2e-5 |
| LR scheduler | Cosine decay | Cosine decay |
| Warmup ratio | 3% | 3% |
| Effective batch size | 16 | 16 |
| Max sequence length | 512 tokens | 512 tokens |
| Precision | bfloat16 | bfloat16 |
| Gradient checkpointing | Enabled | Enabled |
| Epochs | 3 | 3 |
| Validation eval | Per epoch | Per epoch |
| Per-device eval batch size | 1 | 1 |
| Eval accumulation steps | 8 | 8 |

**Sequence length justification:** MedAraBench MCQ prompts are short (p99=~85 tokens). The 512-token limit is more than sufficient.

### Stage 2 Sanity Check (post-bug-fix)

Before training begins, the pipeline verifies trainable parameters fall in expected ranges:

```python
# In train/finetuning.py
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
pct = 100 * trainable / total

if method == "lora":
    assert 0.01 < pct < 10.0, "LoRA Stage 2 should have 0.01-10% trainable params"
elif method == "full":
    assert pct > 99.0, "Full Stage 2 should have ~100% trainable params"

# Verify optimizer is tracking these parameters
trainer.create_optimizer()
optimizer_params = sum(p.numel() for g in trainer.optimizer.param_groups for p in g["params"])
assert optimizer_params > 0, "Optimizer has no parameters to update!"
```

The job aborts immediately if either check fails — saving hours of zero-gradient training.

### Optimizer: AdamW 8-bit

Both stages use `adamw_8bit` from bitsandbytes, storing optimizer momentum in 8-bit precision. Reduces optimizer memory by ~50% (from ~32GB to ~8GB for 8B models) with negligible convergence impact.

---

## Evaluation Protocol

### Log-Probability Method (`evaluation/evaluate.py`)

The evaluation uses **log-probability selection** (no text generation):

1. Format each test MCQ as a prompt (question + options A–E, without the answer).
2. Run a single forward pass through the model.
3. Extract logits at the **last token position** of the prompt.
4. Select logits corresponding to the token IDs of letters A, B, C, D, E.
5. The predicted answer is `argmax` over these 5 logits.

```
Predicted answer = argmax over l in {A,B,C,D,E} of logit(token_id(l))
```

**Advantages over generation-based evaluation:**
- Deterministic (no sampling/temperature/decoding strategy confounds)
- Fast (single forward pass, no autoregressive generation)
- Reproducible across runs

### Token ID Resolution

Answer-letter token IDs are resolved by `utils/model_registry.py:resolve_answer_token_ids`, which **raises** unless A–E map to five distinct single tokens (it never falls back silently). Two modes:

- **`standalone`** (the five models of the original study and revision 1): encode the bare letter, trying `"A"` then `" A"`.
- **`in_context`** (models added in revision 2): encode `"### Answer:\nA"` and take the last token, i.e. exactly the token the model sees at that position during training. This is required for SentencePiece tokenizers such as ALLaM-7B's, where the bare letter encodes to the space-prefixed piece (id 395 for "A") while the token that follows the newline is a different one (id 63683). For BPE tokenizers both modes give the same IDs.

The resolved IDs are printed and stored in the W&B config of every run.

### Test Set Cleaning (post-bug-fix)

The MedAraBench test set is now **cleaned before evaluation** (this was previously skipped — see [Critical Bugs Fixed](#critical-bugs-fixed)):

```python
# In evaluation/evaluate.py:run_evaluation()
raw_test = load_medarabench(split="test", data_dir=data_dir)
test_dataset = clean_medarabench(raw_test)
print(f"Test samples: {len(raw_test):,} raw → {len(test_dataset):,} clean")
```

This ensures:
- All reference labels are valid `A`–`E` letters
- No samples with empty questions, missing options, or duplicate questions
- Metrics computed on 4,761 clean samples instead of 4,959 polluted ones

### Inference Details

- **Padding side:** Left (for batched inference)
- **Batch size:** 16 (configurable)
- **Truncation:** 2,048 tokens max
- **Precision:** bfloat16

### Metrics

| Metric | Description |
|--------|-------------|
| **Accuracy** | Fraction of correctly predicted answers |
| **Macro F1** | Unweighted mean of per-class F1 scores across all 5 answer labels |
| **Per-specialty accuracy** | Accuracy broken down by medical specialty |
| **Per-specialty Macro F1** | Macro F1 broken down by medical specialty |

Metrics computed using scikit-learn (`accuracy_score`, `f1_score(average='macro')`).

### Extended Metrics (`utils/eval_metrics.py`)

Computed for every run from the five answer-letter logits and logged to W&B under `eval/`:

| Metric | Definition |
|--------|------------|
| 95% bootstrap CIs | Accuracy and Macro F1, 1,000 resamples of the questions, seed 0 |
| ECE | 15 equal-width bins on the max softmax probability over the five letters |
| Brier score | Multi-class, mean over questions of the squared error of the probability vector |
| NLL | Mean negative log probability of the gold letter |
| Tie rate | Share of questions whose two largest logits are exactly equal (bf16 logits are coarse) |
| Predicted-label distribution | Share of A / B / C / D / E predictions |

### Prediction Files

- `outputs/{exp}/eval/predictions.csv`: question text, reference, prediction (written with `quoting=csv.QUOTE_ALL`, because Arabic questions contain commas).
- `{predictions_dir}/{run_name}.parquet`: one row per test question with `question_id, gold_label, pred_label, logit_A..logit_E, specialty, umbrella_specialty, level`. All statistical tests, calibration and breakdown scripts work from these files.
- With `--log_predictions_artifact` the parquet is also stored in W&B as artifact `predictions-{run_name}` and as a `predictions` table.
- With `--strict_test_set` the evaluator asserts the table is exactly the 4,761 cleaned test questions in canonical order.

---

## Experiment Grid

### 8B Experiments (14 total)

| Exp | Model | Stage 1 | Stage 2 | Category |
|-----|-------|---------|---------|----------|
| 1 | Llama-3.1-8B | LoRA | LoRA | Two-stage |
| 2 | Llama-3.1-8B | Full | Full | Two-stage |
| 3 | Llama-3.1-8B | LoRA | Full | Two-stage (mixed) |
| 4 | Llama-3.1-8B | Full | LoRA | Two-stage (mixed) |
| 5 | Jais-2-8B-Chat | LoRA | LoRA | Two-stage |
| 6 | Jais-2-8B-Chat | Full | Full | Two-stage |
| 7 | Jais-2-8B-Chat | LoRA | Full | Two-stage (mixed) |
| 8 | Jais-2-8B-Chat | Full | LoRA | Two-stage (mixed) |
| 9 | Llama-3.1-8B | None | LoRA | Baseline (no S1) |
| 10 | Llama-3.1-8B | None | Full | Baseline (no S1) |
| 11 | Jais-2-8B-Chat | None | LoRA | Baseline (no S1) |
| 12 | Jais-2-8B-Chat | None | Full | Baseline (no S1) |
| 13 | Llama-3.1-8B | None | None | Zero-shot |
| 14 | Jais-2-8B-Chat | None | None | Zero-shot |

---

## Hyperparameters

### LoRA Configuration (`configs/lora.yaml`)

```yaml
lora:
  r: 16
  lora_alpha: 32
  lora_dropout: 0.05
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
  task_type: CAUSAL_LM
  bias: none

training:
  optimizer: adamw_8bit
  learning_rate: 0.0002       # 2e-4
  lr_scheduler_type: cosine
  warmup_ratio: 0.03
  per_device_train_batch_size: 8
  gradient_accumulation_steps: 2   # effective batch size = 16
  max_seq_length: 512
  bf16: true
  gradient_checkpointing: true
  seed: 42

stages:
  domain_adaptation:
    num_train_epochs: 1
  task_specific:
    num_train_epochs: 3
```

### Full Fine-tuning Configuration (`configs/full_ft.yaml`)

```yaml
training:
  optimizer: adamw_8bit
  learning_rate: 0.00002      # 2e-5 (10x lower than LoRA)
  lr_scheduler_type: cosine
  warmup_ratio: 0.03
  weight_decay: 0.01
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 4   # effective batch size = 16
  max_seq_length: 512
  bf16: true
  gradient_checkpointing: true
  seed: 42

stages:
  domain_adaptation:
    num_train_epochs: 1
  task_specific:
    num_train_epochs: 3
```

**Key design choices:**
- **Learning rate:** LoRA uses 10x higher LR (2e-4 vs 2e-5) — higher LR compensates for the restricted parameter space.
- **Weight decay:** Applied only to full FT (0.01) as a regularizer; LoRA's low-rank constraint provides implicit regularization.
- **Batch size:** Full FT uses smaller per-device batch (4 vs 8) due to higher memory from optimizer states; gradient accumulation maintains the effective batch size of 16.

---

## Prompt Templates

### AraMed (Stage 1 — Open-ended QA)

```
### Question:
{question}

### Answer:
{answer}
```

### MedAraBench (Stage 2 & Evaluation — MCQ)

**Training (with answer):**
```
### Question:
{question}

### Options:
A) {option_a}
B) {option_b}
C) {option_c}
D) {option_d}
E) {option_e}

### Answer:
{answer_letter}
```

**Evaluation (without answer):**
```
### Question:
{question}

### Options:
A) {option_a}
B) {option_b}
C) {option_c}
D) {option_d}
E) {option_e}

### Answer:

```

The model's prediction is determined by which answer letter token (A/B/C/D/E) receives the highest logit at the position immediately after `### Answer:\n`.

---

## Logging and Tracking

### Weights & Biases (`utils/wandb_logger.py`)

All experiments log to a shared W&B project with:

| Logged Item | When | Details |
|-------------|------|---------|
| **Training loss** | Every 50 steps | Automatic via SFTTrainer `report_to="wandb"` |
| **Validation loss** | End of each epoch | Custom `_ValLossCallback` |
| **Dataset statistics** | Run initialization | Train/val/test sizes, cleaning breakdown |
| **Evaluation accuracy** | After eval | Overall accuracy |
| **Evaluation Macro F1** | After eval | Overall macro F1 |
| **Per-specialty results** | After eval | W&B Table with per-specialty accuracy and F1 |
| **HF repo link** | After upload | Link to uploaded model on HuggingFace Hub |

**Run naming convention:** `{model-short}_s1-{method}_s2-{method}`
Example: `llama-3.1-8b_s1-lora_s2-lora`

The run name is set both via `wandb.init(name=...)` AND `os.environ["WANDB_NAME"]` AND `SFTConfig.run_name=...` to prevent the trainer from overriding with a random name (e.g., "crashed-deep-yogurt"). All three layers must agree.

**Tags:** Model name, stage 1 method, stage 2 method, model size.

### HuggingFace Hub (`utils/hf_hub.py`)

Checkpoints are uploaded to the Hugging Face Hub after each training stage when `HF_TOKEN` is valid and `--no_hub_upload` is not set (revision-2 runs never upload):

- **Repo naming for Stage 1:** `{owner}/{model-short}-s1-{method}-aramed`
- **Repo naming for Stage 2:** `{owner}/{model-short}-s1-{s1-method}-s2-{s2-method}-medarabench`
- **Owner:** Resolved dynamically from `api.whoami()` using the `HF_TOKEN`
- **Metadata:** Training args, dataset stats, and stage info saved as model card

Stage 1 checkpoints can be reused as `--stage1_checkpoint omaratef3221/llama-3.1-8b-s1-lora-aramed` to skip retraining.

### Credentials (`.env`)

```env
WANDB_API_KEY=your_wandb_key_here
WANDB_PROJECT=arabic-medical-llm
HF_TOKEN=your_hf_token_here
```

Loaded automatically by `utils/env_loader.py` at pipeline startup. Environment variables already set take precedence (env > `.env` file). No manual `wandb login` or `huggingface-cli login` required.

---

## Infrastructure

### Hardware

| Resource | Value |
|----------|-------|
| **GPU** | 1× or 4× NVIDIA A10G (24 GB) |
| **Instance** | AWS g5.12xlarge |
| **CPU** | 8–24 cores per job |
| **Memory** | 60–180 GB RAM |

### SLURM Partitions (AWS ParallelCluster)

| Partition | GPUs | Status |
|-----------|------|--------|
| `dcv-1gpu-g5-ond` | 1× A10G | On-demand |
| `dcv-4gpu-g5-ond` | 4× A10G | On-demand |
| `gpu-g5-spt` | 4× A10G | Spot |
| `dcv-p4d-ond` | 8× A100 | On-demand |
| `dcv-p4d-spt` | 8× A100 | Spot |

### SLURM Job Submission

**Single experiment:**
```bash
sbatch slurm/job_single.sh 1        # experiment number from run.sh
```

**Multiple experiments on 4-GPU node:**
```bash
sbatch slurm/jobscript_4_gpu.sh
```

`jobscript_4_gpu.sh` runs experiments 4 and 8 (Full Stage 1 → LoRA Stage 2). The revision matrices are submitted with `slurm/revision_r1.sh <phase>` and `slurm/revision_r2.sh <phase> <test_overlap_policy> [model]`.

**Switch partition on the fly:**
```bash
sbatch --partition=gpu-g5-spt slurm/jobscript_4_gpu.sh
```

### Memory Optimizations

| Optimization | Memory Saved | Description |
|---|---|---|
| `adamw_8bit` optimizer | ~50% optimizer states | 8-bit Adam momentum via bitsandbytes |
| `gradient_checkpointing` | ~40% activation memory | Recompute activations during backward pass |
| `enable_input_require_grads()` | — | Required when combining gradient checkpointing + LoRA on a frozen base; without it, gradients don't flow |
| `max_seq_length=512` | ~4× less attention memory | Justified by dataset statistics (p99 < 500 tokens) |
| `per_device_eval_batch_size=1` | Prevents eval OOM | Evaluation pass uses less memory than training |
| `eval_accumulation_steps=8` | Prevents eval OOM | Accumulates predictions before moving to CPU |
| bfloat16 training | 2× vs fp32 | Standard mixed-precision training |

---

## Usage

### Prerequisites

```bash
# Create conda environment
conda create -n medical_llm python=3.10 -y
conda activate medical_llm

# Install dependencies
pip install -r requirements.txt

# Note: pyarrow may need to be installed via conda due to glibc version requirements:
# conda install -c conda-forge pyarrow -y
```

### Local Dry-Run (Mac/CPU — no GPU required)

```bash
# Zero-shot evaluation on 50 samples
python main.py \
    --model meta-llama/Llama-3.1-8B \
    --stage1_method none --stage2_method none \
    --output_dir outputs/test_dryrun \
    --do_eval --dry_run
```

The `--dry_run` flag automatically:
- Caps training to 100 samples, evaluation to 50 samples
- Forces 1 epoch
- Disables bfloat16 (uses fp32 for CPU compatibility)
- Disables W&B logging and HF Hub upload

### Full Experiments (GPU)

```bash
# Experiment 1: Llama + LoRA → LoRA (two-stage)
python main.py \
    --model meta-llama/Llama-3.1-8B \
    --stage1_method lora --stage2_method lora \
    --output_dir outputs/exp01_llama_lora_lora \
    --do_train --do_eval

# Stage 2 retrain only — reuse Stage 1 from HF Hub
python main.py \
    --model meta-llama/Llama-3.1-8B \
    --stage1_method lora --stage2_method lora \
    --stage1_checkpoint omaratef3221/llama-3.1-8b-s1-lora-aramed \
    --output_dir outputs/exp01_llama_lora_lora \
    --do_train --do_eval

# Zero-shot evaluation
python main.py \
    --model meta-llama/Llama-3.1-8B \
    --stage1_method none --stage2_method none \
    --output_dir outputs/exp13_llama_zeroshot \
    --do_eval
```

### CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | (required) | HuggingFace model identifier |
| `--stage1_method` | `lora` | Stage 1 method: `lora`, `full`, or `none` |
| `--stage2_method` | `lora` | Stage 2 method: `lora`, `full`, or `none` |
| `--output_dir` | (required) | Output directory for checkpoints and results |
| `--do_train` | `False` | Run training |
| `--do_eval` | `False` | Run evaluation |
| `--stage1_checkpoint` | `None` | Pre-existing Stage 1 checkpoint path or HF repo ID |
| `--data_dir` | `Files/datasets/` | Dataset root directory |
| `--eval_batch_size` | `16` | Evaluation inference batch size |
| `--wandb_project` | `arabic-medical-llm` | W&B project name |
| `--no_wandb` | `False` | Disable W&B logging |
| `--hf_private` | `False` | Make uploaded HF repos private |
| `--max_train_samples` | `None` | Cap training set size |
| `--max_eval_samples` | `None` | Cap validation/test set size |
| `--dry_run` | `False` | Smoke test mode (100 train, 50 eval, 1 epoch, fp32) |
| `--run_name` | derived | W&B run name, `{model}_s1-{stage1}_s2-{stage2}[_suffix]` |
| `--wandb_tags` | `None` | Extra W&B tags, comma-separated |
| `--seed`, `--learning_rate` | from YAML | Training overrides |
| `--lora_r`, `--lora_alpha`, `--lora_dropout`, `--lora_target_modules` | from YAML | LoRA overrides |
| `--qlora` | `False` | NF4 4-bit base + LoRA adapters + paged 8-bit AdamW (run must be named `_s2-qlora`) |
| `--stage1_epochs`, `--stage2_epochs` | from YAML | Epoch overrides |
| `--per_device_train_batch_size`, `--gradient_accumulation_steps` | from YAML | Batch split overrides (keep the product at 16) |
| `--predictions_dir` | `predictions/` | Where the per-question parquet is written |
| `--no_hub_upload` | `False` | Never upload checkpoints to the Hugging Face Hub |
| `--no_checkpoints` | `False` | No intermediate checkpoints; LoRA adapters are merged in memory for evaluation |
| `--inference_precision` | `bf16` | `bf16`, `int8` or `nf4` for evaluation-only runs |
| `--max_memory_gib`, `--gpu0_max_memory_gib`, `--device_map` | `None`, `None`, `auto` | GPU-only memory caps; `--device_map sequential` enforces them exactly |
| `--feasibility_first_n`, `--feasibility_max_hours` | `None`, `3.0` | Time the first N questions and only run the full test set if the projection fits |
| `--test_overlap_policy` | `allow` | Training rows that are also test questions: `allow`, `error` or `drop` |
| `--log_predictions_artifact`, `--strict_test_set` | `False` | See [Prediction Files](#prediction-files) |

---

## Revision Experiments

Both orchestrators print a launch/skip plan with `--dry-run`, skip any configuration that already has a finished W&B run of the same name, and can be resubmitted at any time.

### Revision 1 (`scripts/run_revision.py`, `slurm/revision_r1.sh`)

| Phase | Content |
|---|---|
| `stats` | Per-question prediction dumps for existing checkpoints, bootstrap CIs, McNemar tests, breakdowns |
| `seeds` | Seeds 1337 and 2024 for the four Stage-2-only configurations of Llama and Jais |
| `sweep` | LoRA rank {8, 32, 64}, learning rate {1e-4, 4e-4}, dropout {0.0, 0.1}, attention-only targets, QLoRA |
| `newmodels` | Fanar-1-9B, SILMA-9B, Qwen2.5-7B: zero-shot, Stage-2 LoRA, Stage-2 full |
| `stage1diag` | Stage-1-only evaluation, AraMed perplexity before/after Stage 1, 3-epoch Stage-1 ablation |

The LoRA configuration given to the added models is r = 64, alpha = 128, dropout 0.0, lr 2e-4, all linear layers.

### Revision 2 (`scripts/run_revision_r2.py`, `slurm/revision_r2.sh`)

| Phase | Content |
|---|---|
| `smoke` | End-to-end pipeline check, then 50-question checks of each new model (label distribution, answer tokens, LoRA target modules) |
| `silma` | SILMA-9B full fine-tuning with enforced GPU placement (GPU 0 holds only the 256k-token embedding matrix); QLoRA only if full fine-tuning is infeasible |
| `newmodels` | ALLaM-7B, AceGPT-v2-8B, Aya-Expanse-8B, Command-R7B-Arabic: zero-shot and Stage-2 LoRA (same configuration as above) |
| `large` | Fanar-2-27B and AceGPT-v2-32B zero-shot: feasibility on 200 questions, then the full test set; bf16 → int8 → NF4 fallback |
| `ptq` | 4-bit post-training quantization (bitsandbytes NF4, GPTQ, AWQ) of the best fine-tuned checkpoints (`scripts/r2_ptq.py`) |
| `report` | One W&B run `revision-r2-report` with all tables, reliability diagrams, LaTeX files and the written report (`scripts/r2_report.py`) |

```bash
python scripts/run_revision_r2.py --phase all --dry-run          # plan only
sbatch slurm/revision_r2.sh newmodels allow allam-7b-instruct-preview
sbatch slurm/revision_r2.sh newmodels,large allow                # several phases in one job
```

The report is built on any machine with W&B access; nothing is trained:

```bash
python scripts/r2_report.py --preview --keep_dir /tmp/r2_preview   # build everything, log nothing
python scripts/r2_report.py --notes_file notes.md --node_hours 16.58
```

**Results of revision 2.** All 19 planned runs finished; the report run `revision-r2-report` in W&B holds every table, the reliability diagrams, the LaTeX files and the written report. Accuracy on the 4,761-question test set (95% bootstrap CI):

| Model | Zero-shot | Stage-2 LoRA | Stage-2 full |
|---|---|---|---|
| ALLaM-7B-Instruct-preview | 45.07 [43.67, 46.55] | 56.56 [55.16, 57.89] | not run |
| AceGPT-v2-8B-Chat | 40.05 [38.63, 41.48] | 54.97 [53.62, 56.37] | not run |
| Aya-Expanse-8B | 39.82 [38.54, 41.23] | 53.88 [52.45, 55.26] | not run |
| Command-R7B-Arabic | 40.79 [39.26, 42.20] | 55.83 [54.51, 57.17] | not run |
| SILMA-9B-Instruct | 43.81 [42.39, 45.28] (July) | 57.03 [55.68, 58.39] (July) | 55.32 [53.98, 56.67] |
| Fanar-2-27B-Instruct | 52.97 [51.52, 54.42] | not run | not run |
| AceGPT-v2-32B-Chat | 46.82 [45.37, 48.33] | not run | not run |

| 4-bit quantization of the LoRA checkpoint | bf16 | NF4 | GPTQ | AWQ |
|---|---|---|---|---|
| Qwen2.5-7B: accuracy % | 59.90 | 58.33 | 57.76 | 57.93 |
| Qwen2.5-7B: peak inference memory, GiB | 16.4 | 7.4 | 7.4 | 7.1 |
| Fanar-1-9B: accuracy % | 57.32 | 57.26 | 57.24 | 57.21 |
| Fanar-1-9B: peak inference memory, GiB | 18.9 | 7.4 | 7.4 | 7.4 |

- SILMA-9B full fine-tuning needs `--device_map embeddings_first`: GPU 0 holds only the 256k-token embedding matrix and the tied LM head, and the 42 decoder layers are split over GPUs 1-3. With `auto` or capped `sequential` placement it runs out of memory.
- Both large models run zero-shot in bf16 across the four 24 GiB GPUs (58 and 67 GiB peak, about 11 minutes for the test set).
- The three quantization methods cost Fanar about 0.1 points (not significant) and Qwen 1.6 to 2.1 points (significant).

**Storage rule.** Revision-2 jobs keep nothing on shared storage except code. The Hugging Face cache, outputs, merged or quantized models, prediction files and W&B staging all live on node-local scratch (`/scratch/r2_<jobid>`), each run is deleted as soon as it has been logged, and a `trap` removes the directory when the job ends. W&B is the system of record: every run stores its metrics, configuration, cost and the per-question predictions artifact.

**Quantization tools.** The cluster's compute nodes run Amazon Linux 2 (glibc 2.26), for which PyTorch 2.6.0 is the newest release with wheels. Current GPT-QModel and llm-compressor need newer PyTorch, so the quantization phase uses the newest versions that run on PyTorch 2.6.0: `gptqmodel` 2.2.0 for GPTQ and `autoawq` 0.2.9 for AWQ. Both keep the 4-bit weights packed during inference. They are installed, together with Transformers 4.51.3, into a throw-away virtual environment on scratch; an equivalence check against the main environment (identical predictions on 500 questions) runs before any quantized number is trusted. Two safeguards in `scripts/r2_ptq.py` matter when the two Transformers versions are mixed: a checkpoint saved by Transformers 5.x gets the base model's original `config.json` back before 4.51 reads it (5.x writes `rope_parameters`, which 4.51 ignores, silently changing Qwen's positional encoding), and the merged bf16 checkpoint must reproduce the source run's accuracy before anything is quantized. Memory is reported as weights after loading and as the peak during inference, with the peak counter reset after loading.

---

## Test Questions That Also Occur in the Training Data

`question_id` is numbered per split, so it cannot be used to compare the splits. Comparing content shows that part of the cleaned MedAraBench test set also occurs in the cleaned training set:

| Match between a test question and a training question | Test questions |
|---|---|
| Same question text and same options A–D in the same order | 487 (468 of them fall in the Stage-2 training split, seed 42) |
| Same question text and same set of options, any order | 513 |
| Same question text only | 810 |

Fine-tuned models score much higher on these questions than on the rest, while zero-shot models score about the same on both, so fine-tuned accuracy on the full 4,761-question test set is higher than on the questions that do not occur in training.

- `data/leakage.py` detects the overlap; `--test_overlap_policy` controls what Stage-2 training does with it. The default `allow` keeps the split of the published runs so that all runs remain comparable; `drop` removes the overlapping training rows; `error` aborts.
- The revision-2 report (`scripts/r2_report.py`, table `leakage_sensitivity`) gives every run's accuracy on the full test set and on the questions that do not occur in the training data.
- Quantization calibration data is drawn from the training split after removing every row that shares even the question text with a test question.

---

## Critical Bugs Fixed

This codebase went through several rounds of debugging during the experimental campaign. The fixes below were essential for correct results.

### Bug 1: Test Set Was Never Cleaned (evaluation/evaluate.py)

**Symptom:** Evaluation accuracy and Macro F1 were artificially deflated. The MedAraBench test set contained 198 samples with garbage answers (Arabic medical text, multi-label like `'A+B'`, `'?'`, `'V'`, etc.) that were being evaluated as if they had valid letter answers.

**Root cause:** `run_evaluation()` loaded the raw test set without calling `clean_medarabench()`, even though the cleaning function existed and was being applied to training data.

**Fix:** Added cleaning in `evaluation/evaluate.py:225-227`:
```python
raw_test = load_medarabench(split="test", data_dir=data_dir)
test_dataset = clean_medarabench(raw_test)
```

**Impact:** Test set went from 4,959 polluted → 4,761 clean. All previously-reported metrics were slightly pessimistic.

### Bug 2: Stage 2 Training Did Nothing for LoRA → LoRA (train/finetuning.py)

**Symptom:** During Stage 2 of `lora→lora` experiments, `grad_norm` was 0 for every step, training loss was stuck at ~2.7, and token accuracy was flat at 0.50. After 10+ hours of "training", model performance was identical to the Stage 1 checkpoint.

**Root cause:** When loading a Stage 1 LoRA adapter via `PeftModel.from_pretrained()`, the adapter is loaded in **inference mode with `requires_grad=False`**. The original code took this loaded model and passed it directly to the trainer without applying a fresh, trainable adapter — resulting in zero trainable parameters and zero gradient flow.

**Fix:** Rewrote the Stage 2 loading logic in `train/finetuning.py` for all 6 scenarios. For `lora→lora`:

```python
# Load S1 adapter (inference mode)
s1_model, tokenizer = load_from_checkpoint(...)

# Merge S1 adapter into base weights
merged_base = s1_model.merge_and_unload()

# Required when combining gradient checkpointing + LoRA on a frozen base
if hasattr(merged_base, "enable_input_require_grads"):
    merged_base.enable_input_require_grads()

# Apply a fresh trainable LoRA adapter on top
peft_cfg = _build_lora_config(lora_cfg)
model = get_peft_model(merged_base, peft_cfg)
```

**Mandatory sanity check** added before training to catch any future regressions:
```python
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
if method == "lora":
    assert 0.01 < pct < 10.0, "LoRA Stage 2 should have 0.01-10% trainable"
elif method == "full":
    assert pct > 99.0, "Full Stage 2 should have ~100% trainable"

trainer.create_optimizer()
optimizer_params = sum(p.numel() for g in trainer.optimizer.param_groups for p in g["params"])
assert optimizer_params > 0, "Optimizer has no parameters to update!"
```

**Verified working:** After the fix, `grad_norm` values are 0.15–0.55 (non-zero), loss declines from 2.1 → 1.5+, and `mean_token_accuracy` rises from 0.58 → 0.65+ within the first epoch.

### Bug 3: W&B Run Names Were Random (`crashed-deep-yogurt`)

**Symptom:** W&B runs appeared with random names like `crashed-deep-yogurt` instead of the intended `llama-3.1-8b_s1-lora_s2-lora`.

**Root cause:** `SFTConfig(run_name=None)` in `train/adaptation.py` and `train/finetuning.py` caused HuggingFace Trainer to override the name set by `wandb.init()`.

**Fix:** Set the run name in three places (any one of which can override the others):
1. `os.environ["WANDB_NAME"]` in `main.py` before init
2. `wandb.init(name=run_name)` in `wandb_logger.init_run()`
3. `SFTConfig(run_name=...)` in both training scripts

```python
run_name=os.environ.get("WANDB_NAME") or f"{model_name.split('/')[-1].lower()}_s1-{method}_s2-..."
```

### Bug 4: PyYAML Scientific Notation Parsed as String

**Symptom:** `TypeError: '<=' not supported between float and str` for `learning_rate`.

**Root cause:** PyYAML parses `2e-4` as the **string** `"2e-4"` (it requires a decimal point or explicit exponent sign for float parsing).

**Fix:**
1. Use decimal notation in YAMLs (`learning_rate: 0.0002`, `learning_rate: 0.00002`)
2. Defensive cast in `_load_config()`:
   ```python
   for key in ("learning_rate", "warmup_ratio", "weight_decay"):
       if key in train:
           train[key] = float(train[key])
   ```

### Bug 5: AraMed CSV ParserError at Row 108,971

**Symptom:** `pd.errors.ParserError: EOF inside string` when loading AraMed Train.csv.

**Root cause:** Stray quote characters in Arabic medical text confuse the C engine CSV parser.

**Fix:** Added a fallback to Python engine with `quoting=csv.QUOTE_NONE` and `on_bad_lines="skip"` in `_read_csv_robust()`.

### Bug 6: TRL 1.0.0 Breaking API Changes

Multiple keyword renames between TRL versions broke training:

| Old (broken) | New (fixed) |
|---|---|
| `evaluation_strategy="epoch"` | `eval_strategy="epoch"` |
| `tokenizer=tokenizer` (in SFTTrainer) | `processing_class=tokenizer` |
| `max_seq_length=...` (in SFTTrainer) | `max_length=...` (in SFTConfig) |
| `formatting_func` returns `[str]` | Returns `str` (TRL 1.0 calls per-sample) |

### Bug 7: Predictions CSV Had Arabic Text in Wrong Columns

**Symptom:** `predictions.csv` showed Arabic question text appearing in the prediction column.

**Root cause:** Default CSV writer doesn't quote fields containing commas; Arabic medical questions often contain commas.

**Fix:** Use `csv.QUOTE_ALL`:
```python
writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
```

### Bug 8: End-of-Epoch Validation OOM

**Symptom:** Training completed normally, then OOM during the per-epoch validation pass on 24GB A10G GPUs.

**Fix:** Reduced eval memory footprint:
```python
sft_config = SFTConfig(
    per_device_eval_batch_size=1,
    eval_accumulation_steps=8,
    ...
)
```

---

## Reproducibility

### Random Seeds

The default seed is 42 (`transformers.set_seed()`, the train/validation split and data shuffling). Revision 1 repeats the four Stage-2-only configurations of Llama and Jais with seeds 1337 and 2024 (`--seed`); note that the seed also determines the train/validation split. Bootstrap confidence intervals use fixed seeds (42 in `scripts/stats.py`, 0 in `utils/eval_metrics.py`).

### Software Versions

Versions of the environment the reported runs were produced with (`medical_llm`, Python 3.10):

| Package | Version |
|---------|---------|
| PyTorch | 2.6.0 (CUDA 12.4) |
| Transformers | 5.5.1 |
| PEFT | 0.18.1 |
| TRL | 1.0.0 |
| bitsandbytes | 0.49.2 |
| accelerate | 1.13.0 |
| datasets | 4.8.4 |
| tokenizers | 0.22.2 |
| wandb | 0.18.7 (pinned) |
| sentencepiece | 0.2.0 (ALLaM-7B only; installed to scratch by `slurm/revision_r2.sh`) |

`requirements.txt` lists minimum versions. Every revision-2 run records its exact package versions in its W&B config.

**Notes:**
- `wandb` is pinned to 0.18.7 because 0.19+ requires a Go compiler for `wandb-core`.
- `flash-attn` is **not** used: the cluster's glibc is too old for it. Gemma-family models use eager attention.
- The cluster's glibc (2.26) also caps PyTorch at 2.6.0; see [Revision Experiments](#revision-experiments) for what that means for the quantization tools.
- `pyarrow` should be installed via conda, not pip, on that cluster.

### Output Structure

Each experiment produces:

```
outputs/exp01_llama_lora_lora/
├── stage1/
│   ├── adapter_model.safetensors   # LoRA weights (or full model)
│   ├── adapter_config.json
│   ├── tokenizer.json
│   └── training_args.json          # Metadata
├── stage2/
│   ├── adapter_model.safetensors
│   ├── adapter_config.json
│   ├── tokenizer.json
│   └── training_args.json
└── eval/
    ├── results.json                # Accuracy, Macro F1, per-specialty scores
    └── predictions.csv             # Per-sample predictions (with QUOTE_ALL)
```

### Verifying a Successful Run

A correctly trained Stage 2 LoRA experiment should show:

| Indicator | Expected Value |
|---|---|
| `Trainable params` | ~42M (~0.5% of 8B) |
| `Optimizer tracking` | ~42M parameters |
| `Sanity check PASSED` | Printed before training starts |
| `grad_norm` (early steps) | 0.1–0.6 (non-zero) |
| `loss` trajectory | Declining over training |
| `mean_token_accuracy` | Rising over training |
| `train answers` (after cleaning) | `['A', 'B', 'C', 'D', 'E']` |
| `test answers` (after cleaning) | `['A', 'B', 'C', 'D', 'E']` |
