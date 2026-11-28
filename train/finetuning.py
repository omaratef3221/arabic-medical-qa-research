"""
Stage 2: Task-Specific Fine-tuning on MedAraBench (MCQ) dataset.

Handles all combinations:
  - LoRA → LoRA   (continue with same adapter)
  - Full → Full   (continue with full model)
  - LoRA → Full   (merge adapter, then full fine-tune)
  - Full → LoRA   (load full checkpoint, apply fresh LoRA adapter)
  - None → LoRA   (fresh base model + LoRA)
  - None → Full   (fresh base model, full fine-tune)

Logs training loss and per-epoch validation loss to W&B.
Uploads the final checkpoint to HuggingFace Hub.
"""

import os
import json
import time
import yaml
import transformers
from transformers import TrainerCallback

from trl import SFTTrainer, SFTConfig
from peft import get_peft_model

from data.read_data import load_medarabench
from data.clean_data import clean_medarabench
from utils.get_model import (
    load_model_and_tokenizer,
    load_from_checkpoint,
    merge_lora_and_save,
    count_trainable_parameters,
    _build_lora_config,
    placement_report,
    mark_model_parallel,
    assert_on_gpus,
)
from utils.prompt_template import format_medarabench_sample
from utils import wandb_logger
from utils import run_cost
from data.leakage import apply_overlap_policy


def _load_config(config_path: str, overrides: dict | None = None) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    # Revision sweeps: shallow-merge per-section overrides onto the YAML config
    # (e.g. {"training": {"learning_rate": 1e-4}, "lora": {"r": 64}})
    for section in ("training", "lora"):
        if overrides and section in overrides:
            cfg.setdefault(section, {}).update(overrides[section])
    if overrides and "num_train_epochs" in overrides:
        for stage in cfg.get("stages", {}).values():
            stage["num_train_epochs"] = overrides["num_train_epochs"]
    # PyYAML parses scientific notation (e.g. 2e-4) as strings — cast floats explicitly
    train = cfg.get("training", {})
    for key in ("learning_rate", "warmup_ratio", "weight_decay"):
        if key in train:
            train[key] = float(train[key])
    return cfg


class _ValLossCallback(TrainerCallback):
    """Log validation loss to W&B at the end of each evaluation."""

    def __init__(self, stage: str):
        self.stage = stage

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics is None:
            return control
        val_loss = metrics.get("eval_loss")
        if val_loss is not None:
            epoch = int(state.epoch) if state.epoch else state.global_step
            wandb_logger.log_validation_loss(val_loss, epoch=epoch, stage=self.stage)
        return control


def run_task_finetuning(
    model_name: str,
    method: str,
    config_path: str,
    output_dir: str,
    stage1_checkpoint: str | None = None,
    stage1_method: str | None = None,
    data_dir: str = "Files/datasets/",
    load_in_4bit: bool = False,
    hf_token: str | None = None,
    hf_private: bool = False,
    val_split: float = 0.05,
    max_train_samples: int | None = None,
    max_eval_samples: int | None = None,
    dry_run: bool = False,
    overrides: dict | None = None,
    upload_to_hub: bool = True,
    test_overlap_policy: str = "allow",
):
    """
    Run Stage 2 task-specific fine-tuning on MedAraBench.

    upload_to_hub:       False -> never upload the checkpoint to the HF Hub
    test_overlap_policy: what to do with training/validation questions that
                         also appear in the test set: "allow" (protocol of the
                         published runs), "error", or "drop" (see data/leakage.py)

    Args:
        model_name:        HuggingFace model identifier
        method:            Stage 2 fine-tuning method: "lora" or "full"
        config_path:       path to lora.yaml or full_ft.yaml for Stage 2
        output_dir:        directory to save Stage 2 checkpoint
        stage1_checkpoint: path to Stage 1 checkpoint (None → use fresh base model)
        stage1_method:     method used in Stage 1 ("lora", "full", or None)
        data_dir:          root of dataset directory
        load_in_4bit:      enable QLoRA (for 70B models)
        hf_token:          HF API token (falls back to HF_TOKEN env var).
                           If None and HF_TOKEN env var is unset, upload is skipped.
        hf_private:        whether the HF repo should be private
        val_split:         fraction of cleaned training data held out for val loss
        max_train_samples: cap training set size (for dry-run / smoke tests)
        max_eval_samples:  cap validation set size (for dry-run / smoke tests)
        dry_run:           if True: force 1 epoch, fp32, skip HF upload
        overrides:         optional config overrides for revision sweeps, e.g.
                           {"training": {"learning_rate": 1e-4, "seed": 1337},
                            "lora": {"r": 64, "lora_alpha": 128}}
    """
    cfg = _load_config(config_path, overrides=overrides)
    train_cfg = cfg["training"]
    num_epochs = 1 if dry_run else cfg["stages"]["task_specific"]["num_train_epochs"]
    max_seq_length = train_cfg.get("max_seq_length", 2048)
    lora_cfg = cfg.get("lora", {})
    use_bf16 = train_cfg.get("bf16", True) and not dry_run

    transformers.set_seed(train_cfg.get("seed", 42))

    print(f"\n{'='*60}")
    print(f"Stage 2: Task-Specific Fine-tuning")
    print(f"  Model       : {model_name}")
    print(f"  S1 method   : {stage1_method or 'none'}")
    print(f"  S2 method   : {method}")
    print(f"  S1 ckpt     : {stage1_checkpoint or 'N/A (fresh base)'}")
    print(f"  Epochs      : {num_epochs}")
    print(f"  Output      : {output_dir}")
    print(f"{'='*60}\n")

    # ------------------------------------------------------------------ #
    # Load model depending on Stage 1 / Stage 2 method combination
    #
    # CRITICAL: Stage 2 must have trainable parameters. When loading a Stage 1
    # LoRA checkpoint, the adapter is loaded in inference mode with
    # requires_grad=False. We must either merge it (if Stage 2 != lora) or
    # merge+reapply a fresh adapter (if Stage 2 == lora).
    # ------------------------------------------------------------------ #
    if stage1_checkpoint is None:
        # No Stage 1 — load fresh base model with fresh Stage 2 adapter
        print("No Stage 1 checkpoint — loading fresh base model.")
        model, tokenizer = load_model_and_tokenizer(
            model_name=model_name,
            method=method,
            lora_config=lora_cfg,
            load_in_4bit=load_in_4bit,
        )

    elif stage1_method == "lora" and method == "lora":
        # LoRA S1 → LoRA S2: load S1 adapter, MERGE into base, apply fresh LoRA.
        # Without merge+reapply, the loaded adapter is frozen (requires_grad=False)
        # and no new trainable parameters are added.
        print("LoRA S1 → LoRA S2: merging S1 adapter, applying fresh S2 adapter...")
        s1_model, tokenizer = load_from_checkpoint(
            checkpoint_path=stage1_checkpoint,
            base_model_name=model_name,
            method="lora",
            load_in_4bit=load_in_4bit,
        )
        # Merge S1 adapter into base weights, returning a plain causal LM
        merged_base = s1_model.merge_and_unload()
        # Required when combining gradient checkpointing + LoRA on a frozen base
        if hasattr(merged_base, "enable_input_require_grads"):
            merged_base.enable_input_require_grads()
        # Apply a fresh trainable LoRA adapter on top of the merged model
        peft_cfg = _build_lora_config(lora_cfg)
        model = get_peft_model(merged_base, peft_cfg)
        model.print_trainable_parameters()

    elif stage1_method == "lora" and method == "full":
        # LoRA S1 → Full S2: merge adapter, then fine-tune all params.
        print("LoRA S1 → Full S2: merging S1 adapter, enabling full fine-tune...")
        merged_dir = os.path.join(output_dir, "_merged_stage1")
        os.makedirs(merged_dir, exist_ok=True)

        s1_model, tokenizer = load_from_checkpoint(
            checkpoint_path=stage1_checkpoint,
            base_model_name=model_name,
            method="lora",
            load_in_4bit=load_in_4bit,
        )
        model = merge_lora_and_save(s1_model, merged_dir, tokenizer=tokenizer)
        for param in model.parameters():
            param.requires_grad = True

    elif stage1_method == "full" and method == "lora":
        # Full S1 → LoRA S2: load full checkpoint, apply fresh LoRA adapter.
        print("Full S1 → LoRA S2: loading full checkpoint, applying fresh LoRA...")
        base, tokenizer = load_from_checkpoint(
            checkpoint_path=stage1_checkpoint,
            base_model_name=model_name,
            method="full",
            load_in_4bit=load_in_4bit,
        )
        # Required when combining gradient checkpointing + LoRA on a frozen base
        if hasattr(base, "enable_input_require_grads"):
            base.enable_input_require_grads()
        peft_cfg = _build_lora_config(lora_cfg)
        model = get_peft_model(base, peft_cfg)
        model.print_trainable_parameters()

    elif stage1_method == "full" and method == "full":
        # Full S1 → Full S2: load full checkpoint, ensure all params trainable.
        print("Full S1 → Full S2: loading full checkpoint, enabling all params...")
        model, tokenizer = load_from_checkpoint(
            checkpoint_path=stage1_checkpoint,
            base_model_name=model_name,
            method="full",
            load_in_4bit=load_in_4bit,
        )
        for param in model.parameters():
            param.requires_grad = True

    else:
        raise ValueError(
            f"Unsupported combination: stage1_method={stage1_method!r}, method={method!r}"
        )

    # ------------------------------------------------------------------ #
    # Sanity check: verify Stage 2 has trainable parameters
    # (count_trainable_parameters handles 4-bit/QLoRA packed weights)
    # ------------------------------------------------------------------ #
    trainable_params, total_params, pct = count_trainable_parameters(model)

    print(f"\n[Stage 2 Sanity Check]")
    print(f"  Trainable params: {trainable_params:,} ({pct:.2f}%)")
    print(f"  Total params:     {total_params:,}")
    print(f"  S1 method: {stage1_method} | S2 method: {method}")

    if method == "lora":
        assert 0.01 < pct < 10.0, (
            f"LoRA Stage 2 should have 0.01-10% trainable params, got {pct:.4f}%. "
            f"Loading path is broken (likely adapter frozen or not applied)."
        )
    elif method == "full":
        assert pct > 99.0, (
            f"Full Stage 2 should have ~100% trainable params, got {pct:.4f}%. "
            f"Loading path is broken."
        )
    print(f"  Sanity check PASSED\n")

    placement = placement_report(model)
    sharded = mark_model_parallel(model)
    print(f"  Weight placement: {placement} | sharded over GPUs: {sharded}")
    wandb_logger.update_config({"weight_placement": str(placement)})
    assert_on_gpus(placement)

    # The LoRA hyperparameters actually applied (after CLI overrides and any
    # per-architecture target-module mapping) - logged to W&B after training.
    peft_effective = None
    if method == "lora" and hasattr(model, "peft_config"):
        pc = model.peft_config.get("default")
        if pc is not None:
            peft_effective = {"r": pc.r, "alpha": pc.lora_alpha, "dropout": pc.lora_dropout,
                              "target_modules": sorted(pc.target_modules), "bias": pc.bias}

    # ------------------------------------------------------------------ #
    # Load, clean, and split MedAraBench training data
    # ------------------------------------------------------------------ #
    print("Loading and cleaning MedAraBench training data...")
    raw_dataset = load_medarabench(split="train", data_dir=data_dir)
    clean_dataset = clean_medarabench(raw_dataset)

    split = clean_dataset.train_test_split(test_size=val_split, seed=train_cfg.get("seed", 42))
    train_dataset = split["train"]
    eval_dataset = split["test"]

    # Test-set overlap check (the split itself is unchanged: same seed, same
    # 95/5 split as every published run; the policy decides what happens to
    # rows that are also test questions).
    test_clean = clean_medarabench(load_medarabench(split="test", data_dir=data_dir))
    train_dataset, n_overlap_train = apply_overlap_policy(
        train_dataset, test_clean, test_overlap_policy, "Stage-2 train split")
    eval_dataset, n_overlap_val = apply_overlap_policy(
        eval_dataset, test_clean, test_overlap_policy, "Stage-2 validation split")
    wandb_logger.update_config({
        "test_overlap_policy": test_overlap_policy,
        "test_overlap_train_rows": n_overlap_train,
        "test_overlap_val_rows": n_overlap_val,
    })

    if max_train_samples is not None:
        train_dataset = train_dataset.select(range(min(max_train_samples, len(train_dataset))))
    if max_eval_samples is not None:
        eval_dataset = eval_dataset.select(range(min(max_eval_samples, len(eval_dataset))))

    print(f"  Train: {len(train_dataset):,}  |  Val: {len(eval_dataset):,}")

    def formatting_func(sample):
        return format_medarabench_sample(sample, include_answer=True)

    # ------------------------------------------------------------------ #
    # SFTConfig
    # ------------------------------------------------------------------ #
    sft_config = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=train_cfg.get("per_device_train_batch_size", 4),
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=train_cfg.get("gradient_accumulation_steps", 4),
        eval_accumulation_steps=8,
        learning_rate=train_cfg.get("learning_rate", 2e-4),
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=train_cfg.get("warmup_ratio", 0.03),
        weight_decay=train_cfg.get("weight_decay", 0.0),
        bf16=use_bf16,
        gradient_checkpointing=train_cfg.get("gradient_checkpointing", True),
        logging_steps=train_cfg.get("logging_steps", 50),
        save_strategy=train_cfg.get("save_strategy", "epoch"),
        eval_strategy="epoch",
        seed=train_cfg.get("seed", 42),
        optim=train_cfg.get("optimizer", "adamw_torch"),
        max_length=max_seq_length,
        packing=False,
        report_to="wandb",
        run_name=os.environ.get("WANDB_NAME") or f"{model_name.split('/')[-1].lower()}_s1-{stage1_method or 'none'}_s2-{method}",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        formatting_func=formatting_func,
        processing_class=tokenizer,
        callbacks=[_ValLossCallback(stage="stage2")],
    )

    # Force optimizer creation so we can inspect it before training starts
    trainer.create_optimizer()
    optimizer_params = sum(
        p.numel()
        for group in trainer.optimizer.param_groups
        for p in group["params"]
    )
    print(f"  Optimizer tracking: {optimizer_params:,} parameters")
    print(f"  Trainer: is_model_parallel={getattr(trainer, 'is_model_parallel', None)} "
          f"n_gpu={trainer.args.n_gpu} per_device_batch={sft_config.per_device_train_batch_size} "
          f"accum={sft_config.gradient_accumulation_steps}")
    if sharded and trainer.args.n_gpu > 1:
        print("  WARNING: the model is sharded over several GPUs but the Trainer reports "
              "n_gpu > 1 (it may wrap the model in nn.DataParallel).")
    assert optimizer_params > 0, (
        "Optimizer has no parameters to update! Stage 2 training would be a no-op."
    )

    # ------------------------------------------------------------------ #
    # Train
    # ------------------------------------------------------------------ #
    print("Starting Stage 2 training...")
    run_cost.reset_gpu_peaks()
    train_t0 = time.time()
    trainer.train()
    train_seconds = time.time() - train_t0

    # Cost of training -> W&B summary (wall time, peak memory per device,
    # trainable parameter count, effective batch settings)
    cost = {"cost/train_wall_time_s": round(train_seconds, 1),
            "cost/trainable_params": int(trainable_params),
            "cost/total_params": int(total_params),
            "cost/trainable_pct": round(pct, 4)}
    cost.update({f"cost/{k}": v for k, v in run_cost.gpu_peaks("train").items()})
    wandb_logger.update_summary(cost)
    wandb_logger.update_config({
        "effective_per_device_train_batch_size": sft_config.per_device_train_batch_size,
        "effective_gradient_accumulation_steps": sft_config.gradient_accumulation_steps,
        "effective_batch_size": (sft_config.per_device_train_batch_size
                                 * sft_config.gradient_accumulation_steps),
        "effective_learning_rate": sft_config.learning_rate,
        "effective_num_train_epochs": num_epochs,
        "effective_save_strategy": str(sft_config.save_strategy),
        "effective_seed": sft_config.seed,
        "train_samples": len(train_dataset),
        "val_samples": len(eval_dataset),
        **({f"effective_lora_{k}": (list(v) if isinstance(v, (list, tuple, set)) else v)
            for k, v in peft_effective.items()} if peft_effective else {}),
    })
    print(f"  Training wall time: {train_seconds/3600:.2f} h | "
          f"peak GPU memory (total): {cost.get('cost/train_peak_mem_gib_total')} GiB")

    print(f"\nSaving Stage 2 checkpoint to: {output_dir}")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # ------------------------------------------------------------------ #
    # Save metadata
    # ------------------------------------------------------------------ #
    meta = {
        "model_name": model_name,
        "stage1_method": stage1_method,
        "stage2_method": method,
        "stage": "task_specific",
        "num_epochs": num_epochs,
        "config_path": config_path,
        "stage1_checkpoint": stage1_checkpoint,
        "train_samples": len(train_dataset),
        "val_samples": len(eval_dataset),
    }
    with open(os.path.join(output_dir, "training_args.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------ #
    # Upload to HF Hub (non-fatal — never block evaluation on upload failure)
    # ------------------------------------------------------------------ #
    hf_repo_id = None
    resolved_token = hf_token or os.environ.get("HF_TOKEN")
    if not upload_to_hub:
        print("HF Hub upload disabled (--no_hub_upload).")
    if upload_to_hub and resolved_token and not dry_run:
        try:
            from utils.hf_hub import upload_checkpoint_to_hub
            hf_repo_id = upload_checkpoint_to_hub(
                checkpoint_dir=output_dir,
                model_name=model_name,
                stage="stage2",
                s1_method=stage1_method or "none",
                s2_method=method,
                hf_token=resolved_token,
                private=hf_private,
                extra_metadata=meta,
            )
            wandb_logger.log_hf_repo(hf_repo_id, stage="stage2")
        except Exception as e:
            print(f"\n[WARNING] HF Hub upload failed: {e}")
            print("[WARNING] Continuing — local checkpoint is saved at: " + output_dir)

    print("Stage 2 complete.")
    return output_dir, hf_repo_id
