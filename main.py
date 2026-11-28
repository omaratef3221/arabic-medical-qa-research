"""
Pipeline Orchestrator for Arabic Medical LLM Fine-tuning.

Runs any combination of Stage 1 (domain adaptation) and Stage 2
(task-specific fine-tuning) followed by evaluation on MedAraBench.

Credentials (WANDB_API_KEY, HF_TOKEN) are loaded automatically from a .env
file in the project root, then from environment variables.

Example usage:

  # Exp 1: Llama + LoRA → LoRA
  python main.py \\
      --model meta-llama/Llama-3.1-8B \\
      --stage1_method lora \\
      --stage2_method lora \\
      --output_dir outputs/exp01_llama_lora_lora \\
      --do_train --do_eval

  # Zero-shot (no training)
  python main.py \\
      --model meta-llama/Llama-3.1-8B \\
      --stage1_method none \\
      --stage2_method none \\
      --output_dir outputs/exp13_llama_zeroshot \\
      --do_eval
"""

import argparse
import gc
import os
import sys
import torch

# Make sure project root is on the path when called from a different cwd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Load .env early so all subsequent imports see the env vars
from utils.env_loader import load_env
load_env()


def _config_path_for(method: str, script_dir: str) -> str:
    if method == "lora":
        return os.path.join(script_dir, "configs", "lora.yaml")
    return os.path.join(script_dir, "configs", "full_ft.yaml")


def _is_70b(model_name: str) -> bool:
    return "70b" in model_name.lower()


def _make_run_name(model_name: str, stage1_method: str, stage2_method: str) -> str:
    from utils.model_registry import short_name_for
    return f"{short_name_for(model_name)}_s1-{stage1_method}_s2-{stage2_method}"


def _build_overrides(args) -> dict | None:
    """Collect CLI hyperparameter overrides into the dict consumed by the
    training scripts' _load_config (revision sweeps: rank/lr/dropout/seed/QLoRA)."""
    training: dict = {}
    lora: dict = {}
    if args.seed is not None:
        training["seed"] = args.seed
    if args.learning_rate is not None:
        training["learning_rate"] = args.learning_rate
    if args.qlora:
        training["optimizer"] = "paged_adamw_8bit"
    if args.per_device_train_batch_size is not None:
        training["per_device_train_batch_size"] = args.per_device_train_batch_size
    if args.gradient_accumulation_steps is not None:
        training["gradient_accumulation_steps"] = args.gradient_accumulation_steps
    if args.no_checkpoints:
        training["save_strategy"] = "no"   # no intermediate checkpoints on disk
    if args.lora_r is not None:
        lora["r"] = args.lora_r
    if args.lora_alpha is not None:
        lora["lora_alpha"] = args.lora_alpha
    if args.lora_dropout is not None:
        lora["lora_dropout"] = args.lora_dropout
    if args.lora_target_modules:
        lora["target_modules"] = [m.strip() for m in args.lora_target_modules.split(",")]

    overrides: dict = {}
    if training:
        overrides["training"] = training
    if lora:
        overrides["lora"] = lora
    return overrides or None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Arabic Medical LLM Fine-tuning Pipeline"
    )
    parser.add_argument("--model", required=True,
        help="HuggingFace model name (e.g. meta-llama/Llama-3.1-8B)")
    parser.add_argument("--stage1_method", default="lora",
        choices=["lora", "full", "none"],
        help="Stage 1 training method. 'none' skips Stage 1.")
    parser.add_argument("--stage2_method", default="lora",
        choices=["lora", "full", "none"],
        help="Stage 2 training method. 'none' = zero-shot evaluation only.")
    parser.add_argument("--output_dir", required=True,
        help="Root output directory for this experiment.")
    parser.add_argument("--do_train", action="store_true",
        help="Run training (Stage 1 and/or Stage 2 as applicable).")
    parser.add_argument("--do_eval", action="store_true",
        help="Run evaluation on MedAraBench test set.")
    parser.add_argument("--stage1_checkpoint", default=None,
        help="Path to an existing Stage 1 checkpoint (skips Stage 1 training).")
    parser.add_argument("--data_dir", default="Files/datasets/",
        help="Root directory of datasets.")
    parser.add_argument("--eval_batch_size", type=int, default=16,
        help="Batch size for evaluation inference.")

    # W&B
    parser.add_argument("--wandb_project", default=None,
        help="W&B project name. Overrides WANDB_PROJECT env var. "
             "Pass --no_wandb to disable W&B entirely.")
    parser.add_argument("--no_wandb", action="store_true",
        help="Disable W&B logging.")

    # HuggingFace Hub
    parser.add_argument("--hf_private", action="store_true",
        help="Make HF Hub repos private. "
             "Upload is automatic when HF_TOKEN is set in .env or environment.")

    # Revision R1: run naming, tags, and hyperparameter overrides
    parser.add_argument("--run_name", default=None,
        help="Override the derived W&B run name "
             "(e.g. llama-3.1-8b_s1-none_s2-lora_r64 or ..._seed1337).")
    parser.add_argument("--wandb_tags", default=None,
        help="Comma-separated extra W&B tags (e.g. 'revision-r1').")
    parser.add_argument("--seed", type=int, default=None,
        help="Override the training seed (default: from YAML config, 42).")
    parser.add_argument("--learning_rate", type=float, default=None,
        help="Override the learning rate from the YAML config.")
    parser.add_argument("--lora_r", type=int, default=None,
        help="Override LoRA rank r.")
    parser.add_argument("--lora_alpha", type=int, default=None,
        help="Override LoRA alpha (convention: alpha = 2r).")
    parser.add_argument("--lora_dropout", type=float, default=None,
        help="Override LoRA dropout.")
    parser.add_argument("--lora_target_modules", default=None,
        help="Comma-separated LoRA target modules "
             "(e.g. 'q_proj,k_proj,v_proj,o_proj' for attention-only).")
    parser.add_argument("--qlora", action="store_true",
        help="QLoRA: NF4 4-bit quantized base (double quantization) + LoRA "
             "adapters + paged 8-bit AdamW. Use with --stage2_method lora.")
    parser.add_argument("--stage1_epochs", type=int, default=None,
        help="Override Stage 1 epoch count (multi-epoch ablation).")
    parser.add_argument("--stage2_epochs", type=int, default=None,
        help="Override Stage 2 epoch count.")
    parser.add_argument("--predictions_dir", default=None,
        help="Directory for per-sample prediction parquet files "
             "(default: <project>/predictions).")

    # Revision R2: storage rules, memory ladder, precision, W&B-as-record
    parser.add_argument("--no_hub_upload", action="store_true",
        help="Never upload checkpoints to the Hugging Face Hub.")
    parser.add_argument("--no_checkpoints", action="store_true",
        help="save_strategy='no' during training and merge LoRA adapters in "
             "memory for evaluation (nothing but the final Stage-2 weights "
             "needed for evaluation is written to --output_dir).")
    parser.add_argument("--per_device_train_batch_size", type=int, default=None,
        help="Override the per-device train batch size from the YAML config.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None,
        help="Override gradient accumulation steps (keep batch x accumulation "
             "= 16 to match the published runs).")
    parser.add_argument("--inference_precision", default="bf16",
        choices=["bf16", "int8", "nf4"],
        help="Precision of the model loaded for evaluation-only runs "
             "(int8 / nf4 = bitsandbytes fallbacks for the large models).")
    parser.add_argument("--max_memory_gib", type=float, default=None,
        help="Per-GPU max_memory cap in GiB (GPU-only map: no CPU/disk offload).")
    parser.add_argument("--gpu0_max_memory_gib", type=float, default=None,
        help="Lower cap for GPU 0 only (headroom for embeddings + their gradient).")
    parser.add_argument("--device_map", default="auto",
        choices=["auto", "sequential", "embeddings_first"],
        help="'auto' re-balances the weights evenly and ignores a looser cap; "
             "'sequential' fills the GPUs in order up to the max_memory caps; "
             "'embeddings_first' is an explicit map: GPU 0 holds everything "
             "except the decoder layers, which are split evenly over the other GPUs.")
    parser.add_argument("--test_overlap_policy", default="allow",
        choices=["allow", "error", "drop"],
        help="Stage-2 training rows that are also test questions: allow "
             "(protocol of the published runs), error, or drop.")
    parser.add_argument("--log_predictions_artifact", action="store_true",
        help="Store the per-question predictions in W&B as artifact "
             "predictions-{run_name} and as a wandb.Table.")
    parser.add_argument("--strict_test_set", action="store_true",
        help="Assert the prediction table is exactly the 4,761 canonical test "
             "questions in canonical order.")
    parser.add_argument("--feasibility_first_n", type=int, default=None,
        help="Large-model feasibility: time the first N test questions, log "
             "load time / peak memory / seconds per question / projected time, "
             "and only run the full test set if the projection is below "
             "--feasibility_max_hours.")
    parser.add_argument("--feasibility_max_hours", type=float, default=3.0)
    parser.add_argument("--verify_lora_targets", action="store_true",
        help="Smoke test: after loading the base model, check that the "
             "all-linear LoRA target modules exist in this architecture.")
    parser.add_argument("--run_note", default=None,
        help="Free-text note stored in the W&B config (e.g. the memory-ladder rung).")

    # Dry-run / local testing
    parser.add_argument("--max_train_samples", type=int, default=None,
        help="Truncate training data to this many samples. "
             "Use for quick smoke-tests on CPU/MPS (e.g. --max_train_samples 100).")
    parser.add_argument("--max_eval_samples", type=int, default=None,
        help="Truncate validation/test data to this many samples.")
    parser.add_argument("--dry_run", action="store_true",
        help="Shorthand for a 1-epoch, fp32, 100-sample smoke test on CPU/MPS. "
             "Automatically sets --max_train_samples 100 --max_eval_samples 50 "
             "--no_wandb and disables bf16/HF upload.")

    return parser.parse_args()


def main():
    args = parse_args()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(args.output_dir, exist_ok=True)

    # --dry_run applies safe defaults for local CPU/MPS smoke-testing
    if args.dry_run:
        args.max_train_samples = args.max_train_samples or 100
        args.max_eval_samples = args.max_eval_samples or 50
        args.no_wandb = True
        print("Dry-run mode: max_train_samples=100, max_eval_samples=50, W&B disabled, bf16 disabled, 1 epoch")

    from utils import run_cost
    total_watch = run_cost.Stopwatch()

    load_in_4bit = (_is_70b(args.model) or args.qlora
                    or args.inference_precision == "nf4") and not args.dry_run
    load_in_8bit = args.inference_precision == "int8" and not args.dry_run
    if args.do_train and args.inference_precision != "bf16":
        raise SystemExit("--inference_precision int8/nf4 is for evaluation-only runs; "
                         "use --qlora to train on a 4-bit base.")
    overrides = _build_overrides(args)
    run_name = args.run_name or _make_run_name(
        args.model, args.stage1_method, args.stage2_method
    )
    os.environ["WANDB_NAME"] = run_name

    # Naming honesty: a training run on a 4-bit base is QLoRA and must say so.
    if args.do_train and load_in_4bit and "_s2-lora" in run_name:
        raise SystemExit(
            f"Run {run_name!r} trains on a 4-bit quantized base: that is QLoRA and "
            f"must be named '_s2-qlora', never '_s2-lora'."
        )

    quantization = "nf4-4bit" if load_in_4bit else ("int8" if load_in_8bit else "none")
    train_precision = None
    if args.do_train and args.stage2_method != "none":
        train_precision = "nf4-4bit base + bf16 adapters" if load_in_4bit else "bf16"
    inference_precision = {"nf4-4bit": "nf4-4bit", "int8": "int8"}.get(quantization, "bf16")

    from utils.get_model import set_load_options, build_max_memory
    max_memory = build_max_memory(args.max_memory_gib, args.gpu0_max_memory_gib)
    set_load_options(max_memory=max_memory, load_in_8bit=load_in_8bit,
                     device_map=args.device_map)
    if max_memory:
        print(f"max_memory (GPU only, no offload): {max_memory}")

    from utils.model_registry import get_spec
    model_spec = get_spec(args.model)

    # ------------------------------------------------------------------
    # Resolve credentials from env (already loaded from .env)
    # ------------------------------------------------------------------
    wandb_project = args.wandb_project or os.environ.get("WANDB_PROJECT", "arabic-medical-llm")
    hf_token = os.environ.get("HF_TOKEN")  # resolved from .env; repo owner derived automatically

    # ------------------------------------------------------------------
    # W&B run initialisation
    # ------------------------------------------------------------------
    from utils import wandb_logger

    if not args.no_wandb:
        import yaml

        # Build a flat config dict from all relevant settings
        run_config = {
            "model": args.model,
            "stage1_method": args.stage1_method,
            "stage2_method": args.stage2_method,
            "output_dir": args.output_dir,
            "load_in_4bit": load_in_4bit,
            "qlora": args.qlora,
            "seed": args.seed if args.seed is not None else 42,
        }
        if overrides:
            for section, vals in overrides.items():
                for k, v in vals.items():
                    run_config[f"override_{section}_{k}"] = str(v)
        if args.stage1_epochs is not None:
            run_config["stage1_epochs"] = args.stage1_epochs
        if args.stage2_epochs is not None:
            run_config["stage2_epochs"] = args.stage2_epochs
        run_config.update({
            "train_precision": train_precision,
            "inference_precision": inference_precision,
            "quantization": quantization,
            "max_memory": str(max_memory) if max_memory else None,
            "device_map_strategy": args.device_map,
            "eval_batch_size": args.eval_batch_size,
            "test_overlap_policy": args.test_overlap_policy,
            "hub_upload": not args.no_hub_upload,
            "no_checkpoints": args.no_checkpoints,
            "run_note": args.run_note,
            "env_name": run_cost.env_name(),
            "n_gpus": run_cost.n_gpus(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            **{f"pkg_{k}": v for k, v in run_cost.package_versions().items()},
        })
        # Merge hyperparameters from both configs
        for method in {args.stage1_method, args.stage2_method} - {"none"}:
            cfg_path = _config_path_for(method, script_dir)
            with open(cfg_path) as f:
                cfg = yaml.safe_load(f)
            prefix = f"s1_" if method == args.stage1_method else f"s2_"
            for k, v in cfg.get("training", {}).items():
                run_config[f"{prefix}{k}"] = v
            if "lora" in cfg:
                for k, v in cfg["lora"].items():
                    run_config[f"lora_{k}"] = v

        tags = [
            args.model.split("/")[-1],
            f"s1_{args.stage1_method}",
            f"s2_{args.stage2_method}",
            "70b" if _is_70b(args.model) else "8b",
        ]
        if args.qlora:
            tags.append("qlora")
        if args.wandb_tags:
            tags.extend(t.strip() for t in args.wandb_tags.split(",") if t.strip())

        wandb_logger.init_run(
            project=wandb_project,
            run_name=run_name,
            config=run_config,
            tags=tags,
            notes=f"Experiment: {args.model} | Stage1={args.stage1_method} | Stage2={args.stage2_method}",
        )

        # Log dataset statistics once per run
        from data.read_data import load_aramed, load_medarabench
        from data.clean_data import clean_medarabench

        print("Computing dataset statistics for W&B...")
        aramed_train = load_aramed(split="train", data_dir=args.data_dir)
        aramed_test = load_aramed(split="test", data_dir=args.data_dir)
        med_raw = load_medarabench(split="train", data_dir=args.data_dir)
        med_clean = clean_medarabench(med_raw)
        med_test = load_medarabench(split="test", data_dir=args.data_dir)

        wandb_logger.log_dataset_stats(
            aramed_train_size=len(aramed_train),
            aramed_test_size=len(aramed_test),
            medarabench_raw_size=len(med_raw),
            medarabench_clean_size=len(med_clean),
            medarabench_test_size=len(med_test),
            cleaning_breakdown={
                "invalid_answers": len(med_raw) - len(med_clean),
            },
        )
        del aramed_train, aramed_test, med_raw, med_clean, med_test
        gc.collect()

    # ------------------------------------------------------------------
    # Stage dirs
    # ------------------------------------------------------------------
    stage1_dir = os.path.join(args.output_dir, "stage1")
    stage2_dir = os.path.join(args.output_dir, "stage2")
    eval_dir = os.path.join(args.output_dir, "eval")

    stage1_checkpoint = args.stage1_checkpoint
    stage2_checkpoint = None

    # ------------------------------------------------------------------
    # Stage 1: Domain Adaptation
    # ------------------------------------------------------------------
    if args.stage1_method != "none" and args.do_train and stage1_checkpoint is None:
        from train.adaptation import run_domain_adaptation

        s1_config = _config_path_for(args.stage1_method, script_dir)
        os.makedirs(stage1_dir, exist_ok=True)

        stage1_checkpoint, _ = run_domain_adaptation(
            model_name=args.model,
            method=args.stage1_method,
            config_path=s1_config,
            output_dir=stage1_dir,
            data_dir=args.data_dir,
            load_in_4bit=load_in_4bit,
            hf_token=hf_token,
            hf_private=args.hf_private,
            max_train_samples=args.max_train_samples,
            max_eval_samples=args.max_eval_samples,
            dry_run=args.dry_run,
            overrides=overrides,
            num_epochs_override=args.stage1_epochs,
            upload_to_hub=not args.no_hub_upload,
        )

        gc.collect()
        torch.cuda.empty_cache()

    elif args.stage1_method != "none" and stage1_checkpoint is not None:
        print(f"Using existing Stage 1 checkpoint: {stage1_checkpoint}")

    # ------------------------------------------------------------------
    # Stage 2: Task-Specific Fine-tuning
    # ------------------------------------------------------------------
    if args.stage2_method != "none" and args.do_train:
        from train.finetuning import run_task_finetuning

        s2_config = _config_path_for(args.stage2_method, script_dir)
        os.makedirs(stage2_dir, exist_ok=True)

        s2_overrides = dict(overrides) if overrides else {}
        if args.stage2_epochs is not None:
            s2_overrides["num_train_epochs"] = args.stage2_epochs

        stage2_checkpoint, _ = run_task_finetuning(
            model_name=args.model,
            method=args.stage2_method,
            config_path=s2_config,
            output_dir=stage2_dir,
            stage1_checkpoint=stage1_checkpoint,
            stage1_method=args.stage1_method if args.stage1_method != "none" else None,
            data_dir=args.data_dir,
            load_in_4bit=load_in_4bit,
            hf_token=hf_token,
            hf_private=args.hf_private,
            max_train_samples=args.max_train_samples,
            max_eval_samples=args.max_eval_samples,
            dry_run=args.dry_run,
            overrides=s2_overrides or None,
            upload_to_hub=not args.no_hub_upload,
            test_overlap_policy=args.test_overlap_policy,
        )

        gc.collect()
        torch.cuda.empty_cache()

    elif args.stage2_method != "none" and not args.do_train:
        if os.path.isdir(stage2_dir):
            stage2_checkpoint = stage2_dir
        elif stage1_checkpoint:
            stage2_checkpoint = stage1_checkpoint

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    if args.do_eval:
        from evaluation.evaluate import run_evaluation
        from utils.get_model import (load_model_and_tokenizer, load_from_checkpoint,
                                     merge_lora_and_save, assert_no_offload)

        os.makedirs(eval_dir, exist_ok=True)
        run_cost.reset_gpu_peaks()
        eval_watch = run_cost.Stopwatch()
        save_merged = not args.no_checkpoints

        if args.stage2_method == "none" and args.stage1_method == "none":
            print("Zero-shot evaluation — loading base model...")
            model, tokenizer = load_model_and_tokenizer(
                model_name=args.model,
                method="full",
                load_in_4bit=load_in_4bit,
            )
            for p in model.parameters():
                p.requires_grad = False
            print(f"Model class: {model.__class__.__name__} | "
                  f"chat template: {'yes' if getattr(tokenizer, 'chat_template', None) else 'NO'} | "
                  f"pad token: {tokenizer.pad_token!r} (id {tokenizer.pad_token_id})")
            if args.verify_lora_targets:
                import yaml
                from utils.get_model import resolve_lora_targets
                with open(_config_path_for("lora", script_dir)) as f:
                    lora_yaml = yaml.safe_load(f).get("lora", {})
                resolved = resolve_lora_targets(model, lora_yaml, args.model)
                print(f"LoRA target modules OK: {resolved['target_modules']}")

        elif args.stage2_method == "none" and args.stage1_method != "none":
            ckpt = stage1_checkpoint or stage1_dir
            print(f"Evaluating Stage 1 checkpoint: {ckpt}")
            model, tokenizer = load_from_checkpoint(
                checkpoint_path=ckpt,
                base_model_name=args.model,
                method=args.stage1_method,
                load_in_4bit=load_in_4bit,
            )
            if args.stage1_method == "lora" and not args.qlora:
                merged_dir = os.path.join(eval_dir, "_merged")
                model = merge_lora_and_save(model, merged_dir, tokenizer, save=save_merged)

        else:
            ckpt = stage2_checkpoint or stage2_dir
            print(f"Evaluating Stage 2 checkpoint: {ckpt}")
            eval_method = args.stage2_method
            model, tokenizer = load_from_checkpoint(
                checkpoint_path=ckpt,
                base_model_name=args.model,
                method=eval_method,
                load_in_4bit=load_in_4bit,
            )
            # QLoRA adapters cannot be merged into a 4-bit base without
            # dequantization artefacts — evaluate with the adapter attached.
            if eval_method == "lora" and not args.qlora:
                merged_dir = os.path.join(eval_dir, "_merged")
                model = merge_lora_and_save(model, merged_dir, tokenizer, save=save_merged)

        assert_no_offload(model)
        load_seconds = eval_watch.seconds()

        run_full_eval = True
        if args.feasibility_first_n:
            n_feas = args.feasibility_first_n
            feas = run_evaluation(
                model=model, tokenizer=tokenizer,
                output_dir=os.path.join(eval_dir, "feasibility"),
                batch_size=args.eval_batch_size, data_dir=args.data_dir,
                max_samples=n_feas, run_name=None, model_spec=model_spec,
                log_to_wandb=False,
            )["extended"]
            sec_per_q = feas["inference_seconds"] / max(feas["n"], 1)
            projected_h = sec_per_q * 4761 / 3600
            practical = projected_h <= args.feasibility_max_hours
            feas_summary = {
                "feasibility/questions": feas["n"],
                "feasibility/load_time_s": round(load_seconds, 1),
                "feasibility/seconds_per_question": round(sec_per_q, 4),
                "feasibility/projected_hours_full_test": round(projected_h, 3),
                "feasibility/accuracy_first_n": feas["accuracy"],
                "feasibility/practical": practical,
                "feasibility/precision": inference_precision,
            }
            feas_summary.update({f"feasibility/{k}": v
                                 for k, v in run_cost.gpu_peaks("eval").items()})
            wandb_logger.update_summary(feas_summary)
            print("Feasibility:", feas_summary)
            if not practical:
                print(f"Projected {projected_h:.2f} h for the full test set exceeds "
                      f"{args.feasibility_max_hours} h - full evaluation NOT run.")
                run_full_eval = False

        if not run_full_eval:
            if not args.no_wandb:
                wandb_logger.update_summary({"r2/complete": False,
                                             "cost/wall_time_s": round(total_watch.seconds(), 1)})
                wandb_logger.finish_run()
            print("\nAll done (feasibility only).")
            return

        results = run_evaluation(
            model=model,
            tokenizer=tokenizer,
            output_dir=eval_dir,
            batch_size=args.eval_batch_size,
            data_dir=args.data_dir,
            max_samples=args.max_eval_samples,
            run_name=run_name,
            predictions_dir=args.predictions_dir,
            model_spec=model_spec,
            strict_test_set=args.strict_test_set,
            log_predictions_to_wandb=args.log_predictions_artifact and not args.no_wandb,
        )

        eval_cost = {"cost/eval_load_time_s": round(load_seconds, 1),
                     "cost/eval_wall_time_s": round(eval_watch.seconds(), 1)}
        eval_cost.update({f"cost/{k}": v for k, v in run_cost.gpu_peaks("eval").items()})
        wandb_logger.update_summary(eval_cost)
        print(f"  Eval peak GPU memory (total): {eval_cost.get('cost/eval_peak_mem_gib_total')} GiB "
              f"| model load {load_seconds:.0f}s")

        print(f"\nExperiment complete.")
        print(f"  Accuracy : {results['accuracy']:.4f}")
        print(f"  Macro F1 : {results['macro_f1']:.4f}")

        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Finish W&B run
    # ------------------------------------------------------------------
    if not args.no_wandb:
        wall = total_watch.seconds()
        n_gpus = run_cost.n_gpus()
        import wandb
        summ = wandb.run.summary if wandb.run is not None else {}
        peaks = [summ.get("cost/train_peak_mem_gib_total"), summ.get("cost/eval_peak_mem_gib_total")]
        peaks = [p for p in peaks if p is not None]
        wandb_logger.update_summary({
            "cost/wall_time_s": round(wall, 1),
            "cost/n_gpus": n_gpus,
            "cost/gpu_hours": round(wall / 3600 * n_gpus, 4),
            "cost/node_hours": round(wall / 3600, 4),
            "cost/peak_mem_gib_total": max(peaks) if peaks else None,
            "r2/complete": bool(args.do_eval),
        })
        wandb_logger.finish_run()

    print("\nAll done.")


EXIT_OOM = 42            # CUDA out of memory
EXIT_DOES_NOT_FIT = 43   # model cannot be placed on the GPUs without offload

if __name__ == "__main__":
    import traceback
    try:
        main()
    except torch.OutOfMemoryError:
        traceback.print_exc()
        try:
            gib = 1024 ** 3
            usage = {i: (round(torch.cuda.memory_allocated(i) / gib, 2),
                         round(torch.cuda.max_memory_allocated(i) / gib, 2))
                     for i in range(torch.cuda.device_count())}
            print(f"OOM MEMORY (GiB allocated now, peak) per GPU: {usage}")
            from utils import wandb_logger
            wandb_logger.update_summary({"oom/memory_gib_per_gpu": str(usage)})
        except Exception:
            pass
        print("EXIT: CUDA out of memory", file=sys.stderr)
        sys.exit(EXIT_OOM)
    except (RuntimeError, ValueError) as e:
        traceback.print_exc()
        msg = str(e).lower()
        if "out of memory" in msg:
            sys.exit(EXIT_OOM)
        if "offload" in msg or "does not fit on the gpus" in msg:
            print("EXIT: model does not fit on the GPUs without offload", file=sys.stderr)
            sys.exit(EXIT_DOES_NOT_FIT)
        sys.exit(1)
