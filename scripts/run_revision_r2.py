"""
Revision-R2 orchestrator (Cluster Computing major revision).

W&B is the only system of record: every run writes its heavy files to
node-local scratch ($R2_SCRATCH, created by slurm/revision_r2.sh) and this
script deletes them as soon as the run has been logged. Resubmitting a job is
safe: configurations with a finished W&B run are skipped.

Phases:
  preflight  storage / W&B / version report (no GPU)
  smoke      50-question check of the four new 7-9B models (--no_wandb)
  silma      SILMA-9B full fine-tuning memory ladder (QLoRA only if all fail)
  newmodels  ALLaM-7B, AceGPT-v2-8B, Aya-Expanse-8B, Command-R7B-Arabic:
             zero-shot + Stage-2 LoRA (--only <short>[,<short>] restricts the models)
  large      Fanar-2-27B, AceGPT-v2-32B: feasibility + zero-shot evaluation
  ptq        post-training quantization (scripts/r2_ptq.py)
  report     analysis run `revision-r2-report` (scripts/r2_report.py)
  all        everything above, in that order

Usage:
  python scripts/run_revision_r2.py --phase all --dry-run
  python scripts/run_revision_r2.py --phase newmodels --only aya-expanse-8b \
      --test_overlap_policy allow
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
from common import (  # noqa: E402
    PROJECT_ROOT, R2RunSpec, fetch_wandb_runs, r2_run_status, r2_scratch,
    hf_cache_dirname, short_name_for,
)

PHASES = ["preflight", "smoke", "silma", "newmodels", "large", "ptq", "report", "all"]
TRAINING_PHASES = {"silma", "newmodels", "all"}
HOME_HF_HUB = os.path.expanduser("~/.cache/huggingface/hub")
DEGENERATE_SHARE = 0.90   # one letter for >= 90% of answers = prompt/token problem
EXIT_OOM, EXIT_DOES_NOT_FIT = 42, 43   # main.py exit codes for memory failures


# ---------------------------------------------------------------------------
# Scratch management
# ---------------------------------------------------------------------------

def scratch_ready() -> bool:
    root = os.environ.get("R2_SCRATCH")
    return bool(root) and os.path.isdir(root)


def require_scratch():
    root = os.environ.get("R2_SCRATCH")
    if not root:
        sys.exit("R2_SCRATCH is not set. Run through slurm/revision_r2.sh - heavy "
                 "files must never land on the shared home.")
    home = os.path.realpath(os.path.expanduser("~"))
    if os.path.realpath(root).startswith(home + os.sep):
        sys.exit(f"R2_SCRATCH={root} is on the shared home. Refusing to run.")
    for sub in ("outputs", "predictions", "hf/hub"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    hf_home = os.environ.get("HF_HOME", "")
    if not os.path.realpath(hf_home).startswith(os.path.realpath(root)):
        sys.exit(f"HF_HOME={hf_home!r} is not under R2_SCRATCH. Refusing to run.")


def scratch_hub() -> str:
    return os.path.join(r2_scratch(), "hf", "hub")


def stage_model(model: str, dry_run: bool):
    """Pre-cached models (July downloads) are COPIED from the shared-home HF
    cache to scratch (read-only on the source); others download to scratch."""
    name = hf_cache_dirname(model)
    src, dst = os.path.join(HOME_HF_HUB, name), os.path.join(scratch_hub(), name)
    if os.path.isdir(src):
        print(f"  [stage] {model}: copy shared-home HF cache -> scratch (source untouched)")
        if not dry_run and not os.path.isdir(dst):
            subprocess.run(["cp", "-a", src, dst], check=True)
    else:
        print(f"  [stage] {model}: download to scratch HF cache on first use")


def purge_model(model: str, dry_run: bool):
    dst = os.path.join(scratch_hub(), hf_cache_dirname(model))
    print(f"  [purge] HF cache entry of {model} on scratch")
    if not dry_run:
        shutil.rmtree(dst, ignore_errors=True)


def cleanup_run(spec: R2RunSpec):
    """Delete everything a run wrote (always, also after a failure)."""
    shutil.rmtree(spec.output_dir, ignore_errors=True)
    for ext in (".parquet", ".csv"):
        path = os.path.join(spec.predictions_dir, spec.run_name + ext)
        if os.path.isfile(path):
            os.remove(path)


def gpu_report():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15)
        for line in out.stdout.strip().splitlines():
            print(f"  [gpu] {line.strip()} MiB (index, used, total)")
    except Exception:
        print("  [gpu] nvidia-smi unavailable")


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

def wait_until_logged(run_name: str, timeout_s: int = 420) -> tuple[bool, str]:
    """The W&B API lags a few seconds behind a run that has just finished:
    poll until the run shows as finished with its metrics (or time out)."""
    deadline = time.time() + timeout_s
    while True:
        fetch_wandb_runs(force=True)
        done, reason = r2_run_status(run_name)
        if done or time.time() > deadline:
            return done, reason
        time.sleep(20)


def describe(spec: R2RunSpec, policy) -> str:
    return "python main.py " + " ".join(spec.main_py_args(policy))


def launch(spec: R2RunSpec, args, failures: list) -> tuple[bool, int]:
    """Run one main.py call. Returns (finished in W&B, exit code)."""
    done, reason = r2_run_status(spec.run_name)
    if done:
        print(f"SKIP (exists): {spec.run_name}  [{reason}]")
        return True, 0
    print(f"\n{'=' * 70}\n{spec.run_name}  -- {spec.note}\n{'=' * 70}")
    gpu_report()
    cmd = [sys.executable, os.path.join(PROJECT_ROOT, "main.py")] + \
        spec.main_py_args(args.test_overlap_policy)
    print("  " + " ".join(cmd))
    try:
        rc = subprocess.run(cmd, cwd=PROJECT_ROOT).returncode
    finally:
        cleanup_run(spec)
        print(f"  [cleanup] removed {spec.output_dir} and its prediction files")
    if rc == 0:
        done, reason = wait_until_logged(spec.run_name)
    else:
        fetch_wandb_runs(force=True)
        done, reason = r2_run_status(spec.run_name)
    if rc != 0 or not done:
        kind = {EXIT_OOM: "CUDA out of memory", EXIT_DOES_NOT_FIT: "does not fit without offload"}.get(rc, "error")
        print(f"FAILED: {spec.run_name} (exit {rc}: {kind}; finished in W&B: {done})")
        failures.append(spec.run_name)
        return False, rc
    print(f"DONE: {spec.run_name}  [{reason}]")
    return True, rc


def plan_line(spec: R2RunSpec, args, results: list, conditional: str = ""):
    done, reason = r2_run_status(spec.run_name)
    if done:
        print(f"SKIP (exists): {spec.run_name}  [{reason}]")
        results.append("SKIP")
        return
    kind = "train+eval" if spec.train else "eval-only"
    cond = f" [{conditional}]" if conditional else ""
    print(f"LAUNCH ({kind}){cond}: {spec.run_name}\n    {spec.note}\n    {describe(spec, args.test_overlap_policy)}")
    results.append("COND" if conditional else "LAUNCH")


# ---------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------

def phase_preflight(args, results, failures):
    print(f"\n{'#' * 70}\n# Phase: preflight (no GPU)\n{'#' * 70}")
    if args.dry_run:
        print("WOULD REPORT: quota/df of the shared home, du of repo / HF cache / "
              "outputs, package versions, W&B run counts")
        return
    home = os.path.expanduser("~")
    for label, cmd in [
        ("df -h ~", ["df", "-h", home]),
        ("du -sh HF cache", ["du", "-sh", os.path.join(home, ".cache", "huggingface")]),
        ("du -sh repo (excluding outputs/)", ["du", "-sh", "--exclude=outputs", PROJECT_ROOT]),
        ("du -sh outputs/", ["du", "-sh", os.path.join(PROJECT_ROOT, "outputs")]),
        ("du -sh conda envs", ["du", "-sh", os.path.join(home, ".conda", "envs")]),
    ]:
        out = subprocess.run(cmd, capture_output=True, text=True)
        print(f"--- {label} ---\n{(out.stdout or out.stderr).strip()}")
    from utils.run_cost import package_versions, env_name
    print(f"--- env {env_name()} ---\n{json.dumps(package_versions(), indent=2)}")
    runs = fetch_wandb_runs()
    print(f"--- W&B {common.WANDB_ENTITY}/{common.WANDB_PROJECT}: {len(runs)} run names, "
          f"{sum(1 for r in runs.values() if r['state'] == 'finished')} finished, "
          f"{sum(1 for r in runs.values() if common.R2_TAG in r['tags'])} tagged {common.R2_TAG} ---")


PIPECHECK_PROJECT_SUFFIX = "-r2-pipecheck"


def pipeline_check(args, results, failures):
    """
    End-to-end check of the new code path before any multi-hour run: a
    3-minute LoRA training (64 samples, 1 epoch) + 50-question evaluation with
    full W&B logging (config, cost, extended metrics, predictions artifact and
    table). Logged to a SEPARATE W&B project so the paper's project stays clean.
    """
    model = common.ALLAM
    short = short_name_for(model)
    project = common.WANDB_PROJECT + PIPECHECK_PROJECT_SUFFIX
    run_name = f"pipecheck_{short}_{os.environ.get('SLURM_JOB_ID', 'local')}"
    out_dir = os.path.join(r2_scratch(), "outputs", run_name)
    pred_dir = os.path.join(r2_scratch(), "predictions")
    cmd = [sys.executable, os.path.join(PROJECT_ROOT, "main.py"),
           "--model", model, "--stage1_method", "none", "--stage2_method", "lora",
           "--output_dir", out_dir, "--predictions_dir", pred_dir,
           "--run_name", run_name, "--wandb_project", project, "--wandb_tags", "r2-pipecheck",
           "--do_train", "--do_eval", "--max_train_samples", "64", "--max_eval_samples", "50",
           "--stage2_epochs", "1", "--test_overlap_policy", "allow",
           "--lora_r", "64", "--lora_alpha", "128", "--lora_dropout", "0.0",
           "--learning_rate", "0.0002", "--eval_batch_size", str(args.eval_batch_size),
           "--no_hub_upload", "--no_checkpoints", "--log_predictions_artifact"]
    print(f"PIPELINE CHECK (W&B project {project}): {run_name}\n    {' '.join(cmd[1:])}")
    results.append("LAUNCH")
    if args.dry_run:
        return True
    stage_model(model, False)
    try:
        rc = subprocess.run(cmd, cwd=PROJECT_ROOT).returncode
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)
        for ext_ in (".parquet", ".csv"):
            p = os.path.join(pred_dir, run_name + ext_)
            if os.path.isfile(p):
                os.remove(p)
    if rc != 0:
        print(f"PIPELINE CHECK FAILED: exit {rc}")
        failures.append("pipeline_check")
        return False
    import wandb
    run = None
    deadline = time.time() + 420
    while True:      # the API lags a few seconds behind a run that just finished
        api = wandb.Api(timeout=60)
        runs = [r for r in api.runs(f"{common.WANDB_ENTITY}/{project}",
                                    filters={"display_name": run_name})]
        if runs:
            run = api.run(f"{common.WANDB_ENTITY}/{project}/{runs[0].id}")
            if run.state == "finished" and run.summary.get("r2/complete") is not None:
                break
        if time.time() > deadline:
            break
        time.sleep(20)
    if run is None:
        print("PIPELINE CHECK FAILED: run not found in W&B")
        failures.append("pipeline_check")
        return False
    summ, cfg = run.summary, run.config
    need_summary = ["eval/accuracy", "eval/macro_f1", "eval/acc_ci_lo", "eval/f1_ci_hi", "eval/ece",
                    "eval/brier", "eval/nll", "eval/tie_rate", "eval/pred_share_A",
                    "cost/wall_time_s", "cost/gpu_hours", "cost/train_peak_mem_gib_total",
                    "cost/eval_peak_mem_gib_total", "cost/trainable_params",
                    "predictions_artifact", "r2/complete"]
    need_config = ["train_precision", "inference_precision", "quantization", "effective_lora_r",
                   "effective_per_device_train_batch_size", "effective_gradient_accumulation_steps",
                   "effective_seed", "pkg_transformers", "env_name", "test_overlap_train_rows"]
    missing = [k for k in need_summary if summ.get(k) is None] + \
              [k for k in need_config if cfg.get(k) is None]
    arts = [a.name for a in run.logged_artifacts() if a.type == "predictions"]
    print(f"PIPELINE CHECK: state={run.state} acc(50)={summ.get('eval/accuracy')} "
          f"ece={summ.get('eval/ece')} gpu_hours={summ.get('cost/gpu_hours')} "
          f"lora_r={cfg.get('effective_lora_r')} artifacts={arts} url={run.url}")
    if run.state != "finished" or missing or not arts:
        print(f"PIPELINE CHECK FAILED: missing in W&B: {missing}; artifacts: {arts}")
        failures.append("pipeline_check")
        return False
    print("PIPELINE CHECK OK: training, evaluation and every W&B field verified.")
    return True


def phase_smoke(args, results, failures):
    print(f"\n{'#' * 70}\n# Phase: smoke (50 questions, --no_wandb, four 7-9B models)\n{'#' * 70}")
    if not args.only and not pipeline_check(args, results, failures):
        print("Stopping the smoke phase: the pipeline check failed.")
        return
    for model in common.r2_smoke_models():
        short = short_name_for(model)
        if not common.only_matches(args.only, short):
            continue
        out_dir = os.path.join(r2_scratch(), "outputs", f"smoke_{short}")
        cmd = [sys.executable, os.path.join(PROJECT_ROOT, "main.py"),
               "--model", model, "--stage1_method", "none", "--stage2_method", "none",
               "--output_dir", out_dir, "--predictions_dir", os.path.join(r2_scratch(), "predictions"),
               "--run_name", f"smoke_{short}", "--do_eval", "--no_wandb", "--no_hub_upload",
               "--max_eval_samples", "50", "--verify_lora_targets",
               "--eval_batch_size", str(args.eval_batch_size)]
        print(f"SMOKE: {short}\n    {' '.join(cmd[1:])}")
        results.append("LAUNCH")
        if args.dry_run:
            continue
        stage_model(model, False)
        try:
            rc = subprocess.run(cmd, cwd=PROJECT_ROOT).returncode
            res_path = os.path.join(out_dir, "eval", "results.json")
            if rc != 0 or not os.path.isfile(res_path):
                print(f"SMOKE FAILED: {short} (exit {rc})")
                failures.append(f"smoke_{short}")
                continue
            with open(res_path) as f:
                res = json.load(f)
            ext = res["extended"]
            dist = {l: round(ext[f"pred_share_{l}"], 2) for l in "ABCDE"}
            ids = res["answer_token_ids"]
            flag = ""
            if max(dist.values()) >= DEGENERATE_SHARE:
                flag = "  <-- DEGENERATE: same letter for (almost) everything"
                failures.append(f"smoke_{short} (degenerate label distribution)")
            if len(set(ids.values())) != 5:
                flag += "  <-- answer letters do not resolve to 5 distinct tokens"
                failures.append(f"smoke_{short} (answer tokens)")
            print(f"SMOKE RESULT {short}: acc(50)={res['accuracy']:.2f} "
                  f"pred distribution={dist} answer token ids={ids}{flag}")
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)
            for ext_ in (".parquet", ".csv"):
                p = os.path.join(r2_scratch(), "predictions", f"smoke_{short}{ext_}")
                if os.path.isfile(p):
                    os.remove(p)
            # weights stay on scratch only if the same job continues with this model
            if args.phase != "all":
                purge_model(model, False)


def phase_silma(args, results, failures):
    print(f"\n{'#' * 70}\n# Phase: silma (full fine-tuning memory ladder)\n{'#' * 70}")
    ladder = common.r2_silma_ladder()
    done, reason = r2_run_status(common.SILMA_FULL_RUN)
    if done:
        print(f"SKIP (exists): {common.SILMA_FULL_RUN}  [{reason}]")
        results.append("SKIP")
        return
    qdone, qreason = r2_run_status(common.SILMA_QLORA_RUN)
    if qdone:
        print(f"SKIP: full fine-tuning was already recorded as infeasible; "
              f"{common.SILMA_QLORA_RUN} exists  [{qreason}]")
        results.append("SKIP")
        return
    if args.dry_run:
        for i, (rung, spec) in enumerate(ladder):
            cond = "" if i == 0 else f"only if {ladder[i - 1][0]} runs out of memory"
            print(f"--- {rung} ---")
            plan_line(spec, args, results, cond)
        print("--- fallback ---")
        plan_line(common.r2_silma_qlora_spec(), args, results,
                  "only if all three rungs fail; full FT then reported infeasible")
        return
    stage_model(common.SILMA, False)
    try:
        results.append("LAUNCH")
        for rung, spec in ladder:
            print(f"\n>>> SILMA full fine-tuning: {rung}")
            ok, rc = launch(spec, args, [])   # an OOM on a rung is expected, not a job failure
            if ok:
                print(f"SILMA full fine-tuning completed on {rung}.")
                return
            if rc != EXIT_OOM:
                print(f"SILMA {rung} failed for a reason other than out-of-memory "
                      f"(exit {rc}). Not climbing the ladder - stopping to report.")
                failures.append(f"{spec.run_name} [{rung}, exit {rc}]")
                return
            print(f"SILMA {rung} ran out of memory; climbing the ladder.")
        print("ALL THREE RUNGS RAN OUT OF MEMORY: full fine-tuning of SILMA-9B is "
              "infeasible on this node. Running QLoRA instead, labelled QLoRA.")
        launch(common.r2_silma_qlora_spec(), args, failures)
    finally:
        purge_model(common.SILMA, False)


def phase_newmodels(args, results, failures):
    print(f"\n{'#' * 70}\n# Phase: newmodels (zero-shot + Stage-2 LoRA)\n{'#' * 70}")
    cfg = common.r2_lora_config()
    print(f"LoRA config (asserted equal to W&B {common.FANAR_LORA_REFERENCE_RUN}): "
          f"r={cfg['r']} alpha={cfg['alpha']} lr={cfg['lr']} dropout={cfg['dropout']} all-linear")
    for model, specs in common.r2_newmodels_matrix(args.only, args.include_full):
        print(f"\n--- {model} ---")
        if args.dry_run:
            stage_model(model, True)
            for spec in specs:
                plan_line(spec, args, results)
            purge_model(model, True)
            continue
        if all(r2_run_status(s.run_name)[0] for s in specs):
            for s in specs:
                print(f"SKIP (exists): {s.run_name}")
                results.append("SKIP")
            continue
        stage_model(model, False)
        try:
            for spec in specs:
                results.append("LAUNCH")
                ok, _ = launch(spec, args, failures)
                if not ok and not spec.train:
                    print("Zero-shot evaluation failed; not training this model. Stopping to report.")
                    break
        finally:
            purge_model(model, False)


def phase_large(args, results, failures):
    print(f"\n{'#' * 70}\n# Phase: large (zero-shot feasibility, then full evaluation)\n{'#' * 70}")
    for model, ladder in common.r2_large_matrix(args.only):
        print(f"\n--- {model} ---")
        if any(r2_run_status(s.run_name)[0] for s in ladder):
            for s in ladder:
                d, why = r2_run_status(s.run_name)
                if d:
                    print(f"SKIP (exists): {s.run_name}  [{why}]")
                    results.append("SKIP")
            continue
        if args.dry_run:
            stage_model(model, True)
            for i, spec in enumerate(ladder):
                plan_line(spec, args, results,
                          "" if i == 0 else "only if the previous precision does not fit on the 4 GPUs")
            purge_model(model, True)
            continue
        stage_model(model, False)
        try:
            results.append("LAUNCH")
            for spec in ladder:
                ok, rc = launch(spec, args, [])
                if ok:
                    break
                if rc not in (EXIT_OOM, EXIT_DOES_NOT_FIT):
                    print(f"{spec.run_name} failed for a reason other than memory (exit {rc}). "
                          f"Not falling back to a lower precision - stopping to report.")
                    failures.append(f"{spec.run_name} [exit {rc}]")
                    break
                print(f"{spec.run_name} does not fit; trying the next precision.")
            else:
                failures.append(f"{short_name_for(model)} (no precision fits on this node)")
        finally:
            purge_model(model, False)


def _delegate(script: str, label: str, args, results, failures, extra=None):
    path = os.path.join(PROJECT_ROOT, "scripts", script)
    cmd = [sys.executable, path] + (extra or [])
    if args.dry_run:
        cmd.append("--dry-run")
    if not os.path.isfile(path):
        print(f"{label}: scripts/{script} is not written yet.")
        if not args.dry_run:
            failures.append(label)
        return
    rc = subprocess.run(cmd, cwd=PROJECT_ROOT).returncode
    if rc != 0:
        failures.append(label)


def phase_ptq(args, results, failures):
    print(f"\n{'#' * 70}\n# Phase: ptq (post-training quantization: NF4 / GPTQ / AWQ)\n{'#' * 70}")
    for src in common.R2_PTQ_SOURCES:
        print(f"SOURCE ({src['role']}): {src['source_run']}  -- {src['kind']}")
        if "fallback" in src:
            fb = src["fallback"]
            print(f"    fallback if a tool does not support it: {fb['source_run']}  -- {fb['kind']}")
        for v in common.R2_PTQ_VARIANTS:
            name = f"{src['source_run']}_ptq-{v}"
            done, reason = r2_run_status(name)
            print(f"  {'SKIP (exists)' if done else 'LAUNCH (quantize+eval)'}: {name}"
                  + (f"  [{reason}]" if done else ""))
            results.append("SKIP" if done else "LAUNCH")
    _delegate("r2_ptq.py", "ptq", args, results, failures)


def phase_report(args, results, failures):
    print(f"\n{'#' * 70}\n# Phase: report (W&B run `revision-r2-report`, no GPU)\n{'#' * 70}")
    _delegate("r2_report.py", "report", args, results, failures)


PHASE_FUNCS = {"preflight": phase_preflight, "smoke": phase_smoke, "silma": phase_silma,
               "newmodels": phase_newmodels, "large": phase_large, "ptq": phase_ptq,
               "report": phase_report}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", required=True,
                        help=f"One of {PHASES}, or a comma-separated list (the cluster allows "
                             f"only two queued jobs per user, so phases can share a job).")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", default=None,
                        help="Restrict to one model short name, or a comma-separated list.")
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--test_overlap_policy", choices=["allow", "error", "drop"], default=None,
                        help="Required for training phases: what to do with Stage-2 training "
                             "rows that are also test questions (no default on purpose).")
    parser.add_argument("--include_full", action="store_true",
                        help="Also run Stage-2 full fine-tuning for the four new 7-9B models.")
    args = parser.parse_args()

    phases = PHASES[:-1] if args.phase == "all" else [p for p in args.phase.split(",") if p]
    unknown = [p for p in phases if p not in PHASES[:-1]]
    if unknown:
        parser.error(f"unknown phase(s) {unknown}; choose from {PHASES}")
    if not args.dry_run:
        if any(p in TRAINING_PHASES for p in phases) and args.test_overlap_policy is None:
            sys.exit("--test_overlap_policy is required for training phases.")
        if any(p not in ("preflight", "report") for p in phases):
            require_scratch()

    print(f"W&B project: {common.WANDB_ENTITY}/{common.WANDB_PROJECT}  (tag: {common.R2_TAG})")
    print(f"Scratch: {r2_scratch()}  | test-overlap policy: {args.test_overlap_policy or 'DECISION PENDING'}")
    runs = fetch_wandb_runs()
    print(f"  {len(runs)} run names in W&B, "
          f"{sum(1 for r in runs.values() if r['state'] == 'finished')} finished.")

    results: list = []
    failures: list = []
    for phase in phases:
        PHASE_FUNCS[phase](args, results, failures)

    print(f"\n{'=' * 70}")
    if args.dry_run:
        print(f"DRY RUN SUMMARY: {results.count('LAUNCH')} would launch, "
              f"{results.count('COND')} conditional fallbacks, {results.count('SKIP')} skipped.")
    else:
        print(f"SUMMARY: {results.count('LAUNCH')} launched, {results.count('SKIP')} skipped, "
              f"{len(failures)} failed.")
        for f in failures:
            print(f"  FAILED: {f}")
        if failures:
            sys.exit(1)


if __name__ == "__main__":
    main()
