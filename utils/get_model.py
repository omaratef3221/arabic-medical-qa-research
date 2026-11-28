import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    PeftModel,
    prepare_model_for_kbit_training,
)

from utils.model_registry import get_spec, configure_tokenizer as _registry_configure_tokenizer


def _build_lora_config(lora_cfg: dict) -> LoraConfig:
    return LoraConfig(
        r=lora_cfg.get("r", 16),
        lora_alpha=lora_cfg.get("lora_alpha", 32),
        lora_dropout=lora_cfg.get("lora_dropout", 0.05),
        target_modules=lora_cfg.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj",
             "gate_proj", "up_proj", "down_proj"],
        ),
        task_type=TaskType.CAUSAL_LM,
        bias=lora_cfg.get("bias", "none"),
    )


def _configure_tokenizer(tokenizer, model_name: str | None = None):
    """Ensure tokenizer has a pad token and right-padding for training."""
    spec = get_spec(model_name or tokenizer.name_or_path)
    return _registry_configure_tokenizer(tokenizer, spec)


def dtype_kwarg() -> str:
    """from_pretrained takes `dtype` from transformers 4.56 on; the older
    release in the quantization env (4.51.3) only knows `torch_dtype`."""
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return "dtype" if (major, minor) >= (4, 56) else "torch_dtype"


def _nf4_config() -> BitsAndBytesConfig:
    """QLoRA quantization: NF4 4-bit with double quantization (Dettmers 2023)."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


# Process-wide loading options set once by main.py (revision R2):
#   max_memory   - {gpu_index: "21GiB", ...}; never contains "cpu"/"disk",
#                  so nothing can be offloaded silently
#   load_in_8bit - bitsandbytes int8 weights (inference-only fallback for the
#                  large zero-shot models)
#   device_map   - "auto" (default: accelerate re-balances the weights evenly
#                  over the GPUs, which silently overrides a looser max_memory
#                  cap) or "sequential" (fill the GPUs in order up to exactly
#                  the max_memory caps) or "embeddings_first" (an explicit map:
#                  GPU 0 holds everything except the decoder layers, which are
#                  split evenly over the other GPUs; see
#                  embeddings_first_device_map)
LOAD_OPTIONS: dict = {"max_memory": None, "load_in_8bit": False, "device_map": "auto"}


def set_load_options(max_memory: dict | None = None, load_in_8bit: bool = False,
                     device_map: str = "auto"):
    LOAD_OPTIONS["max_memory"] = max_memory
    LOAD_OPTIONS["load_in_8bit"] = load_in_8bit
    LOAD_OPTIONS["device_map"] = device_map


def placement_report(model) -> dict:
    """Per-GPU summary of where the weights live: decoder layers, GiB of
    parameters, and which device holds the embeddings / LM head."""
    per_dev: dict = {}
    for name, p in model.named_parameters():
        d = str(p.device)
        rec = per_dev.setdefault(d, {"params_gib": 0.0, "layers": set()})
        rec["params_gib"] += p.numel() * p.element_size() / 1024 ** 3
        parts = name.split(".")
        if "layers" in parts:
            i = parts.index("layers")
            if i + 1 < len(parts) and parts[i + 1].isdigit():
                rec["layers"].add(int(parts[i + 1]))
    report = {d: {"params_gib": round(r["params_gib"], 2), "n_layers": len(r["layers"])}
              for d, r in sorted(per_dev.items())}
    try:
        report["embeddings_on"] = str(model.get_input_embeddings().weight.device)
    except Exception:
        pass
    return report


def mark_model_parallel(model) -> bool:
    """A model sharded over several GPUs by accelerate must never be wrapped
    in nn.DataParallel by the Trainer; these are the flags the Trainer checks."""
    devices = {str(p.device) for p in model.parameters()}
    if len(devices) > 1:
        model.is_parallelizable = True
        model.model_parallel = True
        return True
    return False


def embeddings_first_device_map(model_name: str, n_gpus: int | None = None,
                                trust_remote_code: bool = False) -> dict:
    """
    Explicit device map for full fine-tuning of a model with a very large
    vocabulary (SILMA: 256k tokens, embedding matrix tied to the LM head).

    GPU 0 holds every module that is not a decoder layer (embeddings, final
    norm, LM head) and therefore also the embedding gradient, its optimizer
    state and the vocabulary-sized logits. The decoder layers are split evenly
    over the remaining GPUs.

    accelerate's "auto" and "sequential" strategies cannot express this: "auto"
    re-balances the weights evenly, and "sequential" with a small cap on GPU 0
    left GPU 0 empty and offloaded five layers to disk (job 15388).
    """
    import math
    from accelerate import init_empty_weights
    from transformers import AutoConfig

    n_gpus = torch.cuda.device_count() if n_gpus is None else n_gpus
    if n_gpus < 2:
        raise RuntimeError("device_map=embeddings_first needs at least two GPUs.")
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    with init_empty_weights():
        skeleton = AutoModelForCausalLM.from_config(config, trust_remote_code=trust_remote_code)
    stacks = [(name, mod) for name, mod in skeleton.named_modules()
              if isinstance(mod, torch.nn.ModuleList) and len(mod) > 0]
    if not stacks:
        raise RuntimeError(f"No decoder layer stack found in {model_name}.")
    stack_name, stack = max(stacks, key=lambda item: len(item[1]))
    per_gpu = math.ceil(len(stack) / (n_gpus - 1))
    device_map = {f"{stack_name}.{i}": 1 + i // per_gpu for i in range(len(stack))}

    def assign_rest(prefix, module):
        for name, child in module.named_children():
            full = f"{prefix}.{name}" if prefix else name
            if full == stack_name:
                continue
            if stack_name.startswith(full + "."):
                assign_rest(full, child)      # container of the layer stack
            else:
                device_map[full] = 0

    assign_rest("", skeleton)
    counts = {g: sum(1 for k, v in device_map.items()
                     if v == g and k.startswith(stack_name + "."))
              for g in range(n_gpus)}
    print(f"device_map=embeddings_first: {len(stack)} layers of '{stack_name}' -> "
          f"{counts}; on GPU 0: {sorted(k for k, v in device_map.items() if v == 0)}")
    return device_map


def assert_on_gpus(placement: dict):
    """Training must never run with weights offloaded to CPU or disk
    (`meta` = accelerate's placeholder for disk-offloaded weights)."""
    devices = [d for d in placement if d != "embeddings_on"]
    bad = [d for d in devices if d == "meta" or (d == "cpu" and any(
        x.startswith("cuda") for x in devices))]
    if bad:
        raise RuntimeError(
            f"Some weights are not on a GPU ({ {d: placement[d] for d in bad} }). "
            f"Offload to CPU/disk is not allowed; change the device map.")


def build_max_memory(per_gpu_gib: float | None, gpu0_gib: float | None = None) -> dict | None:
    """GPU-only max_memory map; `gpu0_gib` leaves extra headroom on GPU 0."""
    if per_gpu_gib is None and gpu0_gib is None:
        return None
    n = torch.cuda.device_count()
    if n == 0:
        return None
    default = per_gpu_gib if per_gpu_gib is not None else 21.0
    mm = {i: f"{default:g}GiB" for i in range(n)}
    if gpu0_gib is not None:
        mm[0] = f"{gpu0_gib:g}GiB"
    return mm


def assert_no_offload(model):
    """Fail if accelerate placed any module on CPU or disk."""
    device_map = getattr(model, "hf_device_map", None) or {}
    bad = {k: v for k, v in device_map.items() if str(v) in ("cpu", "disk")}
    if bad:
        raise RuntimeError(
            f"Model does not fit on the GPUs: {len(bad)} module(s) were placed on "
            f"CPU/disk (e.g. {list(bad.items())[:3]}). Offload is not allowed."
        )


def _from_pretrained_kwargs(model_name: str, load_in_4bit: bool) -> dict:
    """Assemble AutoModelForCausalLM.from_pretrained kwargs from the registry."""
    spec = get_spec(model_name)
    kwargs = {
        "device_map": LOAD_OPTIONS["device_map"],
        "trust_remote_code": spec.trust_remote_code,
    }
    if spec.attn_implementation:
        # e.g. Gemma-2 (SILMA): logit soft-capping is skipped by flash/sdpa
        kwargs["attn_implementation"] = spec.attn_implementation
    if load_in_4bit:
        kwargs["quantization_config"] = _nf4_config()
    elif LOAD_OPTIONS["load_in_8bit"]:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        kwargs[dtype_kwarg()] = torch.bfloat16
    if LOAD_OPTIONS["device_map"] == "embeddings_first":
        # explicit module -> GPU map; max_memory does not apply to it
        kwargs["device_map"] = embeddings_first_device_map(
            model_name, trust_remote_code=spec.trust_remote_code)
    elif LOAD_OPTIONS["max_memory"]:
        kwargs["max_memory"] = LOAD_OPTIONS["max_memory"]
    return kwargs


def resolve_lora_targets(model, lora_cfg: dict, model_name: str | None = None) -> dict:
    """
    Check that every LoRA target-module name matches at least one nn.Linear in
    this architecture. Architectures that name their projections differently
    declare a mapping in the registry (ModelSpec.lora_target_map); the mapping
    is applied here and printed so it ends up in the job log.
    """
    cfg = dict(lora_cfg or {})
    targets = list(cfg.get("target_modules") or
                   ["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"])
    spec = get_spec(model_name) if model_name else None
    mapping = dict(getattr(spec, "lora_target_map", None) or {})
    if mapping:
        mapped = []
        for t in targets:
            new = mapping.get(t, t)
            mapped.extend(new if isinstance(new, (list, tuple)) else [new])
        print(f"LoRA target-module mapping for {model_name}: {targets} -> {mapped}")
        targets = list(dict.fromkeys(mapped))
    linear_suffixes = {name.split(".")[-1] for name, mod in model.named_modules()
                       if isinstance(mod, torch.nn.Linear)
                       or mod.__class__.__name__ in ("Linear4bit", "Linear8bitLt")}
    missing = [t for t in targets if t not in linear_suffixes]
    if missing:
        raise ValueError(
            f"LoRA target modules {missing} do not exist as linear layers in "
            f"{model_name}. Linear layer names found: {sorted(linear_suffixes)}. "
            f"Add a lora_target_map for this model in utils/model_registry.py."
        )
    cfg["target_modules"] = targets
    return cfg


def count_trainable_parameters(model) -> tuple[int, int, float]:
    """
    Return (trainable, total, percent) with correct handling of 4-bit
    quantized weights, whose Params4bit tensors report packed (halved)
    element counts. PEFT's counter compensates for this; fall back to a
    manual count that applies the same correction.
    """
    if hasattr(model, "get_nb_trainable_parameters"):
        trainable, total = model.get_nb_trainable_parameters()
    else:
        trainable, total = 0, 0
        for p in model.parameters():
            numel = p.numel()
            if p.__class__.__name__ == "Params4bit":
                numel = numel * 2  # packed 4-bit: 2 weights per int8 element
            total += numel
            if p.requires_grad:
                trainable += numel
    pct = 100.0 * trainable / max(total, 1)
    return trainable, total, pct


def load_model_and_tokenizer(
    model_name: str,
    method: str = "lora",
    lora_config: dict | None = None,
    load_in_4bit: bool = False,
):
    """
    Load a base causal LM and its tokenizer.

    Args:
        model_name:   HuggingFace model identifier, e.g.
                      "meta-llama/Llama-3.1-8B" or "inceptionai/Jais-2-8B-Chat"
        method:       "lora"  → apply PEFT LoRA adapter after loading
                      "full"  → load base model with no adapter
        lora_config:  dict of LoRA hyperparameters (from lora.yaml['lora']).
                      Only used when method="lora".
        load_in_4bit: Use BitsAndBytesConfig for QLoRA (required for 70B models).

    Returns:
        (model, tokenizer)
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=get_spec(model_name).trust_remote_code
    )
    tokenizer = _configure_tokenizer(tokenizer, model_name)

    model = AutoModelForCausalLM.from_pretrained(
        model_name, **_from_pretrained_kwargs(model_name, load_in_4bit)
    )

    if method == "lora":
        if load_in_4bit:
            # QLoRA: cast norms/embeddings, enable input grads for checkpointing
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=True
            )
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        cfg = resolve_lora_targets(model, lora_config or {}, model_name)
        peft_cfg = _build_lora_config(cfg)
        model = get_peft_model(model, peft_cfg)
        model.print_trainable_parameters()
    elif method == "full":
        # Ensure all parameters are trainable
        for param in model.parameters():
            param.requires_grad = True
    else:
        raise ValueError(f"method must be 'lora' or 'full', got {method!r}")

    return model, tokenizer


def load_from_checkpoint(
    checkpoint_path: str,
    base_model_name: str,
    method: str = "lora",
    load_in_4bit: bool = False,
):
    """
    Load a model from a saved checkpoint.

    For LoRA checkpoints: loads base model + merges/attaches adapter.
    For full FT checkpoints: loads model directly from checkpoint path.

    Args:
        checkpoint_path: path to saved checkpoint directory
        base_model_name: HuggingFace model name for the base model
                         (needed for LoRA checkpoints)
        method:          "lora" or "full"
        load_in_4bit:    enable QLoRA quantization

    Returns:
        (model, tokenizer)
    """
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint_path, trust_remote_code=True
    )
    tokenizer = _configure_tokenizer(tokenizer, base_model_name)

    if method == "lora":
        base = AutoModelForCausalLM.from_pretrained(
            base_model_name, **_from_pretrained_kwargs(base_model_name, load_in_4bit)
        )
        model = PeftModel.from_pretrained(base, checkpoint_path)
    elif method == "full":
        # Full checkpoints inherit the base model's loading quirks
        # (e.g. eager attention for Gemma-2) via the registry lookup.
        kwargs = _from_pretrained_kwargs(base_model_name, load_in_4bit=False)
        kwargs["trust_remote_code"] = True  # checkpoint may carry remote code
        model = AutoModelForCausalLM.from_pretrained(checkpoint_path, **kwargs)
    else:
        raise ValueError(f"method must be 'lora' or 'full', got {method!r}")

    return model, tokenizer


def merge_lora_and_save(model, save_path: str, tokenizer=None, save: bool = True):
    """
    Merge a LoRA adapter into the base model weights and save to disk.
    Used for mixed-method experiments (LoRA Stage 1 → Full Stage 2).

    Args:
        model:     PeftModel with LoRA adapter
        save_path: directory to save the merged model
        tokenizer: if provided, also save the tokenizer
        save:      False -> merge in memory only (revision R2 evaluation: the
                   returned in-memory model is what was always evaluated, so
                   skipping the write changes nothing but disk usage)
    """
    merged = model.merge_and_unload()
    if not save:
        print("Merged LoRA adapter in memory (not written to disk).")
        return merged
    merged.save_pretrained(save_path)
    if tokenizer is not None:
        tokenizer.save_pretrained(save_path)
    print(f"Merged model saved to: {save_path}")
    return merged
