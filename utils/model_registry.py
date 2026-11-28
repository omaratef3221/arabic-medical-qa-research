"""
Model registry: one place for every base model's loading quirks.

Each entry records the HuggingFace model ID, tokenizer/pad-token handling,
trust_remote_code, chat-vs-base flavour, attention implementation, and how
the answer-letter tokens (A-E) are resolved for log-probability evaluation.

Adding a new base model = adding one ModelSpec here. Everything else
(training, evaluation, orchestration) works off the registry.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelSpec:
    hf_id: str                      # HuggingFace model identifier
    short_name: str                 # used in run names: {short_name}_s1-..._s2-...
    is_chat: bool                   # chat/instruct model vs plain base LM
    trust_remote_code: bool = False
    attn_implementation: str | None = None   # None → transformers default (sdpa)
    pad_token_strategy: str = "eos"          # "eos" → pad=eos; "native" → keep tokenizer's own pad token
    # Letter variants to try, in order, when resolving answer-token IDs.
    # Each must encode to exactly ONE token for the resolution to be accepted.
    answer_letter_variants: tuple = ("{letter}", " {letter}")
    # How the answer-letter token ids are resolved:
    #   "standalone" - encode the bare letter (the July models; BPE tokenizers,
    #                  where the bare letter is also the token after a newline)
    #   "in_context" - encode "### Answer:\n" + letter and take the last token,
    #                  i.e. exactly the token the model sees at that position in
    #                  training. Required for SentencePiece tokenizers, where
    #                  the bare letter encodes to the space-prefixed piece.
    answer_token_resolution: str = "standalone"
    # Optional rename of the default all-linear LoRA targets for architectures
    # that name their projections differently, e.g. {"q_proj": "query"}.
    lora_target_map: dict | None = None
    notes: str = ""


REGISTRY: dict[str, ModelSpec] = {}


def _register(spec: ModelSpec):
    REGISTRY[spec.hf_id] = spec
    return spec


# ---------------------------------------------------------------------------
# Existing models
# ---------------------------------------------------------------------------

_register(ModelSpec(
    hf_id="meta-llama/Llama-3.1-8B",
    short_name="llama-3.1-8b",
    is_chat=False,
    trust_remote_code=False,
))

_register(ModelSpec(
    hf_id="inceptionai/Jais-2-8B-Chat",
    short_name="jais-2-8b-chat",
    is_chat=True,
    trust_remote_code=True,
))

# ---------------------------------------------------------------------------
# Revision R1: new base models
# ---------------------------------------------------------------------------

_register(ModelSpec(
    hf_id="QCRI/Fanar-1-9B-Instruct",
    short_name="fanar-1-9b-instruct",
    is_chat=True,
    trust_remote_code=False,
    attn_implementation="eager",
    pad_token_strategy="native",
    notes=(
        "Arabic-centric, Gemma2ForCausalLM (verified from config.json: "
        "sliding_window=4096, logit soft-capping 30/50) - same constraints "
        "as SILMA: eager attention, native <pad> token."
    ),
))

_register(ModelSpec(
    hf_id="silma-ai/SILMA-9B-Instruct-v1.0",
    short_name="silma-9b-instruct-v1.0",
    is_chat=True,
    trust_remote_code=False,
    attn_implementation="eager",
    pad_token_strategy="native",
    notes=(
        "Gemma-2 architecture: sliding-window attention + logit soft-capping. "
        "Soft-capping is silently skipped by flash-attn/sdpa kernels, so eager "
        "attention is forced. Tokenizer ships its own <pad> token - keep it. "
        "Full FT shards across all 4 GPUs via device_map=auto like the 8B models."
    ),
))

_register(ModelSpec(
    hf_id="Qwen/Qwen2.5-7B-Instruct",
    short_name="qwen2.5-7b-instruct",
    is_chat=True,
    trust_remote_code=False,
    notes="General-purpose multilingual. eos=<|im_end|>; pad falls back to eos.",
))


# ---------------------------------------------------------------------------
# Revision R2: additional base models
# (facts read from each repo's config.json / tokenizer_config.json on
#  2026-11-28; all six architectures load with transformers 5.5.1)
# ---------------------------------------------------------------------------

_register(ModelSpec(
    hf_id="humain-ai/ALLaM-7B-Instruct-preview",
    short_name="allam-7b-instruct-preview",
    is_chat=True,
    answer_token_resolution="in_context",
    trust_remote_code=False,
    notes=(
        "LlamaForCausalLM (model_type=llama, 32 layers, hidden 4096, vocab "
        "64000, bf16). Ships a chat template; no pad token -> pad=eos. "
        "Standard q/k/v/o + gate/up/down projection names. SentencePiece "
        "tokenizer (tokenizer.model only, no tokenizer.json): needs the "
        "`sentencepiece` package, and the bare letter 'A' encodes to the "
        "space-prefixed piece, so answer tokens are resolved in context."
    ),
))

_register(ModelSpec(
    hf_id="FreedomIntelligence/AceGPT-v2-8B-Chat",
    short_name="acegpt-v2-8b-chat",
    is_chat=True,
    answer_token_resolution="in_context",
    trust_remote_code=False,
    notes=(
        "LlamaForCausalLM (Llama-3 8B base, vocab 128256, weights stored "
        "fp16, loaded bf16 like every other model). tokenizer_config.json has "
        "NO chat_template; the model card documents a plain-text "
        "'<User>: ... <Assistant>: ' convention. Not used by our protocol "
        "(raw '### Question' prompt for all models). No pad token -> pad=eos."
    ),
))

_register(ModelSpec(
    hf_id="CohereLabs/aya-expanse-8b",
    short_name="aya-expanse-8b",
    is_chat=True,
    answer_token_resolution="in_context",
    trust_remote_code=False,
    pad_token_strategy="native",
    notes=(
        "Gated (terms must be accepted on the model page). CohereForCausalLM "
        "(model_type=cohere), 32 layers, 256k vocabulary, native <PAD> token "
        "(id 0). Answer letters A-E are single tokens (ids 40-44) both bare "
        "and after the prompt. Confirmed from config.json and the tokenizer."
    ),
))

_register(ModelSpec(
    hf_id="CohereLabs/c4ai-command-r7b-arabic-02-2025",
    short_name="command-r7b-arabic",
    is_chat=True,
    answer_token_resolution="in_context",
    trust_remote_code=False,
    pad_token_strategy="native",
    notes=(
        "Gated (terms must be accepted on the model page). Cohere2ForCausalLM "
        "(model_type=cohere2, sliding-window attention), 32 layers, 256k "
        "vocabulary, native <PAD> token (id 0). Answer letters A-E are single "
        "tokens (ids 40-44). Confirmed from config.json and the tokenizer."
    ),
))

_register(ModelSpec(
    hf_id="QCRI/Fanar-2-27B-Instruct",
    short_name="fanar-2-27b-instruct",
    is_chat=True,
    answer_token_resolution="in_context",
    trust_remote_code=False,
    attn_implementation="eager",
    pad_token_strategy="native",
    notes=(
        "Gemma3ForCausalLM (model_type=gemma3_text, 62 layers, hidden 5376, "
        "vocab 262208, 54 GB bf16). Gemma family -> eager attention, native "
        "<pad>. Chat template ships as a separate file. Zero-shot only."
    ),
))

_register(ModelSpec(
    hf_id="FreedomIntelligence/AceGPT-v2-32B-Chat",
    short_name="acegpt-v2-32b-chat",
    is_chat=True,
    answer_token_resolution="in_context",
    trust_remote_code=False,
    pad_token_strategy="native",
    notes=(
        "config.json declares LlamaForCausalLM (64 layers, hidden 5120, vocab "
        "152064 - Qwen1.5-32B dimensions; 65 GB, weights stored fp16, loaded "
        "bf16). Native pad token <|endoftext|>. Zero-shot only."
    ),
))


# ---------------------------------------------------------------------------
# Lookup helpers
# ---------------------------------------------------------------------------

def get_spec(model_name: str) -> ModelSpec:
    """
    Return the ModelSpec for a HF model ID. Unknown models get a permissive
    default spec (trust_remote_code=True, pad=eos) so legacy paths keep working.
    """
    if model_name in REGISTRY:
        return REGISTRY[model_name]
    # Case-insensitive match on the repo name
    for hf_id, spec in REGISTRY.items():
        if hf_id.lower() == model_name.lower():
            return spec
    return ModelSpec(
        hf_id=model_name,
        short_name=model_name.split("/")[-1].lower(),
        is_chat=False,
        trust_remote_code=True,
        notes="Unregistered model - permissive defaults.",
    )


def short_name_for(model_name: str) -> str:
    return get_spec(model_name).short_name


def configure_tokenizer(tokenizer, spec: ModelSpec):
    """Apply the registry's pad-token strategy. Right-padding for training."""
    if spec.pad_token_strategy == "native" and tokenizer.pad_token is not None:
        pass  # tokenizer ships a real pad token (e.g. Gemma-2 <pad>)
    elif tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"
    return tokenizer


def resolve_answer_token_ids(tokenizer, spec: ModelSpec | None = None) -> dict[str, int]:
    """
    Resolve the token ID for each answer letter A-E and VERIFY that each
    resolves to a single token. Logs the resolved IDs (and to the active
    W&B run's config if one exists).

    Raises ValueError if any letter cannot be encoded as a single token
    under any registered variant - that would silently corrupt the
    log-probability evaluation.
    """
    variants = spec.answer_letter_variants if spec else ("{letter}", " {letter}")
    letters = ["A", "B", "C", "D", "E"]
    token_ids: dict[str, int] = {}
    resolved_variant: dict[str, str] = {}

    in_context = bool(spec) and spec.answer_token_resolution == "in_context"
    if in_context:
        prefix_text = "### Answer:\n"
        prefix = tokenizer.encode(prefix_text, add_special_tokens=False)
        for letter in letters:
            full = tokenizer.encode(prefix_text + letter, add_special_tokens=False)
            if full[:len(prefix)] != prefix or len(full) != len(prefix) + 1:
                raise ValueError(
                    f"Answer letter {letter!r} is not a single token after the prompt for "
                    f"tokenizer {tokenizer.name_or_path!r}: prefix={prefix}, with letter={full}."
                )
            token_ids[letter] = full[-1]
            resolved_variant[letter] = "in-context (after '### Answer:\\n')"
        standalone = {l: tokenizer.encode(l, add_special_tokens=False) for l in letters}
        same = all(v == [token_ids[l]] for l, v in standalone.items())
        print(f"Answer tokens resolved in context; bare-letter encoding "
              f"{'gives the same ids' if same else 'DIFFERS: ' + str(standalone)}")

    for letter in ([] if in_context else letters):
        for template in variants:
            text = template.format(letter=letter)
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) == 1:
                token_ids[letter] = ids[0]
                resolved_variant[letter] = repr(text)
                break
        else:
            tried = {template.format(letter=letter):
                     tokenizer.encode(template.format(letter=letter), add_special_tokens=False)
                     for template in variants}
            raise ValueError(
                f"Answer letter {letter!r} does not encode to a single token for "
                f"tokenizer {tokenizer.name_or_path!r}. Tried: {tried}. "
                f"Register a custom answer_letter_variants for this model."
            )

    # All five letters must map to distinct token IDs
    if len(set(token_ids.values())) != len(letters):
        raise ValueError(
            f"Answer token IDs are not distinct for {tokenizer.name_or_path!r}: {token_ids}"
        )

    print(f"Answer token IDs ({tokenizer.name_or_path}):")
    for letter in letters:
        tid = token_ids[letter]
        print(f"  {letter} -> id={tid}  variant={resolved_variant[letter]}  "
              f"decoded={tokenizer.decode([tid])!r}")

    try:
        import wandb
        if wandb.run is not None:
            wandb.config.update(
                {**{f"answer_token_id_{l}": token_ids[l] for l in letters},
                 "answer_token_resolution": "in_context" if in_context else "standalone"},
                allow_val_change=True,
            )
    except ImportError:
        pass

    return token_ids
