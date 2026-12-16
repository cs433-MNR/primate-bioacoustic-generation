"""Prompt templates and precomputed Flan-T5 embedding cache for TangoFlux fine-tuning.

Because the Tai primate dataset has a small closed taxonomy (6 species x 5 call types),
all unique `(species, calltype)` prompts, partial prompts, and the empty CFG null prompt
can be encoded once with frozen `google/flan-t5-large`, saved to a ~2 MB `.pt` cache,
and indexed directly on GPU during training without keeping Flan-T5 in memory.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import torch

from common.constants import CALL_TYPES, CLASSES
from utils.labels import label_to_id
from utils.types import DeviceLike, PathLike
from utils.utils import resolve_device


# Atys -> Cercocebus atys (sooty mangabey)
# Badius -> Piliocolobus badius (western red colobus monkey)
# Campbelli -> Cercopithecus campbelli (Campbell's monkey)
# Diana -> Cercopithecus diana (Diana monkey)
# Petaurista -> Cercopithecus petaurista (lesser spot-nosed monkey)
# Polykomus -> Colobus polykomos (king colobus monkey)
DEFAULT_SPECIES_PROMPTS: dict[str, str] = { # adapts to support text tokenizer
    "Atys": "sooty mangabey",
    "Badius": "western red colobus monkey",
    "Campbelli": "Campbell's monkey",
    "Diana": "Diana monkey",
    "Petaurista": "lesser spot-nosed monkey",
    "Polykomus": "king colobus monkey",
}

DEFAULT_PROMPT_TEMPLATE = "{species_name} {calltype_phrase}, primate vocalization"
DEFAULT_SPECIES_ONLY_TEMPLATE = "{species_name} vocalization, primate call"
DEFAULT_CALLTYPE_ONLY_TEMPLATE = "primate {calltype_phrase}, monkey vocalization"


def format_calltype_phrase(calltype: str) -> str:
    """Normalize a canonical call type into a natural phrase without duplicate `'call'`."""
    clean = calltype.strip().lower()
    if clean.endswith(" call"):
        return clean
    return f"{clean} call"


def make_primate_prompt(
    species: Optional[str],
    calltype: Optional[str],
    *,
    species_map: Optional[Mapping[str, str]] = None,
    template: str = DEFAULT_PROMPT_TEMPLATE,
    species_only_template: str = DEFAULT_SPECIES_ONLY_TEMPLATE,
    calltype_only_template: str = DEFAULT_CALLTYPE_ONLY_TEMPLATE,
) -> str:
    """Build a canonical text prompt for `(species, calltype)` or partial/null conditioning.

    Passing `None` or `"none"` for either attribute produces a partial prompt; passing both
    as `None` / `"none"` returns the empty string `""` used for classifier-free guidance.
    """
    sp_lookup = dict(DEFAULT_SPECIES_PROMPTS)
    if species_map:
        sp_lookup.update({str(k): str(v) for k, v in species_map.items()})

    has_sp = species is not None and str(species).strip().lower() != "none"
    has_ct = calltype is not None and str(calltype).strip().lower() != "none"

    if not has_sp and not has_ct:
        return ""
    if has_sp and not has_ct:
        sp_name = sp_lookup.get(str(species), str(species))
        return species_only_template.format(species_name=sp_name, species=str(species))
    if not has_sp and has_ct:
        ct_phrase = format_calltype_phrase(str(calltype))
        return calltype_only_template.format(calltype_phrase=ct_phrase, calltype=str(calltype))

    sp_name = sp_lookup.get(str(species), str(species))
    ct_phrase = format_calltype_phrase(str(calltype))
    return template.format(
        species_name=sp_name,
        species=str(species),
        calltype_phrase=ct_phrase,
        calltype=str(calltype),
        calltype_lower=str(calltype).strip().lower(),
    )


def enumerate_taxonomy_prompts(
    *,
    species_names: Sequence[str] = CLASSES,
    calltype_names: Sequence[str] = CALL_TYPES,
    species_map: Optional[Mapping[str, str]] = None,
    template: str = DEFAULT_PROMPT_TEMPLATE,
) -> tuple[list[tuple[int, int]], list[str]]:
    """Enumerate all `(sp_id, ct_id)` grid entries including partial and null `""` prompts.

    Index `len(species_names)` represents null species (`"none"`) and index
    `len(calltype_names)` represents null call type (`"none"`).
    """
    n_sp = len(species_names)
    n_ct = len(calltype_names)
    keys: list[tuple[int, int]] = []
    prompts: list[str] = []

    for sp_id in range(n_sp + 1):
        sp_str = species_names[sp_id] if sp_id < n_sp else None
        for ct_id in range(n_ct + 1):
            ct_str = calltype_names[ct_id] if ct_id < n_ct else None
            keys.append((sp_id, ct_id))
            prompts.append(
                make_primate_prompt(
                    sp_str, ct_str, species_map=species_map, template=template
                )
            )
    return keys, prompts


class PromptEmbeddingCache:
    """Fast GPU-friendly lookup table of precomputed frozen text embeddings.

    Stores `(N_entries, max_text_seq_len, D_txt)` embeddings and boolean token masks,
    indexed by `(species_id, calltype_id)` via a dense `(n_species + 1, n_calls + 1)` grid.
    """

    def __init__(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        keys: Sequence[tuple[int, int]],
        prompts: Sequence[str],
        *,
        n_species: int = len(CLASSES),
        n_calls: int = len(CALL_TYPES),
        text_encoder_name: str = "google/flan-t5-large",
        template: str = DEFAULT_PROMPT_TEMPLATE,
        max_text_seq_len: Optional[int] = None,
        species_map: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.hidden_states = hidden_states.detach().cpu()
        self.attention_mask = attention_mask.detach().cpu().to(dtype=torch.bool)
        self.keys = [tuple(int(x) for x in k) for k in keys]
        self.prompts = [str(p) for p in prompts]
        self.n_species = int(n_species)
        self.n_calls = int(n_calls)
        self.null_species_id = self.n_species
        self.null_call_id = self.n_calls
        self.text_encoder_name = str(text_encoder_name)
        self.template = str(template)
        self.max_text_seq_len = int(max_text_seq_len or hidden_states.shape[1])
        self.species_map = dict(species_map or DEFAULT_SPECIES_PROMPTS)

        grid = torch.full((self.n_species + 1, self.n_calls + 1), -1, dtype=torch.long)
        for row_idx, (sp_id, ct_id) in enumerate(self.keys):
            grid[sp_id, ct_id] = row_idx
        if (grid < 0).any():
            raise ValueError("PromptEmbeddingCache keys do not cover the full (n_species+1, n_calls+1) grid.")
        self.index_grid = grid
        self.null_row_idx = int(grid[self.null_species_id, self.null_call_id].item())

    @property
    def embedding_dim(self) -> int:
        return int(self.hidden_states.shape[-1])

    def to(self, device: DeviceLike, dtype: Optional[torch.dtype] = None) -> "PromptEmbeddingCache":
        """Move embedding lookup tensors to `device` (and optional `dtype`) in-place."""
        dev = resolve_device(str(device))
        if dtype is not None:
            self.hidden_states = self.hidden_states.to(device=dev, dtype=dtype)
        else:
            self.hidden_states = self.hidden_states.to(device=dev)
        self.attention_mask = self.attention_mask.to(device=dev)
        self.index_grid = self.index_grid.to(device=dev)
        return self

    def prompt_for(self, species_id: int, calltype_id: int) -> str:
        """Return the raw prompt string stored for `(species_id, calltype_id)`."""
        row_idx = int(self.index_grid[int(species_id), int(calltype_id)].item())
        return self.prompts[row_idx]

    def lookup(
        self,
        species_ids: torch.Tensor,
        calltype_ids: torch.Tensor,
        drop_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized lookup returning `(encoder_hidden_states, boolean_encoder_mask)`.

        Args:
            species_ids: Long tensor `(B,)` in `[0, n_species]` (`n_species` = null).
            calltype_ids: Long tensor `(B,)` in `[0, n_calls]` (`n_calls` = null).
            drop_mask: Optional bool tensor `(B,)` where `True` substitutes the `""` null prompt.
        """
        dev = self.index_grid.device
        sp = species_ids.to(device=dev, dtype=torch.long)
        ct = calltype_ids.to(device=dev, dtype=torch.long)
        rows = self.index_grid[sp, ct]
        if drop_mask is not None:
            dm = drop_mask.to(device=dev, dtype=torch.bool)
            rows = torch.where(dm, torch.full_like(rows, self.null_row_idx), rows)
        return self.hidden_states[rows], self.attention_mask[rows]

    def lookup_unconditional(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(batch_size, L_txt, D_txt)` and `(batch_size, L_txt)` for the `""` prompt."""
        rows = torch.full(
            (batch_size,), self.null_row_idx, dtype=torch.long, device=self.index_grid.device
        )
        return self.hidden_states[rows], self.attention_mask[rows]

    def save(self, path: PathLike) -> Path:
        """Persist the prompt embedding cache to a compact `.pt` file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "hidden_states": self.hidden_states.detach().cpu().to(dtype=torch.float16),
                "attention_mask": self.attention_mask.detach().cpu().to(dtype=torch.bool),
                "keys": self.keys,
                "prompts": self.prompts,
                "n_species": self.n_species,
                "n_calls": self.n_calls,
                "text_encoder_name": self.text_encoder_name,
                "template": self.template,
                "max_text_seq_len": self.max_text_seq_len,
                "species_map": self.species_map,
            },
            out,
        )
        return out

    @classmethod
    def load(cls, path: PathLike) -> "PromptEmbeddingCache":
        """Load a `PromptEmbeddingCache` saved via `.save(...)`."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        return cls(
            hidden_states=payload["hidden_states"],
            attention_mask=payload["attention_mask"],
            keys=[tuple(k) for k in payload["keys"]],
            prompts=payload["prompts"],
            n_species=int(payload["n_species"]),
            n_calls=int(payload["n_calls"]),
            text_encoder_name=str(payload["text_encoder_name"]),
            template=str(payload["template"]),
            max_text_seq_len=int(payload["max_text_seq_len"]),
            species_map=dict(payload.get("species_map", DEFAULT_SPECIES_PROMPTS)),
        )

    @classmethod
    def make_synthetic(
        cls,
        *,
        n_species: int = len(CLASSES),
        n_calls: int = len(CALL_TYPES),
        max_text_seq_len: int = 8,
        embedding_dim: int = 32,
        seed: int = 0,
    ) -> "PromptEmbeddingCache":
        """Create a deterministic random `PromptEmbeddingCache` for offline smoke tests."""
        keys, prompts = enumerate_taxonomy_prompts(
            species_names=CLASSES[:n_species],
            calltype_names=CALL_TYPES[:n_calls],
        )
        gen = torch.Generator().manual_seed(seed)
        hidden = torch.randn(len(keys), max_text_seq_len, embedding_dim, generator=gen)
        mask = torch.ones(len(keys), max_text_seq_len, dtype=torch.bool)
        mask[:, -2:] = False
        return cls(
            hidden_states=hidden,
            attention_mask=mask,
            keys=keys,
            prompts=prompts,
            n_species=n_species,
            n_calls=n_calls,
            text_encoder_name="synthetic",
            max_text_seq_len=max_text_seq_len,
        )


@torch.no_grad()
def encode_free_prompts(
    prompts: Sequence[str],
    *,
    text_encoder_name: str = "google/flan-t5-large",
    max_text_seq_len: int = 64,
    device: DeviceLike = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode arbitrary text prompts once with frozen Flan-T5 and release the encoder."""
    from transformers import AutoTokenizer, T5EncoderModel

    dev = resolve_device(str(device))
    tokenizer = AutoTokenizer.from_pretrained(text_encoder_name)
    text_encoder = T5EncoderModel.from_pretrained(text_encoder_name).to(dev).eval()
    for p in text_encoder.parameters():
        p.requires_grad_(False)

    batch = tokenizer(
        list(prompts),
        max_length=max_text_seq_len,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids = batch.input_ids.to(dev)
    attention_mask = batch.attention_mask.to(dev)
    outputs = text_encoder(input_ids=input_ids, attention_mask=attention_mask)
    hidden = outputs.last_hidden_state.detach().cpu()
    bool_mask = (attention_mask == 1).detach().cpu()

    # Ensure every row has at least one valid token (protects empty-string edge cases).
    empty_rows = ~bool_mask.any(dim=1)
    if empty_rows.any():
        bool_mask[empty_rows, 0] = True

    del text_encoder, tokenizer, outputs, input_ids, attention_mask
    gc.collect()
    if dev == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif dev == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return hidden, bool_mask


def build_or_load_prompt_cache(
    cache_path: PathLike = "data/latents/tangoflux_prompts_flan_t5.pt",
    *,
    text_encoder_name: str = "google/flan-t5-large",
    template: str = DEFAULT_PROMPT_TEMPLATE,
    max_text_seq_len: int = 64,
    species_map: Optional[Mapping[str, str]] = None,
    device: DeviceLike = "auto",
    overwrite: bool = False,
) -> PromptEmbeddingCache:
    """Load an existing prompt embedding cache or build it once with frozen Flan-T5."""
    path = Path(cache_path)
    resolved_species_map = dict(DEFAULT_SPECIES_PROMPTS)
    if species_map:
        resolved_species_map.update({str(k): str(v) for k, v in species_map.items()})

    if path.exists() and not overwrite:
        cached = PromptEmbeddingCache.load(path)
        meta_matches = (
            cached.text_encoder_name == text_encoder_name
            and cached.template == template
            and cached.max_text_seq_len == int(max_text_seq_len)
            and cached.species_map == resolved_species_map
            and cached.n_species == len(CLASSES)
            and cached.n_calls == len(CALL_TYPES)
        )
        if meta_matches:
            return cached
        print(
            f"Prompt cache metadata mismatch in {path}; regenerating embeddings with {text_encoder_name}."
        )

    keys, prompts = enumerate_taxonomy_prompts(
        species_names=CLASSES,
        calltype_names=CALL_TYPES,
        species_map=resolved_species_map,
        template=template,
    )
    hidden, bool_mask = encode_free_prompts(
        prompts,
        text_encoder_name=text_encoder_name,
        max_text_seq_len=max_text_seq_len,
        device=device,
    )
    cache = PromptEmbeddingCache(
        hidden_states=hidden,
        attention_mask=bool_mask,
        keys=keys,
        prompts=prompts,
        n_species=len(CLASSES),
        n_calls=len(CALL_TYPES),
        text_encoder_name=text_encoder_name,
        template=template,
        max_text_seq_len=max_text_seq_len,
        species_map=resolved_species_map,
    )
    cache.save(path)
    print(
        f"Saved {len(prompts)} cached Flan-T5 prompt embeddings to {path} "
        f"(shape={tuple(cache.hidden_states.shape)})"
    )
    return cache


def resolve_condition_ids(
    species: str | int | None,
    calltype: str | int | None,
    *,
    n_species: int = len(CLASSES),
    n_calls: int = len(CALL_TYPES),
) -> tuple[int, int]:
    """Convert species/calltype name or `'none'` into integer IDs (`n_*` for null)."""
    if species is None or (isinstance(species, str) and species.strip().lower() == "none"):
        sp_id = n_species
    else:
        sp_id = int(label_to_id(species, "species"))  # type: ignore[arg-type]

    if calltype is None or (isinstance(calltype, str) and calltype.strip().lower() == "none"):
        ct_id = n_calls
    else:
        ct_id = int(label_to_id(calltype, "calltype"))  # type: ignore[arg-type]

    return sp_id, ct_id
