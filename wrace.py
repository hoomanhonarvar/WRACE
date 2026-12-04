#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gemma wrapper and word-level LIME regression head for WRACE.

Gemma remains frozen. For every input example this module:
  1. Locates the original context and its words inside ``model_input``.
  2. Reads the answer token IDs saved with the precomputed LIME scores.
  3. Runs one causal forward pass over prompt + saved answer tokens.
  4. Pools prompt subword representations into context-word representations.
  5. Predicts one signed LIME coefficient for every context word.

No text generation or LIME computation is performed during training.

Only ``lime_head`` has trainable parameters. Gemma feature extraction is always
performed with autocast disabled; mixed precision used for training therefore
affects only the trainable head.

Revision notes (v2)
-------------------
* ``LimeRegressionHead``: the hidden ``dropout = 0.5 * dropout`` was removed, so
  ``--dropout`` is now the literal dropout probability.
* ``SimpleLimeHead``: compact per-word head working on cached features.
* ``GemmaLimeWrapper.extract_cache_features``: one Gemma forward+backward pass
  per example that produces (a) pooled hidden states, (b) answer-aware
  attention features, (c) gradient x input attribution of the answer
  log-probability, (d) cheap lexical features. Used by ``extract_features.py``
  to build an on-disk cache so the head can be trained in seconds per epoch.
"""

from __future__ import annotations

import math
import re
import string
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence


# ---------------------------------------------------------------------------
# Trainable building blocks
# ---------------------------------------------------------------------------


class LayerwiseProjection(nn.Module):
    """Project every selected Gemma layer independently, then mix per token."""

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int):
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(input_dim) for _ in range(num_layers)])
        self.projections = nn.ModuleList([
            nn.Linear(input_dim, hidden_dim) for _ in range(num_layers)
        ])
        self.layer_scorer = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.activation = nn.GELU()

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        # states: [B, tokens, selected_layers, gemma_hidden]
        layer_features = torch.stack([
            self.activation(projection(norm(states[:, :, index, :])))
            for index, (norm, projection) in enumerate(zip(self.norms, self.projections))
        ], dim=2)
        # Each token learns its own mixture of the selected Gemma layers.
        layer_weights = torch.softmax(self.layer_scorer(layer_features), dim=2)
        mixed = (layer_features * layer_weights).sum(dim=2)
        return self.output_norm(mixed)


class SelfAttentionBlock(nn.Module):
    """Pre-norm Transformer block for context words or answer tokens."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.attention_norm = nn.LayerNorm(hidden_dim)
        self.attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )
        self.ffn_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = self.attention_norm(x)
        attended, _ = self.attention(
            normalized, normalized, normalized, need_weights=False
        )
        x = x + self.attention_dropout(attended)
        return x + self.ffn_dropout(self.ffn(self.ffn_norm(x)))


class CrossAttentionBlock(nn.Module):
    """Let each context word retrieve answer information through gated attention."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.answer_norm = nn.LayerNorm(hidden_dim)
        self.attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.gate = nn.Linear(2 * hidden_dim, hidden_dim)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -1.0)
        self.attention_dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )
        self.ffn_dropout = nn.Dropout(dropout)

    def forward(self, context: torch.Tensor, answer: torch.Tensor) -> torch.Tensor:
        query = self.query_norm(context)
        answer_features = self.answer_norm(answer)
        attended, _ = self.attention(
            query, answer_features, answer_features, need_weights=False
        )
        gate = torch.sigmoid(self.gate(torch.cat((context, attended), dim=-1)))
        context = context + self.attention_dropout(gate * attended)
        return context + self.ffn_dropout(self.ffn(self.ffn_norm(context)))


class ResidualMLPBlock(nn.Module):
    """Residual feed-forward block used after context-answer fusion."""

    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.mlp(self.norm(x)))


class LimeRegressionHead(nn.Module):
    """High-capacity context/answer network producing one signed score per word.

    Shapes:
      context_states: [B, W, L, gemma_hidden]
      answer_states:  [B, A, L, gemma_hidden]
      output:         [B, W]

    Compared with the compact head, this version preserves each Gemma layer
    until token-dependent layer mixing, contextualizes both sequences, applies
    two answer-conditioned attention blocks, and uses a deeper residual
    regression network. The public forward signature is unchanged.
    """

    def __init__(
        self,
        gemma_hidden_size: int,
        num_layers: int,
        hidden_dim: int = 512,
        num_heads: int = 8,
        adapter_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        if min(gemma_hidden_size, num_layers, hidden_dim, num_heads, adapter_dim) < 1:
            raise ValueError("All model dimensions must be positive.")
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})."
            )
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        # NOTE (v2): the previous revision silently halved ``dropout`` here,
        # which made regularization much weaker than the CLI value suggested.
        # The value passed in is now used as is.

        self.context_projection = LayerwiseProjection(
            gemma_hidden_size, hidden_dim, num_layers
        )
        self.answer_projection = LayerwiseProjection(
            gemma_hidden_size, hidden_dim, num_layers
        )

        self.context_encoder = SelfAttentionBlock(hidden_dim, num_heads, dropout)
        self.answer_encoder = SelfAttentionBlock(hidden_dim, num_heads, dropout)

        self.cross_attention = nn.ModuleList([
            CrossAttentionBlock(hidden_dim, num_heads, dropout)
            for _ in range(2)
        ])

        # Keep four complementary views of each context word before fusion.
        self.fusion = nn.Sequential(
            nn.LayerNorm(4 * hidden_dim),
            nn.Linear(4 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fusion_blocks = nn.Sequential(
            ResidualMLPBlock(hidden_dim, dropout),
            ResidualMLPBlock(hidden_dim, dropout),
        )
        self.regressor = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        context_states: torch.Tensor,
        answer_states: torch.Tensor,
    ) -> torch.Tensor:
        if context_states.ndim != 4 or answer_states.ndim != 4:
            raise ValueError(
                "Expected context [B,W,L,H] and answer [B,A,L,H]; "
                f"got {tuple(context_states.shape)} and {tuple(answer_states.shape)}."
            )
        if context_states.shape[0] != answer_states.shape[0]:
            raise ValueError("Context and answer batch sizes do not match.")
        if context_states.shape[2:] != answer_states.shape[2:]:
            raise ValueError("Context and answer layer/hidden dimensions do not match.")
        if context_states.shape[1] < 1 or answer_states.shape[1] < 1:
            raise ValueError("At least one context word and one answer token are required.")

        context = self.context_projection(context_states)
        answer = self.answer_projection(answer_states)
        context = self.context_encoder(context)
        answer = self.answer_encoder(answer)

        answer_aware = context
        for cross_block in self.cross_attention:
            answer_aware = cross_block(answer_aware, answer)

        fused = torch.cat(
            (
                context,
                answer_aware,
                context * answer_aware,
                torch.abs(context - answer_aware),
            ),
            dim=-1,
        )
        fused = self.fusion(fused)
        fused = self.fusion_blocks(fused)
        return self.regressor(fused).squeeze(-1)


class SimpleLimeHead(nn.Module):
    """Compact per-word regressor operating on cached features.

    Inputs (flat over all words of a batch, T = total words, B = examples):
      word_states:   [T, L, H]  pooled Gemma states of each context word
      answer_states: [B, L, H]  mean answer-token state of each example
      example_index: [T]        example id (0..B-1) of every word
      extras:        [T, F]     attention / gradient x input / lexical features
    Output: [T] one signed score per word (in per-example-normalized units).

    There is no attention across words: the head is a small MLP over
    (word, word * answer, extras). ``use_states=False`` gives a features-only
    ablation that never looks at Gemma hidden states.
    """

    def __init__(
        self,
        gemma_hidden_size: int,
        num_layers: int,
        num_extra: int,
        hidden_dim: int = 128,
        dropout: float = 0.3,
        use_states: bool = True,
    ):
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        self.use_states = bool(use_states)
        self.num_extra = int(num_extra)
        in_dim = 0
        if self.use_states:
            self.state_norm = nn.LayerNorm(gemma_hidden_size)
            self.layer_logits = nn.Parameter(torch.zeros(num_layers))
            self.word_proj = nn.Sequential(
                nn.Linear(gemma_hidden_size, hidden_dim), nn.GELU(), nn.Dropout(dropout)
            )
            self.answer_proj = nn.Sequential(
                nn.Linear(gemma_hidden_size, hidden_dim), nn.GELU(), nn.Dropout(dropout)
            )
            in_dim += 2 * hidden_dim
        if self.num_extra > 0:
            self.extra_proj = nn.Sequential(
                nn.Linear(self.num_extra, 32), nn.GELU(), nn.Dropout(dropout)
            )
            in_dim += 32
        if in_dim == 0:
            raise ValueError("SimpleLimeHead needs hidden states and/or extra features.")
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def _mix_layers(self, states: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.layer_logits, dim=0)
        normed = self.state_norm(states.float())
        return (normed * weights.view(1, -1, 1)).sum(dim=1)

    def forward(
        self,
        word_states: torch.Tensor,
        answer_states: torch.Tensor,
        example_index: torch.Tensor,
        extras: torch.Tensor,
    ) -> torch.Tensor:
        parts: List[torch.Tensor] = []
        if self.use_states:
            word = self.word_proj(self._mix_layers(word_states))
            answer = self.answer_proj(self._mix_layers(answer_states))[example_index]
            parts.extend([word, word * answer])
        if self.num_extra > 0:
            parts.append(self.extra_proj(extras.float()))
        return self.mlp(torch.cat(parts, dim=-1)).squeeze(-1)


# ---------------------------------------------------------------------------
# Cheap lexical features
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset(
    "a an the and or but if of at by for with about against between into through during "
    "before after above below to from up down in out on off over under again further then "
    "once here there when where why how all any both each few more most other some such no "
    "nor not only own same so than too very can will just is are was were be been being have "
    "has had having do does did doing i me my we our you your he him his she her it its they "
    "them their what which who whom this that these those am s t".split()
)
_PUNCT_STRIP = string.punctuation + "“”‘’«»"

STATIC_FEATURE_NAMES = (
    "rel_pos", "log_num_words", "log_char_len", "is_alpha", "is_digit", "is_capitalized",
    "is_punct_only", "in_answer", "in_question", "is_first_occurrence", "log_occurrences",
    "is_stopword",
)


def _clean_word(word: str) -> str:
    return word.strip(_PUNCT_STRIP).lower()


def static_word_features(
    words: Sequence[str], answer_text: str, prompt_rest_text: str
) -> torch.Tensor:
    """Return [W, len(STATIC_FEATURE_NAMES)] lexical/positional features."""
    answer_set = {_clean_word(w) for w in re.split(r"\s+", answer_text) if _clean_word(w)}
    rest_set = {_clean_word(w) for w in re.split(r"\s+", prompt_rest_text) if _clean_word(w)}
    cleaned = [_clean_word(w) for w in words]
    counts: Dict[str, int] = {}
    for item in cleaned:
        counts[item] = counts.get(item, 0) + 1
    seen: set = set()
    num_words = len(words)
    rows: List[List[float]] = []
    for index, (raw, clean) in enumerate(zip(words, cleaned)):
        first = clean not in seen
        seen.add(clean)
        rows.append([
            index / max(1, num_words - 1),
            math.log(num_words),
            math.log1p(len(raw)),
            float(raw.isalpha()),
            float(any(ch.isdigit() for ch in raw)),
            float(raw[:1].isupper()),
            float(clean == ""),
            float(bool(clean) and clean in answer_set),
            float(bool(clean) and clean in rest_set),
            float(first),
            math.log1p(counts[clean]),
            float(clean in _STOPWORDS),
        ])
    return torch.tensor(rows, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Frozen Gemma + trainable regression head
# ---------------------------------------------------------------------------


class GemmaLimeWrapper(nn.Module):
    """Frozen causal Gemma model with a trainable word-level LIME head."""

    def __init__(
        self,
        gemma: nn.Module,
        tokenizer: Any,
        selected_layers: Sequence[int] = (-4, -3, -2, -1),
        max_new_tokens: int = 128,
        hidden_dim: int = 512,
        num_heads: int = 8,
        adapter_dim: int = 256,
        dropout: float = 0.2,
        build_head: bool = True,
    ):
        super().__init__()
        # Kept in the constructor for compatibility with existing training commands.
        # The saved answer_token_ids are used; no generation takes place.
        if not selected_layers:
            raise ValueError("selected_layers cannot be empty.")
        if not getattr(tokenizer, "is_fast", False):
            raise ValueError("A fast tokenizer is required for character offset mappings.")
        if getattr(gemma.config, "is_encoder_decoder", False):
            raise ValueError("GemmaLimeWrapper requires a causal decoder-only language model.")

        self.gemma = gemma
        self.tokenizer = tokenizer
        self.selected_layers = tuple(int(layer) for layer in selected_layers)
        self.max_new_tokens = int(max_new_tokens)

        config = getattr(gemma, "config", None)
        # Some multimodal Gemma-family configs keep decoder dimensions in
        # config.text_config; ordinary Gemma configs expose them at the top level.
        text_config = getattr(config, "text_config", None)
        config_candidates = (config, text_config)
        hidden_size = next((
            getattr(candidate, name, None)
            for candidate in config_candidates if candidate is not None
            for name in ("hidden_size", "n_embd")
            if getattr(candidate, name, None) is not None
        ), None)
        layer_count = next((
            getattr(candidate, name, None)
            for candidate in config_candidates if candidate is not None
            for name in ("num_hidden_layers", "n_layer")
            if getattr(candidate, name, None) is not None
        ), None)
        if hidden_size is None or layer_count is None:
            raise ValueError("Could not infer Gemma hidden_size and num_hidden_layers from config.")
        self._max_position_embeddings = next((
            getattr(candidate, "max_position_embeddings", None)
            for candidate in config_candidates if candidate is not None
            and getattr(candidate, "max_position_embeddings", None) is not None
        ), None)

        # HF hidden_states contains the embedding output at index 0 followed
        # by one tensor per transformer block. Positive indices use that API.
        hidden_state_count = int(layer_count) + 1
        resolved_layers: List[int] = []
        for layer in self.selected_layers:
            resolved = layer if layer >= 0 else hidden_state_count + layer
            if resolved < 0 or resolved >= hidden_state_count:
                raise ValueError(
                    f"selected layer {layer} is invalid; Gemma returns "
                    f"{hidden_state_count} hidden-state entries."
                )
            resolved_layers.append(resolved)
        if len(set(resolved_layers)) != len(resolved_layers):
            raise ValueError("selected_layers contains duplicate layer references.")
        self._resolved_layers = tuple(resolved_layers)

        self.gemma_hidden_size = int(hidden_size)
        # ``build_head=False`` is used by feature extraction, which needs no head.
        self.lime_head = (
            LimeRegressionHead(
                gemma_hidden_size=int(hidden_size),
                num_layers=len(self._resolved_layers),
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                adapter_dim=adapter_dim,
                dropout=dropout,
            )
            if build_head else None
        )

        # Freeze Gemma completely. Its mode is also forced to eval in train().
        self.gemma.eval()
        for parameter in self.gemma.parameters():
            parameter.requires_grad_(False)

        self._special_token_ids = {int(token_id) for token_id in tokenizer.all_special_ids}
        self._eos_token_ids = self._as_token_id_set(tokenizer.eos_token_id)
        self._pad_token_id = tokenizer.pad_token_id

    @staticmethod
    def _as_token_id_set(value: Any) -> set[int]:
        if value is None:
            return set()
        if isinstance(value, (list, tuple, set)):
            return {int(item) for item in value}
        return {int(value)}

    def train(self, mode: bool = True):
        """Change the head's mode while keeping frozen Gemma in evaluation mode."""
        super().train(mode)
        self.gemma.eval()
        return self

    # ------------------------------------------------------------------
    # Context and word alignment
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_with_mapping(text: str) -> Tuple[str, List[int]]:
        """Collapse whitespace and map each normalized character to its source.

        This handles differences such as repeated spaces, tabs and newlines
        without changing any non-whitespace character or using fuzzy matching.
        """
        normalized: List[str] = []
        source_positions: List[int] = []
        pending_whitespace: int | None = None

        for source_index, char in enumerate(text):
            if char.isspace():
                if normalized and pending_whitespace is None:
                    pending_whitespace = source_index
                continue
            if pending_whitespace is not None:
                normalized.append(" ")
                source_positions.append(pending_whitespace)
                pending_whitespace = None
            normalized.append(char)
            source_positions.append(source_index)

        return "".join(normalized), source_positions

    @staticmethod
    def _get_word_spans(context: str, words: Sequence[str]) -> List[Tuple[int, int]]:
        """Find words in order, preserving repeated occurrences in the context."""
        if isinstance(words, (str, bytes)) or not words:
            raise ValueError("context_words must be a non-empty sequence of words.")

        spans: List[Tuple[int, int]] = []
        cursor = 0
        for index, raw_word in enumerate(words):
            if not isinstance(raw_word, str):
                raise TypeError(f"context_words[{index}] must be a string.")
            word, _ = GemmaLimeWrapper._normalize_with_mapping(raw_word)
            word = word.strip()
            if not word:
                raise ValueError(f"context_words[{index}] is empty after whitespace normalization.")

            start = context.find(word, cursor)
            if start < 0:
                excerpt = context[max(0, cursor - 60):cursor + 160]
                raise ValueError(
                    f"Could not align context_words[{index}]={raw_word!r} inside context. "
                    f"Search position={cursor}; nearby context={excerpt!r}. "
                    "The word list must use the same tokenization/order as lime_importance."
                )
            end = start + len(word)
            spans.append((start, end))
            cursor = end

        return spans

    def _locate_context(
        self,
        prompt: str,
        context: str,
        context_words: Sequence[str],
    ) -> List[Tuple[int, int]]:
        """Return each word's character span in the original prompt string."""
        normalized_prompt, prompt_map = self._normalize_with_mapping(prompt)
        normalized_context, _ = self._normalize_with_mapping(context)
        if not normalized_context:
            raise ValueError("context is empty after whitespace normalization.")

        # The expected data format labels the context explicitly. Prefer the
        # occurrence following that marker so repeated text in the question or
        # instructions cannot be mistaken for the true context.
        marker_position = normalized_prompt.find("Context:")
        search_from = marker_position + len("Context:") if marker_position >= 0 else 0
        context_start = normalized_prompt.find(normalized_context, search_from)
        if context_start < 0 and marker_position >= 0:
            context_start = normalized_prompt.find(normalized_context)
        if context_start < 0:
            excerpt_start = max(0, marker_position)
            raise ValueError(
                "The supplied context does not occur inside model_input after "
                "whitespace normalization. The wrapper will not guess an alignment. "
                f"Context prefix={normalized_context[:180]!r}; "
                f"prompt excerpt={normalized_prompt[excerpt_start:excerpt_start + 400]!r}. "
                "Check that model_input contains the complete, unchanged context."
            )

        context_word_spans = self._get_word_spans(normalized_context, context_words)
        prompt_word_spans: List[Tuple[int, int]] = []
        for word_start, word_end in context_word_spans:
            normalized_start = context_start + word_start
            normalized_end = context_start + word_end
            if normalized_start < 0 or normalized_end > len(prompt_map):
                raise RuntimeError("Context-to-prompt character mapping exceeded prompt bounds.")
            original_start = prompt_map[normalized_start]
            original_end = prompt_map[normalized_end - 1] + 1
            prompt_word_spans.append((original_start, original_end))
        return prompt_word_spans

    # ------------------------------------------------------------------
    # Hidden-state extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _stack_selected_layers(
        hidden_states: Sequence[torch.Tensor],
        layer_indices: Sequence[int],
    ) -> torch.Tensor:
        """Return selected hidden states as [layers, sequence, hidden]."""
        if hidden_states is None:
            raise RuntimeError("Gemma returned no hidden_states; set output_hidden_states=True.")
        if not layer_indices or max(layer_indices) >= len(hidden_states):
            raise RuntimeError(
                f"Requested hidden-state indices {tuple(layer_indices)}, but Gemma returned "
                f"{len(hidden_states)} entries. Check the model configuration/version."
            )
        selected = [hidden_states[index] for index in layer_indices]
        if any(state.ndim != 3 or state.shape[0] != 1 for state in selected):
            raise RuntimeError("Expected each selected hidden state to have shape [1, seq, hidden].")
        if len({tuple(state.shape[1:]) for state in selected}) != 1:
            raise RuntimeError("Selected Gemma hidden states have inconsistent dimensions.")
        return torch.stack(selected, dim=0)[:, 0, :, :]

    @staticmethod
    def _pool_context_words(
        selected_states: torch.Tensor,
        token_offsets: Sequence[Sequence[int]],
        word_spans: Sequence[Tuple[int, int]],
    ) -> torch.Tensor:
        """Mean-pool subword states overlapping each word's character span.

        Input:  selected_states [layers, prompt_tokens, hidden]
        Output: word_states     [words, layers, hidden]
        """
        if selected_states.ndim != 3:
            raise ValueError("selected_states must have shape [layers, sequence, hidden].")
        if selected_states.shape[1] != len(token_offsets):
            raise ValueError("Tokenizer offset count does not match prompt token count.")

        token_spans = [(int(start), int(end)) for start, end in token_offsets]
        word_states: List[torch.Tensor] = []
        for word_index, (word_start, word_end) in enumerate(word_spans):
            overlapping = [
                token_index
                for token_index, (token_start, token_end) in enumerate(token_spans)
                if token_end > token_start and token_start < word_end and token_end > word_start
            ]
            if not overlapping:
                raise ValueError(
                    f"No tokenizer token overlaps context word {word_index} "
                    f"(characters {word_start}:{word_end}). This usually indicates "
                    "a prompt/tokenizer offset mismatch."
                )
            # Mean over subword tokens while retaining the layer dimension.
            word_states.append(selected_states[:, overlapping, :].mean(dim=1))
        return torch.stack(word_states, dim=0)

    def _prepare_example(
        self,
        text: str,
        context: str,
        context_words: Sequence[str],
        saved_answer_ids: Sequence[int],
    ) -> Dict[str, Any]:
        """Tokenize the prompt, align words and clean the saved answer tokens."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Each model_input must be a non-empty string.")
        if not isinstance(context, str) or not context.strip():
            raise ValueError("Each context must be a non-empty string.")
        if not saved_answer_ids:
            raise ValueError("output_token_ids is empty; saved answer tokens are required.")

        prompt_word_spans = self._locate_context(text, context, context_words)
        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            return_attention_mask=True,
            return_tensors="pt",
            truncation=False,
        )
        gemma_device = self._gemma_device()
        input_ids = encoded["input_ids"].to(gemma_device)
        offsets = encoded["offset_mapping"][0].tolist()
        attention_mask = encoded.get("attention_mask")
        attention_mask = (
            torch.ones_like(input_ids)
            if attention_mask is None
            else attention_mask.to(gemma_device)
        )

        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
            raise ValueError(f"Expected one non-empty prompt; got input_ids {tuple(input_ids.shape)}.")
        if len(offsets) != input_ids.shape[1]:
            raise RuntimeError("Tokenizer offsets and token IDs have different sequence lengths.")

        prompt_length = int(input_ids.shape[1])
        answer_ids = [int(token_id) for token_id in saved_answer_ids]

        # Some data writers store the complete prompt+continuation sequence;
        # others store only the generated continuation. Accept both formats.
        prompt_ids = input_ids[0].tolist()
        if len(answer_ids) >= prompt_length and answer_ids[:prompt_length] == prompt_ids:
            answer_ids = answer_ids[prompt_length:]

        # Stop at EOS (and discard any batch padding after it).
        clean_answer_ids: List[int] = []
        for token_id in answer_ids:
            if token_id in self._eos_token_ids:
                break
            clean_answer_ids.append(token_id)
        # Remove terminal markers such as Gemma's <end_of_turn> and any
        # padding that may have been saved after the generated answer.
        while clean_answer_ids and clean_answer_ids[-1] in self._special_token_ids:
            clean_answer_ids.pop()
        answer_ids = clean_answer_ids
        answer_positions = [
            prompt_length + index
            for index, token_id in enumerate(answer_ids)
            if token_id not in self._special_token_ids
        ]
        valid_answer_ids = [
            answer_ids[position - prompt_length] for position in answer_positions
        ]
        answer_text = self.tokenizer.decode(
            valid_answer_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()
        if not answer_positions or not answer_text:
            raise ValueError("Saved output_token_ids contains no decodable answer tokens.")

        full_ids = torch.cat(
            [input_ids, torch.tensor(answer_ids, dtype=input_ids.dtype, device=gemma_device).unsqueeze(0)],
            dim=1,
        )
        max_positions = self._max_position_embeddings
        if max_positions is not None and full_ids.shape[1] > int(max_positions):
            raise ValueError(
                f"Prompt plus saved answer has {full_ids.shape[1]} tokens, exceeding "
                f"Gemma max_position_embeddings={max_positions}. No truncation was applied "
                "because it could invalidate context/answer alignment."
            )

        return {
            "full_ids": full_ids,
            "prompt_length": prompt_length,
            "offsets": offsets,
            "prompt_word_spans": prompt_word_spans,
            "answer_ids": answer_ids,
            "answer_positions": answer_positions,
            "answer_text": answer_text,
            "device": gemma_device,
            "text": text,
            "context_words": list(context_words),
        }


    def _extract_from_saved_answer(
        self,
        text: str,
        context: str,
        context_words: Sequence[str],
        saved_answer_ids: Sequence[int],
    ) -> Tuple[torch.Tensor, torch.Tensor, str]:
        """Extract features using the exact answer token IDs saved with the LIME targets."""
        prep = self._prepare_example(text, context, context_words, saved_answer_ids)
        full_ids = prep["full_ids"]
        prompt_length = prep["prompt_length"]
        offsets = prep["offsets"]
        prompt_word_spans = prep["prompt_word_spans"]
        answer_positions = prep["answer_positions"]
        answer_text = prep["answer_text"]
        gemma_device = prep["device"]

        # Gemma is used only for a forward pass over the original prompt and
        # the answer tokens saved when the LIME scores were computed.
        with torch.no_grad(), torch.autocast(device_type=gemma_device.type, enabled=False):
            full_outputs = self.gemma(
                input_ids=full_ids,
                attention_mask=torch.ones_like(full_ids),
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
            selected_states = self._stack_selected_layers(
                full_outputs.hidden_states,
                self._resolved_layers,
            )
            if selected_states.shape[1] != full_ids.shape[1]:
                raise RuntimeError(
                    "Gemma hidden-state sequence length does not match prompt+saved-answer length."
                )

            context_states = self._pool_context_words(
                selected_states[:, :prompt_length, :],
                offsets,
                prompt_word_spans,
            )
            answer_states = selected_states[:, answer_positions, :].transpose(0, 1)

        # The head is maintained in FP32; outer autocast may accelerate its ops.
        head_parameter = next(self.lime_head.parameters())
        context_states = context_states.unsqueeze(0).to(
            device=head_parameter.device, dtype=head_parameter.dtype
        )
        answer_states = answer_states.unsqueeze(0).to(
            device=head_parameter.device, dtype=head_parameter.dtype
        )
        return context_states, answer_states, answer_text

    @staticmethod
    def _word_token_indices(
        token_offsets: Sequence[Sequence[int]],
        word_spans: Sequence[Tuple[int, int]],
    ) -> List[List[int]]:
        """Indices of the prompt tokens overlapping each word's character span."""
        token_spans = [(int(start), int(end)) for start, end in token_offsets]
        result: List[List[int]] = []
        for word_index, (word_start, word_end) in enumerate(word_spans):
            overlapping = [
                token_index
                for token_index, (token_start, token_end) in enumerate(token_spans)
                if token_end > token_start and token_start < word_end and token_end > word_start
            ]
            if not overlapping:
                raise ValueError(
                    f"No tokenizer token overlaps context word {word_index} "
                    f"(characters {word_start}:{word_end})."
                )
            result.append(overlapping)
        return result

    DYNAMIC_FEATURE_NAMES_PREFIX = "dyn_"

    def extract_cache_features(
        self,
        text: str,
        context: str,
        context_words: Sequence[str],
        saved_answer_ids: Sequence[int],
        num_attention_layers: int = 4,
        compute_gradients: bool = True,
    ) -> Dict[str, Any]:
        """One Gemma forward (+ backward) pass producing everything the cached head uses.

        Returns a dict with
          word_states  [W, Lc, H]  float16, pooled hidden states of the cached layers
          answer_mean  [Lc, H]     float16, mean answer-token state per cached layer
          extras       [W, F]      float32 (dynamic features are normalized per example)
          extra_names  list[str]
          answer_text  str

        Dynamic features (names start with ``dyn_``):
          * attention paid by the answer-generating positions to each word in the
            last ``num_attention_layers`` blocks (head-mean; mean and max over
            answer positions) -> 2 * num_attention_layers columns
          * gradient x input attribution of the total answer log-probability
            (signed sum, absolute sum, gradient norm) -> 3 columns
          * cosine similarity between word states and answer-token states for
            each cached layer (mean and max over answer tokens) -> 2 * Lc columns
        Requires an eager-attention Gemma so that attention weights are returned.
        """
        prep = self._prepare_example(text, context, context_words, saved_answer_ids)
        full_ids = prep["full_ids"]
        prompt_length = prep["prompt_length"]
        answer_positions = prep["answer_positions"]
        device = prep["device"]
        word_tokens = self._word_token_indices(prep["offsets"], prep["prompt_word_spans"])
        seq_len = int(full_ids.shape[1])
        attention_mask = torch.ones_like(full_ids)

        with torch.autocast(device_type=device.type, enabled=False):
            with torch.no_grad():
                embeds = self.gemma.get_input_embeddings()(full_ids)
            embeds = embeds.detach().clone().requires_grad_(compute_gradients)
            with torch.set_grad_enabled(compute_gradients):
                outputs = self.gemma(
                    inputs_embeds=embeds,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                    output_attentions=True,
                    use_cache=False,
                    return_dict=True,
                )
                if not outputs.attentions or outputs.attentions[-1] is None:
                    raise RuntimeError(
                        "Gemma returned no attention weights. Load the model with "
                        "attn_implementation='eager' (extract_features.py does this)."
                    )
                gradient = None
                if compute_gradients:
                    query_positions = torch.tensor(
                        [position - 1 for position in answer_positions], device=device
                    )
                    answer_target_ids = full_ids[0, torch.tensor(answer_positions, device=device)]
                    answer_logits = outputs.logits[0, query_positions, :].float()
                    log_probs = torch.log_softmax(answer_logits, dim=-1)
                    objective = log_probs.gather(-1, answer_target_ids.unsqueeze(-1)).sum()
                    gradient = torch.autograd.grad(objective, embeds)[0][0].detach().float()

            hidden = self._stack_selected_layers(
                [state.detach() for state in outputs.hidden_states], self._resolved_layers
            ).float()  # [Lc, seq, H]
            if hidden.shape[1] != seq_len:
                raise RuntimeError("Hidden-state length does not match prompt+answer length.")

            num_words = len(word_tokens)
            word_states = torch.stack(
                [hidden[:, tokens, :].mean(dim=1) for tokens in word_tokens], dim=0
            )  # [W, Lc, H]
            answer_states = hidden[:, answer_positions, :]  # [Lc, A, H]
            answer_mean = answer_states.mean(dim=1)  # [Lc, H]

            names: List[str] = []
            columns: List[torch.Tensor] = []

            # --- attention from answer-generating positions to context words ---
            query_rows = [position - 1 for position in answer_positions]
            for offset in range(num_attention_layers):
                layer_attention = outputs.attentions[-num_attention_layers + offset]
                attention = layer_attention[0].detach().float().mean(dim=0)  # [seq, seq]
                to_prompt = attention[query_rows, :prompt_length]  # [A, prompt]
                mean_tok, max_tok = to_prompt.mean(dim=0), to_prompt.max(dim=0).values
                columns.append(torch.stack([mean_tok[t].sum() for t in word_tokens]))
                columns.append(torch.stack([max_tok[t].max() for t in word_tokens]))
                names.extend([f"dyn_attn_mean_L{offset}", f"dyn_attn_max_L{offset}"])

            # --- gradient x input attribution of the answer log-probability ---
            if compute_gradients:
                grad_times_input = gradient * embeds.detach().float()[0]  # [seq, H]
                signed = grad_times_input.sum(dim=-1)
                absolute = grad_times_input.abs().sum(dim=-1)
                grad_norm = gradient.norm(dim=-1)
                columns.append(torch.stack([signed[t].sum() for t in word_tokens]))
                columns.append(torch.stack([absolute[t].mean() for t in word_tokens]))
                columns.append(torch.stack([grad_norm[t].mean() for t in word_tokens]))
                names.extend(["dyn_gxi_signed", "dyn_gxi_abs", "dyn_grad_norm"])

            # --- word / answer-token similarity per cached layer ---
            for layer in range(hidden.shape[0]):
                words_n = torch.nn.functional.normalize(word_states[:, layer, :], dim=-1)
                answer_n = torch.nn.functional.normalize(answer_states[layer], dim=-1)
                similarity = words_n @ answer_n.T  # [W, A]
                columns.append(similarity.mean(dim=1))
                columns.append(similarity.max(dim=1).values)
                names.extend([f"dyn_cos_mean_C{layer}", f"dyn_cos_max_C{layer}"])

        dynamic = torch.stack(columns, dim=1).detach().cpu().float()  # [W, Fd]
        for column, name in enumerate(names):
            values = dynamic[:, column]
            if name == "dyn_gxi_signed":  # keep the sign, only fix the scale
                dynamic[:, column] = values / values.square().mean().sqrt().clamp(min=1e-12)
            else:
                dynamic[:, column] = (values - values.mean()) / values.std(unbiased=False).clamp(min=1e-12)

        static = static_word_features(
            context_words,
            prep["answer_text"],
            self._prompt_without_context(text, prep["prompt_word_spans"]),
        )
        extras = torch.cat([static, dynamic], dim=1)
        if not torch.isfinite(extras).all() or not torch.isfinite(word_states).all():
            raise ValueError("Non-finite feature values (overflow in low precision?).")
        return {
            "word_states": word_states.to(torch.float16).cpu(),
            "answer_mean": answer_mean.to(torch.float16).cpu(),
            "extras": extras,
            "extra_names": list(STATIC_FEATURE_NAMES) + names,
            "answer_text": prep["answer_text"],
        }


    def extract_cache_features_batch(
        self,
        prepared_examples: Sequence[Dict[str, Any]],
        num_attention_layers: int = 4,
        compute_gradients: bool = True,
    ) -> List[Dict[str, Any]]:
        """Extract cache features for a padded batch of independently prepared examples.

        Each item must be returned by ``_prepare_example``. Right padding and an
        attention mask keep examples independent. The summed answer log-probability
        objective yields per-example gradients because the batch has no cross-example
        operations.
        """
        if not prepared_examples:
            return []
        device = prepared_examples[0]["device"]
        if any(item["device"] != device for item in prepared_examples):
            raise ValueError("All prepared examples in a batch must use the same device.")

        lengths = [int(item["full_ids"].shape[1]) for item in prepared_examples]
        pad_id = self._pad_token_id if self._pad_token_id is not None else 0
        full_ids = pad_sequence(
            [item["full_ids"].squeeze(0) for item in prepared_examples],
            batch_first=True,
            padding_value=int(pad_id),
        )
        batch_size, padded_length = full_ids.shape
        attention_mask = (
            torch.arange(padded_length, device=device).unsqueeze(0)
            < torch.tensor(lengths, device=device).unsqueeze(1)
        ).long()

        word_tokens = [
            self._word_token_indices(item["offsets"], item["prompt_word_spans"])
            for item in prepared_examples
        ]

        with torch.autocast(device_type=device.type, enabled=False):
            with torch.no_grad():
                embeds = self.gemma.get_input_embeddings()(full_ids)
            embeds = embeds.detach().clone().requires_grad_(compute_gradients)
            with torch.set_grad_enabled(compute_gradients):
                outputs = self.gemma(
                    inputs_embeds=embeds,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                    output_attentions=True,
                    use_cache=False,
                    return_dict=True,
                )
                if not outputs.attentions or outputs.attentions[-1] is None:
                    raise RuntimeError(
                        "Gemma returned no attention weights. Load the model with "
                        "attn_implementation='eager'."
                    )
                if num_attention_layers < 1 or num_attention_layers > len(outputs.attentions):
                    raise ValueError(
                        f"num_attention_layers={num_attention_layers}, but Gemma returned "
                        f"{len(outputs.attentions)} attention layers."
                    )

                gradient = None
                if compute_gradients:
                    objectives = []
                    for batch_index, item in enumerate(prepared_examples):
                        positions = torch.tensor(item["answer_positions"], device=device)
                        query_positions = positions - 1
                        target_ids = full_ids[batch_index, positions]
                        answer_logits = outputs.logits[
                            batch_index, query_positions, :
                        ].float()
                        log_probs = torch.log_softmax(answer_logits, dim=-1)
                        objectives.append(
                            log_probs.gather(-1, target_ids.unsqueeze(-1)).sum()
                        )
                    objective = torch.stack(objectives).sum()
                    gradient = torch.autograd.grad(objective, embeds)[0].detach().float()

            results: List[Dict[str, Any]] = []
            for batch_index, item in enumerate(prepared_examples):
                seq_len = lengths[batch_index]
                prompt_length = item["prompt_length"]
                answer_positions = item["answer_positions"]
                answer_text = item["answer_text"]
                sample_hidden = torch.stack(
                    [
                        outputs.hidden_states[layer_index][batch_index, :seq_len, :].detach()
                        for layer_index in self._resolved_layers
                    ],
                    dim=0,
                ).float()

                num_words = len(word_tokens[batch_index])
                sample_word_tokens = word_tokens[batch_index]
                word_states = torch.stack(
                    [
                        sample_hidden[:, tokens, :].mean(dim=1)
                        for tokens in sample_word_tokens
                    ],
                    dim=0,
                )
                answer_states = sample_hidden[:, answer_positions, :]
                answer_mean = answer_states.mean(dim=1)

                names: List[str] = []
                columns: List[torch.Tensor] = []
                query_rows = [position - 1 for position in answer_positions]

                for offset in range(num_attention_layers):
                    layer_attention = outputs.attentions[-num_attention_layers + offset]
                    attention = (
                        layer_attention[batch_index, :, :seq_len, :seq_len]
                        .detach().float().mean(dim=0)
                    )
                    to_prompt = attention[query_rows, :prompt_length]
                    mean_tok = to_prompt.mean(dim=0)
                    max_tok = to_prompt.max(dim=0).values
                    columns.append(
                        torch.stack([mean_tok[t].sum() for t in sample_word_tokens])
                    )
                    columns.append(
                        torch.stack([max_tok[t].max() for t in sample_word_tokens])
                    )
                    names.extend(
                        [f"dyn_attn_mean_L{offset}", f"dyn_attn_max_L{offset}"]
                    )

                if compute_gradients:
                    sample_gradient = gradient[batch_index, :seq_len]
                    grad_times_input = (
                        sample_gradient * embeds.detach().float()[batch_index, :seq_len]
                    )
                    signed = grad_times_input.sum(dim=-1)
                    absolute = grad_times_input.abs().sum(dim=-1)
                    grad_norm = sample_gradient.norm(dim=-1)
                    columns.append(
                        torch.stack([signed[t].sum() for t in sample_word_tokens])
                    )
                    columns.append(
                        torch.stack([absolute[t].mean() for t in sample_word_tokens])
                    )
                    columns.append(
                        torch.stack([grad_norm[t].mean() for t in sample_word_tokens])
                    )
                    names.extend(
                        ["dyn_gxi_signed", "dyn_gxi_abs", "dyn_grad_norm"]
                    )

                for layer in range(sample_hidden.shape[0]):
                    words_n = torch.nn.functional.normalize(
                        word_states[:, layer, :], dim=-1
                    )
                    answer_n = torch.nn.functional.normalize(
                        answer_states[layer], dim=-1
                    )
                    similarity = words_n @ answer_n.T
                    columns.append(similarity.mean(dim=1))
                    columns.append(similarity.max(dim=1).values)
                    names.extend(
                        [f"dyn_cos_mean_C{layer}", f"dyn_cos_max_C{layer}"]
                    )

                dynamic = torch.stack(columns, dim=1).detach().cpu().float()
                for column, name in enumerate(names):
                    values = dynamic[:, column]
                    if name == "dyn_gxi_signed":
                        dynamic[:, column] = values / values.square().mean().sqrt().clamp(min=1e-12)
                    else:
                        dynamic[:, column] = (
                            values - values.mean()
                        ) / values.std(unbiased=False).clamp(min=1e-12)

                static = static_word_features(
                    item["context_words"],
                    answer_text,
                    self._prompt_without_context(item["text"], item["prompt_word_spans"]),
                )
                extras = torch.cat([static, dynamic], dim=1)
                if not torch.isfinite(extras).all() or not torch.isfinite(word_states).all():
                    raise ValueError("Non-finite feature values (overflow in low precision?).")
                results.append({
                    "word_states": word_states.to(torch.float16).cpu(),
                    "answer_mean": answer_mean.to(torch.float16).cpu(),
                    "extras": extras,
                    "extra_names": list(STATIC_FEATURE_NAMES) + names,
                    "answer_text": answer_text,
                })

        return results


    @staticmethod
    def _prompt_without_context(prompt: str, word_spans: Sequence[Tuple[int, int]]) -> str:
        """Prompt text outside the span covered by the context words."""
        first_start = min(start for start, _ in word_spans)
        last_end = max(end for _, end in word_spans)
        return prompt[:first_start] + " " + prompt[last_end:]

    def _gemma_device(self) -> torch.device:
        try:
            return next(self.gemma.parameters()).device
        except StopIteration as error:
            raise RuntimeError("Gemma has no parameters; cannot determine its device.") from error

    def forward(
        self,
        texts: Sequence[str],
        contexts: Sequence[str],
        context_words: Sequence[Sequence[str]],
        answer_token_ids: Sequence[Sequence[int]],
    ) -> Dict[str, Any]:
        """Return predictions using saved answer tokens; no answer is generated."""
        if not (len(texts) == len(contexts) == len(context_words) == len(answer_token_ids)):
            raise ValueError("texts, contexts, context_words and answer_token_ids must have equal batch lengths.")
        if not texts:
            raise ValueError("Cannot run GemmaLimeWrapper on an empty batch.")

        sample_scores: List[torch.Tensor] = []
        answers: List[str] = []
        for sample_index, (text, context, words, saved_ids) in enumerate(
            zip(texts, contexts, context_words, answer_token_ids)
        ):
            if isinstance(words, (str, bytes)) or not isinstance(words, Sequence) or not words:
                raise TypeError(f"context_words[{sample_index}] must be a non-empty word sequence.")
            context_states, answer_states, answer_text = self._extract_from_saved_answer(
                text=text,
                context=context,
                context_words=words,
                saved_answer_ids=saved_ids,
            )
            scores = self.lime_head(context_states, answer_states).squeeze(0)
            if scores.ndim != 1 or scores.shape[0] != len(words):
                raise RuntimeError(
                    f"Sample {sample_index}: returned {tuple(scores.shape)} for "
                    f"{len(words)} context words."
                )
            sample_scores.append(scores)
            answers.append(answer_text)

        # pad_sequence preserves autograd links from every unpadded sample.
        predicted_scores = pad_sequence(sample_scores, batch_first=True, padding_value=0.0)
        lengths = torch.tensor(
            [score.numel() for score in sample_scores],
            device=predicted_scores.device,
            dtype=torch.long,
        )
        word_mask = torch.arange(predicted_scores.shape[1], device=predicted_scores.device)
        word_mask = word_mask.unsqueeze(0) < lengths.unsqueeze(1)

        return {
            "predicted_scores": predicted_scores,
            "word_mask": word_mask,
            "answers": answers,
        }