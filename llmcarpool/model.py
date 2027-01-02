"""Llama-family decoder written against an external KV cache.

The module and parameter names match the Hugging Face checkpoint layout, so
weights load with a plain ``load_state_dict``. The forward pass differs from
the reference implementation in one way that matters for serving: each
sequence in a batch has its own cache slot and its own start position, so
sequences of different lengths, admitted at different times, share a batch.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from llmcarpool.kv_cache import KVCache


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool
    eos_token_ids: tuple[int, ...]

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_json(cls, path: str | Path) -> "ModelConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("model_type") != "llama":
            raise ValueError(
                f"unsupported model_type {raw.get('model_type')!r}: only Llama-architecture "
                "checkpoints are supported"
            )
        if raw.get("hidden_act", "silu") != "silu":
            raise ValueError(f"unsupported hidden_act {raw['hidden_act']!r}")
        if raw.get("attention_bias") or raw.get("mlp_bias"):
            raise ValueError("checkpoints with attention or MLP biases are not supported")
        eos = raw.get("eos_token_id")
        eos_ids = tuple(eos) if isinstance(eos, list) else (() if eos is None else (eos,))
        return cls(
            vocab_size=raw["vocab_size"],
            hidden_size=raw["hidden_size"],
            intermediate_size=raw["intermediate_size"],
            num_hidden_layers=raw["num_hidden_layers"],
            num_attention_heads=raw["num_attention_heads"],
            num_key_value_heads=raw.get("num_key_value_heads", raw["num_attention_heads"]),
            rms_norm_eps=raw.get("rms_norm_eps", 1e-6),
            rope_theta=raw.get("rope_theta", 10000.0),
            max_position_embeddings=raw["max_position_embeddings"],
            tie_word_embeddings=raw.get("tie_word_embeddings", False),
            eos_token_ids=eos_ids,
        )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate x [B, H, T, D] by per-token angles cos/sin [B, 1, T, D]."""
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=False)
        self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,  # [B, T, C]
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor,  # [B, 1, 1, T, L], 0 where attention is allowed, -inf elsewhere
        cache_k: torch.Tensor,  # [slots, Hkv, ctx, D], this layer's view
        cache_v: torch.Tensor,
        slots: torch.Tensor,  # [B]
        positions: torch.Tensor,  # [B, T]
        attn_len: int,
    ) -> torch.Tensor:
        B, T, C = x.shape
        hq, hkv, d = self.n_heads, self.n_kv_heads, self.head_dim

        q = self.q_proj(x).view(B, T, hq, d).transpose(1, 2)
        k = self.k_proj(x).view(B, T, hkv, d).transpose(1, 2)
        v = self.v_proj(x).view(B, T, hkv, d).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # Store the new keys/values at each sequence's own positions, then read
        # back everything each sequence has so far.
        rows = slots[:, None]
        cache_k[rows, :, positions] = k.transpose(1, 2)
        cache_v[rows, :, positions] = v.transpose(1, 2)
        keys = cache_k[slots, :, :attn_len]  # [B, Hkv, L, D]
        vals = cache_v[slots, :, :attn_len]

        # Grouped-query attention as two batched matrix products. The query heads
        # that share a key/value head are stacked into one matrix, so that head's
        # keys and values are read once for the whole group. Expanding them across
        # the group for scaled_dot_product_attention measured 4 to 19 times slower
        # on CPU (experiments/attn-routine).
        groups = hq // hkv
        q = q.reshape(B * hkv, groups * T, d)
        keys = keys.reshape(B * hkv, attn_len, d)
        vals = vals.reshape(B * hkv, attn_len, d)
        scores = torch.bmm(q, keys.transpose(1, 2)).view(B, hkv, groups, T, attn_len)
        scores.mul_(d**-0.5).add_(mask)
        probs = torch.softmax(scores, dim=-1).view(B * hkv, groups * T, attn_len)
        out = torch.bmm(probs, vals).view(B, hq, T, d).transpose(1, 2).reshape(B, T, C)
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.self_attn = Attention(cfg)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x, cos, sin, mask, cache_k, cache_v, slots, positions, attn_len):
        x = x + self.self_attn(
            self.input_layernorm(x), cos, sin, mask, cache_k, cache_v, slots, positions, attn_len
        )
        return x + self.mlp(self.post_attention_layernorm(x))


class _Decoder(nn.Module):
    """Holds the layers under the ``model.`` prefix used by HF checkpoints."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(Block(cfg) for _ in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.model = _Decoder(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        d = cfg.head_dim
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
        angles = torch.outer(torch.arange(cfg.max_position_embeddings, dtype=torch.float32), inv_freq)
        angles = torch.cat((angles, angles), dim=-1)
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)

    def new_cache(self, max_slots: int, max_ctx: int) -> KVCache:
        if max_ctx > self.cfg.max_position_embeddings:
            raise ValueError(f"max_ctx {max_ctx} exceeds the model limit {self.cfg.max_position_embeddings}")
        p = self.lm_head.weight
        return KVCache(
            self.cfg.num_hidden_layers,
            max_slots,
            self.cfg.num_key_value_heads,
            max_ctx,
            self.cfg.head_dim,
            device=p.device,
            dtype=p.dtype,
        )

    def forward(
        self,
        tokens: torch.Tensor,  # [B, T] new tokens, right-padded
        slots: torch.Tensor,  # [B] cache slot of each sequence
        start_pos: torch.Tensor,  # [B] tokens each sequence already has cached
        cache: KVCache,
        lengths: torch.Tensor | None = None,  # [B] real (unpadded) new tokens
        all_logits: bool = False,
    ) -> torch.Tensor:
        """Run new tokens through the model and extend the cache.

        Returns next-token logits [B, V] taken at each sequence's last real
        token, or [B, T, V] when ``all_logits`` is set. Padding positions
        write unused cache entries past the sequence's end; the caller must
        keep ``start_pos + T`` within the cache's context length.
        """
        B, T = tokens.shape
        positions = start_pos[:, None] + torch.arange(T, device=tokens.device)[None]
        attn_len = int(positions.max()) + 1
        if attn_len > cache.max_ctx:
            raise ValueError(f"sequence length {attn_len} exceeds cache context {cache.max_ctx}")

        dtype = self.lm_head.weight.dtype
        cos = self.rope_cos[positions][:, None].to(dtype)
        sin = self.rope_sin[positions][:, None].to(dtype)
        # A token at position p sees cache positions 0..p of its own slot. The mask is
        # added to the attention scores: 0 where a key may be seen, -inf where it may not.
        key_pos = torch.arange(attn_len, device=tokens.device)
        hidden = key_pos[None, None, :] > positions[:, :, None]  # [B, T, L]
        mask = torch.zeros(hidden.shape, dtype=dtype, device=tokens.device)
        mask = mask.masked_fill_(hidden, float("-inf"))[:, None, None]

        x = self.model.embed_tokens(tokens)
        for i, layer in enumerate(self.model.layers):
            x = layer(x, cos, sin, mask, cache.k[i], cache.v[i], slots, positions, attn_len)

        if all_logits:
            return self.lm_head(self.model.norm(x))
        if lengths is None:
            last = x[:, -1]
        else:
            last = x[torch.arange(B, device=x.device), lengths - 1]
        # Only the last real token's logits are needed to pick the next token.
        return self.lm_head(self.model.norm(last))


def resolve_model_dir(name_or_path: str) -> Path:
    """Return a local directory for a path or a Hugging Face repo id."""
    path = Path(name_or_path)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            name_or_path,
            allow_patterns=[
                "config.json",
                "*.safetensors",
                "tokenizer*",
                "special_tokens_map.json",
                "vocab.json",
                "merges.txt",
                "generation_config.json",
                "chat_template*",
            ],
        )
    )


def load_model(
    name_or_path: str,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[Transformer, Path]:
    """Load a Llama-architecture checkpoint. Returns the model and its directory."""
    from safetensors.torch import load_file

    model_dir = resolve_model_dir(name_or_path)
    cfg = ModelConfig.from_json(model_dir / "config.json")
    model = Transformer(cfg)

    state: dict[str, torch.Tensor] = {}
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors weights in {model_dir}")
    for f in files:
        state.update(load_file(f))

    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_missing = {"lm_head.weight"} if cfg.tie_word_embeddings else set()
    if set(missing) - allowed_missing or unexpected:
        raise RuntimeError(f"weight mismatch: missing={missing} unexpected={unexpected}")

    model.to(device=device, dtype=dtype).eval()
    return model, model_dir
