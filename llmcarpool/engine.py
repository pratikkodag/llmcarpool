"""Continuous-batching engine.

Requests wait in a queue. On every step the engine admits as many waiting
requests as it has free cache slots, runs their prompts through the model
(prefill), then generates one token for every running request in a single
batched forward pass (decode). A request leaves the batch the moment it
finishes, and its slot goes to the next waiting request, so the batch stays
full under load instead of waiting for the slowest member.
"""

from __future__ import annotations

import itertools
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import torch

from llmcarpool.metrics import Metrics
from llmcarpool.model import Transformer
from llmcarpool.sampler import SamplingParams, sample


@dataclass
class RequestOutput:
    request_id: str
    text: str  # text produced since the previous output
    token_ids: list[int]  # tokens produced since the previous output
    finished: bool = False
    finish_reason: str | None = None  # "stop", "length" or "cancelled"
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class Request:
    request_id: str
    prompt_ids: list[int]
    params: SamplingParams
    emit: Callable[[RequestOutput], None]
    arrival_time: float = field(default_factory=time.perf_counter)
    admit_time: float | None = None
    first_token_time: float | None = None
    finish_time: float | None = None
    output_ids: list[int] = field(default_factory=list)
    cancelled: bool = False
    source: str = "api"  # who sent it: "api", "loadtest" or "dashboard"
    # Engine-owned state.
    slot: int = -1
    pos: int = 0  # tokens of this sequence already in the cache
    generator: torch.Generator | None = None
    detok: "IncrementalDetokenizer | None" = None
    pending_text: str = ""

    def cancel(self) -> None:
        self.cancelled = True


class IncrementalDetokenizer:
    """Turns a growing token list into text deltas.

    Decoding one token at a time breaks multi-byte characters and loses
    spaces, so each call decodes a short window and emits only the new
    suffix, holding back output while the window ends mid-character.
    """

    def __init__(self, tokenizer, prompt_ids: list[int]) -> None:
        self.tokenizer = tokenizer
        self.ids = list(prompt_ids[-6:])  # a little context for correct spacing
        self.prefix_offset = 0
        self.read_offset = len(self.ids)

    def push(self, token_id: int) -> str:
        self.ids.append(token_id)
        decode = self.tokenizer.decode
        prefix = decode(self.ids[self.prefix_offset : self.read_offset], skip_special_tokens=True)
        text = decode(self.ids[self.prefix_offset :], skip_special_tokens=True)
        if len(text) > len(prefix) and not text.endswith("\ufffd"):
            self.prefix_offset = self.read_offset
            self.read_offset = len(self.ids)
            return text[len(prefix) :]
        return ""


@dataclass
class EngineStats:
    steps: int = 0
    prefill_tokens: int = 0
    decode_tokens: int = 0
    prefill_seconds: float = 0.0
    decode_seconds: float = 0.0
    finished_requests: int = 0

    @property
    def mean_decode_batch(self) -> float:
        return self.decode_tokens / self.steps if self.steps else 0.0


class Engine:
    def __init__(
        self,
        model: Transformer,
        tokenizer,
        max_slots: int = 8,
        max_ctx: int = 1024,
        max_prefill_tokens: int = 2048,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_slots = max_slots
        self.max_ctx = max_ctx
        # Never more than the cache can hold, so the value always sits inside its allowed range.
        self.max_prefill_tokens = min(max_prefill_tokens, max_slots * max_ctx)
        self.max_active = max_slots  # runtime limit on parallel requests, <= max_slots
        self._pending_config: dict[str, int] = {}
        self.cache = model.new_cache(max_slots, max_ctx)
        self.device = model.lm_head.weight.device
        self.stats = EngineStats()
        self.metrics = Metrics()

        # Constants for the compute estimate (see `flops_for`).
        cfg = model.cfg
        self._layer_params = sum(p.numel() for p in model.model.layers.parameters())
        self._head_params = cfg.vocab_size * cfg.hidden_size
        self._attn_per_context_token = 4 * cfg.num_hidden_layers * cfg.hidden_size

        eos = set(model.cfg.eos_token_ids)
        if tokenizer is not None and tokenizer.eos_token_id is not None:
            eos.add(tokenizer.eos_token_id)
        self.eos_ids = eos

        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self._ids = itertools.count()
        self._cond = threading.Condition()
        self._thread: threading.Thread | None = None
        self._stopping = False

    # ---- public API -----------------------------------------------------

    def submit(
        self,
        prompt_ids: list[int],
        params: SamplingParams,
        emit: Callable[[RequestOutput], None],
        request_id: str | None = None,
        source: str = "api",
    ) -> Request:
        """Queue a request. ``emit`` is called from the engine thread."""
        if not prompt_ids:
            raise ValueError("prompt is empty")
        if len(prompt_ids) >= self.max_ctx:
            raise ValueError(
                f"prompt has {len(prompt_ids)} tokens; the context limit is {self.max_ctx} "
                "and at least one must be left for the answer"
            )
        req = Request(
            request_id=request_id or f"req-{next(self._ids)}",
            prompt_ids=list(prompt_ids),
            params=params,
            emit=emit,
            source=source,
        )
        if params.seed is not None:
            req.generator = torch.Generator(device=self.device).manual_seed(params.seed)
        if self.tokenizer is not None:
            req.detok = IncrementalDetokenizer(self.tokenizer, req.prompt_ids)
        with self._cond:
            self.waiting.append(req)
            self._cond.notify()
        return req

    def start(self) -> None:
        """Run the step loop on a background thread."""
        if self._thread is not None:
            return
        self._stopping = False
        self._thread = threading.Thread(target=self._loop, name="llmcarpool-engine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._cond:
            self._stopping = True
            self._cond.notify()
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def tunables(self) -> dict[str, dict]:
        """Settings that can change while serving, with their allowed ranges."""
        return {
            "max_active": {
                "value": self.max_active,
                "min": 1,
                "max": self.max_slots,
                "description": "Requests generated in parallel. Higher raises total throughput "
                "and slows each request's tokens; lower does the opposite.",
            },
            "max_prefill_tokens": {
                "value": self.max_prefill_tokens,
                "min": 1,
                "max": self.max_slots * self.max_ctx,
                "description": "Prompt tokens (batch size x longest prompt) admitted per step. "
                "Lower keeps running requests streaming smoothly when new prompts "
                "arrive; higher gets new requests their first token sooner.",
            },
            "threads": {
                "value": torch.get_num_threads(),
                "min": 1,
                "max": os.cpu_count() or 1,
                "description": "CPU threads PyTorch uses inside each operation.",
            },
        }

    def configure(self, **changes: int) -> dict[str, dict]:
        """Change tunable settings. They take effect at the start of the next step."""
        spec = self.tunables()
        for name, value in changes.items():
            if name not in spec:
                raise ValueError(f"unknown setting {name!r}; choose from {sorted(spec)}")
            lo, hi = spec[name]["min"], spec[name]["max"]
            if not isinstance(value, int) or isinstance(value, bool) or not lo <= value <= hi:
                raise ValueError(f"{name} must be a whole number from {lo} to {hi}, got {value!r}")
        with self._cond:
            self._pending_config.update(changes)
            self._cond.notify()
        if self._thread is None:
            self._apply_config()
        return self.tunables()

    def _apply_config(self) -> None:
        with self._cond:
            changes, self._pending_config = self._pending_config, {}
        for name, value in changes.items():
            if name == "threads":
                torch.set_num_threads(value)
            else:
                setattr(self, name, value)

    def flops_for(self, tokens: int, context_sum: int, sampled: int) -> float:
        """Estimated floating-point operations for a piece of work.

        Two per layer weight for every token that passes through the layers,
        two per output-layer weight for every token sampled, and an attention
        term that grows with how much context each token looks back over
        (`context_sum` adds up that context across the tokens). A rule of
        thumb for comparing models and machines, not a measurement.
        """
        return float(
            2 * self._layer_params * tokens
            + 2 * self._head_params * sampled
            + self._attn_per_context_token * context_sum
        )

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    @torch.inference_mode()
    def step(self) -> None:
        """One scheduling iteration: drop cancelled, admit + prefill, decode."""
        started = time.time()
        if self._pending_config:
            self._apply_config()
        self._drop_cancelled()
        admitted = self._admit()
        prompt_tokens = sum(len(r.prompt_ids) for r in admitted)
        by_source: dict[str, int] = {}
        for r in admitted:
            by_source[r.source] = by_source.get(r.source, 0) + 1
        # A prompt of n tokens: token i looks back over i earlier ones.
        context_sum = sum(len(r.prompt_ids) * (len(r.prompt_ids) - 1) // 2 for r in admitted)
        if admitted:
            self._prefill(admitted)
        decoding = list(self.running)
        for r in decoding:
            by_source[r.source] = by_source.get(r.source, 0) + 1
        context_sum += sum(r.pos for r in decoding)
        if decoding:
            self._decode()
        self.stats.steps += 1
        generated = len(admitted) + len(decoding)
        self.metrics.on_step(
            started,
            time.time(),
            generated,
            prompt_tokens,
            running=max(len(decoding), len(admitted)),
            waiting=len(self.waiting),
            flops=self.flops_for(prompt_tokens + len(decoding), context_sum, generated),
            by_source=by_source,
        )

    def active_requests(self) -> list[dict]:
        """What each busy slot is doing. Safe to call from another thread."""
        now = time.perf_counter()
        return [
            {
                "id": r.request_id,
                "source": r.source,
                "slot": r.slot,
                "prompt_tokens": len(r.prompt_ids),
                "generated": len(r.output_ids),
                "max_tokens": r.params.max_tokens,
                "context_used": r.pos,
                "age_s": round(now - r.arrival_time, 1),
            }
            for r in list(self.running)
            if r.slot >= 0
        ]

    # ---- internals ------------------------------------------------------

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._stopping and not self.has_work() and not self._pending_config:
                    self._cond.wait()
                if self._stopping:
                    return
            if self.has_work():
                self.step()
            else:
                self._apply_config()

    def _drop_cancelled(self) -> None:
        with self._cond:
            dropped = [r for r in self.waiting if r.cancelled]
            if dropped:
                self.waiting = deque(r for r in self.waiting if not r.cancelled)
        for req in dropped:
            self._finish(req, "cancelled", in_batch=False)
        for req in [r for r in self.running if r.cancelled]:
            self._finish(req, "cancelled")

    def _admit(self) -> list[Request]:
        """First come, first served, limited by free slots and a prefill budget.

        The budget counts padded tokens (batch size x longest prompt), which is
        what the prefill forward pass actually costs.
        """
        admitted: list[Request] = []
        longest = 0
        with self._cond:
            while (
                self.waiting
                and self.cache.num_free > 0
                and len(self.running) + len(admitted) < self.max_active
            ):
                nxt = self.waiting[0]
                new_longest = max(longest, len(nxt.prompt_ids))
                if admitted and new_longest * (len(admitted) + 1) > self.max_prefill_tokens:
                    break
                self.waiting.popleft()
                nxt.slot = self.cache.alloc()
                nxt.admit_time = time.perf_counter()
                admitted.append(nxt)
                longest = new_longest
        return admitted

    def _prefill(self, reqs: list[Request]) -> None:
        t0 = time.perf_counter()
        lengths = [len(r.prompt_ids) for r in reqs]
        width = max(lengths)
        tokens = torch.zeros((len(reqs), width), dtype=torch.long, device=self.device)
        for i, r in enumerate(reqs):
            tokens[i, : lengths[i]] = torch.tensor(r.prompt_ids, device=self.device)
        logits = self.model(
            tokens,
            torch.tensor([r.slot for r in reqs], device=self.device),
            torch.zeros(len(reqs), dtype=torch.long, device=self.device),
            self.cache,
            lengths=torch.tensor(lengths, device=self.device),
        )
        for r, n in zip(reqs, lengths, strict=True):
            r.pos = n
        self.running.extend(reqs)
        self.stats.prefill_tokens += sum(lengths)
        self._accept(reqs, logits)
        self.stats.prefill_seconds += time.perf_counter() - t0

    def _decode(self) -> None:
        t0 = time.perf_counter()
        reqs = list(self.running)
        tokens = torch.tensor([[r.output_ids[-1]] for r in reqs], device=self.device)
        logits = self.model(
            tokens,
            torch.tensor([r.slot for r in reqs], device=self.device),
            torch.tensor([r.pos for r in reqs], device=self.device),
            self.cache,
        )
        for r in reqs:
            r.pos += 1
        self.stats.decode_tokens += len(reqs)
        self._accept(reqs, logits)
        self.stats.decode_seconds += time.perf_counter() - t0

    def _accept(self, reqs: list[Request], logits: torch.Tensor) -> None:
        """Sample one token per request, emit its text, finish what is done."""
        next_ids = sample(logits, [r.params for r in reqs], [r.generator for r in reqs])
        now = time.perf_counter()
        for req, token in zip(reqs, next_ids, strict=True):
            if req.first_token_time is None:
                req.first_token_time = now
            if token in self.eos_ids and not req.params.ignore_eos:
                self._finish(req, "stop")
                continue
            req.output_ids.append(token)

            if req.detok is not None:
                req.pending_text += req.detok.push(token)
            text, stop_hit = self._releasable_text(req)
            if stop_hit:
                self._finish(req, "stop", text=text, token_ids=[token])
            elif len(req.output_ids) >= req.params.max_tokens or req.pos + 1 > self.max_ctx:
                # Out of budget, or no cache room left to feed this token back.
                self._finish(req, "length", text=text + req.pending_text, token_ids=[token])
            else:
                req.emit(
                    RequestOutput(
                        req.request_id,
                        text,
                        [token],
                        prompt_tokens=len(req.prompt_ids),
                        completion_tokens=len(req.output_ids),
                    )
                )

    def _releasable_text(self, req: Request) -> tuple[str, bool]:
        """Text safe to send now, and whether a stop string was reached.

        While stop strings are set, the tail of the text is held back so the
        beginning of a stop string is never sent to the client.
        """
        stops = req.params.stop
        if not stops:
            text, req.pending_text = req.pending_text, ""
            return text, False
        cut = min((i for i in (req.pending_text.find(s) for s in stops) if i >= 0), default=-1)
        if cut >= 0:
            text, req.pending_text = req.pending_text[:cut], ""
            return text, True
        hold = max(len(s) for s in stops) - 1
        keep = len(req.pending_text) - hold
        if keep <= 0:
            return "", False
        text, req.pending_text = req.pending_text[:keep], req.pending_text[keep:]
        return text, False

    def _finish(
        self,
        req: Request,
        reason: str,
        text: str = "",
        token_ids: list[int] | None = None,
        in_batch: bool = True,
    ) -> None:
        if in_batch:
            self.running.remove(req)
            self.cache.free(req.slot)
            req.slot = -1
        req.finish_time = time.perf_counter()
        self.stats.finished_requests += 1
        self.metrics.on_finish(req, reason)
        req.emit(
            RequestOutput(
                req.request_id,
                text,
                token_ids or [],
                finished=True,
                finish_reason=reason,
                prompt_tokens=len(req.prompt_ids),
                completion_tokens=len(req.output_ids),
            )
        )
