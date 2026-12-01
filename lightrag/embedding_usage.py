"""Check the embedding token counter against the usage the provider reports.

``EmbeddingFunc.count_tokens`` decides where the embedding limit cuts. When no
tokenizer matches the embedding model, that count is an approximation, and
nothing local can tell how good it is. The provider can: every embedding
response carries the number of tokens it actually consumed. This module
compares the two and reports the ratio once, so a wrong or missing tokenizer
shows up in the log instead of as a rejected or silently truncated input.

It only reports. The embedding limit is never adjusted from what was observed,
so where a text is split never depends on the calls a process happened to make.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, Sequence

from lightrag.utils import logger

if TYPE_CHECKING:
    from lightrag.utils import EmbeddingFunc

# Local tokens to observe before a ratio is trusted. Small batches are noisy:
# a model that adds two special tokens per text reads 1.4x on five-token texts.
VERDICT_WINDOW_TOKENS = 20_000
# The provider counting this much more than the local counter is reported as a
# warning. Different tiktoken encodings agree within 3% on Latin text.
UNDER_COUNT_RATIO = 1.05
# Below this the counter over-counts enough to be worth naming in the report.
OVER_COUNT_RATIO = 0.95
# A later window is reported again only when it is this much worse than the
# worst ratio already reported (the ratio depends on the script of the text).
WORSE_BY = 1.1
# After the first verdict only every Nth call is counted locally: the count is
# CPU-bound and shares the tokenizer worker thread with query-side counting.
SAMPLE_EVERY = 16


class UsageCollector:
    """The ``token_tracker`` handed to one embedding call.

    Bindings call ``add_usage`` with the provider's counters after a
    successful response; ``prompt_tokens`` is the embedding input.
    """

    def __init__(self) -> None:
        self.prompt_tokens = 0

    def add_usage(self, token_counts: Any) -> None:
        try:
            self.prompt_tokens += int(token_counts.get("prompt_tokens") or 0)
        except (AttributeError, TypeError, ValueError):
            # A shape this collector cannot read is "no usage reported".
            pass


class EmbeddingUsageMonitor:
    """Compare local embedding token counts with provider-reported usage.

    One instance belongs to one ``LightRAG`` embedding function and is shared
    by every copy of it (``dataclasses.replace``, ``copy.deepcopy``). It is
    safe to call from several threads.

    A call is compared only when every text counts at most half the limit
    locally: a provider that truncates over-long input reports the truncated
    size, which would hide exactly the under-count this looks for.
    """

    def __init__(self, limit: int, model_name: str | None = None) -> None:
        self.limit = limit
        self.model_name = model_name
        self._lock = threading.Lock()
        self._calls = 0
        self._local = 0
        self._reported = 0
        self._verdicts = 0
        self._worst_reported_ratio = 0.0
        self.last_ratio: float | None = None

    def __deepcopy__(self, memo: dict) -> "EmbeddingUsageMonitor":
        # ``dataclasses.asdict`` deep-copies the owning EmbeddingFunc; the
        # observations are one shared record, not per-copy state.
        return self

    def new_collector(self) -> UsageCollector:
        return UsageCollector()

    def wants_sample(self) -> bool:
        """Whether the next call should be measured. Counts the call."""
        with self._lock:
            self._calls += 1
            return self._verdicts == 0 or self._calls % SAMPLE_EVERY == 0

    def observe(
        self,
        embedding_func: "EmbeddingFunc",
        texts: Sequence[str],
        context: str,
        reported_tokens: int,
    ) -> None:
        """Record one successful call. Synchronous and CPU-bound; never raises."""
        if reported_tokens <= 0 or not texts:
            return
        try:
            counts = [embedding_func.count_tokens(text, context) for text in texts]
        except Exception as exc:  # a custom counter must not fail an embedding
            logger.debug(f"Embedding usage check skipped: local count failed: {exc}")
            return
        if max(counts) > self.limit // 2:
            return
        local = sum(counts)
        if local <= 0:
            return
        with self._lock:
            self._local += local
            self._reported += reported_tokens
            if self._local < VERDICT_WINDOW_TOKENS:
                return
            ratio = self._reported / self._local
            window_local, window_reported = self._local, self._reported
            self._local = self._reported = 0
            self.last_ratio = ratio
            first = self._verdicts == 0
            self._verdicts += 1
            worse = ratio >= UNDER_COUNT_RATIO and ratio >= (
                self._worst_reported_ratio * WORSE_BY
            )
            if worse:
                self._worst_reported_ratio = ratio
        if worse:
            self._warn_under_count(ratio, window_local, window_reported)
        elif first:
            note = (
                " The counter over-counts, which is safe: texts are split or "
                "truncated earlier than the model requires."
                if ratio <= OVER_COUNT_RATIO
                else ""
            )
            logger.info(
                f"Embedding token counter checked against provider usage"
                f"{self._model_note()}: the provider reported {window_reported} "
                f"tokens where the local counter counted {window_local} "
                f"(ratio {ratio:.2f}).{note}"
            )

    def _model_note(self) -> str:
        return f" for model {self.model_name}" if self.model_name else ""

    def _warn_under_count(self, ratio: float, local: int, reported: int) -> None:
        logger.warning(
            f"Embedding token counter under-counts by {ratio:.2f}x"
            f"{self._model_note()}: the provider reported {reported} tokens where "
            f"the local counter counted {local}. A text near the embedding token "
            f"limit ({self.limit}) can exceed the model's real limit and be "
            f"rejected or truncated by the provider. Configure a tokenizer that "
            f"matches the model (EmbeddingFunc(tokenizer=...)), or lower the "
            f"limit to about {int(self.limit / ratio)} (EMBEDDING_TOKEN_LIMIT on "
            f"the API server, max_token_size on the embedding function)."
        )
