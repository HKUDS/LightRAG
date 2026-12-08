"""Check the embedding token counter against the usage the provider reports.

``EmbeddingFunc.count_tokens`` decides where the embedding limit cuts. When no
tokenizer matches the embedding model, that count is an approximation, and
nothing local can tell how good it is. The provider can: every embedding
response carries the number of tokens it actually consumed.

Two steps, kept apart on purpose:

- **Learn the ratio** (provider tokens / local tokens) from ordinary embedding
  calls, and log it once at INFO. A ratio alone is not a problem: a deployment
  whose texts stay far below the limit is unaffected by an under-count.
- **Warn only on a text at risk**: one whose local count times the worst ratio
  observed exceeds the limit, so the provider may reject or truncate it. The
  enforcement sites already hold that count, so the check costs a multiply.
  It is logged once per process for a given ratio.

It only reports. The embedding limit is never adjusted from what was observed,
so where a text is split never depends on the calls a process happened to make.
"""

from __future__ import annotations

import contextvars
import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterator, Sequence

from lightrag.utils import logger

if TYPE_CHECKING:
    from lightrag.utils import EmbeddingFunc

# Local tokens to observe before a ratio is trusted. Small batches are noisy:
# a model that adds two special tokens per text reads 1.4x on five-token texts.
VERDICT_WINDOW_TOKENS = 20_000
# Outside this band the ratio report says which way the counter is off.
# Different tiktoken encodings agree within 3% on Latin text.
UNDER_COUNT_RATIO = 1.05
OVER_COUNT_RATIO = 0.95
# A later window, and the at-risk warning, are logged again only when the
# ratio is this much worse than the one already logged (the ratio depends on
# the script of the text).
WORSE_BY = 1.1
# After the first verdict only every Nth call is counted locally: the count is
# CPU-bound and shares the tokenizer worker thread with query-side counting.
SAMPLE_EVERY = 16
# A window outside this range is not a tokenizer difference: the endpoint is
# reporting something else (characters, a constant, a billing unit). The widest
# ratios measured between a real embedding tokenizer and cl100k_base are about
# 0.5 and 2.0.
PLAUSIBLE_RATIO_RANGE = (0.25, 4.0)


class UsageCollector:
    """Provider-reported input tokens of the one embedding call in progress."""

    def __init__(self) -> None:
        self.prompt_tokens = 0


# Set by ``EmbeddingFunc.__call__`` around the wrapped function. A context
# variable, not an argument: nothing is added to the embedding function's
# call, so no signature or caller-owned ``token_tracker`` can be disturbed.
# LightRAG's priority queue runs the call in a copy of the caller's context,
# and the copy refers to the same collector object.
_COLLECTOR: contextvars.ContextVar[UsageCollector | None] = contextvars.ContextVar(
    "lightrag_embedding_usage_collector", default=None
)


def report_embedding_usage(prompt_tokens: Any) -> None:
    """Report the input tokens a provider counted for the current embedding call.

    An embedding binding calls this after a successful response with the
    provider's own input-token count for the whole batch. It is a no-op when
    nothing is collecting (no limit set, an unsampled call, or a call outside
    ``LightRAG``) and for a value that is not a positive number.
    """
    collector = _COLLECTOR.get()
    if collector is None:
        return
    try:
        tokens = int(prompt_tokens)
    except (TypeError, ValueError):
        return
    if tokens > 0:
        collector.prompt_tokens += tokens


class EmbeddingUsageMonitor:
    """Compare local embedding token counts with provider-reported usage.

    One instance belongs to one ``LightRAG`` embedding function and is shared
    by every copy of it (``dataclasses.replace``, ``copy.deepcopy``). It is
    safe to call from several threads.

    A call is compared only when every text counts at most half the limit
    locally: a provider that truncates over-long input reports the truncated
    size, which would hide exactly the under-count this looks for.

    ``check_limit_risk`` is the only source of warnings; see the module
    docstring for why the ratio alone is reported at INFO.
    """

    def __init__(self, limit: int, model_name: str | None = None) -> None:
        self.limit = limit
        self.model_name = model_name
        self._lock = threading.Lock()
        self._calls = 0
        self._local = 0
        self._reported = 0
        self._verdicts = 0
        self._largest_count = 0
        # The ratio the at-risk warning was last logged for, if it was.
        self._warned_ratio: float | None = None
        self._implausible = False
        # Closed windows, plausible or not: sampling slows down after the first.
        self._windows = 0
        self.last_ratio: float | None = None
        # The largest ratio of any window; what a text at risk is judged by.
        self.worst_ratio: float | None = None

    def __deepcopy__(self, memo: dict) -> "EmbeddingUsageMonitor":
        # ``dataclasses.asdict`` deep-copies the owning EmbeddingFunc; the
        # observations are one shared record, not per-copy state.
        return self

    @contextmanager
    def collecting(self) -> Iterator[UsageCollector]:
        """Collect what ``report_embedding_usage`` reports inside the block."""
        collector = UsageCollector()
        token = _COLLECTOR.set(collector)
        try:
            yield collector
        finally:
            _COLLECTOR.reset(token)

    def wants_sample(self) -> bool:
        """Whether the next call should be measured. Counts the call."""
        with self._lock:
            self._calls += 1
            return self._windows == 0 or self._calls % SAMPLE_EVERY == 0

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
            self._windows += 1
            if not PLAUSIBLE_RATIO_RANGE[0] <= ratio <= PLAUSIBLE_RATIO_RANGE[1]:
                implausible_first, self._implausible = not self._implausible, True
                ratio_used = False
            else:
                ratio_used = True
        if not ratio_used:
            # No ratio is stored, so no text is judged by this number.
            if implausible_first:
                logger.info(
                    f"Embedding token counter check{self._model_note()}: the "
                    f"provider reported {window_reported} tokens where the local "
                    f"counter counted {window_local} (ratio {ratio:.2f}). That is "
                    f"not a plausible tokenizer difference, so the reported "
                    f"usage is not used."
                )
            return
        with self._lock:
            self.last_ratio = ratio
            first = self._verdicts == 0
            self._verdicts += 1
            previous_worst = self.worst_ratio
            if previous_worst is None or ratio > previous_worst:
                self.worst_ratio = ratio
            largest_count = self._largest_count
        if first or ratio >= (previous_worst or 0.0) * WORSE_BY:
            if ratio >= UNDER_COUNT_RATIO:
                note = (
                    " The counter under-counts: a text sent near the embedding "
                    f"token limit ({self.limit}) will be reported when one occurs."
                )
            elif ratio <= OVER_COUNT_RATIO:
                note = (
                    " The counter over-counts, which is safe: texts are split or "
                    "truncated earlier than the model requires."
                )
            else:
                note = ""
            logger.info(
                f"Embedding token counter checked against provider usage"
                f"{self._model_note()}: the provider reported {window_reported} "
                f"tokens where the local counter counted {window_local} "
                f"(ratio {ratio:.2f}).{note}"
            )
        # Texts enforced before this ratio was known were not judged by it.
        if previous_worst is None or ratio > previous_worst:
            self.check_limit_risk(largest_count)

    def check_limit_risk(self, token_count: int) -> None:
        """Warn when a text of ``token_count`` local tokens may exceed the limit.

        Call it with the embedding token count of a text that is about to be
        embedded, where that count is already known. Cheap and thread-safe.

        The warning is logged once per process, and again only if the ratio
        gets materially worse. The monitor knows the configured limit, not the
        model's real one, so it cannot tell a limit the operator has already
        lowered to compensate: repeating the warning would then never stop.
        """
        if token_count > self._largest_count:
            self._largest_count = token_count
        ratio = self.worst_ratio
        if ratio is None or token_count * ratio <= self.limit:
            return
        with self._lock:
            warned = self._warned_ratio
            if warned is not None and ratio < warned * WORSE_BY:
                return
            self._warned_ratio = ratio
        logger.warning(
            f"Embedding input may exceed the model's limit{self._model_note()}: "
            f"a text of {token_count} tokens by the local counter is about "
            f"{int(token_count * ratio)} as the provider counts (ratio "
            f"{ratio:.2f}, limit {self.limit}), so the provider may reject or "
            f"truncate it. The fix is a tokenizer that matches the model "
            f"(EmbeddingFunc(tokenizer=...)). This is logged once per process "
            f"for this ratio; see 'Custom Embedding Functions' in "
            f"docs/ProgramingWithCore.md for what to do until then."
        )

    def _model_note(self) -> str:
        return f" for model {self.model_name}" if self.model_name else ""
