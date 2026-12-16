"""Composable fallback wrapper for LLM model functions."""

from __future__ import annotations

import inspect
from functools import wraps
from typing import Any, Callable

from lightrag.exceptions import PipelineCancelledException
from lightrag.utils import logger


def _candidate_name(candidate: Callable[..., Any]) -> str:
    configured_name = getattr(candidate, "__llm_fallback_name__", None)
    if configured_name:
        return str(configured_name)
    return getattr(candidate, "__name__", None) or repr(candidate)


def _is_async_iterable(value: Any) -> bool:
    return hasattr(value, "__aiter__")


async def _invoke_candidate(
    candidate: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Any:
    result = candidate(*args, **kwargs)
    if inspect.isawaitable(result):
        result = await result
    return result


async def _close_async_iterator(iterator: Any) -> None:
    closer = getattr(iterator, "aclose", None)
    if not callable(closer):
        closer = getattr(iterator, "close", None)
    if not callable(closer):
        return
    try:
        result = closer()
        if inspect.isawaitable(result):
            await result
    except Exception as exc:
        logger.debug(f"Failed to close failed LLM fallback stream: {exc}")


def _attach_failure_notes(
    error: BaseException, failures: list[tuple[str, BaseException]]
) -> None:
    add_note = getattr(error, "add_note", None)
    if not callable(add_note):
        return
    for name, failed in failures:
        note = (
            f"LLM fallback candidate {name!r} failed: {type(failed).__name__}: {failed}"
        )
        if note not in getattr(error, "__notes__", ()):
            add_note(note)


def with_llm_fallback(
    primary: Callable[..., Any],
    *fallbacks: Callable[..., Any],
    should_fallback: Callable[[BaseException], bool] | None = None,
) -> Callable[..., Any]:
    """Wrap LLM model functions so later candidates run when earlier ones fail.

    Candidates are called with the same arguments. The first result is
    returned; when every candidate raises, the last error is raised unchanged
    (with earlier failures added as exception notes). A streaming result is
    retried on the next candidate only before its first chunk is yielded.

    By default any ``Exception`` triggers fallback except
    :class:`PipelineCancelledException`; pass ``should_fallback`` to narrow the
    trigger set. Cancellation is never retried.
    """
    candidates = (primary, *fallbacks)
    for candidate in candidates:
        if not callable(candidate):
            raise TypeError("with_llm_fallback candidates must be callable")

    def should_failover(exc: BaseException) -> bool:
        if isinstance(exc, PipelineCancelledException):
            return False
        if should_fallback is None:
            return True
        return bool(should_fallback(exc))

    def log_and_record_failure(
        index: int,
        error: BaseException,
        failures: list[tuple[str, BaseException]],
    ) -> int | None:
        if index == len(candidates) - 1:
            _attach_failure_notes(error, failures)
            return None
        failed_name = _candidate_name(candidates[index])
        next_name = _candidate_name(candidates[index + 1])
        logger.warning(
            f"LLM fallback: candidate {failed_name!r} failed with "
            f"{type(error).__name__}: {error}; falling back to {next_name!r}"
        )
        failures.append((failed_name, error))
        return index + 1

    async def stream_with_fallback(
        first_result: Any,
        start_index: int,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        failures: list[tuple[str, BaseException]],
    ):
        index = start_index
        result = first_result
        have_result = True
        while True:
            if not have_result:
                candidate = candidates[index]
                try:
                    result = await _invoke_candidate(candidate, args, kwargs)
                except Exception as exc:
                    if not should_failover(exc):
                        raise
                    next_index = log_and_record_failure(index, exc, failures)
                    if next_index is None:
                        raise
                    index = next_index
                    continue
                have_result = True

            if _is_async_iterable(result):
                iterator = None
                sent_chunk = False
                try:
                    iterator = result.__aiter__()
                    async for chunk in iterator:
                        sent_chunk = True
                        yield chunk
                    return
                except Exception as exc:
                    if sent_chunk or not should_failover(exc):
                        raise
                    if iterator is not None:
                        await _close_async_iterator(iterator)
                    next_index = log_and_record_failure(index, exc, failures)
                    if next_index is None:
                        raise
                    index = next_index
                    have_result = False
                    continue
            yield result
            return

    @wraps(primary)
    async def fallback_func(*args: Any, **kwargs: Any) -> Any:
        failures: list[tuple[str, BaseException]] = []
        for index, candidate in enumerate(candidates):
            try:
                result = await _invoke_candidate(candidate, args, kwargs)
            except Exception as exc:
                if not should_failover(exc):
                    raise
                next_index = log_and_record_failure(index, exc, failures)
                if next_index is None:
                    raise
                continue
            if _is_async_iterable(result):
                return stream_with_fallback(result, index, args, kwargs, failures)
            return result

    return fallback_func
