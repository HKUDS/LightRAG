"""``TokenTracker.add_usage`` with nullable and optional counts.

Provider SDKs report optional usage fields as ``None`` on successful calls; an
``int += None`` there would discard the generated answer. Each binding's own
tests cover what it passes in; this pins the tracker's own fallback and how
it sums the optional cache counts.
"""

import copy
import pickle

import pytest

from lightrag.utils import (
    TokenTracker,
    get_active_token_tracker,
    resolve_token_tracker,
)

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    ("reported_total", "expected_total"),
    [
        pytest.param(None, 2, id="none-total-is-summed"),
        pytest.param(0, 0, id="reported-zero-is-kept"),
    ],
)
def test_add_usage_treats_none_counts_as_missing(reported_total, expected_total):
    tracker = TokenTracker()

    tracker.add_usage(
        {"prompt_tokens": 2, "completion_tokens": None, "total_tokens": reported_total}
    )

    assert tracker.get_usage() == {
        "prompt_tokens": 2,
        "completion_tokens": 0,
        "total_tokens": expected_total,
        "call_count": 1,
    }


@pytest.mark.parametrize(
    ("field", "label"),
    [
        ("cached_prompt_tokens", "Cached prompt tokens"),
        ("cache_creation_tokens", "Cache write tokens"),
    ],
)
def test_optional_cache_counts_sum_only_reported_calls(field, label):
    tracker = TokenTracker()
    usage = {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5}

    tracker.add_usage({**usage, field: 2})
    tracker.add_usage(usage)
    tracker.add_usage({**usage, field: 3})

    assert tracker.get_usage()[field] == 5
    assert str(tracker).endswith(f", {label}: 5")
    tracker.reset()
    assert field not in tracker.get_usage()


def test_context_manager_activates_tracker_and_restores_outer(capsys):
    """``with tracker:`` makes it the active tracker for the block.

    Role LLM wrappers read the active tracker at call time, so this is
    what connects the context-manager form to the calls inside it.
    Nesting restores the outer tracker instead of clearing it.
    """
    outer = TokenTracker()
    inner = TokenTracker()

    assert get_active_token_tracker() is None
    with outer:
        assert get_active_token_tracker() is outer
        with inner:
            assert get_active_token_tracker() is inner
        assert get_active_token_tracker() is outer
    assert get_active_token_tracker() is None
    capsys.readouterr()  # the exit summaries are not under test here


def test_resolve_token_tracker_prefers_explicit_over_active(capsys):
    """Bindings resolve through this: explicit wins, else the active one.

    The fallback is what lets a ``**kwargs`` wrapper that never names
    ``token_tracker`` (the default bindings) still collect into the
    enclosing ``with`` block.
    """
    explicit = TokenTracker()
    active = TokenTracker()

    assert resolve_token_tracker(None) is None
    assert resolve_token_tracker(explicit) is explicit
    with active:
        assert resolve_token_tracker(None) is active
        assert resolve_token_tracker(explicit) is explicit
    capsys.readouterr()


def test_tracker_in_llm_model_kwargs_survives_deepcopy_inside_with(capsys):
    """The documented explicit-plus-``with`` combination must not break.

    ``_build_global_config`` deep-copies ``llm_model_kwargs`` via
    ``asdict`` while the block is open; a ``contextvars.Token`` held on
    the instance made that raise ``cannot pickle`` and fail every
    document. The reset tokens live in a context variable instead.
    """
    tracker = TokenTracker()

    with tracker:
        tracker.add_usage(
            {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        )
        copied = copy.deepcopy({"token_tracker": tracker})["token_tracker"]
        restored = pickle.loads(pickle.dumps(tracker))

    assert copied is not tracker
    assert copied.get_usage() == tracker.get_usage()
    assert restored.get_usage() == tracker.get_usage()
    assert get_active_token_tracker() is None
    capsys.readouterr()
