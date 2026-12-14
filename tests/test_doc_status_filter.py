import pytest

from lightrag.base import DocStatus, DocStatusStorage

pytestmark = pytest.mark.offline


def test_empty_status_filters_override_legacy_status_filter():
    assert (
        DocStatusStorage.resolve_status_filter_values(DocStatus.PROCESSED, []) is None
    )


def test_non_empty_status_filters_take_precedence():
    assert DocStatusStorage.resolve_status_filter_values(
        DocStatus.PROCESSED, [DocStatus.FAILED]
    ) == {"failed"}


def test_legacy_status_filter_when_multi_unset():
    assert DocStatusStorage.resolve_status_filter_values(DocStatus.PROCESSED, None) == {
        "processed"
    }
