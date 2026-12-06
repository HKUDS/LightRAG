"""PaddleOCR-VL parser integration (raw client, cache, IR adapter).

Public surface for the rest of the codebase. ``parser.py`` imports only from
this facade so the inner module layout stays free to evolve.
"""

from lightrag.constants import PADDLEOCR_VL_RAW_DIR_SUFFIX

MANIFEST_ENGINE = "paddleocr_vl"

# Imported after ``MANIFEST_ENGINE`` because the submodules read it at import
# time.
from lightrag.parser.external.paddleocr_vl.cache import (  # noqa: E402
    is_bundle_valid,
)
from lightrag.parser.external.paddleocr_vl.client import (  # noqa: E402
    PaddleOCRVLRawClient,
)
from lightrag.parser.external.paddleocr_vl.ir_builder import (  # noqa: E402
    PaddleOCRVLIRBuilder,
)

__all__ = [
    "MANIFEST_ENGINE",
    "PADDLEOCR_VL_RAW_DIR_SUFFIX",
    "PaddleOCRVLIRBuilder",
    "PaddleOCRVLRawClient",
    "is_bundle_valid",
]
