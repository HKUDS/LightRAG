"""Internal consistency checks for the prompt templates in ``lightrag/prompt.py``."""

from __future__ import annotations

import re

import pytest

from lightrag.prompt import PROMPTS

pytestmark = pytest.mark.offline


@pytest.mark.parametrize("prompt_key", ["rag_response", "naive_rag_response"])
def test_references_section_rule_matches_its_own_example(prompt_key):
    """The References rule and the worked example below it name one bullet marker.

    Nothing parses the rendered References section, so only this test sees
    the two drift apart. A reworded rule or example needs the patterns updated.
    """
    template = PROMPTS[prompt_key]

    rule = re.search(r"adhere to the format: `(.) \[n\] Document Title`", template)
    example = re.search(r"\n(.) \[1\] Document Title One", template)

    assert rule is not None, f"{prompt_key}: References format rule not found"
    assert example is not None, f"{prompt_key}: References example not found"
    assert rule.group(1) == example.group(1)
