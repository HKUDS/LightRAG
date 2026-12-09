"""Internal consistency checks for the prompt templates in ``lightrag/prompt.py``.

Nothing in ``lightrag/operate.py`` parses the model's rendered References
section programmatically -- it is read by a human, not re-ingested -- so a
self-contradiction inside one prompt template is invisible to every
placeholder/format test. ``rag_response`` and ``naive_rag_response`` each
state a References Section Format rule and then show a worked example right
below it; the two must prescribe the same bullet marker, or the prompt tells
the model two different things about the one section it is about to write.
"""

from __future__ import annotations

import re

import pytest

from lightrag.prompt import PROMPTS

pytestmark = pytest.mark.offline


@pytest.mark.parametrize("prompt_key", ["rag_response", "naive_rag_response"])
def test_references_section_rule_matches_its_own_example(prompt_key):
    template = PROMPTS[prompt_key]

    rule_match = re.search(
        r"Reference list entries should adhere to the format: `(.) \[n\] Document Title`",
        template,
    )
    assert rule_match is not None, (
        f"{prompt_key}: References Section Format rule not found or reworded; "
        "update this test's pattern to match."
    )
    rule_marker = rule_match.group(1)

    example_match = re.search(r"\n(.) \[1\] Document Title One", template)
    assert example_match is not None, (
        f"{prompt_key}: Reference Section Example not found or reworded; "
        "update this test's pattern to match."
    )
    example_marker = example_match.group(1)

    assert rule_marker == example_marker, (
        f"{prompt_key}: References Section Format rule says '{rule_marker} [n] ...' "
        f"but the Reference Section Example right below it uses "
        f"'{example_marker} [1] ...' -- the prompt tells the model two different "
        "bullet markers for the same section."
    )
