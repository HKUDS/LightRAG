"""OpenAPI marker for inputs that carry free text.

An entity name, a query or a document may legitimately contain ``/etc/passwd``
or ``OR 1=1``, so a WAF in front of the server has to exclude these inputs from
its injection and XSS rules. The marker makes them readable from
``/openapi.json``, and ``tests/api/test_free_text_inputs.py`` fails when a route
gains a string input that is neither marked nor listed there as constrained.
"""

FREE_TEXT = {"x-lightrag-free-text": True}
