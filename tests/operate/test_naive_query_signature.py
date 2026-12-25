"""``naive_query``'s typed signature is the one it runs with.

Type checkers and IDEs read ``@overload`` stubs instead of the implementation,
so a stub with a parameter the implementation lacks advertises a call that
raises ``TypeError`` at runtime.
"""

import inspect
import typing

import pytest

from lightrag import operate

pytestmark = pytest.mark.offline


def test_naive_query_overloads_only_declare_real_parameters():
    implementation = set(inspect.signature(operate.naive_query).parameters)
    for stub in typing.get_overloads(operate.naive_query):
        assert set(inspect.signature(stub).parameters) - implementation == set()
