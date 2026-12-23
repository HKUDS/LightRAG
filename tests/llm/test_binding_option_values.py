"""How provider option values are read from the env and the command line.

Booleans: ``get_env_value(..., bool)`` strips the raw value before matching
it, so ``OLLAMA_LLM_LOW_VRAM=" true "`` is read as ``True``. The role-specific
override (``EXTRACT_OLLAMA_LLM_LOW_VRAM``) is parsed separately by
``BindingOptions.options_dict_for_role`` and must read the same value the
same way, and so must the command-line flag (``--ollama-llm-low_vram``).

Role overrides that do not parse (a bool, int, float or JSON field): the
override is ignored with a warning naming the variable, so the role keeps the
base option. Storing the raw string instead would send e.g.
``temperature="0.7x"`` to the provider and fail at request time.

String options: a blank value (``KEY=`` in .env/Compose, or whitespace only) is
"unset", as for the numeric ones, so ``reasoning_effort=""`` never reaches the
provider. A non-blank value is passed through verbatim, whitespace included.
"""

from argparse import ArgumentParser, Namespace

import pytest

from lightrag.llm.binding_options import OllamaLLMOptions, OpenAILLMOptions

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (" ON ", True),
        ("  0\n", False),
    ],
)
def test_role_bool_override_ignores_surrounding_whitespace(monkeypatch, raw, expected):
    monkeypatch.setenv("EXTRACT_OLLAMA_LLM_LOW_VRAM", raw)

    options = OllamaLLMOptions.options_dict_for_role(Namespace(), "extract")

    assert options["low_vram"] is expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (" ON ", True),
        ("  0\n", False),
    ],
)
def test_cli_bool_option_ignores_surrounding_whitespace(monkeypatch, raw, expected):
    monkeypatch.delenv("OLLAMA_LLM_LOW_VRAM", raising=False)
    parser = ArgumentParser()
    OllamaLLMOptions.add_args(parser)

    args = parser.parse_args(["--ollama-llm-low_vram", raw])

    assert args.ollama_llm_low_vram is expected


@pytest.mark.parametrize(
    ("options_cls", "env_name", "raw", "field_name", "base_value", "warns"),
    [
        (
            OllamaLLMOptions,
            "EXTRACT_OLLAMA_LLM_LOW_VRAM",
            "ture",
            "low_vram",
            True,
            True,
        ),
        (
            OpenAILLMOptions,
            "EXTRACT_OPENAI_LLM_MAX_COMPLETION_TOKENS",
            "500.0",
            "max_completion_tokens",
            321,
            True,
        ),
        (
            OpenAILLMOptions,
            "EXTRACT_OPENAI_LLM_TEMPERATURE",
            "0.7x",
            "temperature",
            0.3,
            True,
        ),
        (
            OpenAILLMOptions,
            "EXTRACT_OPENAI_LLM_EXTRA_BODY",
            "not json",
            "extra_body",
            {"base": True},
            True,
        ),
        (
            OpenAILLMOptions,
            "EXTRACT_OPENAI_LLM_STOP",
            '{"a": 1}',
            "stop",
            ["END"],
            True,
        ),
        (
            OpenAILLMOptions,
            "EXTRACT_OPENAI_LLM_EXTRA_HEADERS",
            '{"X-Gateway-Key": "gateway-secret"',
            "extra_headers",
            {"X-Gateway-Key": "base"},
            True,
        ),
        # A blank override is "unset", quietly: it keeps the base instead of
        # sending e.g. reasoning_effort="".
        (
            OpenAILLMOptions,
            "EXTRACT_OPENAI_LLM_REASONING_EFFORT",
            "",
            "reasoning_effort",
            "high",
            False,
        ),
        (
            OpenAILLMOptions,
            "EXTRACT_OPENAI_LLM_SERVICE_TIER",
            "  ",
            "service_tier",
            "flex",
            False,
        ),
    ],
    ids=[
        "bool",
        "int",
        "float",
        "json-invalid",
        "json-wrong-shape",
        "json-headers",
        "str-empty",
        "str-whitespace",
    ],
)
def test_role_override_that_does_not_parse_keeps_base(
    monkeypatch,
    lightrag_log_records,
    options_cls,
    env_name,
    raw,
    field_name,
    base_value,
    warns,
):
    monkeypatch.setenv(env_name, raw)
    args = Namespace(**{f"{options_cls._binding_name}_{field_name}": base_value})

    options = options_cls.options_dict_for_role(args, "extract")

    assert options[field_name] == base_value
    warnings = [
        r.getMessage() for r in lightrag_log_records if env_name in r.getMessage()
    ]
    assert len(warnings) == int(warns)
    # The warning names what applies instead, not the internal sentinel.
    assert all("base option or provider default" in m for m in warnings)
    # A header value can be a credential, so it is not echoed back.
    assert all("gateway-secret" not in m for m in warnings)


def test_cli_bool_option_rejects_typo(monkeypatch, capsys):
    monkeypatch.delenv("OLLAMA_LLM_LOW_VRAM", raising=False)
    parser = ArgumentParser()
    OllamaLLMOptions.add_args(parser)

    with pytest.raises(SystemExit):
        parser.parse_args(["--ollama-llm-low_vram", "ture"])
    assert "OLLAMA_LLM_LOW_VRAM" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("env_name", "raw", "dest", "warns"),
    [
        ("OLLAMA_LLM_LOW_VRAM", "ture", "ollama_llm_low_vram", True),
        (
            "OPENAI_LLM_MAX_COMPLETION_TOKENS",
            "500.0",
            "openai_llm_max_completion_tokens",
            True,
        ),
        ("OPENAI_LLM_TEMPERATURE", "0.7x", "openai_llm_temperature", True),
        # A non-finite float used to reach the provider request as-is.
        ("OPENAI_LLM_TOP_P", "nan", "openai_llm_top_p", True),
        # ``KEY=`` is the .env/Compose idiom for unset: no warning. argparse
        # used to convert the raw "" itself and exit, so the server did not
        # start.
        ("OPENAI_LLM_TEMPERATURE", "", "openai_llm_temperature", False),
        ("OLLAMA_LLM_NUM_CTX", "  ", "ollama_llm_num_ctx", False),
        # A blank str option would otherwise send e.g. service_tier="".
        ("OPENAI_LLM_SERVICE_TIER", "", "openai_llm_service_tier", False),
        ("OPENAI_LLM_REASONING_EFFORT", " \t", "openai_llm_reasoning_effort", False),
    ],
    ids=[
        "bool",
        "int",
        "float",
        "float-nan",
        "float-blank",
        "int-blank",
        "str-empty",
        "str-whitespace",
    ],
)
def test_env_option_that_does_not_parse_keeps_binding_default(
    monkeypatch, lightrag_log_records, env_name, raw, dest, warns
):
    monkeypatch.setenv(env_name, raw)
    parser = ArgumentParser()
    OllamaLLMOptions.add_args(parser)
    OpenAILLMOptions.add_args(parser)

    args = parser.parse_args([])

    assert not hasattr(args, dest)
    warnings = [m for r in lightrag_log_records if env_name in (m := r.getMessage())]
    assert bool(warnings) is warns
    # The fallback is named readably, not as argparse's "==SUPPRESS==" sentinel.
    assert not [m for m in warnings if "SUPPRESS" in m]


def test_non_blank_str_option_is_passed_verbatim(monkeypatch):
    monkeypatch.setenv("OPENAI_LLM_SERVICE_TIER", " flex ")
    monkeypatch.setenv("EXTRACT_OPENAI_LLM_SERVICE_TIER", " priority ")
    parser = ArgumentParser()
    OpenAILLMOptions.add_args(parser)
    args = parser.parse_args([])

    assert OpenAILLMOptions.options_dict(args)["service_tier"] == " flex "
    role = OpenAILLMOptions.options_dict_for_role(args, "extract")
    assert role["service_tier"] == " priority "
