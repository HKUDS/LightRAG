"""
Module that implements containers for specific LLM bindings.

This module provides container implementations for various Large Language Model
bindings and integrations.
"""

from argparse import ArgumentParser, Namespace
import argparse
import json
from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar, List, Literal, Union, get_args, get_origin

from lightrag.utils import (
    ENV_BOOL_FALSE_WORDS,
    ENV_BOOL_TRUE_WORDS,
    get_env_value,
    logger,
)
from lightrag.constants import DEFAULT_TEMPERATURE

# Spellings accepted for boolean-valued options, shared with get_env_value so
# the env, CLI and bool-or-literal parsers cannot drift apart.
_BOOL_TRUE_WORDS = ENV_BOOL_TRUE_WORDS
_BOOL_FALSE_WORDS = ENV_BOOL_FALSE_WORDS


class _Unset:
    """Marks "the env value was unusable" for paths that must leave a field unset.

    Passed to ``get_env_value`` as the default, so its repr is what the
    operator reads in the "using default ..." warning.
    """

    def __repr__(self) -> str:
        return "<not set: base option or provider default>"


_UNSET = _Unset()


def _parse_role_json(env_name: str, raw: str, field_type: Any) -> Any:
    """Parse a JSON role override, or warn and return ``_UNSET``."""
    expected = dict if field_type is dict else list
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = _UNSET
    if isinstance(parsed, expected):
        return parsed
    logger.warning(
        "Environment variable %s=%r is not a valid JSON %s, using default %r",
        env_name,
        raw,
        "object" if expected is dict else "array",
        _UNSET,
    )
    return _UNSET


def _resolve_optional_type(field_type: Any) -> Any:
    """Return the concrete type for Optional/Union annotations."""
    origin = get_origin(field_type)
    if origin in (list, dict, tuple):
        return field_type

    args = get_args(field_type)
    if args:
        non_none_args = [arg for arg in args if arg is not type(None)]
        if len(non_none_args) == 1:
            return non_none_args[0]
    return field_type


def _bool_or_literal_choices(field_type: Any) -> tuple[str, ...] | None:
    """Named string values of a ``Union[bool, Literal["a", "b"]]`` annotation.

    Some provider options are a boolean that additionally accepts a few named
    levels -- Ollama's ``think`` is on/off *or* ``low``/``medium``/``high``.
    Returns the literal spellings for such an annotation and ``None`` for
    everything else, so the parsers below stay generic instead of special-casing
    one field. Written with ``typing.Union`` on purpose: ``bool | Literal[...]``
    builds a ``types.UnionType`` whose ``get_origin`` is not ``Union``, and this
    detection would silently miss it.
    """
    if get_origin(field_type) is not Union:
        return None
    args = get_args(field_type)
    literals = [arg for arg in args if get_origin(arg) is Literal]
    if len(args) != 2 or len(literals) != 1 or bool not in args:
        return None
    choices = get_args(literals[0])
    if not all(isinstance(choice, str) for choice in choices):
        return None
    return choices


def _make_bool_or_literal_parser(choices: tuple[str, ...], env_name: str):
    """Build the value parser for a :func:`_bool_or_literal_choices` field.

    Unrecognized input raises instead of falling back. A plain bool option can
    afford "not true means false", but here a typo (``hgih`` for ``high``) would
    otherwise be silently downgraded to *off* -- turning a feature the user
    asked to dial up into one they turned off, with nothing in the logs. That
    also deliberately differs from the list/dict branches of ``add_args``, which
    treat unparseable env values as unset: raising surfaces the mistake while
    the server is still starting.
    """

    def parse(value):
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in _BOOL_TRUE_WORDS:
            return True
        if text in _BOOL_FALSE_WORDS:
            return False
        if text in choices:
            return text
        raise argparse.ArgumentTypeError(
            f"{env_name}={value!r} is not valid: expected a boolean "
            f"({'/'.join(_BOOL_TRUE_WORDS[:2])}/{'/'.join(_BOOL_FALSE_WORDS[:2])}) "
            f"or one of {', '.join(choices)}"
        )

    return parse


# =============================================================================
# BindingOptions Base Class
# =============================================================================
#
# The BindingOptions class serves as the foundation for all LLM provider bindings
# in LightRAG. It provides a standardized framework for:
#
# 1. Configuration Management:
#    - Defines how each LLM provider's configuration parameters are structured
#    - Handles default values and type information for each parameter
#    - Maps configuration options to command-line arguments and environment variables
#
# 2. Environment Integration:
#    - Automatically generates environment variable names from binding parameters
#    - Provides methods to create sample .env files for easy configuration
#    - Supports configuration via environment variables with fallback to defaults
#
# 3. Command-Line Interface:
#    - Dynamically generates command-line arguments for all registered bindings
#    - Maintains consistent naming conventions across different LLM providers
#    - Provides help text and type validation for each configuration option
#
# 4. Extensibility:
#    - Uses class introspection to automatically discover all binding subclasses
#    - Requires minimal boilerplate code when adding new LLM provider bindings
#    - Maintains separation of concerns between different provider configurations
#
# This design pattern ensures that adding support for a new LLM provider requires
# only defining the provider-specific parameters and help text, while the base
# class handles all the common functionality for argument parsing, environment
# variable handling, and configuration management.
#
# Instances of a derived class of BindingOptions can be used to store multiple
# runtime configurations of options for a single LLM provider. using the
# asdict() method to convert the options to a dictionary.
#
# =============================================================================
@dataclass
class BindingOptions:
    """Base class for binding options."""

    # mandatory name of binding
    _binding_name: ClassVar[str]

    # optional help message for each option
    _help: ClassVar[dict[str, str]]

    @staticmethod
    def _all_class_vars(klass: type, include_inherited=True) -> dict[str, Any]:
        """Print class variables, optionally including inherited ones"""
        if include_inherited:
            # Get all class variables from MRO
            vars_dict = {}
            for base in reversed(klass.__mro__[:-1]):  # Exclude 'object'
                vars_dict.update(
                    {
                        k: v
                        for k, v in base.__dict__.items()
                        if (
                            not k.startswith("_")
                            and not callable(v)
                            and not isinstance(v, classmethod)
                        )
                    }
                )
        else:
            # Only direct class variables
            vars_dict = {
                k: v
                for k, v in klass.__dict__.items()
                if (
                    not k.startswith("_")
                    and not callable(v)
                    and not isinstance(v, classmethod)
                )
            }

        return vars_dict

    @classmethod
    def add_args(cls, parser: ArgumentParser):
        group = parser.add_argument_group(f"{cls._binding_name} binding options")
        for arg_item in cls.args_env_name_type_value():
            # Handle JSON parsing for list types (use equality/get_origin, not
            # `is`, because typing._tp_cache cleanup breaks GenericAlias identity)
            if arg_item["type"] == List[str] or get_origin(arg_item["type"]) is list:

                def json_list_parser(value):
                    try:
                        parsed = json.loads(value)
                        if not isinstance(parsed, list):
                            raise argparse.ArgumentTypeError(
                                f"Expected JSON array, got {type(parsed).__name__}"
                            )
                        return parsed
                    except json.JSONDecodeError as e:
                        raise argparse.ArgumentTypeError(f"Invalid JSON: {e}")

                # Get environment variable with JSON parsing
                env_value = get_env_value(f"{arg_item['env_name']}", argparse.SUPPRESS)
                if env_value is not argparse.SUPPRESS:
                    try:
                        env_value = json_list_parser(env_value)
                    except argparse.ArgumentTypeError:
                        env_value = argparse.SUPPRESS

                group.add_argument(
                    f"--{arg_item['argname']}",
                    type=json_list_parser,
                    default=env_value,
                    help=arg_item["help"],
                )
            # Handle JSON parsing for dict types
            elif arg_item["type"] is dict:

                def json_dict_parser(value):
                    try:
                        parsed = json.loads(value)
                        if not isinstance(parsed, dict):
                            raise argparse.ArgumentTypeError(
                                f"Expected JSON object, got {type(parsed).__name__}"
                            )
                        return parsed
                    except json.JSONDecodeError as e:
                        raise argparse.ArgumentTypeError(f"Invalid JSON: {e}")

                # Get environment variable with JSON parsing
                env_value = get_env_value(f"{arg_item['env_name']}", argparse.SUPPRESS)
                if env_value is not argparse.SUPPRESS:
                    try:
                        env_value = json_dict_parser(env_value)
                    except argparse.ArgumentTypeError:
                        env_value = argparse.SUPPRESS

                group.add_argument(
                    f"--{arg_item['argname']}",
                    type=json_dict_parser,
                    default=env_value,
                    help=arg_item["help"],
                )
            # Handle booleans that also accept a few named levels (Ollama's
            # think). Checked before the plain-bool branch: the annotation is a
            # Union, so `is bool` would miss it and argparse would be handed the
            # Union itself as a value converter.
            elif bool_literal_choices := _bool_or_literal_choices(arg_item["type"]):
                bool_or_literal_parser = _make_bool_or_literal_parser(
                    bool_literal_choices, arg_item["env_name"]
                )
                # get_env_value with no value_type hands back the raw string;
                # the parser owns every conversion, including the raise on
                # garbage -- which propagates out of parse_args() by design.
                env_value = get_env_value(f"{arg_item['env_name']}", argparse.SUPPRESS)
                if env_value is not argparse.SUPPRESS:
                    env_value = bool_or_literal_parser(env_value)

                group.add_argument(
                    f"--{arg_item['argname']}",
                    type=bool_or_literal_parser,
                    default=env_value,
                    help=arg_item["help"],
                )
            # Handle boolean types specially to avoid argparse bool() constructor issues
            elif arg_item["type"] is bool:

                def bool_parser(value, _env_name=arg_item["env_name"]):
                    """Parse a CLI boolean; an unrecognized spelling is an error."""
                    if isinstance(value, bool):
                        return value
                    if isinstance(value, str):
                        text = value.strip().lower()
                        if text in _BOOL_TRUE_WORDS:
                            return True
                        if text in _BOOL_FALSE_WORDS:
                            return False
                        raise argparse.ArgumentTypeError(
                            f"{value!r} is not a valid boolean for "
                            f"{_env_name}: expected true/false"
                        )
                    return bool(value)

                # Get environment variable with proper type conversion. _UNSET
                # rather than argparse.SUPPRESS is the fallback so the typo
                # warning names it readably instead of printing "==SUPPRESS==".
                env_value = get_env_value(f"{arg_item['env_name']}", _UNSET, bool)
                if env_value is _UNSET:
                    env_value = argparse.SUPPRESS

                group.add_argument(
                    f"--{arg_item['argname']}",
                    type=bool_parser,
                    default=env_value,
                    help=arg_item["help"],
                )
            else:
                resolved_type = arg_item["type"]
                if resolved_type is not None:
                    resolved_type = _resolve_optional_type(resolved_type)

                # Convert numbers here rather than leave the raw string for
                # argparse: argparse converts a string default with `type` and
                # exits on failure, so a blank OPENAI_LLM_TEMPERATURE= stopped
                # the server. get_env_value keeps the binding default instead,
                # quietly for a blank value and with a warning for a typo or a
                # non-finite float (nan/inf). A blank string option (KEY= in
                # .env/Compose) stays unset the same way; non-blank is verbatim.
                env_type = resolved_type if resolved_type in (int, float) else str
                env_value = get_env_value(f"{arg_item['env_name']}", _UNSET, env_type)
                if env_value is _UNSET or (
                    resolved_type is str and not env_value.strip()
                ):
                    env_value = argparse.SUPPRESS
                group.add_argument(
                    f"--{arg_item['argname']}",
                    type=resolved_type,
                    default=env_value,
                    help=arg_item["help"],
                )

    @classmethod
    def args_env_name_type_value(cls):
        import dataclasses

        args_prefix = f"{cls._binding_name}".replace("_", "-")
        env_var_prefix = f"{cls._binding_name}_".upper()
        help = cls._help

        # Check if this is a dataclass and use dataclass fields
        if dataclasses.is_dataclass(cls):
            for field in dataclasses.fields(cls):
                # Skip private fields
                if field.name.startswith("_"):
                    continue

                # Get default value
                if field.default is not dataclasses.MISSING:
                    default_value = field.default
                elif field.default_factory is not dataclasses.MISSING:
                    default_value = field.default_factory()
                else:
                    default_value = None

                argdef = {
                    "argname": f"{args_prefix}-{field.name}",
                    "env_name": f"{env_var_prefix}{field.name.upper()}",
                    "type": _resolve_optional_type(field.type),
                    "default": default_value,
                    "help": f"{cls._binding_name} -- " + help.get(field.name, ""),
                }

                yield argdef
        else:
            # Fallback to old method for non-dataclass classes
            class_vars = {
                key: value
                for key, value in cls._all_class_vars(cls).items()
                if not callable(value) and not key.startswith("_")
            }

            # Get type hints to properly detect List[str] types
            type_hints = {}
            for base in cls.__mro__:
                if hasattr(base, "__annotations__"):
                    type_hints.update(base.__annotations__)

            for class_var in class_vars:
                # Use type hint if available, otherwise fall back to type of value
                var_type = type_hints.get(class_var, type(class_vars[class_var]))

                argdef = {
                    "argname": f"{args_prefix}-{class_var}",
                    "env_name": f"{env_var_prefix}{class_var.upper()}",
                    "type": var_type,
                    "default": class_vars[class_var],
                    "help": f"{cls._binding_name} -- " + help.get(class_var, ""),
                }

                yield argdef

    @classmethod
    def generate_dot_env_sample(cls):
        """
        Generate a sample .env file for all LightRAG binding options.

        This method creates a .env file that includes all the binding options
        defined by the subclasses of BindingOptions. It uses the args_env_name_type_value()
        method to get the list of all options and their default values.

        Returns:
            str: A string containing the contents of the sample .env file.
        """
        from io import StringIO

        sample_top = (
            "#" * 80
            + "\n"
            + (
                "# Autogenerated .env entries list for LightRAG binding options\n"
                "#\n"
                "# To generate run:\n"
                "# $ python -m lightrag.llm.binding_options\n"
            )
            + "#" * 80
            + "\n"
        )

        sample_bottom = (
            ("#\n# End of .env entries for LightRAG binding options\n")
            + "#" * 80
            + "\n"
        )

        sample_stream = StringIO()
        sample_stream.write(sample_top)
        for klass in cls.__subclasses__():
            for arg_item in klass.args_env_name_type_value():
                if arg_item["help"]:
                    sample_stream.write(f"# {arg_item['help']}\n")

                # Handle JSON formatting for list and dict types
                if (
                    arg_item["type"] == List[str]
                    or get_origin(arg_item["type"]) is list
                    or arg_item["type"] is dict
                ):
                    default_value = json.dumps(arg_item["default"])
                else:
                    default_value = arg_item["default"]

                sample_stream.write(f"# {arg_item['env_name']}={default_value}\n\n")

        sample_stream.write(sample_bottom)
        return sample_stream.getvalue()

    @classmethod
    def options_dict(cls, args: Namespace) -> dict[str, Any]:
        """
        Extract options dictionary for a specific binding from parsed arguments.

        This method filters the parsed command-line arguments to return only those
        that belong to the specific binding class. It removes the binding prefix
        from argument names to create a clean options dictionary.

        Args:
            args (Namespace): Parsed command-line arguments containing all binding options

        Returns:
            dict[str, Any]: Dictionary mapping option names (without prefix) to their values

        Example:
            If args contains {'ollama_num_ctx': 512, 'other_option': 'value'}
            and this is called on OllamaOptions, it returns {'num_ctx': 512}
        """
        prefix = cls._binding_name + "_"
        skipchars = len(prefix)
        options = {
            key[skipchars:]: value
            for key, value in vars(args).items()
            if key.startswith(prefix)
        }

        return options

    @classmethod
    def options_dict_for_role(
        cls, args: Namespace, role: str, is_cross_provider: bool = False
    ) -> dict[str, Any]:
        """
        Extract role-specific provider options with proper inheritance.

        Same provider:
        - inherit the base binding options from parsed args
        - overlay any role-specific environment variable overrides

        Cross provider:
        - start from empty provider options
        - overlay any role-specific environment variable overrides

        Role env vars follow the pattern:
        `{ROLE}_{BINDING_PREFIX}_{FIELD}`
        e.g. `EXTRACT_OPENAI_LLM_TEMPERATURE`
        """
        import os

        if is_cross_provider:
            base: dict[str, Any] = {}
        else:
            base = cls.options_dict(args)

        role_upper = role.upper()
        env_prefix = cls._binding_name.upper() + "_"

        for arg_item in cls.args_env_name_type_value():
            original_env = arg_item["env_name"]
            role_env = f"{role_upper}_{original_env}"
            field_name = original_env[len(env_prefix) :].lower()

            env_raw = os.getenv(role_env)
            if env_raw is None:
                continue

            field_type = _resolve_optional_type(arg_item["type"])

            # A typed value that does not parse must never reach the provider
            # payload as its raw string, where it would fail at request time
            # far from the config. A bool-or-literal option raises (as its CLI
            # flag does); every other typed option warns and stays unset, so
            # the base option or the provider default applies.
            literal_choices = _bool_or_literal_choices(field_type)
            if literal_choices is not None:
                base[field_name] = _make_bool_or_literal_parser(
                    literal_choices, role_env
                )(env_raw)
                continue

            if field_type in (bool, int, float):
                parsed = get_env_value(role_env, _UNSET, field_type)
            elif field_type in (list, List[str], dict):
                parsed = _parse_role_json(role_env, env_raw, field_type)
            elif field_type is str:
                parsed = env_raw if env_raw.strip() else _UNSET
            else:
                parsed = env_raw
            if parsed is not _UNSET:
                base[field_name] = parsed

        return base

    def asdict(self) -> dict[str, Any]:
        """
        Convert an instance of binding options to a dictionary.

        This method uses dataclasses.asdict() to convert the dataclass instance
        into a dictionary representation, including all its fields and values.

        Returns:
            dict[str, Any]: Dictionary representation of the binding options instance
        """
        return asdict(self)


# =============================================================================
# Binding Options for Ollama
# =============================================================================
#
# Ollama binding options provide configuration for the Ollama local LLM server.
# These options control model behavior, sampling parameters, hardware utilization,
# and performance settings. The parameters are based on Ollama's API specification
# and provide fine-grained control over model inference and generation.
#
# The _OllamaOptionsMixin defines the complete set of available options, while
# OllamaEmbeddingOptions and OllamaLLMOptions provide specialized configurations
# for embedding and language model tasks respectively.
# =============================================================================
@dataclass
class _OllamaOptionsMixin:
    """Options for Ollama bindings."""

    # Core context and generation parameters
    num_ctx: int = 32768  # Context window size (number of tokens)
    num_predict: int = 128  # Maximum number of tokens to predict
    num_keep: int = 0  # Number of tokens to keep from the initial prompt
    seed: int = -1  # Random seed for generation (-1 for random)

    # Sampling parameters
    temperature: float = DEFAULT_TEMPERATURE  # Controls randomness (0.0-2.0)
    top_k: int = 40  # Top-k sampling parameter
    top_p: float = 0.9  # Top-p (nucleus) sampling parameter
    tfs_z: float = 1.0  # Tail free sampling parameter
    typical_p: float = 1.0  # Typical probability mass
    min_p: float = 0.0  # Minimum probability threshold

    # Repetition control
    repeat_last_n: int = 64  # Number of tokens to consider for repetition penalty
    repeat_penalty: float = 1.1  # Penalty for repetition
    presence_penalty: float = 0.0  # Penalty for token presence
    frequency_penalty: float = 0.0  # Penalty for token frequency

    # Mirostat sampling
    mirostat: int = (
        # Mirostat sampling algorithm (0=disabled, 1=Mirostat 1.0, 2=Mirostat 2.0)
        0
    )
    mirostat_tau: float = 5.0  # Mirostat target entropy
    mirostat_eta: float = 0.1  # Mirostat learning rate

    # Hardware and performance parameters
    numa: bool = False  # Enable NUMA optimization
    num_batch: int = 512  # Batch size for processing
    num_gpu: int = -1  # Number of GPUs to use (-1 for auto)
    main_gpu: int = 0  # Main GPU index
    low_vram: bool = False  # Optimize for low VRAM
    num_thread: int = 0  # Number of CPU threads (0 for auto)

    # Memory and model parameters
    f16_kv: bool = True  # Use half-precision for key/value cache
    logits_all: bool = False  # Return logits for all tokens
    vocab_only: bool = False  # Only load vocabulary
    use_mmap: bool = True  # Use memory mapping for model files
    use_mlock: bool = False  # Lock model in memory
    embedding_only: bool = False  # Only use for embeddings

    # Output control
    penalize_newline: bool = True  # Penalize newline tokens
    stop: List[str] = field(default_factory=list)  # Stop sequences

    # optional help strings
    _help: ClassVar[dict[str, str]] = {
        "num_ctx": "Context window size (number of tokens)",
        "num_predict": "Maximum number of tokens to predict",
        "num_keep": "Number of tokens to keep from the initial prompt",
        "seed": "Random seed for generation (-1 for random)",
        "temperature": "Controls randomness (0.0-2.0, higher = more creative)",
        "top_k": "Top-k sampling parameter (0 = disabled)",
        "top_p": "Top-p (nucleus) sampling parameter (0.0-1.0)",
        "tfs_z": "Tail free sampling parameter (1.0 = disabled)",
        "typical_p": "Typical probability mass (1.0 = disabled)",
        "min_p": "Minimum probability threshold (0.0 = disabled)",
        "repeat_last_n": "Number of tokens to consider for repetition penalty",
        "repeat_penalty": "Penalty for repetition (1.0 = no penalty)",
        "presence_penalty": "Penalty for token presence (-2.0 to 2.0)",
        "frequency_penalty": "Penalty for token frequency (-2.0 to 2.0)",
        "mirostat": "Mirostat sampling algorithm (0=disabled, 1=Mirostat 1.0, 2=Mirostat 2.0)",
        "mirostat_tau": "Mirostat target entropy",
        "mirostat_eta": "Mirostat learning rate",
        "numa": "Enable NUMA optimization",
        "num_batch": "Batch size for processing",
        "num_gpu": "Number of GPUs to use (-1 for auto)",
        "main_gpu": "Main GPU index",
        "low_vram": "Optimize for low VRAM",
        "num_thread": "Number of CPU threads (0 for auto)",
        "f16_kv": "Use half-precision for key/value cache",
        "logits_all": "Return logits for all tokens",
        "vocab_only": "Only load vocabulary",
        "use_mmap": "Use memory mapping for model files",
        "use_mlock": "Lock model in memory",
        "embedding_only": "Only use for embeddings",
        "penalize_newline": "Penalize newline tokens",
        "stop": 'Stop sequences (JSON array of strings, e.g., \'["</s>", "\\n\\n"]\')',
        "think": (
            "Enable the model's extended-thinking/reasoning trace (LLM only, ignored "
            "for embeddings). true/false or a reasoning level (low/medium/high, needs "
            "an Ollama server that supports levels). Leave unset to follow the "
            "model's own default -- setting true for a model without thinking support "
            "makes Ollama reject the request"
        ),
    }


@dataclass
class OllamaEmbeddingOptions(_OllamaOptionsMixin, BindingOptions):
    """Options for Ollama embeddings with specialized configuration for embedding tasks."""

    # mandatory name of binding
    _binding_name: ClassVar[str] = "ollama_embedding"


@dataclass
class OllamaLLMOptions(_OllamaOptionsMixin, BindingOptions):
    """Options for Ollama LLM with specialized configuration for LLM tasks."""

    # Whether the model may emit a hidden reasoning trace before its answer.
    # Only meaningful for LLM calls, not embeddings, hence living here rather
    # than on _OllamaOptionsMixin. Defaults to True (matching each model's
    # own default) for every role, including extraction/keyword, and the
    # framework never overrides that default itself. A thinking-capable
    # model can exhaust its whole generation budget on hidden reasoning
    # before extraction ever emits structured output, but
    # disabling thinking isn't universally correct either -- it measurably
    # hurts extraction quality on some smaller models. That's a judgment
    # call about a specific model, which the person running it is better
    # placed to make than this library: set EXTRACT_OLLAMA_LLM_THINK=false
    # / KEYWORD_OLLAMA_LLM_THINK=false (or OLLAMA_LLM_THINK=false globally)
    # if your model needs it.
    #
    # The True here is documentation, not a value that ships: every field is
    # argparse.SUPPRESS-defaulted, so an unconfigured think stays absent from
    # the options dict and out of the request body entirely, leaving Ollama to
    # apply its own default (which, for a thinking-capable model, is exactly
    # this True). Beyond on/off, Ollama accepts named reasoning levels, hence
    # the Union -- spelled with typing.Union because `bool | Literal[...]` is a
    # types.UnionType that _bool_or_literal_choices does not recognize.
    think: Union[bool, Literal["low", "medium", "high"]] = True

    # mandatory name of binding
    _binding_name: ClassVar[str] = "ollama_llm"


# =============================================================================
# Binding Options for Gemini
# =============================================================================
@dataclass
class GeminiLLMOptions(BindingOptions):
    """Options for Google Gemini models."""

    _binding_name: ClassVar[str] = "gemini_llm"

    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = 0.95
    top_k: int = 40
    max_output_tokens: int | None = None
    candidate_count: int = 1
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    stop_sequences: List[str] = field(default_factory=list)
    seed: int | None = None
    thinking_config: dict | None = None
    safety_settings: dict | None = None

    _help: ClassVar[dict[str, str]] = {
        "temperature": "Controls randomness (0.0-2.0, higher = more creative)",
        "top_p": "Nucleus sampling parameter (0.0-1.0)",
        "top_k": "Limits sampling to the top K tokens (1 disables the limit)",
        "max_output_tokens": "Maximum tokens generated in the response",
        "candidate_count": "Number of candidates returned per request",
        "presence_penalty": "Penalty for token presence (-2.0 to 2.0)",
        "frequency_penalty": "Penalty for token frequency (-2.0 to 2.0)",
        "stop_sequences": "Stop sequences (JSON array of strings, e.g., '[\"END\"]')",
        "seed": "Random seed for reproducible generation (leave empty for random)",
        "thinking_config": "Thinking configuration (JSON dict, e.g., '{\"thinking_budget\": 1024}' or '{\"include_thoughts\": true}')",
        "safety_settings": 'Safety settings as a JSON object mapping category to threshold (e.g., \'{"HARM_CATEGORY_HARASSMENT": "BLOCK_NONE"}\')',
    }


@dataclass
class GeminiEmbeddingOptions(BindingOptions):
    """Options for Google Gemini embedding models."""

    _binding_name: ClassVar[str] = "gemini_embedding"

    task_type: str | None = None

    _help: ClassVar[dict[str, str]] = {
        "task_type": "Task type for embedding optimization. If not specified, automatically determined from context (RETRIEVAL_QUERY for queries, RETRIEVAL_DOCUMENT for documents). Supported types: RETRIEVAL_DOCUMENT, RETRIEVAL_QUERY, SEMANTIC_SIMILARITY, CLASSIFICATION, CLUSTERING, CODE_RETRIEVAL_QUERY, QUESTION_ANSWERING, FACT_VERIFICATION",
    }


# =============================================================================
# Binding Options for OpenAI
# =============================================================================
#
# OpenAI binding options provide configuration for OpenAI's API and Azure OpenAI.
# These options control model behavior, sampling parameters, and generation settings.
# The parameters are based on OpenAI's API specification and provide fine-grained
# control over model inference and generation.
#
# =============================================================================
@dataclass
class OpenAILLMOptions(BindingOptions):
    """Options for OpenAI LLM with configuration for OpenAI and Azure OpenAI API calls."""

    # mandatory name of binding
    _binding_name: ClassVar[str] = "openai_llm"

    # Sampling and generation parameters
    frequency_penalty: float = 0.0  # Penalty for token frequency (-2.0 to 2.0)
    max_completion_tokens: int = None  # Maximum number of tokens to generate
    presence_penalty: float = 0.0  # Penalty for token presence (-2.0 to 2.0)
    reasoning_effort: str = "medium"  # Accepted values depend on the model
    safety_identifier: str = ""  # Safety identifier for content filtering
    service_tier: str = ""  # Service tier for API usage
    stop: List[str] = field(default_factory=list)  # Stop sequences
    temperature: float = DEFAULT_TEMPERATURE  # Controls randomness (0.0 to 2.0)
    top_p: float = 1.0  # Nucleus sampling parameter (0.0 to 1.0)
    max_tokens: int = None  # Maximum number of tokens to generate(deprecated, use max_completion_tokens instead)
    extra_body: dict = None  # Extra body parameters for OpenRouter of vLLM

    # Help descriptions
    _help: ClassVar[dict[str, str]] = {
        "frequency_penalty": "Penalty for token frequency (-2.0 to 2.0, positive values discourage repetition)",
        "max_completion_tokens": "Maximum number of tokens to generate (optional, leave empty for model default)",
        "presence_penalty": "Penalty for token presence (-2.0 to 2.0, positive values encourage new topics)",
        "reasoning_effort": "Reasoning effort for reasoning models (e.g. none, low, medium, high); accepted values depend on the model",
        "safety_identifier": "Safety identifier for content filtering (optional)",
        "service_tier": "Service tier for API usage (optional)",
        "stop": 'Stop sequences (JSON array of strings, e.g., \'["</s>", "\\n\\n"]\')',
        "temperature": "Controls randomness (0.0-2.0, higher = more creative)",
        "top_p": "Nucleus sampling parameter (0.0-1.0, lower = more focused)",
        "max_tokens": "Maximum number of tokens to generate (deprecated, use max_completion_tokens instead)",
        "extra_body": 'Extra body parameters for OpenRouter of vLLM (JSON dict, e.g., \'"reasoning": {"reasoning": {"enabled": false}}\')',
    }


# =============================================================================
# Binding Options for OpenAI Responses API
# =============================================================================
#
# Deliberately a separate namespace from ``openai_llm``: the Responses API
# spells several parameters differently (``max_output_tokens`` rather than
# ``max_completion_tokens``, a nested ``reasoning`` object rather than a flat
# ``reasoning_effort``) and does not accept others at all. Sharing the
# ``OPENAI_LLM_*`` namespace would let Chat Completions settings leak into the
# Responses driver, where they are either wrong or rejected.
# =============================================================================
@dataclass
class OpenAIResponsesLLMOptions(BindingOptions):
    """Options for the OpenAI Responses API (``/v1/responses``)."""

    # mandatory name of binding
    _binding_name: ClassVar[str] = "openai_responses_llm"

    # Sampling and generation parameters
    max_output_tokens: int = None  # Maximum number of output tokens to generate
    reasoning_effort: str = ""  # Accepted values depend on the model
    reasoning_summary: str = ""  # Reasoning summary detail (auto, concise, detailed)
    service_tier: str = ""  # Service tier for API usage
    store: bool = False  # Server-side retention; the driver sends false unless set
    temperature: float = DEFAULT_TEMPERATURE  # Controls randomness (0.0 to 2.0)
    top_p: float = 1.0  # Nucleus sampling parameter (0.0 to 1.0)
    truncation: str = ""  # Context-overflow strategy (auto, disabled)
    extra_body: dict = None  # Extra body parameters for compatible gateways

    # Help descriptions
    _help: ClassVar[dict[str, str]] = {
        "max_output_tokens": "Maximum number of output tokens to generate (optional, leave empty for model default)",
        "reasoning_effort": "Reasoning effort for reasoning models (e.g. none, low, medium, high; accepted values depend on the model); sent as reasoning.effort",
        "reasoning_summary": "Request reasoning summaries (auto, concise, detailed) so enable_cot calls can emit <think> content; sent as reasoning.summary. Leave empty for models without reasoning",
        "service_tier": "Service tier for API usage (optional)",
        "store": "Whether OpenAI retains the response server-side for later retrieval (default false; the API's own default is true)",
        "temperature": "Controls randomness (0.0-2.0, higher = more creative)",
        "top_p": "Nucleus sampling parameter (0.0-1.0, lower = more focused)",
        "truncation": "Context-overflow strategy (auto, disabled)",
        "extra_body": 'Extra body parameters for OpenAI-compatible gateways (JSON dict, e.g., \'{"foo": "bar"}\')',
    }


# =============================================================================
# Binding Options for Anthropic Messages API
# =============================================================================
#
# These map onto the parameters ``anthropic_complete_if_cache`` forwards to
# ``AsyncAnthropic.messages.create``. Unset fields stay out of the request:
# newer Claude models reject a request carrying both ``temperature`` and
# ``top_p``, and ``max_tokens`` is required by the driver (it defaults to 8192
# when no option is set).
# =============================================================================
@dataclass
class AnthropicLLMOptions(BindingOptions):
    """Options for the Anthropic Messages API."""

    _binding_name: ClassVar[str] = "anthropic_llm"

    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int | None = None
    top_p: float | None = None
    top_k: int | None = None
    stop_sequences: List[str] = field(default_factory=list)
    cache_system_prompt: bool = False

    _help: ClassVar[dict[str, str]] = {
        "temperature": "Controls randomness (0.0-1.0; leave top_p unset when this is set)",
        "max_tokens": "Maximum tokens generated in the response (leave empty for the binding's 8192 default)",
        "top_p": "Nucleus sampling parameter (0.0-1.0); leave unset when temperature is set, newer Claude models reject both",
        "top_k": "Top-k sampling parameter (leave empty for the provider default; only Anthropic-compatible gateways accept it)",
        "stop_sequences": "Stop sequences (JSON array of strings, e.g., '[\"</s>\"]')",
        "cache_system_prompt": "Put an ephemeral cache_control breakpoint on the system prompt (Anthropic prompt caching). Enable it for the extract role only via EXTRACT_ANTHROPIC_LLM_CACHE_SYSTEM_PROMPT=true",
    }


# =============================================================================
# Binding Options for AWS Bedrock
# =============================================================================
#
# Bedrock binding options map to the subset of the Bedrock Converse API
# inferenceConfig that LightRAG's bedrock driver actually forwards. See
# ``lightrag/llm/bedrock.py`` for the whitelist — any field added here that is
# not in that whitelist will be silently dropped by the driver.
# =============================================================================
@dataclass
class BedrockLLMOptions(BindingOptions):
    """Options for AWS Bedrock LLM (Converse API inferenceConfig)."""

    _binding_name: ClassVar[str] = "bedrock_llm"

    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int | None = None
    top_p: float = 1.0
    stop_sequences: List[str] = field(default_factory=list)
    extra_fields: dict = None  # Converse API additionalModelRequestFields
    cache_system_prompt: bool = False

    _help: ClassVar[dict[str, str]] = {
        "temperature": "Controls randomness (0.0-1.0 for most Bedrock models)",
        "max_tokens": "Maximum tokens generated in the response (leave empty for model default)",
        "top_p": "Nucleus sampling parameter (0.0-1.0)",
        "stop_sequences": "Stop sequences (JSON array of strings, e.g., '[\"</s>\"]')",
        "extra_fields": 'Model-specific request fields forwarded as Converse API additionalModelRequestFields (JSON dict, e.g., \'{"reasoning_config": {"type": "enabled"}}\')',
        "cache_system_prompt": "Put a Converse cachePoint after the system prompt (prompt caching). Set it for the extract role only (EXTRACT_BEDROCK_LLM_CACHE_SYSTEM_PROMPT) and only for a model that supports Bedrock prompt caching",
    }


# =============================================================================
# Main Section - For Testing and Sample Generation
# =============================================================================
#
# When run as a script, this module:
# 1. Generates and prints a sample .env file with all binding options
# 2. If "test" argument is provided, demonstrates argument parsing with Ollama binding
#
# Usage:
#   python -m lightrag.llm.binding_options           # Generate .env sample
#   python -m lightrag.llm.binding_options test      # Test argument parsing
#
# =============================================================================

if __name__ == "__main__":
    import sys
    import dotenv
    # from io import StringIO

    dotenv.load_dotenv(dotenv_path=".env", override=False)

    # env_strstream = StringIO(
    #     ("OLLAMA_LLM_TEMPERATURE=0.1\nOLLAMA_EMBEDDING_TEMPERATURE=0.2\n")
    # )
    # # Load environment variables from .env file
    # dotenv.load_dotenv(stream=env_strstream)

    if len(sys.argv) > 1 and sys.argv[1] == "test":
        # Add arguments for OllamaEmbeddingOptions, OllamaLLMOptions, and OpenAILLMOptions
        parser = ArgumentParser(description="Test binding options")
        OllamaEmbeddingOptions.add_args(parser)
        OllamaLLMOptions.add_args(parser)
        OpenAILLMOptions.add_args(parser)

        # Parse arguments test
        args = parser.parse_args(
            [
                "--ollama-embedding-num_ctx",
                "1024",
                "--ollama-llm-num_ctx",
                "2048",
                "--openai-llm-temperature",
                "0.7",
                "--openai-llm-max_completion_tokens",
                "1000",
                "--openai-llm-stop",
                '["</s>", "\\n\\n"]',
                "--openai-llm-reasoning",
                '{"effort": "high", "max_tokens": 2000, "exclude": false, "enabled": true}',
            ]
        )
        print("Final args for LLM and Embedding:")
        print(f"{args}\n")

        print("Ollama LLM options:")
        print(OllamaLLMOptions.options_dict(args))

        print("\nOllama Embedding options:")
        print(OllamaEmbeddingOptions.options_dict(args))

        print("\nOpenAI LLM options:")
        print(OpenAILLMOptions.options_dict(args))

        # Test creating OpenAI options instance
        openai_options = OpenAILLMOptions(
            temperature=0.8,
            max_completion_tokens=1500,
            frequency_penalty=0.1,
            presence_penalty=0.2,
            stop=["<|end|>", "\n\n"],
        )
        print("\nOpenAI LLM options instance:")
        print(openai_options.asdict())

        # Test creating OpenAI options instance with reasoning parameter
        openai_options_with_reasoning = OpenAILLMOptions(
            temperature=0.9,
            max_completion_tokens=2000,
            reasoning={
                "effort": "medium",
                "max_tokens": 1500,
                "exclude": True,
                "enabled": True,
            },
        )
        print("\nOpenAI LLM options instance with reasoning:")
        print(openai_options_with_reasoning.asdict())

        # Test dict parsing functionality
        print("\n" + "=" * 50)
        print("TESTING DICT PARSING FUNCTIONALITY")
        print("=" * 50)

        # Test valid JSON dict parsing
        test_parser = ArgumentParser(description="Test dict parsing")
        OpenAILLMOptions.add_args(test_parser)

        try:
            test_args = test_parser.parse_args(
                ["--openai-llm-reasoning", '{"effort": "low", "max_tokens": 1000}']
            )
            print("✓ Valid JSON dict parsing successful:")
            print(
                f"  Parsed reasoning: {OpenAILLMOptions.options_dict(test_args)['reasoning']}"
            )
        except Exception as e:
            print(f"✗ Valid JSON dict parsing failed: {e}")

        # Test invalid JSON dict parsing
        try:
            test_args = test_parser.parse_args(
                [
                    "--openai-llm-reasoning",
                    '{"effort": "low", "max_tokens": 1000',  # Missing closing brace
                ]
            )
            print("✗ Invalid JSON should have failed but didn't")
        except SystemExit:
            print("✓ Invalid JSON dict parsing correctly rejected")
        except Exception as e:
            print(f"✓ Invalid JSON dict parsing correctly rejected: {e}")

        # Test non-dict JSON parsing
        try:
            test_args = test_parser.parse_args(
                [
                    "--openai-llm-reasoning",
                    '["not", "a", "dict"]',  # Array instead of dict
                ]
            )
            print("✗ Non-dict JSON should have failed but didn't")
        except SystemExit:
            print("✓ Non-dict JSON parsing correctly rejected")
        except Exception as e:
            print(f"✓ Non-dict JSON parsing correctly rejected: {e}")

        print("\n" + "=" * 50)
        print("TESTING ENVIRONMENT VARIABLE SUPPORT")
        print("=" * 50)

        # Test environment variable support for dict
        import os

        os.environ["OPENAI_LLM_REASONING"] = (
            '{"effort": "high", "max_tokens": 3000, "exclude": false}'
        )

        env_parser = ArgumentParser(description="Test env var dict parsing")
        OpenAILLMOptions.add_args(env_parser)

        try:
            env_args = env_parser.parse_args(
                []
            )  # No command line args, should use env var
            reasoning_from_env = OpenAILLMOptions.options_dict(env_args).get(
                "reasoning"
            )
            if reasoning_from_env:
                print("✓ Environment variable dict parsing successful:")
                print(f"  Parsed reasoning from env: {reasoning_from_env}")
            else:
                print("✗ Environment variable dict parsing failed: No reasoning found")
        except Exception as e:
            print(f"✗ Environment variable dict parsing failed: {e}")
        finally:
            # Clean up environment variable
            if "OPENAI_LLM_REASONING" in os.environ:
                del os.environ["OPENAI_LLM_REASONING"]

    else:
        print(BindingOptions.generate_dot_env_sample())
