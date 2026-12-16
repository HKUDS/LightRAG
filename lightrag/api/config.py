"""
Configs for the LightRAG API.
"""

import os
import argparse
import logging
from dotenv import load_dotenv
from lightrag import ROLES
from lightrag.utils import get_env_value, logger, normalize_server_workspace
from lightrag.llm.binding_options import (
    BedrockLLMOptions,
    GeminiEmbeddingOptions,
    GeminiLLMOptions,
    OllamaEmbeddingOptions,
    OllamaLLMOptions,
    OpenAILLMOptions,
    OpenAIResponsesLLMOptions,
)
from lightrag.base import OllamaServerInfos

from lightrag.constants import (
    DEFAULT_WOKERS,
    DEFAULT_WORKING_DIR,
    DEFAULT_INPUT_DIR,
    DEFAULT_TIMEOUT,
    DEFAULT_TOP_K,
    DEFAULT_CHUNK_TOP_K,
    DEFAULT_MAX_ENTITY_TOKENS,
    DEFAULT_MAX_RELATION_TOKENS,
    DEFAULT_MAX_TOTAL_TOKENS,
    DEFAULT_COSINE_THRESHOLD,
    DEFAULT_RELATED_CHUNK_NUMBER,
    DEFAULT_MIN_RERANK_SCORE,
    DEFAULT_FORCE_LLM_SUMMARY_ON_MERGE,
    DEFAULT_MAX_ASYNC,
    DEFAULT_MAX_PARALLEL_INSERT,
    DEFAULT_PIPELINE_SCHEDULING_PAGE_SIZE,
    DEFAULT_PIPELINE_REQUIRE_STRICT_STORAGE_READS,
    DEFAULT_MAX_PENDING_DOCUMENTS,
    DEFAULT_MAX_REQUEST_BODY_BYTES,
    DEFAULT_MAX_TEXTS_PER_REQUEST,
    DEFAULT_SCAN_ENQUEUE_BATCH_SIZE,
    DEFAULT_SUMMARY_MAX_TOKENS,
    DEFAULT_SUMMARY_LENGTH_RECOMMENDED,
    DEFAULT_SUMMARY_CONTEXT_SIZE,
    DEFAULT_SUMMARY_LANGUAGE,
    DEFAULT_EMBEDDING_FUNC_MAX_ASYNC,
    DEFAULT_EMBEDDING_BATCH_NUM,
    DEFAULT_EMBEDDING_CHUNK_OVERLAP_TOKEN_SIZE,
    DEFAULT_OLLAMA_MODEL_NAME,
    DEFAULT_OLLAMA_MODEL_TAG,
    DEFAULT_RERANK_BINDING,
    DEFAULT_LLM_TIMEOUT,
    DEFAULT_EMBEDDING_TIMEOUT,
    DEFAULT_RERANK_TIMEOUT,
)

# use the .env that is inside the current folder
# allows to use different .env file for each lightrag instance
# the OS environment variables take precedence over the .env file
load_dotenv(dotenv_path=".env", override=False)


ollama_server_infos = OllamaServerInfos()
DEFAULT_TOKEN_SECRET = "lightrag-jwt-default-secret-key!"
NO_PREFIX_SENTINEL = "NO_PREFIX"
PROVIDER_ASYMMETRIC_EMBEDDING_BINDINGS = {"bedrock", "gemini", "jina", "voyageai"}
PREFIX_ASYMMETRIC_EMBEDDING_BINDINGS = {"azure_openai", "ollama", "openai"}


class DefaultRAGStorageConfig:
    KV_STORAGE = "JsonKVStorage"
    VECTOR_STORAGE = "NanoVectorDBStorage"
    GRAPH_STORAGE = "NetworkXStorage"
    DOC_STATUS_STORAGE = "JsonDocStatusStorage"


def get_default_host(binding_type: str, *, use_llm_host: bool = True) -> str:
    """Resolve a binding's endpoint, optionally applying the base host override."""
    defaults = {
        "ollama": "http://localhost:11434",
        "lollms": "http://localhost:9600",
        "azure_openai": os.getenv("AZURE_OPENAI_ENDPOINT", "https://api.openai.com/v1"),
        "openai": "https://api.openai.com/v1",
        "openai_responses": "https://api.openai.com/v1",
        # Let the SDK choose its regional endpoint unless explicitly overridden.
        "bedrock": "DEFAULT_BEDROCK_ENDPOINT",
        "gemini": "DEFAULT_GEMINI_ENDPOINT",
        "voyageai": "DEFAULT_VOYAGEAI_ENDPOINT",
        "jina": "https://api.jina.ai/v1/embeddings",
    }
    default_host = defaults.get(binding_type, "http://localhost:11434")
    # voyageai and jina are embedding-only, so LLM_BINDING_HOST never names
    # their endpoint.
    if use_llm_host and binding_type not in {"azure_openai", "voyageai", "jina"}:
        return os.getenv("LLM_BINDING_HOST", default_host)
    return default_host


def resolve_asymmetric_embedding_opt_in(
    *,
    binding: str,
    embedding_asymmetric: bool,
    embedding_asymmetric_configured: bool,
    query_prefix: str | None,
    document_prefix: str | None,
    query_prefix_configured: bool = False,
    document_prefix_configured: bool = False,
) -> bool:
    """Resolve whether query/document-aware embedding behavior should be enabled."""
    has_non_empty_prefix = bool(query_prefix or document_prefix)
    has_prefix_config = query_prefix_configured or document_prefix_configured

    if not embedding_asymmetric:
        if has_prefix_config:
            state = "false" if embedding_asymmetric_configured else "unset"
            logger.warning(
                f"EMBEDDING_ASYMMETRIC is {state}; "
                "EMBEDDING_QUERY_PREFIX and EMBEDDING_DOCUMENT_PREFIX will be ignored."
            )
        return False

    if binding in PROVIDER_ASYMMETRIC_EMBEDDING_BINDINGS:
        if has_prefix_config:
            logger.warning(
                f"{binding} embeddings use provider task parameters for asymmetric "
                "mode; EMBEDDING_QUERY_PREFIX and EMBEDDING_DOCUMENT_PREFIX will be ignored."
            )
        return True

    if binding in PREFIX_ASYMMETRIC_EMBEDDING_BINDINGS:
        if not query_prefix_configured or not document_prefix_configured:
            raise ValueError(
                f"EMBEDDING_ASYMMETRIC=true for {binding} embeddings requires both "
                "EMBEDDING_QUERY_PREFIX and EMBEDDING_DOCUMENT_PREFIX. Use "
                f"{NO_PREFIX_SENTINEL} for a side that should intentionally have no prefix."
            )

        if not has_non_empty_prefix:
            raise ValueError(
                "At least one of EMBEDDING_QUERY_PREFIX or EMBEDDING_DOCUMENT_PREFIX "
                f"must be non-empty. Use {NO_PREFIX_SENTINEL} only for the side that "
                "should intentionally have no prefix."
            )
        return True

    raise ValueError(
        f"EMBEDDING_ASYMMETRIC=true is not supported for {binding} embeddings."
    )


def get_embedding_prefix_config(env_key: str) -> tuple[str | None, bool]:
    """Read an embedding prefix and whether it was explicitly configured."""
    if env_key not in os.environ:
        return None, False

    value = os.environ[env_key]
    if value == "None":
        return None, False
    if value == NO_PREFIX_SENTINEL:
        return "", True
    if value == "":
        raise ValueError(
            f"{env_key} is empty. Use {NO_PREFIX_SENTINEL} to explicitly request "
            "no prefix, or remove the variable to leave it unconfigured."
        )
    return value, True


def validate_auth_configuration(args: argparse.Namespace) -> None:
    """Reject insecure JWT auth settings before the API starts."""
    auth_accounts = (getattr(args, "auth_accounts", "") or "").strip()
    token_secret = (getattr(args, "token_secret", "") or "").strip()

    if auth_accounts and (not token_secret or token_secret == DEFAULT_TOKEN_SECRET):
        raise ValueError(
            "TOKEN_SECRET must be explicitly set to a non-default value when AUTH_ACCOUNTS is configured."
        )


def validate_scan_batch_configuration(args: argparse.Namespace) -> None:
    """Reject a non-positive scan enqueue batch size (LR2 §8.2/§11).

    Unlike ``PIPELINE_SCHEDULING_PAGE_SIZE`` — where ``0`` legitimately means
    "one page holds everything" — there is no unbounded scan batch to fall back
    to: streaming discovery holds at most this many claimed files before it
    writes them, so ``0`` or a negative value would mean "never flush" (or flush
    on every file, depending on how it is read). Fail at startup instead of
    silently picking one of those readings.
    """
    if not hasattr(args, "scan_enqueue_batch_size"):
        # A programmatic caller may hand ``initialize_config`` a partial
        # namespace (the documented custom-configuration path); ``parse_args``
        # always sets this field, so an absent one is not an operator's
        # misconfiguration. The scan's reader falls back to the bounded default.
        return
    batch_size = args.scan_enqueue_batch_size
    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or batch_size <= 0
    ):
        raise ValueError(
            "SCAN_ENQUEUE_BATCH_SIZE must be a positive integer (it bounds how "
            f"many discovered files one scan batch holds); got {batch_size!r}"
        )


def validate_admission_configuration(args: argparse.Namespace) -> None:
    """Reject negative values for the three ingestion ceilings (LR2 §9.1/§11).

    ``0`` legitimately disables each of them, but a negative value would refuse
    every request — never what an operator meant, and a failure mode that only
    shows up on the first request.
    """
    if not hasattr(args, "max_pending_documents"):
        # Partial namespace from a programmatic caller — see
        # validate_scan_batch_configuration.
        return
    capacity = args.max_pending_documents
    if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 0:
        raise ValueError(
            "MAX_PENDING_DOCUMENTS must be an integer >= 0 (0 disables "
            f"admission control); got {capacity!r}"
        )
    if hasattr(args, "max_request_body_bytes"):
        body_limit = args.max_request_body_bytes
        if (
            not isinstance(body_limit, int)
            or isinstance(body_limit, bool)
            or body_limit < 0
        ):
            raise ValueError(
                "MAX_REQUEST_BODY_BYTES must be an integer >= 0 (0 disables the "
                f"body limit); got {body_limit!r}"
            )
    if hasattr(args, "max_texts_per_request"):
        texts_limit = args.max_texts_per_request
        if (
            not isinstance(texts_limit, int)
            or isinstance(texts_limit, bool)
            or texts_limit < 0
        ):
            raise ValueError(
                "MAX_TEXTS_PER_REQUEST must be an integer >= 0 (0 disables the "
                f"per-request text limit); got {texts_limit!r}"
            )


def _is_set(value: str | None) -> bool:
    return bool((value or "").strip())


def validate_bedrock_auth_configuration(args: argparse.Namespace) -> None:
    """Validate explicitly configured Bedrock credentials.

    When no explicit credentials or bearer token is provided, boto3 resolves
    credentials through its default provider chain, including web identity
    tokens used by Kubernetes IRSA.
    """

    def has_no_partial_explicit_credentials(prefix: str | None = None) -> bool:
        if prefix:
            role_access_key = getattr(args, f"{prefix}_aws_access_key_id", None)
            role_secret_key = getattr(args, f"{prefix}_aws_secret_access_key", None)
            if _is_set(role_access_key) or _is_set(role_secret_key):
                return _is_set(role_access_key) and _is_set(role_secret_key)

        access_key = getattr(args, "aws_access_key_id", None)
        secret_key = getattr(args, "aws_secret_access_key", None)
        return not (_is_set(access_key) or _is_set(secret_key)) or (
            _is_set(access_key) and _is_set(secret_key)
        )

    if getattr(args, "llm_binding", None) == "bedrock":
        if not has_no_partial_explicit_credentials():
            raise ValueError(
                "Bedrock LLM binding requires both AWS_ACCESS_KEY_ID and "
                "AWS_SECRET_ACCESS_KEY when either explicit credential is set."
            )
        if _is_set(getattr(args, "llm_binding_api_key", None)):
            logging.warning(
                "LLM_BINDING_API_KEY is set but ignored for Bedrock LLM binding. "
                "Use AWS credentials, the default AWS credential provider chain, or "
                "process-level AWS_BEARER_TOKEN_BEDROCK instead."
            )

    if getattr(args, "embedding_binding", None) == "bedrock":
        if not has_no_partial_explicit_credentials():
            raise ValueError(
                "Bedrock embedding binding requires both AWS_ACCESS_KEY_ID and "
                "AWS_SECRET_ACCESS_KEY when either explicit credential is set."
            )
        if _is_set(getattr(args, "embedding_binding_api_key", None)):
            logging.warning(
                "EMBEDDING_BINDING_API_KEY is set but ignored for Bedrock embedding binding. "
                "Use AWS credentials, the default AWS credential provider chain, or "
                "process-level AWS_BEARER_TOKEN_BEDROCK instead."
            )

    for spec in ROLES:
        role = spec.name
        if getattr(
            args, f"{role}_llm_binding", None
        ) == "bedrock" and not has_no_partial_explicit_credentials(role):
            raise ValueError(
                f"Bedrock role '{role}' requires both "
                f"{spec.env_prefix}_AWS_ACCESS_KEY_ID and "
                f"{spec.env_prefix}_AWS_SECRET_ACCESS_KEY when either explicit "
                "credential is set."
            )
        if getattr(
            args, f"{role}_llm_fallback_binding", None
        ) == "bedrock" and not has_no_partial_explicit_credentials(role):
            raise ValueError(
                f"Bedrock fallback for role '{role}' requires both "
                f"{spec.env_prefix}_AWS_ACCESS_KEY_ID and "
                f"{spec.env_prefix}_AWS_SECRET_ACCESS_KEY when either explicit "
                "credential is set."
            )


def normalize_binding_name(binding: str | None) -> str | None:
    """Normalize environment-provided binding aliases to canonical names."""
    if binding == "aws_bedrock":
        return "bedrock"
    return binding


def get_binding_env_value(env_key: str, default: str) -> str:
    """Read a binding env var and normalize legacy aliases."""
    return normalize_binding_name(get_env_value(env_key, default)) or default


def normalize_api_prefix(value: str | None) -> str:
    """Canonicalize an API prefix before handing it to FastAPI's ``root_path``.

    Strips surrounding whitespace, ensures a leading slash, drops a trailing
    slash, and treats empty/"/" as "no prefix". Raw CLI/env input like
    ``"site01"`` or ``"/site01/"`` would otherwise feed an invalid form to
    FastAPI and to the WebUI prefix injection.

    Lives here rather than beside its consumer in ``lightrag_server`` because
    more than one layer has to answer "is there actually a mount prefix?" --
    ``create_app`` and the startup security banner -- and they must answer it
    identically. Reading the raw value instead makes ``LIGHTRAG_API_PREFIX=/``
    look like a prefixed deployment when it is not.
    """
    if value is None:
        return ""
    value = value.strip()
    if not value or value == "/":
        return ""
    if not value.startswith("/"):
        value = "/" + value
    return value.rstrip("/")


def default_whitelist_paths(api_key: str | None) -> str:
    """``WHITELIST_PATHS`` when the operator has not set it.

    The Ollama-compatible ``/api/*`` routes follow ``LIGHTRAG_API_KEY``: exempt
    while no key is configured, protected by it once one is. The key, not
    ``AUTH_ACCOUNTS``, decides because it is the only credential an Ollama client
    can carry -- it cannot run the ``/login`` flow a JWT needs -- so requiring
    authentication there without a key would lock every Ollama client out.

    An explicit ``WHITELIST_PATHS`` always wins, ``/health,/api/*`` included,
    which is how an operator keeps the routes open next to a key.
    """
    return "/health" if api_key else "/health,/api/*"


def _read_llm_fallback_env(env_prefix: str) -> dict[str, str | None]:
    def read(suffix: str) -> str | None:
        value = get_env_value(f"{env_prefix}_{suffix}", None, special_none=True)
        if value is None or str(value).strip() == "":
            return None
        return value

    return {
        "binding": normalize_binding_name(read("BINDING")),
        "model": read("MODEL"),
        "host": read("BINDING_HOST"),
        "api_key": read("BINDING_API_KEY"),
    }


def _resolve_llm_fallback_config(
    raw: dict[str, str | None],
    *,
    env_prefix: str,
    scope: str,
    base_binding: str,
    base_api_key: str | None,
) -> tuple[str, str, str, str | None] | None:
    if not any(value is not None for value in raw.values()):
        return None

    model_key = f"{env_prefix}_MODEL"
    if not raw["model"]:
        raise SystemExit(
            f"{model_key} is required when {env_prefix}_* fallback variables "
            f"are set ({scope})."
        )

    binding = raw["binding"] or base_binding
    model = raw["model"]
    host_key = f"{env_prefix}_BINDING_HOST"
    host = raw["host"]
    if not host:
        host = get_default_host(binding, use_llm_host=False)
        if binding != base_binding:
            logger.warning(
                f"LLM fallback for {scope} ({binding}) has no {host_key}; "
                f"using the {binding} default host {host}, not LLM_BINDING_HOST"
            )

    apikey_key = f"{env_prefix}_BINDING_API_KEY"
    if binding == "bedrock":
        if raw["api_key"]:
            raise SystemExit(
                f"Bedrock LLM fallback for {scope} does not support "
                f"{apikey_key}; use role-specific SigV4 AWS_* variables or "
                "process-level AWS_BEARER_TOKEN_BEDROCK."
            )
        api_key = None
    else:
        api_key = raw["api_key"]
        if api_key is None and binding == base_binding:
            api_key = base_api_key
        if binding != base_binding and not api_key:
            raise SystemExit(
                f"Cross-provider error for {scope}: fallback "
                f"binding={binding} differs from base={base_binding}, but "
                f"required env vars are missing: {apikey_key}"
            )

    return binding, model, host, api_key


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """
    Parse command line arguments with environment variable fallback

    Returns:
        argparse.Namespace: Parsed arguments
    """

    parser = argparse.ArgumentParser(description="LightRAG API Server")

    parser.add_argument(
        "--custom-chunker",
        default=get_env_value("CUSTOM_CHUNKER", ""),
        help="Registered third-party chunker name (CUSTOM_CHUNKER); not a Python import path",
    )

    # Server configuration
    parser.add_argument(
        "--host",
        default=get_env_value("HOST", "0.0.0.0"),
        help="Server host (default: from env or 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=get_env_value("PORT", 9621, int),
        help="Server port (default: from env or 9621)",
    )

    # Directory configuration
    parser.add_argument(
        "--working-dir",
        default=get_env_value("WORKING_DIR", DEFAULT_WORKING_DIR),
        help=f"Working directory for RAG storage (default: from env or {DEFAULT_WORKING_DIR})",
    )
    parser.add_argument(
        "--input-dir",
        default=get_env_value("INPUT_DIR", DEFAULT_INPUT_DIR),
        help=f"Directory containing input documents (default: from env or {DEFAULT_INPUT_DIR})",
    )

    parser.add_argument(
        "--timeout",
        default=get_env_value("TIMEOUT", DEFAULT_TIMEOUT, int, special_none=True),
        type=int,
        help=(
            "Base of the Gunicorn worker timeout in integer seconds "
            "(worker timeout = value + 30; 0 does not disable it). "
            "Ignored by lightrag-server; LLM requests use LLM_TIMEOUT"
        ),
    )

    # RAG configuration
    parser.add_argument(
        "--max-async",
        type=int,
        default=get_env_value(
            "MAX_ASYNC_LLM", get_env_value("MAX_ASYNC", DEFAULT_MAX_ASYNC, int), int
        ),
        help=f"Maximum async operations (default: from env or {DEFAULT_MAX_ASYNC})",
    )
    parser.add_argument(
        "--summary-max-tokens",
        type=int,
        default=get_env_value("SUMMARY_MAX_TOKENS", DEFAULT_SUMMARY_MAX_TOKENS, int),
        help=f"Maximum token size for entity/relation summary(default: from env or {DEFAULT_SUMMARY_MAX_TOKENS})",
    )
    parser.add_argument(
        "--summary-context-size",
        type=int,
        default=get_env_value(
            "SUMMARY_CONTEXT_SIZE", DEFAULT_SUMMARY_CONTEXT_SIZE, int
        ),
        help=f"LLM Summary Context size (default: from env or {DEFAULT_SUMMARY_CONTEXT_SIZE})",
    )
    parser.add_argument(
        "--summary-length-recommended",
        type=int,
        default=get_env_value(
            "SUMMARY_LENGTH_RECOMMENDED", DEFAULT_SUMMARY_LENGTH_RECOMMENDED, int
        ),
        help=f"Recommended length of the LLM summary output (default: from env or {DEFAULT_SUMMARY_LENGTH_RECOMMENDED})",
    )

    # Logging configuration
    parser.add_argument(
        "--log-level",
        default=get_env_value("LOG_LEVEL", "INFO"),
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level (default: from env or INFO)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=get_env_value("VERBOSE", False, bool),
        help="Enable verbose debug output(only valid for DEBUG log-level)",
    )

    parser.add_argument(
        "--key",
        type=str,
        default=get_env_value("LIGHTRAG_API_KEY", None),
        help="API key for authentication. This protects lightrag server against unauthorized access",
    )

    # Optional https parameters
    parser.add_argument(
        "--ssl",
        action="store_true",
        default=get_env_value("SSL", False, bool),
        help="Enable HTTPS (default: from env or False)",
    )
    parser.add_argument(
        "--ssl-certfile",
        default=get_env_value("SSL_CERTFILE", None),
        help="Path to SSL certificate file (required if --ssl is enabled)",
    )
    parser.add_argument(
        "--ssl-keyfile",
        default=get_env_value("SSL_KEYFILE", None),
        help="Path to SSL private key file (required if --ssl is enabled)",
    )

    # Ollama model configuration
    parser.add_argument(
        "--simulated-model-name",
        type=str,
        default=get_env_value("OLLAMA_EMULATING_MODEL_NAME", DEFAULT_OLLAMA_MODEL_NAME),
        help="Name for the simulated Ollama model (default: from env or lightrag)",
    )

    parser.add_argument(
        "--simulated-model-tag",
        type=str,
        default=get_env_value("OLLAMA_EMULATING_MODEL_TAG", DEFAULT_OLLAMA_MODEL_TAG),
        help="Tag for the simulated Ollama model (default: from env or latest)",
    )

    # Namespace
    parser.add_argument(
        "--workspace",
        type=str,
        default=get_env_value("WORKSPACE", ""),
        help="Default workspace for all storage",
    )

    # Path prefix configuration
    parser.add_argument(
        "--api-prefix",
        type=str,
        default=get_env_value("LIGHTRAG_API_PREFIX", ""),
        help="API path prefix (e.g., /api/v1). Prepended to all API routes. Default: none (root).",
    )

    # Root-path default UI entry. Scope is pinned to exactly one behavior: the
    # redirect target of '/'. It does NOT control whether either UI entry is
    # mounted, and it is an enum on purpose (a free URL would open a redirect
    # surface and could not participate in the availability degradation logic).
    parser.add_argument(
        "--default-ui",
        type=str,
        choices=["webui", "workspace"],
        default=get_env_value("LIGHTRAG_DEFAULT_UI", "webui"),
        help=(
            "UI entry the root path '/' redirects to: 'webui' (admin UI, "
            "default) or 'workspace' (query-user entry). Controls only the "
            "'/' redirect target."
        ),
    )

    # Server workers configuration
    parser.add_argument(
        "--workers",
        type=int,
        default=get_env_value("WORKERS", DEFAULT_WOKERS, int),
        help="Number of worker processes (default: from env or 1)",
    )

    # LLM and embedding bindings
    parser.add_argument(
        "--llm-binding",
        type=str,
        default=get_binding_env_value("LLM_BINDING", "ollama"),
        choices=[
            "lollms",
            "ollama",
            "openai",
            "openai-ollama",
            "openai_responses",
            "azure_openai",
            "bedrock",
            "gemini",
        ],
        help="LLM binding type (default: from env or ollama)",
    )
    parser.add_argument(
        "--embedding-binding",
        type=str,
        default=get_binding_env_value("EMBEDDING_BINDING", "ollama"),
        choices=[
            "lollms",
            "ollama",
            "openai",
            "azure_openai",
            "bedrock",
            "jina",
            "gemini",
            "voyageai",
        ],
        help="Embedding binding type (default: from env or ollama)",
    )
    parser.add_argument(
        "--embedding-tokenizer",
        default=get_env_value("EMBEDDING_TOKENIZER", None) or None,
        help="Embedding budget counter: hf:<name under $TOKENIZER_DIR/hf, or absolute path>, "
        "tiktoken:<encoding>, or tiktoken-model:<model> (default: automatic)",
    )
    parser.add_argument(
        "--rerank-binding",
        type=str,
        default=get_env_value("RERANK_BINDING", DEFAULT_RERANK_BINDING),
        choices=["null", "cohere", "jina", "aliyun"],
        help=f"Rerank binding type (default: from env or {DEFAULT_RERANK_BINDING})",
    )

    # Conditionally add binding-specific options (Ollama, OpenAI, Azure OpenAI, Gemini)
    # This registers command line arguments (e.g., --openai-llm-temperature)
    # and reads corresponding environment variables (e.g., OPENAI_LLM_TEMPERATURE)

    # Pre-parse the two selectors with argparse itself, so the provider options
    # registered below follow the binding the final parse will report: equals
    # syntax, the last of repeated options and abbreviations (``allow_abbrev``
    # stays on, as on ``parser``) all resolve the same way. ``add_help=False``
    # keeps --help for the final parse, which lists the provider options. A
    # malformed selector (e.g. a missing value) falls back to the defaults and
    # is reported by the final parse, with the full usage text.
    binding_parser = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    binding_parser.add_argument(
        "--llm-binding", default=parser.get_default("llm_binding")
    )
    binding_parser.add_argument(
        "--embedding-binding", default=parser.get_default("embedding_binding")
    )
    try:
        binding_args, _ = binding_parser.parse_known_args(argv)
    except argparse.ArgumentError:
        binding_args = binding_parser.parse_known_args([])[0]
    llm_binding_value = binding_args.llm_binding

    # Add LLM binding options based on determined value
    if llm_binding_value == "ollama":
        OllamaLLMOptions.add_args(parser)
    elif llm_binding_value in ["openai", "azure_openai"]:
        OpenAILLMOptions.add_args(parser)
    elif llm_binding_value == "openai_responses":
        OpenAIResponsesLLMOptions.add_args(parser)
    elif llm_binding_value == "gemini":
        GeminiLLMOptions.add_args(parser)
    elif llm_binding_value == "bedrock":
        BedrockLLMOptions.add_args(parser)

    embedding_binding_value = binding_args.embedding_binding

    # Add embedding binding options based on determined value
    if embedding_binding_value == "ollama":
        OllamaEmbeddingOptions.add_args(parser)
    elif embedding_binding_value == "gemini":
        GeminiEmbeddingOptions.add_args(parser)

    args = parser.parse_args(argv)

    # argparse ``choices`` validates only values explicitly passed on the
    # command line — an env-provided default bypasses it (same shape as
    # --rerank-binding). Validate explicitly so a typo like
    # LIGHTRAG_DEFAULT_UI=workspaces fails at startup instead of silently
    # falling back to the webui redirect.
    if args.default_ui not in ("webui", "workspace"):
        parser.error(
            "--default-ui / LIGHTRAG_DEFAULT_UI must be 'webui' or "
            f"'workspace', got {args.default_ui!r}"
        )

    # convert relative path to absolute path
    args.working_dir = os.path.abspath(args.working_dir)
    args.input_dir = os.path.abspath(args.input_dir)

    # Inject storage configuration from environment variables
    args.kv_storage = get_env_value(
        "LIGHTRAG_KV_STORAGE", DefaultRAGStorageConfig.KV_STORAGE
    )
    args.doc_status_storage = get_env_value(
        "LIGHTRAG_DOC_STATUS_STORAGE", DefaultRAGStorageConfig.DOC_STATUS_STORAGE
    )
    args.graph_storage = get_env_value(
        "LIGHTRAG_GRAPH_STORAGE", DefaultRAGStorageConfig.GRAPH_STORAGE
    )
    args.vector_storage = get_env_value(
        "LIGHTRAG_VECTOR_STORAGE", DefaultRAGStorageConfig.VECTOR_STORAGE
    )
    # The configuration storage is its own category. Passed through
    # UNRESOLVED: empty means "follow kv_storage", and LightRAG resolves it
    # once so there is a single answer to report. The JSON backend's
    # location is derived from WORKING_DIR and the workspace; no setting
    # moves it.
    args.config_storage = get_env_value("LIGHTRAG_CONFIG_STORAGE", "")

    # Get MAX_PARALLEL_INSERT from environment
    args.max_parallel_insert = get_env_value(
        "MAX_PARALLEL_INSERT", DEFAULT_MAX_PARALLEL_INSERT, int
    )

    # Bounded scheduling page size (LR2 Phase 2); 0 disables paging.
    args.pipeline_scheduling_page_size = get_env_value(
        "PIPELINE_SCHEDULING_PAGE_SIZE", DEFAULT_PIPELINE_SCHEDULING_PAGE_SIZE, int
    )

    # Turn a missing strict doc_status capability into a startup failure instead
    # of a warning + /health degradation report (LR2 §11).
    args.pipeline_require_strict_storage_reads = get_env_value(
        "PIPELINE_REQUIRE_STRICT_STORAGE_READS",
        DEFAULT_PIPELINE_REQUIRE_STRICT_STORAGE_READS,
        bool,
    )

    # How many newly claimed files one /documents/scan batch holds before
    # writing them to doc_status (LR2 §8.2). Always positive — validated below.
    args.scan_enqueue_batch_size = get_env_value(
        "SCAN_ENQUEUE_BATCH_SIZE", DEFAULT_SCAN_ENQUEUE_BATCH_SIZE, int
    )

    # Where /documents/scan puts its disposable candidate spool, which holds the
    # O(files-in-INPUT_DIR) ordering state that keeps scan memory bounded (LR2
    # §8.2). Empty → WORKING_DIR/scan_spool. Set this when WORKING_DIR is a
    # network volume, or when the OS temp dir is a RAM-backed tmpfs (the usual
    # systemd default) — the point of the spool is to be on real disk.
    args.scan_spool_dir = get_env_value("SCAN_SPOOL_DIR", "", str)

    # Admission capacity for ordinary ingestion (LR2 §9.1); 0 disables it.
    args.max_pending_documents = get_env_value(
        "MAX_PENDING_DOCUMENTS", DEFAULT_MAX_PENDING_DOCUMENTS, int
    )

    # Raw request-body ceiling (LR2 §9.4); 0 disables. Whether the operator
    # supplied a value is recorded separately and MUST NOT be inferred by
    # comparing the value to the default: an explicit MAX_REQUEST_BODY_BYTES
    # equal to DEFAULT_MAX_REQUEST_BODY_BYTES is indistinguishable that way, and
    # resolve_body_limits() would then hand the text-ingestion routes the 50 MiB
    # built-in tier instead of the ceiling the operator asked for. A None default
    # also folds in an unparseable value: it falls back here, and falling back to
    # the default value should mean falling back to the default tiering too.
    _configured_body_limit = get_env_value("MAX_REQUEST_BODY_BYTES", None, int)
    args.max_request_body_bytes_explicit = _configured_body_limit is not None
    args.max_request_body_bytes = (
        DEFAULT_MAX_REQUEST_BODY_BYTES
        if _configured_body_limit is None
        else _configured_body_limit
    )

    # Document fan-out ceiling for one /documents/texts request (LR2 §11); 0 disables.
    args.max_texts_per_request = get_env_value(
        "MAX_TEXTS_PER_REQUEST", DEFAULT_MAX_TEXTS_PER_REQUEST, int
    )

    # Get MAX_GRAPH_NODES from environment
    args.max_graph_nodes = get_env_value("MAX_GRAPH_NODES", 1000, int)

    # Handle openai-ollama special case
    if args.llm_binding == "openai-ollama":
        args.llm_binding = "openai"
        args.embedding_binding = "ollama"

    args.llm_binding_host = get_env_value(
        "LLM_BINDING_HOST", get_default_host(args.llm_binding)
    )
    args.embedding_binding_host = get_env_value(
        "EMBEDDING_BINDING_HOST", get_default_host(args.embedding_binding)
    )
    args.llm_binding_api_key = get_env_value("LLM_BINDING_API_KEY", None)
    args.embedding_binding_api_key = get_env_value("EMBEDDING_BINDING_API_KEY", "")

    args.aws_region = get_env_value("AWS_REGION", None, special_none=True)
    args.aws_access_key_id = get_env_value("AWS_ACCESS_KEY_ID", None, special_none=True)
    args.aws_secret_access_key = get_env_value(
        "AWS_SECRET_ACCESS_KEY", None, special_none=True
    )
    args.aws_session_token = get_env_value("AWS_SESSION_TOKEN", None, special_none=True)

    # Inject model configuration
    args.llm_model = get_env_value("LLM_MODEL", "mistral-nemo:latest")
    # EMBEDDING_MODEL defaults to None - each binding will use its own default model
    # e.g., OpenAI uses "text-embedding-3-small", Jina uses "jina-embeddings-v4"
    args.embedding_model = get_env_value("EMBEDDING_MODEL", None, special_none=True)
    # Model behind an opaque Bedrock ARN (application inference profile,
    # provisioned throughput); shapes the request, EMBEDDING_MODEL is invoked.
    args.bedrock_embedding_base_model = get_env_value(
        "BEDROCK_EMBEDDING_BASE_MODEL", None, special_none=True
    )
    # EMBEDDING_DIM defaults to None - each binding will use its own default dimension
    # Value is inherited from provider defaults via wrap_embedding_func_with_attrs decorator
    args.embedding_dim = get_env_value("EMBEDDING_DIM", None, int, special_none=True)
    # Reject non-positive dimensions here rather than downstream: the embedding
    # factory resolves the effective dimension with a truthiness test
    # (`args.embedding_dim if args.embedding_dim else provider_default`), so a
    # configured 0 would silently fall back to the provider default while still
    # satisfying the `EMBEDDING_DIM is set` startup guard, and a negative value
    # would propagate into the vector stores unchecked.
    if args.embedding_dim is not None and args.embedding_dim <= 0:
        raise SystemExit(
            f"EMBEDDING_DIM must be a positive integer (got {args.embedding_dim}). "
            "Leave it unset to inherit the embedding binding's default dimension."
        )
    args.embedding_send_dim = get_env_value("EMBEDDING_SEND_DIM", False, bool)

    # Inject chunk configuration
    args.chunk_size = get_env_value("CHUNK_SIZE", 1200, int)
    args.chunk_overlap_size = get_env_value("CHUNK_OVERLAP_SIZE", 100, int)
    # Embedding hard-fallback overlap — independent of chunk_overlap_size above,
    # see LightRAG.embedding_chunk_overlap_token_size.
    args.embedding_chunk_overlap_token_size = get_env_value(
        "EMBEDDING_CHUNK_OVERLAP_TOKEN_SIZE",
        DEFAULT_EMBEDDING_CHUNK_OVERLAP_TOKEN_SIZE,
        int,
    )

    # Inject LLM cache configuration
    # Should not be disabled； LLM cache is required for entity/realtion rebuild after file deletion.
    args.enable_llm_cache_for_extract = get_env_value(
        "ENABLE_LLM_CACHE_FOR_EXTRACT", True, bool
    )
    args.enable_llm_cache = get_env_value("ENABLE_LLM_CACHE", True, bool)

    # --- Base LLM fallback configuration (extract/keyword/query only) ---
    base_fallback = _resolve_llm_fallback_config(
        _read_llm_fallback_env("LLM_FALLBACK"),
        env_prefix="LLM_FALLBACK",
        scope="LLM fallback",
        base_binding=args.llm_binding,
        base_api_key=args.llm_binding_api_key,
    )
    if base_fallback is not None:
        (
            args.llm_fallback_binding,
            args.llm_fallback_model,
            args.llm_fallback_binding_host,
            args.llm_fallback_binding_api_key,
        ) = base_fallback
    else:
        args.llm_fallback_binding = None
        args.llm_fallback_model = None
        args.llm_fallback_binding_host = None
        args.llm_fallback_binding_api_key = None

    # --- Per-role LLM configuration (driven by lightrag.ROLES registry) ---
    for spec in ROLES:
        prefix = spec.env_prefix
        attr_prefix = spec.name
        binding_key = f"{prefix}_LLM_BINDING"
        model_key = f"{prefix}_LLM_MODEL"
        host_key = f"{prefix}_LLM_BINDING_HOST"
        apikey_key = f"{prefix}_LLM_BINDING_API_KEY"
        max_async_key = f"{prefix}_MAX_ASYNC_LLM"
        timeout_key = f"{prefix}_LLM_TIMEOUT"

        role_binding = normalize_binding_name(
            get_env_value(binding_key, None, special_none=True)
        )
        role_model = get_env_value(model_key, None, special_none=True)
        role_host = get_env_value(host_key, None, special_none=True)
        role_apikey = get_env_value(apikey_key, None, special_none=True)
        role_max_async = get_env_value(max_async_key, None, int, special_none=True)
        role_timeout = get_env_value(timeout_key, None, int, special_none=True)
        role_aws_region = get_env_value(f"{prefix}_AWS_REGION", None, special_none=True)
        role_aws_access_key_id = get_env_value(
            f"{prefix}_AWS_ACCESS_KEY_ID", None, special_none=True
        )
        role_aws_secret_access_key = get_env_value(
            f"{prefix}_AWS_SECRET_ACCESS_KEY", None, special_none=True
        )
        role_aws_session_token = get_env_value(
            f"{prefix}_AWS_SESSION_TOKEN", None, special_none=True
        )

        setattr(args, f"{attr_prefix}_llm_binding", role_binding)
        setattr(args, f"{attr_prefix}_llm_model", role_model)
        setattr(args, f"{attr_prefix}_llm_binding_host", role_host)
        setattr(args, f"{attr_prefix}_llm_binding_api_key", role_apikey)
        setattr(args, f"{attr_prefix}_llm_max_async", role_max_async)
        setattr(args, f"{attr_prefix}_llm_timeout", role_timeout)
        setattr(args, f"{attr_prefix}_aws_region", role_aws_region)
        setattr(args, f"{attr_prefix}_aws_access_key_id", role_aws_access_key_id)
        setattr(
            args, f"{attr_prefix}_aws_secret_access_key", role_aws_secret_access_key
        )
        setattr(args, f"{attr_prefix}_aws_session_token", role_aws_session_token)

        if role_binding == "bedrock" and role_apikey:
            raise SystemExit(
                f"Bedrock role '{spec.name}' does not support {apikey_key}; use "
                "role-specific SigV4 AWS_* variables or process-level "
                "AWS_BEARER_TOKEN_BEDROCK."
            )

        # Cross-provider validation
        if role_binding and role_binding != args.llm_binding:
            missing = []
            if not role_model:
                missing.append(model_key)
            if not role_host:
                role_host = get_default_host(role_binding, use_llm_host=False)
                setattr(args, f"{attr_prefix}_llm_binding_host", role_host)
                logger.warning(
                    f"Role '{spec.name}' ({role_binding}) has no {host_key}; "
                    f"using the {role_binding} default host {role_host}, "
                    "not LLM_BINDING_HOST"
                )
            if role_binding != "bedrock" and not role_apikey:
                missing.append(apikey_key)
            if missing:
                raise SystemExit(
                    f"Cross-provider error for role '{spec.name}': "
                    f"binding={role_binding} differs from base={args.llm_binding}, "
                    f"but required env vars are missing: {', '.join(missing)}"
                )

        role_fallback_prefix = f"{prefix}_LLM_FALLBACK"
        role_fallback_raw = _read_llm_fallback_env(role_fallback_prefix)
        if any(value is not None for value in role_fallback_raw.values()):
            role_fallback = _resolve_llm_fallback_config(
                role_fallback_raw,
                env_prefix=role_fallback_prefix,
                scope=f"role '{spec.name}' fallback",
                base_binding=args.llm_binding,
                base_api_key=args.llm_binding_api_key,
            )
        elif spec.name != "vlm" and base_fallback is not None:
            role_fallback = base_fallback
        else:
            role_fallback = None
        if role_fallback is not None:
            (
                fallback_binding,
                fallback_model,
                fallback_host,
                fallback_api_key,
            ) = role_fallback
        else:
            fallback_binding = None
            fallback_model = None
            fallback_host = None
            fallback_api_key = None
        setattr(args, f"{attr_prefix}_llm_fallback_binding", fallback_binding)
        setattr(args, f"{attr_prefix}_llm_fallback_model", fallback_model)
        setattr(args, f"{attr_prefix}_llm_fallback_binding_host", fallback_host)
        setattr(args, f"{attr_prefix}_llm_fallback_binding_api_key", fallback_api_key)

    # VLM multimodal master switch. It gates IMAGE (`i`) analysis only —
    # table and equation items are analyzed by the EXTRACT role and ignore
    # it. When off, a document carrying `i` does not skip its images: the
    # first one that survives _analyze_drawing's pre-filters raises and the
    # document lands in FAILED. When on, the effective VLM binding must
    # accept image inputs; lollms is the only binding this server offers
    # whose complete_if_cache rejects image_inputs outright.
    args.vlm_process_enable = get_env_value("VLM_PROCESS_ENABLE", False, bool)
    if args.vlm_process_enable:
        effective_vlm_binding = (
            getattr(args, "vlm_llm_binding", None) or args.llm_binding
        )
        vlm_incompatible = {"lollms"}
        if effective_vlm_binding in vlm_incompatible:
            raise SystemExit(
                f"VLM_PROCESS_ENABLE=true but the effective VLM binding "
                f"'{effective_vlm_binding}' does not support image inputs. "
                "Configure VLM_LLM_BINDING (or LLM_BINDING) to one of: "
                "openai, openai_responses, azure_openai, gemini, bedrock, ollama."
            )

    # Add environment variables that were previously read directly
    # Unset means same-origin only: the bundled WebUI is served same-origin,
    # and a wildcard would let any web page read an unauthenticated instance
    # (even one bound to loopback). "*" must be opted into explicitly.
    args.cors_origins = get_env_value("CORS_ORIGINS", "")
    args.summary_language = get_env_value("SUMMARY_LANGUAGE", DEFAULT_SUMMARY_LANGUAGE)
    args.whitelist_paths = get_env_value(
        "WHITELIST_PATHS", default_whitelist_paths(args.key)
    )

    # Single authoritative switch for the interactive API documentation
    # surfaces (/docs, /docs/oauth2-redirect, /redoc, /openapi.json and the
    # /static/swagger-ui mount). When False all five return 404 (one flag). Any route audit must condition the same set on this flag.
    args.enable_api_docs = get_env_value("ENABLE_API_DOCS", True, bool)

    # AI-generated content notice shown under every answer in the two query
    # UIs (the admin /webui retrieval panel and the /workspace query entry).
    # Deployments that must label machine-generated output (a regulatory
    # requirement in several jurisdictions) turn it on here; the default keeps
    # the existing chat appearance untouched. The flag is deployment-level
    # display configuration like WEBUI_TITLE, so it travels to the frontend on
    # the same responses (/auth-status, /login, /health) and never in the
    # answer text itself.
    args.enable_ai_content_notice = get_env_value(
        "ENABLE_AI_CONTENT_NOTICE", False, bool
    )

    # Optional external UI customization bundle (workspace-entry PRD §8).
    # Empty/unset means "no customization" — the normal state, not an error;
    # a set value must point at a bundle that validates completely or the
    # server refuses to start (see lightrag/api/ui_customization.py).
    args.ui_templates_dir = get_env_value("UI_TEMPLATES_DIR", "", str)

    # For JWT Auth
    args.auth_accounts = get_env_value("AUTH_ACCOUNTS", "")
    args.token_secret = get_env_value("TOKEN_SECRET", None)
    args.token_expire_hours = get_env_value("TOKEN_EXPIRE_HOURS", 48, float)
    args.guest_token_expire_hours = get_env_value("GUEST_TOKEN_EXPIRE_HOURS", 24, float)
    args.jwt_algorithm = get_env_value("JWT_ALGORITHM", "HS256")

    # Token auto-renewal configuration (sliding window expiration)
    args.token_auto_renew = get_env_value("TOKEN_AUTO_RENEW", True, bool)
    args.token_renew_threshold = get_env_value("TOKEN_RENEW_THRESHOLD", 0.5, float)

    # Login brute-force protection: max failed /login attempts per client IP +
    # username within the window before further attempts are rejected with HTTP
    # 429. Set LOGIN_MAX_FAILED_ATTEMPTS=0 to disable (CWE-307).
    args.login_max_failed_attempts = get_env_value("LOGIN_MAX_FAILED_ATTEMPTS", 5, int)
    args.login_lockout_window_seconds = get_env_value(
        "LOGIN_LOCKOUT_WINDOW_SECONDS", 300, float
    )

    # Rerank model configuration
    args.rerank_model = get_env_value("RERANK_MODEL", None)
    args.rerank_binding_host = get_env_value("RERANK_BINDING_HOST", None)
    args.rerank_binding_api_key = get_env_value("RERANK_BINDING_API_KEY", None)
    # Note: rerank_binding is already set by argparse, no need to override from env

    # Min rerank score configuration
    args.min_rerank_score = get_env_value(
        "MIN_RERANK_SCORE", DEFAULT_MIN_RERANK_SCORE, float
    )

    # LLM / Embedding request timeouts
    args.llm_timeout = get_env_value("LLM_TIMEOUT", DEFAULT_LLM_TIMEOUT, int)
    args.embedding_timeout = get_env_value(
        "EMBEDDING_TIMEOUT", DEFAULT_EMBEDDING_TIMEOUT, int
    )

    # Rerank async/timeout configuration (independent from base LLM)
    # rerank_max_async falls back to MAX_ASYNC_LLM; rerank_timeout has its own default.
    args.rerank_max_async = get_env_value("MAX_ASYNC_RERANK", args.max_async, int)
    args.rerank_timeout = get_env_value("RERANK_TIMEOUT", DEFAULT_RERANK_TIMEOUT, int)

    # Query configuration
    args.top_k = get_env_value("TOP_K", DEFAULT_TOP_K, int)
    args.chunk_top_k = get_env_value("CHUNK_TOP_K", DEFAULT_CHUNK_TOP_K, int)
    # These are the defaults of every query that names no size of its own, and
    # the core refuses a size below 1: refuse to start instead of failing each
    # query.
    for env_key, value in (("TOP_K", args.top_k), ("CHUNK_TOP_K", args.chunk_top_k)):
        if value < 1:
            raise SystemExit(f"{env_key} must be a positive integer (got {value}).")
    args.max_entity_tokens = get_env_value(
        "MAX_ENTITY_TOKENS", DEFAULT_MAX_ENTITY_TOKENS, int
    )
    args.max_relation_tokens = get_env_value(
        "MAX_RELATION_TOKENS", DEFAULT_MAX_RELATION_TOKENS, int
    )
    args.max_total_tokens = get_env_value(
        "MAX_TOTAL_TOKENS", DEFAULT_MAX_TOTAL_TOKENS, int
    )
    args.cosine_threshold = get_env_value(
        "COSINE_THRESHOLD", DEFAULT_COSINE_THRESHOLD, float
    )
    args.related_chunk_number = get_env_value(
        "RELATED_CHUNK_NUMBER", DEFAULT_RELATED_CHUNK_NUMBER, int
    )

    # Add missing environment variables for health endpoint
    args.force_llm_summary_on_merge = get_env_value(
        "FORCE_LLM_SUMMARY_ON_MERGE", DEFAULT_FORCE_LLM_SUMMARY_ON_MERGE, int
    )
    args.embedding_func_max_async = get_env_value(
        "EMBEDDING_FUNC_MAX_ASYNC", DEFAULT_EMBEDDING_FUNC_MAX_ASYNC, int
    )
    args.embedding_batch_num = get_env_value(
        "EMBEDDING_BATCH_NUM", DEFAULT_EMBEDDING_BATCH_NUM, int
    )

    # Embedding token limit configuration
    args.embedding_token_limit = get_env_value(
        "EMBEDDING_TOKEN_LIMIT", None, int, special_none=True
    )

    # File upload size limit (in bytes, None for unlimited)
    # Default: 100MB (104857600 bytes)
    args.max_upload_size = get_env_value(
        "MAX_UPLOAD_SIZE", 104857600, int, special_none=True
    )

    # Embedding prefix configuration for context-aware embeddings. Empty prefixes
    # must be explicit via NO_PREFIX so missing config is distinguishable.
    (
        args.embedding_document_prefix,
        args.embedding_document_prefix_configured,
    ) = get_embedding_prefix_config("EMBEDDING_DOCUMENT_PREFIX")
    (
        args.embedding_query_prefix,
        args.embedding_query_prefix_configured,
    ) = get_embedding_prefix_config("EMBEDDING_QUERY_PREFIX")
    args.embedding_prefix_no_prefix_sentinel = NO_PREFIX_SENTINEL
    args.embedding_prefixes_configured = (
        args.embedding_document_prefix_configured
        or args.embedding_query_prefix_configured
    )
    # Asymmetric embedding behavior toggle
    args.embedding_asymmetric_configured = "EMBEDDING_ASYMMETRIC" in os.environ
    args.embedding_asymmetric = get_env_value("EMBEDDING_ASYMMETRIC", False, bool)

    ollama_server_infos.LIGHTRAG_NAME = args.simulated_model_name
    ollama_server_infos.LIGHTRAG_TAG = args.simulated_model_tag

    try:
        args.workspace = normalize_server_workspace(args.workspace)
    except ValueError as e:
        # A configuration refusal, reported like the others in this parser:
        # one line naming the setting, no traceback.
        raise SystemExit(f"WORKSPACE: {e}") from None

    validate_auth_configuration(args)
    validate_bedrock_auth_configuration(args)
    return args


def update_uvicorn_mode_config():
    # If in uvicorn mode and workers > 1, force it to 1 and log warning
    if global_args.workers > 1:
        original_workers = global_args.workers
        global_args.workers = 1
        # Log warning directly here
        logging.debug(
            f">> Forcing workers=1 in uvicorn mode(Ignoring workers={original_workers})"
        )


# Global configuration with lazy initialization
_global_args = None
_initialized = False


def initialize_config(args=None, force=False):
    """Initialize global configuration

    This function allows explicit initialization of the configuration,
    which is useful for programmatic usage, testing, or embedding LightRAG
    in other applications.

    Args:
        args: Pre-parsed argparse.Namespace or None to parse from sys.argv
        force: Force re-initialization even if already initialized

    Returns:
        argparse.Namespace: The configured arguments

    Example:
        # Use parsed command line arguments (default)
        initialize_config()

        # Use custom configuration programmatically
        custom_args = argparse.Namespace(
            host='localhost',
            port=8080,
            working_dir='./custom_rag',
            # ... other config
        )
        initialize_config(custom_args)
    """
    global _global_args, _initialized

    if _initialized and not force:
        return _global_args

    resolved_args = args if args is not None else parse_args()
    validate_auth_configuration(resolved_args)
    validate_bedrock_auth_configuration(resolved_args)
    validate_scan_batch_configuration(resolved_args)
    validate_admission_configuration(resolved_args)
    _global_args = resolved_args
    _initialized = True
    return _global_args


def get_config():
    """Get global configuration, auto-initializing if needed

    Returns:
        argparse.Namespace: The configured arguments
    """
    if not _initialized:
        initialize_config()
    return _global_args


class _GlobalArgsProxy:
    """Proxy object that auto-initializes configuration on first access

    This maintains backward compatibility with existing code while
    allowing programmatic control over initialization timing.

    The proxy fully delegates to the underlying argparse.Namespace,
    including support for vars() calls which is used by binding_options
    to extract provider-specific configuration options.
    """

    def __getattribute__(self, name):
        """Override attribute access to support vars() and regular attribute access.

        This method intercepts __dict__ access (used by vars()) and delegates
        to the underlying _global_args namespace, ensuring binding options
        can be properly extracted.
        """
        global _initialized, _global_args

        # Handle __dict__ access for vars() support
        if name == "__dict__":
            if not _initialized:
                initialize_config()
            return vars(_global_args)

        # Handle class-level attributes that should come from the proxy itself
        if name in ("__class__", "__repr__", "__getattribute__", "__setattr__"):
            return object.__getattribute__(self, name)

        # Delegate all other attribute access to the underlying namespace
        if not _initialized:
            initialize_config()
        return getattr(_global_args, name)

    def __setattr__(self, name, value):
        global _initialized, _global_args
        if not _initialized:
            initialize_config()
        setattr(_global_args, name, value)

    def __repr__(self):
        global _initialized, _global_args
        if not _initialized:
            return "<GlobalArgsProxy: Not initialized>"
        return repr(_global_args)


# Create proxy instance for backward compatibility
# Existing code like `from config import global_args` continues to work
# The proxy will auto-initialize on first attribute access
global_args = _GlobalArgsProxy()
