import itertools
import warnings

import pipmaster as pm  # Pipmaster for dynamic library install

# install specific modules
if not pm.is_installed("lmdeploy"):
    pm.install("lmdeploy[all]")

from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception,
)

from lightrag.utils import TruncatedResponse, logger


from functools import lru_cache

# Every generate() call needs its own lmdeploy session: LightRAG runs LLM calls
# concurrently, and lmdeploy refuses (409 REQUEST_CONFLICT) or, in older
# releases, serializes a request on a session that is already generating.
# lmdeploy 0.18 drops a session when its request finishes. lmdeploy 0.6 keeps
# a small per-id entry (id2step, id2generator) for every id it has seen, the
# same cost its own batch_infer pays with an unbounded session counter.
_session_ids = itertools.count(1)


@lru_cache(maxsize=1)
def initialize_lmdeploy_pipeline(
    model,
    tp=1,
    chat_template=None,
    log_level="WARNING",
    model_format="hf",
    quant_policy=0,
):
    from lmdeploy import pipeline, ChatTemplateConfig, TurbomindEngineConfig

    lmdeploy_pipe = pipeline(
        model_path=model,
        backend_config=TurbomindEngineConfig(
            tp=tp, model_format=model_format, quant_policy=quant_policy
        ),
        chat_template_config=(
            ChatTemplateConfig(model_name=chat_template) if chat_template else None
        ),
        log_level="WARNING",
    )
    return lmdeploy_pipe


def _is_retryable_lmdeploy_error(exc: BaseException) -> bool:
    """True for an lmdeploy ``RequestError`` reporting an engine-side 5xx.

    Since lmdeploy 0.16.0, ``Pipeline.generate()`` propagates lmdeploy's
    own ``lmdeploy.serve.core.exceptions.RequestError`` uncaught -- a
    ``RuntimeError`` subclass carrying ``status_code`` -- for engine-side
    failures such as ``ENGINE_UNAVAILABLE`` (503) or ``INTERNAL_ERROR``
    (500). Some of them may be transient; for the rest (an engine whose
    main loop has died stays dead, since the pipeline is cached) a retry
    only delays the same error by a few seconds. It never raises
    ``lightrag.exceptions.RateLimitError`` / ``APIConnectionError`` /
    ``APITimeoutError``: those are a different client's exception types
    and this binding has no code path that translates into them, so a
    predicate built on them never matches and the retry never fires. A
    4xx ``RequestError`` (bad request, cancelled, context length exceeded)
    is a permanent failure and must not be retried.

    The import is local and best-effort: it only runs once an exception
    has actually been raised, and an environment where lmdeploy's error
    module cannot be found simply treats the error as non-retryable
    rather than failing the retry predicate itself.
    """
    try:
        from lmdeploy.serve.core.exceptions import RequestError
    except ImportError:
        return False
    return isinstance(exc, RequestError) and exc.status_code >= 500


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=4, max=10),
    retry=retry_if_exception(_is_retryable_lmdeploy_error),
    # Surface the last attempt's own exception rather than tenacity.RetryError,
    # so the document's error_msg carries lmdeploy's message and callers can
    # still catch RequestError.
    reraise=True,
)
async def lmdeploy_model_if_cache(
    model,
    prompt,
    system_prompt=None,
    history_messages=[],
    enable_cot: bool = False,
    chat_template=None,
    model_format="hf",
    quant_policy=0,
    **kwargs,
) -> str:
    """Run lmdeploy generation with LightRAG-compatible shims.

    Structured output note:
    - This adapter does not support OpenAI-style ``response_format`` JSON mode.
    - If callers pass ``response_format``, it is stripped before generation.
    - Deprecated ``keyword_extraction`` and ``entity_extraction`` booleans are
      accepted only as compatibility shims; they emit warnings and are ignored.

    Args:
        model (str): The path to the model.
            It could be one of the following options:
                    - i) A local directory path of a turbomind model which is
                        converted by `lmdeploy convert` command or download
                        from ii) and iii).
                    - ii) The model_id of a lmdeploy-quantized model hosted
                        inside a model repo on huggingface.co, such as
                        "InternLM/internlm-chat-20b-4bit",
                        "lmdeploy/llama2-chat-70b-4bit", etc.
                    - iii) The model_id of a model hosted inside a model repo
                        on huggingface.co, such as "internlm/internlm-chat-7b",
                        "Qwen/Qwen-7B-Chat ", "baichuan-inc/Baichuan2-7B-Chat"
                        and so on.
        chat_template (str): needed when model is a pytorch model on
            huggingface.co, such as "internlm-chat-7b",
            "Qwen-7B-Chat ", "Baichuan2-7B-Chat" and so on,
            and when the model name of local path did not match the original model name in HF.
        tp (int): tensor parallel
        prompt (Union[str, List[str]]): input texts to be completed.
        do_preprocess (bool): whether pre-process the messages. Default to
            True, which means chat_template will be applied.
        skip_special_tokens (bool): Whether or not to remove special tokens
            in the decoding. Default to be True.
        do_sample (bool): Whether or not to use sampling, use greedy decoding otherwise.
            Default to be False, which means greedy decoding will be applied.
    """
    if enable_cot:
        logger.debug(
            "enable_cot=True is not supported for lmdeploy and will be ignored."
        )
    try:
        import lmdeploy
        from lmdeploy import version_info, GenerationConfig
    except Exception:
        raise ImportError("Please install lmdeploy before initialize lmdeploy backend.")
    kwargs.pop("hashing_kv", None)
    # lmdeploy has no JSON mode; drop response_format and warn when legacy
    # boolean shim flags are set.
    if kwargs.pop("keyword_extraction", False):
        warnings.warn(
            "lmdeploy_model_if_cache(keyword_extraction=True) is deprecated; "
            "pass response_format={'type': 'json_object'} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
    if kwargs.pop("entity_extraction", False):
        warnings.warn(
            "lmdeploy_model_if_cache(entity_extraction=True) is deprecated; "
            "pass response_format={'type': 'json_object'} instead.",
            DeprecationWarning,
            stacklevel=2,
        )
    kwargs.pop("response_format", None)
    # The query pipeline always passes `stream`, which GenerationConfig
    # rejects. Streaming is not implemented here: complete without it.
    if kwargs.pop("stream", None):
        logger.warning(
            "lmdeploy_model_if_cache: streaming is not supported by this "
            "binding; completing the request without streaming"
        )
    max_tokens = kwargs.pop("max_tokens", 512)
    max_new_tokens = kwargs.pop("max_new_tokens", max_tokens)
    tp = kwargs.pop("tp", 1)
    skip_special_tokens = kwargs.pop("skip_special_tokens", True)
    do_preprocess = kwargs.pop("do_preprocess", True)
    do_sample = kwargs.pop("do_sample", False)
    gen_params = kwargs

    version = version_info
    if do_sample is not None and version < (0, 6, 0):
        raise RuntimeError(
            "`do_sample` parameter is not supported by lmdeploy until "
            f"v0.6.0, but currently using lmdeploy {lmdeploy.__version__}"
        )
    else:
        gen_params.update(do_sample=do_sample)

    lmdeploy_pipe = initialize_lmdeploy_pipeline(
        model=model,
        tp=tp,
        chat_template=chat_template,
        model_format=model_format,
        quant_policy=quant_policy,
        log_level="WARNING",
    )

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})

    gen_config = GenerationConfig(
        skip_special_tokens=skip_special_tokens,
        max_new_tokens=max_new_tokens,
        **gen_params,
    )

    response = ""
    finish_reason = None
    async for res in lmdeploy_pipe.generate(
        messages,
        gen_config=gen_config,
        do_preprocess=do_preprocess,
        stream_response=False,
        session_id=next(_session_ids),
    ):
        response += getattr(res, "text", getattr(res, "response", ""))
        if getattr(res, "finish_reason", None) is not None:
            finish_reason = res.finish_reason
    if finish_reason == "error":
        # lmdeploy releases before 0.16 report an engine failure (prompt
        # longer than session_len, a dead engine) in band: the error message
        # arrives as the response text. Returned, it would be cached and used
        # as the model's answer. 0.16+ raises RequestError instead.
        raise RuntimeError(f"lmdeploy generation failed: {response}")
    if finish_reason == "length":
        return TruncatedResponse(response)
    return response
