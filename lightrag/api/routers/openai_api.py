"""OpenAI-compatible chat and model routes for the LightRAG API server."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import datetime
from typing import Any, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, field_validator, model_validator

from lightrag import LightRAG, QueryParam
from lightrag.base import OllamaServerInfos
from lightrag.api.input_limits import count_conversation_input_chars
from lightrag.api.routers.ollama_api import (
    SearchMode,
    _bound_input_chars,
    _done_reason,
    _require_nonempty_ollama_query,
    _validate_ollama_rag_query,
    aestimate_tokens,
    is_openwebui_metadata_task,
    parse_query_mode,
    parse_request_body,
)
from lightrag.api.utils_api import (
    ManagedStreamingResponse,
    UpstreamStreamCancelled,
    get_combined_auth_dependency,
    internal_server_error,
    iter_async_stream,
    make_once_stream_closer,
    stream_error_message,
)
from lightrag.constants import (
    DEFAULT_QUERY_PRIORITY,
    MAX_MESSAGE_CHARS,
    MAX_MESSAGES_PER_REQUEST,
    MAX_MODEL_NAME_CHARS,
    MAX_ROLE_CHARS,
)
from lightrag.utils import is_truncated_response, logger


class StreamOptions(BaseModel):
    include_usage: bool = False


class OpenAIMessage(BaseModel):
    role: str = Field(max_length=MAX_ROLE_CHARS)
    content: str = Field(max_length=MAX_MESSAGE_CHARS)

    @field_validator("content", mode="before")
    @classmethod
    def _normalize_content(cls, content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts: list[str] = []
            for part in content:
                if not isinstance(part, dict):
                    raise ValueError("Each content part must be an object.")
                part_type = part.get("type")
                if part_type != "text":
                    raise ValueError(
                        "Only text content parts are supported; image parts are not accepted."
                    )
                text = part.get("text")
                if not isinstance(text, str):
                    raise ValueError(
                        "Text content parts must include a string 'text' field."
                    )
                texts.append(text)
            return "".join(texts)
        raise ValueError(
            "Message content must be a string or a list of text content parts."
        )


# Roles whose content is an instruction to the model, not a conversation turn.
# ``developer`` replaces ``system`` for newer OpenAI models and SDKs.
_INSTRUCTION_ROLES = frozenset({"system", "developer"})


def _split_openai_messages(
    messages: List[OpenAIMessage],
) -> tuple[str, list[dict[str, str]], str]:
    """Return the query, the conversation history and the joined instructions.

    Instruction messages (``system``, ``developer``) are kept out of the
    history: the caller forwards them as ``user_prompt`` or ``system_prompt``.
    """
    if not messages:
        return "", [], ""
    query = messages[-1].content
    history: list[dict[str, str]] = []
    system_parts: list[str] = []
    for message in messages[:-1]:
        if message.role in _INSTRUCTION_ROLES:
            if message.content:
                system_parts.append(message.content)
            continue
        history.append({"role": message.role, "content": message.content})
    return query, history, "\n\n".join(system_parts)


def _merge_user_prompt(
    system_prompt: str, parsed_user_prompt: Optional[str]
) -> Optional[str]:
    parts = [part for part in (system_prompt, parsed_user_prompt) if part]
    if not parts:
        return None
    return "\n\n".join(parts)


class OpenAIChatRequest(BaseModel):
    model: str = Field(max_length=MAX_MODEL_NAME_CHARS)
    messages: List[OpenAIMessage] = Field(max_length=MAX_MESSAGES_PER_REQUEST)
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    mode: Optional[SearchMode] = None

    @model_validator(mode="after")
    def _bound_aggregate_text(self) -> "OpenAIChatRequest":
        query, history, system_prompt = _split_openai_messages(self.messages)
        _bound_input_chars(
            count_conversation_input_chars(query, system_prompt, history)
        )
        return self


class OpenAIModel(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: str = "lightrag"


class OpenAIModelList(BaseModel):
    object: str = "list"
    data: List[OpenAIModel]


def _model_created_timestamp(model_infos: Any) -> int:
    created_at = getattr(model_infos, "LIGHTRAG_CREATED_AT", None)
    if isinstance(created_at, str) and created_at:
        try:
            return int(
                datetime.fromisoformat(created_at.replace("Z", "+00:00")).timestamp()
            )
        except ValueError:
            pass
    return int(time.time())


class OpenAIAPI:
    def __init__(self, rag: LightRAG, top_k: int = 60, api_key: Optional[str] = None):
        self.rag = rag
        self.ollama_server_infos = (
            getattr(rag, "ollama_server_infos", None) or OllamaServerInfos()
        )
        self.top_k = top_k
        self.api_key = api_key
        self.router = APIRouter(tags=["openai"])
        self.setup_routes()

    def setup_routes(self):
        combined_auth = get_combined_auth_dependency(
            self.api_key, accept_bearer_api_key=True
        )

        @self.router.get("/models", dependencies=[Depends(combined_auth)])
        async def list_models():
            """List the simulated LightRAG model using the OpenAI model schema."""
            return OpenAIModelList(
                data=[
                    OpenAIModel(
                        id=self.ollama_server_infos.LIGHTRAG_MODEL,
                        created=_model_created_timestamp(self.ollama_server_infos),
                    )
                ]
            )

        @self.router.post(
            "/chat/completions",
            dependencies=[Depends(combined_auth)],
            include_in_schema=True,
        )
        async def chat_completions(raw_request: Request):
            """Run an OpenAI chat completion through LightRAG or the query LLM."""
            try:
                request = await parse_request_body(raw_request, OpenAIChatRequest)

                messages = request.messages
                if not messages:
                    raise HTTPException(status_code=400, detail="No messages provided")
                if messages[-1].role != "user":
                    raise HTTPException(
                        status_code=400, detail="Last message must be from user role"
                    )

                query, conversation_history, system_prompt = _split_openai_messages(
                    messages
                )
                cleaned_query, mode, only_need_context, parsed_user_prompt = (
                    parse_query_mode(query)
                )

                if request.mode is not None:
                    if request.mode == SearchMode.context:
                        mode = SearchMode.mix
                        only_need_context = True
                    else:
                        mode = request.mode
                        only_need_context = False

                _require_nonempty_ollama_query(cleaned_query)

                user_prompt = _merge_user_prompt(system_prompt, parsed_user_prompt)
                # Everything the caller sent the model: instructions, history
                # and query. Retrieved context is not counted; no estimate
                # here can see it.
                prompt_tokens = await aestimate_tokens(
                    "\n\n".join(
                        part
                        for part in (
                            user_prompt,
                            *(turn["content"] for turn in conversation_history),
                            cleaned_query,
                        )
                        if part
                    )
                )
                model_name = self.ollama_server_infos.LIGHTRAG_MODEL
                completion_id = f"chatcmpl-{uuid.uuid4().hex}"
                created = int(time.time())

                param_dict = {
                    "mode": mode.value,
                    "stream": request.stream,
                    "only_need_context": only_need_context,
                    "conversation_history": conversation_history,
                    "top_k": self.top_k,
                }
                if user_prompt is not None:
                    param_dict["user_prompt"] = user_prompt
                query_param = QueryParam(**param_dict)

                def _build_usage(completion_tokens: int) -> dict[str, int]:
                    return {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    }

                def _chunk(
                    delta: dict[str, Any],
                    finish_reason: Optional[str] = None,
                ) -> dict[str, Any]:
                    return {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": delta,
                                "finish_reason": finish_reason,
                            }
                        ],
                    }

                include_usage = bool(
                    request.stream_options and request.stream_options.include_usage
                )

                # /bypass, and Open WebUI's title/tag generation tasks (as on
                # the Ollama routes), go to the query LLM without retrieval.
                direct_llm = mode == SearchMode.bypass or is_openwebui_metadata_task(
                    cleaned_query
                )

                async def _call_query_llm(stream: bool):
                    role_kwargs = (
                        dict(self.rag.role_llm_kwargs["query"])
                        if self.rag.role_llm_kwargs["query"] is not None
                        else dict(self.rag.llm_model_kwargs)
                    )
                    if user_prompt:
                        role_kwargs["system_prompt"] = user_prompt
                    return await (self.rag.role_llm_funcs["query"])(
                        cleaned_query,
                        stream=stream,
                        history_messages=conversation_history,
                        _priority=DEFAULT_QUERY_PRIORITY,
                        **role_kwargs,
                    )

                if request.stream:
                    if direct_llm:
                        response = await _call_query_llm(stream=True)
                    else:
                        cleaned_query = _validate_ollama_rag_query(cleaned_query)
                        response = await self.rag.aquery(
                            cleaned_query, param=query_param
                        )

                    close_upstream = (
                        make_once_stream_closer(response)
                        if not isinstance(response, str)
                        else None
                    )

                    async def stream_generator():
                        total_response = ""
                        finish_reason = _done_reason(response)
                        role_sent = False

                        if isinstance(response, str):
                            total_response = str(response)
                            role_sent = True
                            yield f"data: {json.dumps(_chunk({'role': 'assistant', 'content': total_response}), ensure_ascii=False)}\n\n"
                        else:
                            chunks = iter_async_stream(
                                response,
                                close_stream=close_upstream,
                                wrap_upstream_cancel=True,
                            )
                            try:
                                async for chunk in chunks:
                                    if is_truncated_response(chunk):
                                        finish_reason = "length"
                                    if chunk:
                                        total_response += chunk
                                        delta: dict[str, Any] = {"content": chunk}
                                        if not role_sent:
                                            delta["role"] = "assistant"
                                            role_sent = True
                                        yield f"data: {json.dumps(_chunk(delta), ensure_ascii=False)}\n\n"
                            except asyncio.CancelledError:
                                logger.info("OpenAI chat stream was cancelled")
                                raise
                            except (UpstreamStreamCancelled, Exception) as e:
                                if isinstance(e, UpstreamStreamCancelled):
                                    error_msg = "Stream was cancelled by server"
                                    logger.error(f"Stream error: {error_msg}")
                                else:
                                    error_msg = stream_error_message(
                                        e, "Stream error: provider error"
                                    )
                                error_data = {
                                    "error": {
                                        "message": error_msg,
                                        "type": "server_error",
                                        "param": None,
                                        "code": None,
                                    }
                                }
                                yield f"data: {json.dumps(error_data, ensure_ascii=False)}\n\n"
                                yield "data: [DONE]\n\n"
                                return
                            finally:
                                await chunks.aclose()

                        if not role_sent:
                            yield f"data: {json.dumps(_chunk({'role': 'assistant', 'content': ''}), ensure_ascii=False)}\n\n"

                        completion_tokens = await aestimate_tokens(total_response)
                        yield f"data: {json.dumps(_chunk({}, finish_reason), ensure_ascii=False)}\n\n"
                        if include_usage:
                            usage_data = {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [],
                                "usage": _build_usage(completion_tokens),
                            }
                            yield f"data: {json.dumps(usage_data, ensure_ascii=False)}\n\n"
                        yield "data: [DONE]\n\n"

                    stream = stream_generator()
                    close_stream = make_once_stream_closer(stream)

                    async def _close_chat_stream():
                        try:
                            await close_stream()
                        finally:
                            if close_upstream is not None:
                                await close_upstream()

                    return ManagedStreamingResponse(
                        stream,
                        media_type="text/event-stream",
                        headers={
                            "Cache-Control": "no-cache",
                            "Connection": "keep-alive",
                            "Content-Type": "text/event-stream",
                            "X-Accel-Buffering": "no",
                        },
                        on_close=_close_chat_stream,
                    )

                if direct_llm:
                    response_text = await _call_query_llm(stream=False)
                else:
                    cleaned_query = _validate_ollama_rag_query(cleaned_query)
                    response_text = await self.rag.aquery(
                        cleaned_query, param=query_param
                    )

                finish_reason = _done_reason(response_text)
                if not response_text:
                    response_text = "No response generated"
                response_text = str(response_text)
                completion_tokens = await aestimate_tokens(response_text)

                return {
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": response_text,
                            },
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": _build_usage(completion_tokens),
                }
            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"OpenAI chat error: {str(e)}", exc_info=True)
                raise internal_server_error(e)
