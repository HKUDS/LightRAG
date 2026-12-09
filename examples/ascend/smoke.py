"""Verify LightRAG graph retrieval and generation with Ascend model services."""

import argparse
import asyncio
import os
from tempfile import TemporaryDirectory
from uuid import uuid4

import httpx
import numpy as np

from lightrag import LightRAG, QueryParam
from lightrag.utils import EmbeddingFunc


class AscendModels:
    """Connect generation and vector encoding to their respective services."""

    def __init__(self, client, chat_url, chat_model, embedding_url, embedding_key):
        self.client = client
        self.chat_url = chat_url.rstrip("/")
        self.chat_model = chat_model
        self.chat_key = os.getenv("ASCEND_CHAT_API_KEY")
        self.embedding_url = embedding_url.rstrip("/")
        self.embedding_key = embedding_key
        self.embedding_identity = None
        self.embedding_dim = None

    async def initialize_embeddings(self):
        response = await self.client.get(f"{self.embedding_url}/healthz")
        response.raise_for_status()
        health = response.json()
        identity = health.get("identity")
        dimensions = health.get("dimensions")
        if (
            health.get("status") != "ready"
            or not isinstance(identity, str)
            or not identity.strip()
            or type(dimensions) is not int
            or dimensions <= 0
        ):
            raise RuntimeError("Embedding service is not ready with a valid model.")
        self.embedding_identity = identity
        self.embedding_dim = dimensions

    async def embed(self, texts: list[str], context: str | None = None) -> np.ndarray:
        if context not in (None, "query", "document"):
            raise ValueError(f"Unsupported embedding context: {context}")
        if self.embedding_dim is None:
            raise RuntimeError("Initialize the embedding service before encoding.")

        vectors = np.empty((len(texts), self.embedding_dim), dtype=np.float32)
        for start in range(0, len(texts), 32):
            batch = texts[start : start + 32]
            response = await self.client.post(
                f"{self.embedding_url}/encode",
                headers={"X-API-Key": self.embedding_key},
                json={"texts": batch, "query": context == "query"},
            )
            response.raise_for_status()
            if response.headers.get("X-Embedding-Identity") != self.embedding_identity:
                raise RuntimeError("Embedding model identity changed during encoding.")
            if (
                response.headers.get("X-Embedding-Rows") != str(len(batch))
                or response.headers.get("X-Embedding-Dimensions")
                != str(self.embedding_dim)
                or len(response.content) != len(batch) * self.embedding_dim * 4
            ):
                raise RuntimeError(
                    "Embedding service returned an invalid vector shape."
                )

            encoded = np.frombuffer(response.content, dtype="<f4")
            if not np.isfinite(encoded).all():
                raise RuntimeError("Embedding service returned non-finite vectors.")
            vectors[start : start + len(batch)] = encoded.reshape(
                len(batch), self.embedding_dim
            )
        return vectors

    async def complete(
        self,
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list[dict] | None = None,
        keyword_extraction: bool = False,
        **_,
    ) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(history_messages or [])
        messages.append({"role": "user", "content": prompt})
        request = {
            "model": self.chat_model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 2400,
            "stream": False,
        }
        if keyword_extraction:
            request["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.chat_key}"} if self.chat_key else {}
        response = await self.client.post(
            f"{self.chat_url}/chat/completions", headers=headers, json=request
        )
        response.raise_for_status()
        choices = response.json().get("choices") or []
        if not choices or choices[0].get("finish_reason") == "length":
            raise RuntimeError(
                "Chat service returned a missing or truncated completion."
            )
        answer = choices[0].get("message", {}).get("content")
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("Chat service returned no text.")
        return answer


async def run_smoke(args, embedding_key):
    with TemporaryDirectory(prefix="lightrag-ascend-") as workspace:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(240, connect=10), trust_env=False
        ) as client:
            models = AscendModels(
                client,
                args.chat_url,
                args.chat_model,
                args.embedding_url,
                embedding_key,
            )
            await models.initialize_embeddings()

            # LightRAG deep-copies its configuration. Keep the HTTP client in
            # the callbacks' closure so it isn't copied with a bound method.
            async def complete(prompt, **kwargs):
                return await models.complete(prompt, **kwargs)

            async def embed(texts, context=None):
                return await models.embed(texts, context=context)

            rag = LightRAG(
                working_dir=workspace,
                llm_model_name=args.chat_model,
                llm_model_func=complete,
                embedding_func=EmbeddingFunc(
                    embedding_dim=models.embedding_dim,
                    max_token_size=args.embedding_max_tokens,
                    func=embed,
                    send_dimensions=False,
                    supports_asymmetric=True,
                ),
            )
            source = "pine-ridge-verification.txt"
            verification_code = f"RAG-{uuid4().hex[:12]}"
            document = (
                "Cedar Lake Research Institute operates the Pine Ridge Field Station. "
                f"The station's exact verification code is {verification_code}."
            )
            question = (
                "What is the exact verification code for Pine Ridge Field Station?"
            )
            try:
                await rag.initialize_storages()
                await rag.ainsert(document, file_paths=source)
                result = await rag.aquery_llm(
                    question,
                    param=QueryParam(
                        mode="mix",
                        enable_rerank=False,
                        stream=False,
                        hl_keywords=["verification code"],
                        ll_keywords=["Pine Ridge Field Station"],
                    ),
                )
                if result.get("status") != "success":
                    raise RuntimeError(
                        f"Mixed retrieval failed: {result.get('message')}"
                    )
                data = result.get("data") or {}
                if not data.get("entities") or not data.get("relationships"):
                    raise RuntimeError("Mixed retrieval did not return graph records.")
                reference_ids = {
                    reference["reference_id"]
                    for reference in data.get("references", [])
                    if reference["file_path"] == source
                }
                if not any(
                    chunk["reference_id"] in reference_ids
                    and verification_code in chunk["content"]
                    for chunk in data.get("chunks", [])
                ):
                    raise RuntimeError("Retrieval did not return the cited fixture.")
                answer = (result.get("llm_response") or {}).get("content")
                if not isinstance(answer, str) or verification_code not in answer:
                    raise RuntimeError("The generated answer did not contain the code.")
            finally:
                await rag.finalize_storages()
    print("LIGHTRAG_ASCEND_SMOKE_OK: graph records, cited chunk, and grounded answer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chat-url", required=True, help="Chat API base ending in /v1")
    parser.add_argument("--chat-model", required=True, help="Served chat model name")
    parser.add_argument(
        "--embedding-url", required=True, help="Binary encoder base URL"
    )
    parser.add_argument("--embedding-max-tokens", type=int, required=True)
    args = parser.parse_args()
    if args.embedding_max_tokens <= 0:
        parser.error("--embedding-max-tokens must be positive")
    embedding_key = os.getenv("ASCEND_EMBEDDING_API_KEY")
    if not embedding_key:
        parser.error("Set ASCEND_EMBEDDING_API_KEY before running this example")
    asyncio.run(run_smoke(args, embedding_key))


if __name__ == "__main__":
    main()
