"""Combine LightRAG and external search results before reranking.

Run from the repository root with python -m examples.merge_retrieval_results.
The temporary graph, tokenizer and embeddings keep the demo offline.
"""

import asyncio
from tempfile import TemporaryDirectory

import numpy as np

from lightrag import LightRAG, QueryParam
from lightrag.utils import Tokenizer, logger, wrap_embedding_func_with_attrs


def merge_passages(result: dict, **external_hits: list[dict]) -> dict[str, list[dict]]:
    """Group exact text matches after trimming, keeping sources in first-seen order.

    Pass one list per retriever. The name "lightrag" is reserved for graph hits.
    """
    if result["status"] == "success":
        chunks = result["data"]["chunks"]
    elif result.get("metadata", {}).get("failure_reason") == "no_results":
        chunks = []
    else:
        raise RuntimeError(result["message"])

    passages: dict[str, list[dict]] = {}
    for retriever, hits in (("lightrag", chunks), *external_hits.items()):
        for hit in hits:
            text = hit["content"].strip()
            if not text:
                continue
            # A LightRAG reference identifies a file within this query.
            # Different chunks can share it, and external IDs are independent.
            source = {
                "retriever": retriever,
                "file_path": hit["file_path"],
                "chunk_id": hit["chunk_id"],
                "reference_id": hit.get("reference_id", ""),
            }
            sources = passages.setdefault(text, [])
            if source not in sources:
                sources.append(source)
    return passages


async def retrieve(rag: LightRAG) -> None:
    result = await rag.aquery_data(
        "Which planet does Europa orbit?",
        QueryParam(
            mode="hybrid",
            ll_keywords=["Europa"],
            hl_keywords=["orbit"],
            enable_rerank=False,
        ),
    )
    # Adapt hits from your existing indexes to these three fields.
    vector_hits = [
        {"content": "Europa orbits Jupiter.", "file_path": "atlas.md", "chunk_id": "a1"}
    ]
    text_hits = [
        {
            "content": "Europa completes an orbit in 3.5 days.",
            "file_path": "log.md",
            "chunk_id": "b2",
        }
    ]
    passages = merge_passages(result, vector=vector_hits, full_text=text_hits)
    # Rerank list(passages) once, then look up the sources for each selected text.
    for text, sources in passages.items():
        logger.info("%s -> %s", text, sources)


# Offline setup for this small graph. In an application, use the tokenizer and
# embedding model you indexed with.
class CharacterTokenizer:
    def encode(self, text: str) -> list[int]:
        return list(map(ord, text))

    def decode(self, tokens: list[int]) -> str:
        return "".join(map(chr, tokens))


@wrap_embedding_func_with_attrs(embedding_dim=3)
async def embed(texts: list[str]) -> np.ndarray:
    terms = ("europa", "jupiter", "orbit")
    return np.array(
        [[text.lower().count(term) for term in terms] for text in texts],
        dtype=np.float32,
    )


async def no_llm(*args, **kwargs) -> str:
    raise RuntimeError("This example supplies its own graph and query keywords.")


async def main() -> None:
    source = {"source_id": "orbit", "file_path": "moons.md"}
    fact = "Europa orbits Jupiter."
    with TemporaryDirectory() as directory:
        rag = LightRAG(
            working_dir=directory,
            tokenizer=Tokenizer("character", CharacterTokenizer()),
            embedding_func=embed,
            llm_model_func=no_llm,
        )
        try:
            await rag.initialize_storages()
            await rag.ainsert_custom_kg(
                {
                    "chunks": [{**source, "content": fact}],
                    "entities": [
                        {**source, "entity_name": name, "description": fact}
                        for name in ("Europa", "Jupiter")
                    ],
                    "relationships": [
                        {
                            **source,
                            "src_id": "Europa",
                            "tgt_id": "Jupiter",
                            "keywords": "orbit",
                            "description": fact,
                        }
                    ],
                }
            )
            await retrieve(rag)
        finally:
            await rag.finalize_storages()


if __name__ == "__main__":
    asyncio.run(main())
