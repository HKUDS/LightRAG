"""
Preview public web results, pick the ones to keep, and index them in LightRAG.

The search runs on its own, before any LightRAG query: only the public
``--search`` phrase is sent to the search provider, never your LightRAG data
or question. Each picked result becomes one document whose text starts with
its full source URL and title, and whose file path is a unique, readable name,
so the URL survives even though LightRAG keeps only the basename of
``file_paths`` for references.

Web search and page reading use WebRouter (https://github.com/Nimbleway/webrouter),
which works without an API key. ``use_environment=False`` keeps it from reading
search-provider keys out of your environment; pass keys you want it to use
through ``provider_config`` instead.

The LLM and embeddings run on a local Ollama server, as in
``examples/lightrag_ollama_demo.py``.

Requirements:
    pip install "webrouter>=0.17"
    ollama pull qwen2.5-coder:7b
    ollama pull bge-m3:latest

Usage:
    # Preview results and choose them at the prompt
    python examples/unofficial-sample/lightrag_web_search_demo.py \\
        --search "python venv official documentation" \\
        --query "How do I create a virtual environment?"

    # Non-interactive: keep results 1 and 2, and read their full pages
    python examples/unofficial-sample/lightrag_web_search_demo.py \\
        --search "python venv official documentation" \\
        --select 1,2 --full-page \\
        --query "How do I create a virtual environment?"
"""

import argparse
import asyncio
import hashlib
import os
import re
from dataclasses import dataclass
from functools import partial
from urllib.parse import urlparse

from lightrag import LightRAG, QueryParam
from lightrag.llm.ollama import ollama_embed, ollama_model_complete
from lightrag.utils import EmbeddingFunc
from web_router import AsyncWebRouter

WORKING_DIR = os.getenv("WORKING_DIR", "./web_search_rag")


@dataclass
class WebSource:
    title: str
    url: str
    excerpt: str


async def search_web(router, phrase: str, max_results: int) -> list[WebSource]:
    """Search the public web for ``phrase`` and return previewable sources."""
    response = await router.search(phrase, max_results=max_results)
    return [
        WebSource(
            title=(result.title or result.url).strip(),
            url=result.url,
            excerpt=(result.content or result.description or "").strip(),
        )
        for result in response.results
        if result.url
    ]


async def read_full_pages(router, sources: list[WebSource]) -> list[WebSource]:
    """Replace each excerpt with the page's full text, keeping it on failure."""
    response = await router.extract([source.url for source in sources])
    pages = {doc.url: doc.content for doc in response.documents if doc.content}
    for failure in response.failures:
        print(f"Could not read {failure.url}: {failure.error}; keeping the excerpt.")
    return [
        WebSource(source.title, source.url, pages.get(source.url, source.excerpt))
        for source in sources
    ]


def preview(sources: list[WebSource], excerpt_chars: int = 300) -> None:
    for number, source in enumerate(sources, start=1):
        excerpt = " ".join(source.excerpt.split())[:excerpt_chars]
        print(f"\n[{number}] {source.title}\n    {source.url}\n    {excerpt}")


def parse_selection(text: str, count: int) -> list[int]:
    """Turn "1,3" or "all" into zero-based indexes; ignore out-of-range numbers."""
    text = text.strip().lower()
    if text in ("", "all"):
        return list(range(count))
    picked = []
    for part in re.split(r"[,\s]+", text):
        if part.isdigit() and 1 <= int(part) <= count and int(part) - 1 not in picked:
            picked.append(int(part) - 1)
    return picked


def source_document(source: WebSource) -> str:
    """Document text: the full URL and title first, then the excerpt."""
    return f"Source: {source.url}\nTitle: {source.title}\n\n{source.excerpt}\n"


def source_file_path(source: WebSource) -> str:
    """A unique, readable name such as ``docs.python.org-3f2a9c1b.md``.

    LightRAG reduces ``file_paths`` to basenames, so the full URL lives in the
    document text and the name only has to be unique per URL.
    """
    host = re.sub(r"[^A-Za-z0-9.-]", "_", urlparse(source.url).netloc) or "web"
    digest = hashlib.sha256(source.url.encode("utf-8")).hexdigest()[:8]
    return f"{host}-{digest}.md"


async def initialize_rag() -> LightRAG:
    rag = LightRAG(
        working_dir=WORKING_DIR,
        llm_model_func=ollama_model_complete,
        llm_model_name=os.getenv("LLM_MODEL", "qwen2.5-coder:7b"),
        summary_max_tokens=8192,
        llm_model_kwargs={
            "host": os.getenv("LLM_BINDING_HOST", "http://localhost:11434"),
            "options": {"num_ctx": 8192},
            "timeout": int(os.getenv("TIMEOUT", "300")),
        },
        embedding_func=EmbeddingFunc(
            embedding_dim=int(os.getenv("EMBEDDING_DIM", "1024")),
            max_token_size=int(os.getenv("MAX_EMBED_TOKENS", "8192")),
            func=partial(
                ollama_embed.func,
                embed_model=os.getenv("EMBEDDING_MODEL", "bge-m3:latest"),
                host=os.getenv("EMBEDDING_BINDING_HOST", "http://localhost:11434"),
            ),
        ),
    )
    await rag.initialize_storages()
    return rag


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--search", required=True, help="public web search phrase")
    parser.add_argument("--query", help="question to ask LightRAG afterwards")
    parser.add_argument("--max-results", type=int, default=5)
    parser.add_argument("--select", help='results to keep, e.g. "1,3" or "all"')
    parser.add_argument(
        "--full-page",
        action="store_true",
        help="index each picked page's full text instead of the search excerpt",
    )
    parser.add_argument("--mode", default="hybrid", help="LightRAG query mode")
    args = parser.parse_args()

    async with AsyncWebRouter(use_environment=False) as router:
        sources = await search_web(router, args.search, args.max_results)
        if not sources:
            print("No results.")
            return
        preview(sources)
        selection = args.select
        if selection is None:
            selection = input("\nResults to index (e.g. 1,3; Enter for all): ")
        picked = [sources[i] for i in parse_selection(selection, len(sources))]
        if not picked:
            print("Nothing selected.")
            return
        if args.full_page:
            picked = await read_full_pages(router, picked)

    os.makedirs(WORKING_DIR, exist_ok=True)
    rag = None
    try:
        rag = await initialize_rag()
        await rag.ainsert(
            [source_document(source) for source in picked],
            file_paths=[source_file_path(source) for source in picked],
        )
        print(f"\nIndexed {len(picked)} source(s) into {WORKING_DIR}.")
        if args.query:
            answer = await rag.aquery(args.query, param=QueryParam(mode=args.mode))
            print(f"\n{answer}")
    finally:
        if rag is not None:
            await rag.finalize_storages()


if __name__ == "__main__":
    asyncio.run(main())
