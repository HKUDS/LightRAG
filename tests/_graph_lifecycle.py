"""Offline models and extraction for graph lifecycle tests."""

import numpy as np


class _Characters:
    def encode(self, content):
        return [ord(c) for c in content]

    def decode(self, tokens):
        return "".join(chr(c) for c in tokens)


async def _embed(texts):
    return np.ones((len(texts), 8))


async def _no_llm(*args, **kwargs):
    raise AssertionError("This lifecycle fixture must not call an LLM")


async def _extract(chunks, *args, **kwargs):
    results = []
    for chunk_id, payload in chunks.items():
        entities = {
            name: [
                {
                    "entity_name": name,
                    "entity_type": "company",
                    "description": f"{name} company",
                    "source_id": chunk_id,
                    "file_path": payload["file_path"],
                    "timestamp": 1,
                }
            ]
            for name in ("Atlas", "Borealis")
        }
        relations = {
            ("Atlas", "Borealis"): [
                {
                    "src_id": "Atlas",
                    "tgt_id": "Borealis",
                    "weight": 1.0,
                    "description": "Atlas cooperates with Borealis",
                    "keywords": "cooperates",
                    "source_id": chunk_id,
                    "file_path": payload["file_path"],
                    "timestamp": 1,
                }
            ]
        }
        results.append((entities, relations))
    return results
