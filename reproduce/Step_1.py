import os
import json
import time
import asyncio

from lightrag import LightRAG


def insert_text(rag, file_path):
    with open(file_path, mode="r") as f:
        unique_contexts = json.load(f)

    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        try:
            rag.insert(unique_contexts)
            return
        except Exception as e:
            if attempt == max_attempts:
                raise
            print(f"Insertion failed, retrying ({attempt}/{max_attempts}), error: {e}")
            time.sleep(10)


cls = "agriculture"
WORKING_DIR = f"../{cls}"

if not os.path.exists(WORKING_DIR):
    os.mkdir(WORKING_DIR)


async def initialize_rag():
    rag = LightRAG(working_dir=WORKING_DIR)

    await rag.initialize_storages()  # Auto-initializes pipeline_status
    return rag


def main():
    # Initialize RAG instance
    rag = asyncio.run(initialize_rag())
    insert_text(rag, f"../datasets/unique_contexts/{cls}_unique_contexts.json")


if __name__ == "__main__":
    main()
