# LightRAG on Ascend

This example runs LightRAG against an OpenAI-compatible chat service and a
binary vector encoder deployed on Ascend. LightRAG's index and retrieval
run on the CPU client. The two model services perform inference on Ascend.

## Prepare the model services

1. On the Ascend host, install the firmware, driver, and CANN version
   required by your model runtime and device. Use `npu-smi info` to confirm
   device visibility. For vLLM Ascend, follow the
   [device-specific quick start](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/quick_start.html)
   and select an image and model supported by your device.
2. Start the chat service with its model weights and expose
   `POST /v1/chat/completions`. Use the served model name in the smoke
   command. The service must support text responses for graph extraction and
   answer generation.
3. Start the deployment's binary vector encoder. Its `GET /healthz` must
   report `status: "ready"`, a nonempty `identity`, and a positive integer
   `dimensions`. Its authenticated `POST /encode` accepts
   `{"texts": ["..."], "query": false}` with the `X-API-Key` header. It returns
   row-major little-endian float32 vectors with `X-Embedding-Rows`,
   `X-Embedding-Dimensions`, and `X-Embedding-Identity` headers. LightRAG
   sends `query: true` for retrieval and `false` for document indexing.

The service contract is the same one used by the
[RAG-Anything Ascend example](https://github.com/HKUDS/RAG-Anything/blob/d29be9a951bf64e61957525058d65affc25dc9e3/examples/ascend/README.md).
Run the client on a host that can reach both services and load the service
keys from your deployment's secret store.

## Install the client

Run these commands from the root of this LightRAG checkout. Keep the client
environment separate from the Ascend inference runtime.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r examples/ascend/requirements.txt -e .
```

LightRAG may download its tiktoken tokenizer data on the first run. Populate
`TIKTOKEN_CACHE_DIR` ahead of time when the client runs offline.

## Run the smoke test

Set `ASCEND_EMBEDDING_API_KEY` for the vector service and, if the chat
service requires bearer authentication, set `ASCEND_CHAT_API_KEY`. Supply
the chat base URL ending in `/v1`, the served model name, the encoder base
URL hosting `/healthz` and `/encode`, and the encoder's per-input token
limit.

```sh
python examples/ascend/smoke.py \
  --chat-url "$ASCEND_CHAT_URL" \
  --chat-model "$ASCEND_CHAT_MODEL" \
  --embedding-url "$ASCEND_EMBEDDING_URL" \
  --embedding-max-tokens "$ASCEND_EMBEDDING_MAX_TOKENS"
```

The script indexes a synthetic document in a temporary workspace. It uses
fixed query keywords for the fixture so the test can check LightRAG's
`mix` retrieval mode independently of keyword extraction. A pass
requires entities and relationships, a chunk matching the expected source
and its unique verification code, and a generated answer containing that
code. The script prints `LIGHTRAG_ASCEND_SMOKE_OK` on success.

For a run on Ascend, record the output and `git rev-parse HEAD` along with
the device, driver, CANN version, and model-service image or runtime version
from the same run.
