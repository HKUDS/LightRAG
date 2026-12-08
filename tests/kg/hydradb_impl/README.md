# HydraDB graph-storage feasibility (experimental, not a supported backend)

This test-only first slice investigates the compatibility questions in #4986 before registering any storage implementation. No production graph, vector, KV or document-status storage is changed. See [HydraDB's query guide](https://github.com/hydra-db/hydradb/blob/main/USING-HYDRADB.md).

| Contract | Probe | Status |
| --- | --- | --- |
| Numeric entity identity | Stable 63-bit hash of the workspace/entity pair; preflight check for existing IDs | Offline helper checked; live collision handling not verified |
| Typed response decoding | Explicit vertex_id and string types, reject error/malformed/paginated/oversized results | Offline checked |
| Node and edge upserts | Repeated node and edge writes, isolated node read | Live pending |
| Provenance | Relationship source_id round trip | Live pending |
| Traversal | Bounded two-hop read | Live pending |
| Namespace isolation | Same numeric ID queried in separate namespace | Live pending |
| Targeted deletion | Remove one edge or node, verify unrelated fixture survives | Live pending |

The probe is not an implementation of BaseGraphStorage. It does not establish undirected edge semantics, general property serialization, complete pagination, concurrent upsert guarantees, search_labels, ranked edges, lifecycle, or production authorization. A production adapter must verify those contracts and implement durable collision detection, rather than assume the hash is collision-free. Do not treat a successful probe as production certification.

## Running

Offline: `pytest tests/kg/hydradb_impl/test_hydradb_contract.py -m offline`.

For the live probe, provision **two dedicated disposable namespaces** on a disposable HydraDB instance; the test performs writes and deletes. Never configure a shared or production graph. Configure the following environment variables from the operator; keep the credential out of source control:

- HYDRADB_TEST_URL, HYDRADB_TEST_GRAPH, HYDRADB_TEST_CELL, HYDRADB_TEST_TOKEN
- HYDRADB_TEST_NAMESPACE and HYDRADB_TEST_OTHER_NAMESPACE (distinct)
- HYDRADB_TEST_DISPOSABLE=1 (explicit opt-in)

Run `pytest tests/kg/hydradb_impl/test_hydradb_contract.py --run-integration -m integration`.

The test uses fresh fixture IDs, preflights both namespaces before writing, disables redirects, rejects unexpected response envelopes and tries to remove only its own fixture IDs in a finally block. HTTP socket timeout is not a remote execution deadline. If a write or cleanup has an ambiguous outcome, discard the disposable graph before reusing it. No live server was available for the initial offline validation.
