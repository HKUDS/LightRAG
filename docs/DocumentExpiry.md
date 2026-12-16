# Document Expiry

A document can carry an expiry time (`expires_at`). Once that time has passed,
the document can be deleted through the normal deletion path: on request
(`POST /documents/expired/delete`) or by an optional sweeper in the server.

Use it for content that is only valid for a while: weekly reports, support
tickets, news digests, price lists, drafts that get replaced.

## Setting an expiry

The value is an ISO-8601 timestamp. A value without a time zone is read as UTC.
It is stored as `doc_status.metadata["expires_at"]`, normalized to UTC
(for example `2027-01-31T00:00:00+00:00`). An invalid value is refused before
anything is written. A timestamp in the past is accepted; the document is then
selected by the next sweep.

| Where | How |
| --- | --- |
| Core | `await rag.ainsert(texts, expires_at="2027-01-31T00:00:00Z")` or `apipeline_enqueue_documents(..., expires_at=...)`. One value for every document, or a list aligned with the input (`None` entries for no expiry). |
| `POST /documents/text`, `POST /documents/texts` | JSON field `expires_at` (one value for every text in the request). |
| `POST /documents/upload` | Form field `expires_at`. |
| An existing document | `PUT /documents/{doc_id}/expiry` with `{"expires_at": "..."}`, or `{"expires_at": null}` to clear it. Core: `await rag.aset_document_expiry(doc_id, value)`. |

An expiry given at insert time is written only on a new document. When the
insert is refused as a duplicate, the stored document keeps its own expiry; use
`PUT /documents/{doc_id}/expiry` to change it.

`PUT /documents/{doc_id}/expiry` answers:

- `200` with the stored value;
- `404` when the document does not exist;
- `409` when the document is not `processed` or `failed`, or when the pipeline
  is processing, scanning, clearing or deleting. Retry when it is idle.

### Why the change is limited to finished documents and an idle pipeline

`doc_status.metadata` is rewritten as a whole by the pipeline's status
transitions, by deletion (the purge journal) and by source-conflict repair
(the duplicate-demotion keys). Changing the expiry is a read-modify-write of
that same field. To make sure no other writer rewrites it between the read and
the write, `aset_document_expiry`:

1. takes the document's source lock (`source_candidate_set_lock`, the lock that
   source-conflict repair takes), then the `pipeline_status` lock, in the
   documented lock order;
2. refuses while `busy`, `scanning` or `destructive_busy` is set. A pipeline
   run, a scan, a clear and a deletion each set one of these under the same
   `pipeline_status` lock before they write, so none of them can start until
   the expiry write is done;
3. re-reads the row inside the locks and refuses a document that is no longer
   `processed` or `failed`;
4. writes with `update_doc_status_fields(..., missing_ok=False)`, so a row that
   has disappeared is never written again.

The cost is that the expiry of an existing document cannot be changed while
the pipeline is busy. Setting the expiry at insert time has no such limit.

## Expiry is a directive

`expires_at` is in both `_DOC_STATUS_METADATA_CARRY_OVER_KEYS` and
`_DOC_STATUS_METADATA_DIRECTIVE_KEYS` (`lightrag/utils_pipeline.py`), next to
`process_options`. It survives every status transition and a manual retry
(`FAILED` to `PENDING`): a retry must not make a document permanent.

## Finding expired documents

`await rag.aget_expired_doc_ids(now=None, limit=None)` returns
`{doc_id: expires_at}` for `processed` and `failed` documents whose expiry is at
or before `now`, earliest expiry first. It deletes nothing.

- It pages through those two statuses with
  `get_docs_by_statuses_page(..., strict=True)`, so a backend error raises
  instead of returning a partial list, and reads each page's rows for their
  metadata. No new column or index is needed on any backend.
- A document still in the pipeline (`pending`, `parsing`, `analyzing`,
  `processing`) is never selected, even after its expiry. It is selected by the
  first sweep after it finishes.
- A stored value that does not parse is treated as "no expiry". The sweep never
  deletes a document on a value it cannot read.

## Deleting expired documents

`POST /documents/expired/delete`:

```json
{"dry_run": false, "limit": 1000, "delete_file": false, "delete_llm_cache": false}
```

| `status` | Meaning |
| --- | --- |
| `nothing_expired` | No document has expired. |
| `dry_run` | `expired` lists what would be deleted. Nothing was changed. |
| `deletion_started` | The ids in `expired` were handed to the background deletion. |
| `busy` | Another writer holds the pipeline. Nothing was scheduled; retry later. |

A real run takes the same destructive reservation as
`DELETE /documents/delete_document` and hands the ids to the same background
deletion (`background_delete_documents`). The KG purge, the rebuild of shared
entities and relations, `delete_file`, `delete_llm_cache` and the
pipeline-status messages are therefore exactly those of a manual deletion. See
[the purge recovery contract](design/PurgeRecoveryContract.md).

## The sweeper

| Variable | Default | Meaning |
| --- | --- | --- |
| `DOCUMENT_EXPIRY_SWEEP_INTERVAL` | `0` | Seconds between sweeps. `0` disables the sweeper. |
| `DOCUMENT_EXPIRY_DELETE_FILE` | `false` | Also delete each expired document's file from the input directory. |

Each round runs the same step as `POST /documents/expired/delete` with the
default `limit`. A round that finds the pipeline busy is skipped and logged; the
next round selects the same documents again. Any other error is logged with its
traceback and the next round tries again. An expired document is therefore
never lost, only deleted later. A round deletes at most `limit` documents; the
rest are picked up by the next rounds.

With several Gunicorn workers, each worker runs its own sweeper. The destructive
reservation lets only one deletion run at a time; the other workers' rounds
see `busy` and skip.

Pick an interval that matches how precise the deadline needs to be (minutes to
hours). A document can live up to one interval, plus the time the pipeline is
busy, past its expiry.
