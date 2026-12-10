# Content-Hash Holder Selection

Read this before touching `DocStatusStorage.get_doc_by_content_hash` on any backend, `DocStatusStorage._skip_hash_marker`, the two helpers in `lightrag/utils_pipeline.py` that call it (`get_existing_doc_by_content_hash`, `get_duplicate_doc_by_content_hash`), or the marker written by `_mark_duplicate_after_parse` in `lightrag/pipeline.py`.

## What the lookup answers

Content dedup asks one question: **does another document hold this content?** The answer is persisted (`original_doc_id` on the duplicate's row) and acted on destructively: a match fails the asking document and deletes its body, `None` admits it. So the lookup is fail-closed and deterministic (the earliest row by `(created_at, id)`), as the base docstring states.

A row that merely carries the hash is not always a holder. With `exclude_doc_id` set (every dedup caller sets it), three kinds of row are not a match:

| Row | Why it is not a holder |
|---|---|
| The row with that id | It is the document being processed; its own hash is already persisted when the post-parse check runs. |
| `is_duplicate` with `duplicate_kind == "content_hash"` | A post-parse duplicate marker. It keeps the hash but its `full_docs` body was deleted when it was marked, so it holds no content. |
| `is_duplicate` with `original_doc_id == exclude_doc_id` | A record that the content belongs to the asking document. |

Every other row is a holder, **including a row demoted by a source-conflict repair**: the repair sets `is_duplicate` and `original_doc_id` but keeps the row's content and status, so for any document other than the kept primary it is a real holder. The repair does not write `duplicate_kind`, which is what tells the two kinds of `is_duplicate` row apart.

Without `exclude_doc_id` the lookup returns any row carrying the hash, markers included. No dedup decision is taken from that form.

## What each exclusion prevents

- **Marker rows.** A marker outlives its original. Without the exclusion, deleting the original leaves the content with no holder while the marker keeps answering for it: the same bytes under any new file name are marked a duplicate of a row with no body, and the content can never be ingested again.
- **Rows pointing back at the asker.** Returning one makes the asking document a duplicate of a record of itself. Both rows then carry `is_duplicate` naming each other and their canonical source has no primary, which the repair endpoint cannot settle (it accepts only a current primary candidate) and a re-upload cannot undo (the doc id is derived from the file name, so it asks about the id the pointer names). It is reachable without a race: a repair demotes the losing candidates in favor of a primary that is not parsed yet, and that primary later reaches its post-parse check with the hash a demoted row still holds.

## Exclusions apply where the row is selected

Skipping a row must not end the search: the answer is the earliest row that survives the exclusions. A backend that fetched one row and filtered it afterwards would hide a real holder behind a marker and admit a duplicate. So:

- **JSON, Redis** scan every row regardless; the exclusions are predicates of that pass (`_skip_hash_marker`).
- **PostgreSQL, MongoDB** put them in the query, before `LIMIT 1` / `limit(1)`.
  - PostgreSQL reads the flag as `(metadata->>'is_duplicate')::boolean`, the same reading as `_PRIMARY_PREDICATE`, so a non-boolean value raises instead of silently deciding. Both compared fields are wrapped in `COALESCE`: a `NULL` would make the whole `NOT (...)` `NULL`, and a `WHERE` that is `NULL` drops the row, which would exclude a repair-demoted holder that has no `duplicate_kind`.
- **OpenSearch** applies them to `_source`, not as a term query. `metadata` is `dynamic: true` with no declared mapping for `duplicate_kind` or `original_doc_id`, so a string there is mapped as `text` with a `.keyword` subfield; a term query on the bare path can match nothing, which fails open exactly where a row must be excluded.
  - It first reads the `_CONTENT_HASH_PROBE_SIZE` earliest rows from the live index. A short page, or any surviving row, answers the lookup with one search, which is every ordinary case.
  - A full page of skipped rows cannot establish absence. The lookup then opens a point-in-time view and pages it **from the beginning**, not from the probe's last row: a holder can acquire the hash between the probe and the view at a sort position before that row.
  - Searches pass `allow_partial_search_results=False` and the view is created with `allow_partial_pit_creation=false`; a search that reports `timed_out` raises. A partial page would otherwise be read as a confirmed absence.

## Accepted residues

- **A marker that kept its body.** `_mark_duplicate_after_parse` logs and continues when deleting the marker's `full_docs` row fails. A manual retry skips a `FAILED` row with no body, but resets one that still has it, and the reset carries `is_duplicate` / `duplicate_kind` across (`DUPLICATE_DEMOTION_METADATA_KEYS`). If the original is gone by then, the row is processed and holds content while still reading as a marker, so the lookup skips it and the same content can be ingested once more under another name. The direction is harmless (a duplicate, never a loss); deleting either document removes it.
- **A marker stays `FAILED` after its original is deleted.** It is not promoted to hold the content. Uploading the content under a new name works; re-uploading under the marker's own name is a file-name duplicate until the marker is deleted.
- **Cost on OpenSearch grows with the markers of one hash** only once `_CONTENT_HASH_PROBE_SIZE` of them sort before the first holder; each further page reads `_CONTENT_HASH_PAGE_SIZE` rows.
