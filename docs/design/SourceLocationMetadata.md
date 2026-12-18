# Source location metadata

`doc_status.metadata.source_location` records where a document's managed source file is **now**. It is the storage groundwork for the "Document Artifact Downloads" RFC, which reads it as the authoritative source locator for downloading the original file and for deleting exactly that file. Nothing reads it yet. It is recorded now so that documents ingested from this release on need no migration when that RFC lands. That RFC forbids reconstructing the location from a directory listing, so a document without the field can never get it back without guessing.

## What is recorded

The value is a POSIX path relative to the workspace input directory. It is recorded only for **managed sources**: files the API wrote there (upload) or found there (scan; it does not recurse). The marker is the source digest (`source_sha256` / `source_size`), which only those two paths supply. A caller of `apipeline_enqueue_documents` without a digest (SDK use of `pending_parse`) may enqueue from any directory. A path relative to that directory would name a different file once read against the input directory, so such a row gets no location, from enqueue or from its archive move. A scan whose read of the file fails enqueues without a digest, and the row then gets no location either.

| When | Value | Written by |
| --- | --- | --- |
| Enqueue of a managed source (`pending_parse` with a known source name and a source digest) | the source's own name, the same as `metadata.source_file` (`report.[mineru-iet].pdf`) | `_initial_doc_status` in `apipeline_enqueue_documents` |
| After the parse stage archives the source of a row that has a location | `__parsed__/<archived name>`, using the name the move actually chose (`__parsed__/report.[mineru-iet]_001.pdf` when the plain name was taken) | the parse worker, from the path `ParseContext.archive_source` received from the move |
| After a scan archives the tracked source of a PROCESSED document (the parse-time move was skipped, so the file was still in the input directory) | `__parsed__/<archived name>`, from the path the scan's move returned | `record_scan_archived_source`, called by the scan's PROCESSED branch |

Rules:

- The value comes only from facts: the name that was enqueued, and the path the archive move returned. It is never derived from a listing of `__parsed__` or from stripping a `_NNN` suffix.
- If the archive move returns a path the field cannot express (one not directly inside a `__parsed__` directory), the key is **removed** rather than left at its stale enqueue value. A missing location means "unknown"; a wrong location would mean the wrong file.
- If the archive is skipped (the move failed or the source was gone), the value is left unchanged, which is still correct: the file has not moved.
- A scan rewrites a row only when the row is PROCESSED and its location is still exactly the name of the file the scan archived. Any other spelling (a hinted alias), an already archived location, or a row without the field names a different file, and the row is left alone. The write is a targeted `metadata` update of that one row during the scan's classification phase, which API deletion, clear and custom-chunk writes refuse to overlap. A failed write is reported as a scan error.
- When the parse worker runs a reuse or passthrough parser (the stored `full_docs` format is no longer `pending_parse`, so an earlier parse already persisted its result and reached its archive move) and the row still names a location outside `__parsed__`, the key is **removed**. Either that move was skipped, or the earlier run stopped before recording it, and nothing left can tell the two apart or recover the name the move chose. A location already under `__parsed__` is kept.
- A source that is already in `__parsed__` (a retry that resolved the archived copy) is "moved" in place, and the value becomes its `__parsed__/<name>`.
- The key is in `_DOC_STATUS_METADATA_CARRY_OVER_KEYS` and in `_DOC_STATUS_METADATA_DIRECTIVE_KEYS`, so every status transition and a FAILED → PENDING reset keep it.
- It is internal: `DocStatusResponse` strips it (`_INTERNAL_METADATA_KEYS`), as the RFC requires. `source_file`, `source_sha256` and `source_size` stay public.
- Duplicate markers get no location: neither duplicate-attempt rows (an upload refused as a duplicate, whose file the route archives) nor the FAILED marker a post-parse content duplicate turns into (its archive move runs after the marker is written). A marker is not a document with artifacts, and the RFC lists a post-parse duplicate's archived copy as an orphan candidate.

## What is not recorded yet

The RFC also defines `metadata.source_archive_location`: the canonical archive target, chosen and persisted **before** the move, with a different-name file at that target moved aside first. Today's archive move picks the first free name (`_001` and so on) at move time. Recording that pick as `source_archive_location` would store a value whose meaning differs from the RFC's, and it would then need migrating. It is therefore left to the RFC's implementation. `source_location` needs no such change: it is the exact current location under both schemes.

Every row with a location also has a source digest, so a reader can check the file it finds against `source_sha256` before serving or deleting it. The RFC's artifact API should do so: a location that names the wrong bytes then fails closed instead of handing out another file.

## Accepted residue

The archive move and the metadata write are not one transaction. The parse stage first persists the parsed result to `full_docs` (which changes its format), then moves the source. The parse worker records the new location in memory right after the parser returns, before the post-parse cancellation check. The next `doc_status` write of the row then carries it: the post-parse PARSING write or the FAILED write of a cancellation (a duplicate marker drops it, see above).

If the process dies after the `full_docs` write but before that `doc_status` write, the row still names the enqueue location. It is left PARSING, an interrupted state the next pipeline run resets and reprocesses on its own. That run takes the reuse or passthrough path, which does not archive, so it removes the key (rule above): the document ends with no recorded location, the same as one ingested before the field existed. This happens whether or not the move had completed. When the post-parse write fails instead and the document ends FAILED, the same holds on its retry. The location is lost, never wrong. Only recording the chosen target before the move closes this window, which is the RFC's `source_archive_location`.

If the process dies before the `full_docs` write, the file has not moved, and the retry parses and archives as usual.

A failed scan write leaves the row naming the input location, where the file no longer is. The scan reports it as an error. A reader of the field (the future artifact API) then finds no file at the recorded location and must fail closed, as the RFC's recovery table already requires for a missing source.
