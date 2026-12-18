# Source location metadata

`doc_status.metadata.source_location` records where a document's managed source file is **now**. It is the storage groundwork for the "Document Artifact Downloads" RFC, which reads it as the authoritative source locator for downloading the original file and for deleting exactly that file. Nothing reads it yet. It is recorded now so that documents ingested from this release on need no migration when that RFC lands. That RFC forbids reconstructing the location from a directory listing, so a document without the field can never get it back without guessing.

## What is recorded

The value is a POSIX path relative to the directory the source was enqueued from. For every API upload and scan, that directory is the workspace input directory: uploads are written there and the scan does not recurse.

| When | Value | Written by |
| --- | --- | --- |
| Enqueue of a file-backed document (`pending_parse` with a known source name) | the source's own name, the same as `metadata.source_file` (`report.[mineru-iet].pdf`) | `_initial_doc_status` in `apipeline_enqueue_documents` |
| After the parse stage archives the source | `__parsed__/<archived name>`, using the name the move actually chose (`__parsed__/report.[mineru-iet]_001.pdf` when the plain name was taken) | the parse worker, from the path `ParseContext.archive_source` received from the move |

Rules:

- The value comes only from facts: the name that was enqueued, and the path the archive move returned. It is never derived from a listing of `__parsed__` or from stripping a `_NNN` suffix.
- If the archive move returns a path the field cannot express (one not directly inside a `__parsed__` directory), the key is **removed** rather than left at its stale enqueue value. A missing location means "unknown"; a wrong location would mean the wrong file.
- If the archive is skipped (the move failed or the source was gone), the value is left unchanged, which is still correct: the file has not moved.
- A source that is already in `__parsed__` (a retry that resolved the archived copy) is "moved" in place, and the value becomes its `__parsed__/<name>`.
- The key is in `_DOC_STATUS_METADATA_CARRY_OVER_KEYS` and in `_DOC_STATUS_METADATA_DIRECTIVE_KEYS`, so every status transition and a FAILED → PENDING reset keep it.
- It is internal: `DocStatusResponse` strips it (`_INTERNAL_METADATA_KEYS`), as the RFC requires. `source_file`, `source_sha256` and `source_size` stay public.
- Duplicate-attempt rows (an upload refused as a duplicate) get no location: their file is archived by the route, and the row is a marker, not a document with artifacts.

## What is not recorded yet

The RFC also defines `metadata.source_archive_location`: the canonical archive target, chosen and persisted **before** the move, with a different-name file at that target moved aside first. Today's archive move picks the first free name (`_001` and so on) at move time. Recording that pick as `source_archive_location` would store a value whose meaning differs from the RFC's, and it would then need migrating. It is therefore left to the RFC's implementation. `source_location` needs no such change: it is the exact current location under both schemes.

## Accepted residue

The archive move and the metadata write are not one transaction. The parse worker records the new location in memory right after the parser returns, before the post-parse cancellation check. The next `doc_status` write of the row carries it: the post-parse PARSING write, the FAILED write of a cancellation, or the duplicate marker.

If the process dies between the move and that write, the row still names the enqueue location, where the file no longer is. Such a row is left PARSING, an interrupted state the next pipeline run resets and reprocesses on its own, and that run rewrites the location from its own archive move. When that write fails instead and the document ends FAILED, a manual retry rewrites it the same way. Until then, a reader of the field (the future artifact API) finds no file at the recorded location and must fail closed, as the RFC's recovery table already requires for a missing source.

The retry finds its source by name, not through this field. When the interrupted move had chosen a numbered name because the plain name was taken, the retry resolves the plain-named file instead, parses it, and records its location. The field then matches what was processed, but that file may not hold the bytes the record was enqueued from. This is existing behavior of name-based resolution, not something this field introduces. The RFC removes it by resolving the parser's input through `source_location`, which is a possible follow-up once the field is in place.
