# SVG rasterization budget (native Markdown engine)

The native Markdown engine turns every SVG image it embeds (base64 `data:`
URL, `.textpack` file, download) into a PNG with CairoSVG. This document
explains why that rendering runs in a child process, the limits on it, and
what they do not cover. The rules for callers are in the docstring of
`lightrag/parser/markdown/svg_budget.py`.

## Why a child process

The pixel check (`NATIVE_MD_IMAGE_MAX_SVG_PIXELS`) reads only the declared
canvas of the root `<svg>`. The work behind that canvas is unbounded: nested
`<use>` references multiply, so an SVG of about 1.4 KB that declares a 10x10
canvas and nests ten references five levels deep makes CairoSVG walk 100,000
elements, which costs tens of CPU seconds before CairoSVG's own reference cap
aborts it. A document can carry any number of such images, inline images cost
no download budget, and the parse runs in a thread that cannot be interrupted.
`.textpack` uploads reach this parser by default, so one small unauthenticated
upload could keep a parse slot and a core busy for hours.

What CairoSVG will do with a given SVG cannot be predicted reliably from
outside (references, patterns, filters and markers all multiply work), so
the defence is a hard limit on the rendering, not a pre-scan.

## Limits

| Limit | Default | Env | Enforced by |
|---|---|---|---|
| Declared canvas | 16,000,000 px | `NATIVE_MD_IMAGE_MAX_SVG_PIXELS` | parent, before rendering |
| CPU per image | 5 s | `NATIVE_MD_IMAGE_SVG_MAX_CPU_SECONDS` | child's profiling timer |
| CPU per document | 60 s | `NATIVE_MD_IMAGE_SVG_TOTAL_CPU_SECONDS` | parent's accounting; child's `RLIMIT_CPU` |
| Memory | 1024 MiB | `NATIVE_MD_IMAGE_SVG_MAX_MEMORY_MB` | child's `RLIMIT_AS` (twice the value) |
| PNG size | `NATIVE_MD_IMAGE_MAX_BYTES` | | parent, before reading the response |
| Wall clock per image | 4 x CPU limit + 30 s | derived | parent kills the child |

Like the other per-document budgets of this engine, a value of 0 or below
falls back to the default instead of disabling the limit. A refused image is
skipped with a warning and counted in `images_svg_budget_exceeded`; it does
not fail the document, matching how an image that fails to render was
already treated.

## Protocol

One child per document, started by `SvgRasterizer` on the first SVG and
stopped by `close()` when the document's parse ends (the resolver's `close()`,
called in a `finally` by `NativeMarkdownParser._extract_text`; a
`weakref.finalize` covers a rasterizer that is dropped unclosed). Starting a
child costs about 0.4 s, mostly importing CairoSVG, so one child per image
would make a document with dozens of ordinary SVGs noticeably slower.

The child is `python -P svg_worker.py`: run by path so that it imports
neither the `lightrag` package nor the sibling `parser.py`. It reads a JSON
header (the parent's `sys.path`, the lifetime CPU limit, the memory limit),
then serves requests one at a time: a JSON line `{"size", "cpu_seconds"}`
followed by the SVG bytes, answered by a JSON line `{"kind", "cpu", "size",
"message"}` followed by the PNG. The child moves its own stdout to the null
device so a library that prints cannot corrupt a response.

- **Per image.** Before each render the child arms `ITIMER_PROF` with the
  request's allowance. The signal handler raises a `BaseException` subclass,
  so no `except Exception` inside CairoSVG can swallow it; the render unwinds
  and the child answers `budget` and keeps serving. The timer repeats every
  0.05 CPU seconds after the first expiry, until the render has ended: Python
  discards an exception raised while a destructor callback runs ("Exception
  ignored in ..."), and cairocffi frees cairo objects through such callbacks
  (`ffi.gc`). With a one-shot timer about 2% of over-budget renders lost
  their only expiry that way (measured on CPython 3.12 with the nested-`<use>`
  SVG of the tests) and ran on to CairoSVG's own reference cap or the
  backstops below, reported as a rendering failure instead of a refusal. The
  handler raises only while a render is under its timer, so a repeat that
  arrives after the render ended cannot break the protocol loop.
- **Per document.** The parent adds up the CPU each response reports and
  sends each request at most what the document has left. Once the budget is
  spent, the remaining SVGs are refused without a request.
- **Backstops.** `RLIMIT_CPU` is set to the document budget plus 10 s, so a
  child the timer cannot stop dies at the kernel's limit. The parent waits for
  each response for at most four times the request's allowance plus 30 s,
  then kills the child; a child that dies, breaks the protocol or times out is
  charged the request's whole allowance and is restarted for the next image.
- **Concurrency.** Each request holds a slot of
  `lightrag/parser/child_slots.py`, the process-wide cap of
  `MAX_PARALLEL_PARSE_NATIVE` shared with PDF extraction
  ([PdfExtractionBudget.md](PdfExtractionBudget.md)). The host's worst case
  stays that many busy cores whichever parser the uploads reach. An idle
  child between requests holds no slot.
- **Parent death.** A child between requests sees end of file on its stdin
  and exits. One in the middle of a render stops at its per-image timer.

## Accepted limits

- **The budget bounds the cost of one upload, not the number of uploads.**
  An uploader can still spend up to 60 CPU seconds per document, on
  `MAX_PARALLEL_PARSE_NATIVE` cores, for as long as they keep uploading.
  Limiting upload rates belongs to the reverse proxy and to authentication,
  not to the parser; the PDF budget makes the same choice.
- **The budget is CPU time, so a small host stretches it in wall-clock time.**
  One wave of `MAX_PARALLEL_PARSE_NATIVE` such uploads holds every native
  parse slot for about `MAX_PARALLEL_PARSE_NATIVE x 60 s / cores`: 60 s with
  five or more cores, about 150 s on two. The cap is not derived from the
  core count, and could not be reliably: inside a container `os.cpu_count()`
  reports the host's cores, not the CPU quota. On a host or container with
  fewer cores than `MAX_PARALLEL_PARSE_NATIVE`, lower
  `MAX_PARALLEL_PARSE_NATIVE` to the cores available, and lower
  `NATIVE_MD_IMAGE_SVG_TOTAL_CPU_SECONDS` if its documents carry few SVGs.
- **Windows has no profiling timer.** There the per-image limit is the
  wall-clock timeout (4 x 5 s + 30 s = 50 s at the defaults), after which the
  child is killed and restarted; the per-document accounting still applies,
  charging each killed request its full allowance.
- **A long C call delays the timer.** The signal is handled between Python
  bytecodes. CairoSVG walks the tree in Python and calls cairo for drawing, so
  a single drawing call (a huge blur, say) runs to its end, bounded by the
  canvas check, `RLIMIT_CPU` and the wall clock.
- **The canvas check is an estimate.** `_svg_pixel_dimensions` reads the
  root's `width`, `height` and `viewBox` attributes the way CairoSVG resolves
  them (a number, or a number with one of its units; anything else, such as
  `%`, `auto` or `100PX`, comes from the `viewBox`, per axis). It does not
  read CSS: a root `style="width:..."` or a `<style>` rule that matches the
  root overrides the attributes in CairoSVG, and CairoSVG also reads a few
  malformed lengths (`100px-1`) that the check takes from the `viewBox`. Such
  an SVG passes the check with a canvas larger than the one checked, and is
  then bounded like any other render: by the child's address-space limit
  (a surface that does not fit is not allocated), the CPU limits and the PNG
  size limit.
  Parsing CSS in the parent to close this was rejected: only CairoSVG's own
  cascade gives the answer, and the limits above already hold without it.
  What the check must never do is skip an image CairoSVG renders within the
  budget, or raise: an unresolvable length falls back to the `viewBox`
  instead of rejecting the image, and a non-finite size is a skipped image.
- **The startup probe renders in-process.** `check_svg_rasterizer()` renders
  a fixed one-pixel SVG to find a missing libcairo. It takes no input.
- **The raw-image cache is unaffected.** `.native_raw/` stores the PNG of a
  downloaded SVG, so a cache hit does not render at all, and a refused image is
  never stored. The new limits are therefore not part of
  `native_md_options_signature()`, for the reasons given there for the other
  per-document budgets.
