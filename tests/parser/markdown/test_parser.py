"""Tests for ``NativeMarkdownParser`` extract/resolver behaviour.

Covers base64 decoding, ``.textpack`` extraction + file-reference resolution
with a traversal guard, zip-bomb rejection, and the SSRF-guarded remote image
download (monkeypatched ``urllib``), including the env-controlled failure
policy.
"""

from __future__ import annotations

import base64
import codecs
import http.client
import io
import zipfile
from pathlib import Path
from unittest.mock import Mock

import pytest

from lightrag.parser.markdown import parser as md_parser
from lightrag.parser.markdown import svg_budget
from lightrag.parser.markdown.parser import (
    NativeMarkdownParser,
    _host_is_public,
    _image_bytes_and_ext,
    _image_ext_from_magic,
    _looks_like_svg,
    _pin_socket,
    _unwrap_embedded_ipv4,
)
from lightrag.parser.text_decoding import TextDecodeError

from tests.parser.markdown.conftest import PNG_BYTES as _PNG_BYTES


pytestmark = pytest.mark.offline

_PNG_B64 = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
_SECOND_PNG_BYTES = base64.b64decode(_PNG_B64.partition(",")[2])


def _make_parser() -> NativeMarkdownParser:
    return NativeMarkdownParser()


_SVG_BYTES = (
    b'<?xml version="1.0"?>\n'
    b'<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4">'
    b'<rect width="4" height="4" fill="red"/></svg>'
)


@pytest.fixture
def svg_children(monkeypatch) -> list:
    """Every SVG rendering process the test starts, in order."""
    children: list = []
    real_popen = svg_budget.subprocess.Popen

    def popen(*args, **kwargs):
        children.append(real_popen(*args, **kwargs))
        return children[-1]

    monkeypatch.setattr(svg_budget.subprocess, "Popen", popen)
    return children


@pytest.fixture(scope="module")
def require_svg_rasterizer():
    if md_parser.check_svg_rasterizer() is not None:
        pytest.skip("SVG rendering requires CairoSVG with a working native libcairo")


def test_magic_detection():
    assert _image_ext_from_magic(_PNG_BYTES) == "png"
    assert _image_ext_from_magic(b"\xff\xd8\xff\xe0junk") == "jpg"
    assert _image_ext_from_magic(b"not an image") is None
    # SVG is text, not a raster magic — recognised only by the SVG sniffer.
    assert _image_ext_from_magic(_SVG_BYTES) is None


def test_looks_like_svg():
    assert _looks_like_svg(_SVG_BYTES) is True
    assert _looks_like_svg(b"\xef\xbb\xbf  \n<svg></svg>") is True  # BOM + space
    assert _looks_like_svg(_PNG_BYTES) is False
    assert _looks_like_svg(b"<html><body>no svg</body></html>") is False


def test_svg_rasterized_to_png_via_coerce(require_svg_rasterizer, svg_children):
    coerced = _image_bytes_and_ext(
        _SVG_BYTES, max_bytes=25 * 1024 * 1024, max_svg_pixels=16_000_000
    )
    # Without a document's renderer the image is still rendered in a bounded
    # child, which is stopped once the image is done.
    assert len(svg_children) == 1
    assert svg_children[0].poll() is not None
    assert coerced is not None
    data, ext = coerced
    assert ext == "png"
    assert data.startswith(b"\x89PNG")


def test_svg_coerce_skips_when_rasterization_fails(monkeypatch):
    # cairosvg unavailable / render failure -> coerce returns None (caller skips).
    monkeypatch.setattr(md_parser, "_rasterize_svg", lambda raw, **kw: None)
    assert (
        _image_bytes_and_ext(_SVG_BYTES, max_bytes=25 * 1024 * 1024, max_svg_pixels=1)
        is None
    )


def test_svg_coerce_skips_when_rasterized_png_too_large(monkeypatch):
    monkeypatch.setattr(md_parser, "_rasterize_svg", lambda raw, **kw: _PNG_BYTES)
    assert (
        _image_bytes_and_ext(_SVG_BYTES, max_bytes=4, max_svg_pixels=16_000_000) is None
    )


def _svg(attrs: str) -> bytes:
    return f'<svg xmlns="http://www.w3.org/2000/svg" {attrs}/>'.encode()


@pytest.mark.parametrize(
    ("svg", "expected"),
    [
        pytest.param(_SVG_BYTES, (4, 4), id="unitless-width-height"),
        pytest.param(_svg('width="1in" height="2in"'), (96, 192), id="absolute-units"),
        pytest.param(_svg('width="1.5in" height=".5in"'), (144, 48), id="decimals"),
        pytest.param(_svg('width="1.e2" height="5E1px"'), (100, 50), id="exponent"),
        pytest.param(_svg('width="2em" height="3ex"'), (32, 24), id="font-relative"),
        # width/height missing or relative (%) -> the viewBox's width/height.
        pytest.param(
            _svg('width="100%" viewBox="-10 -5 30 20"'), (30, 20), id="percentage"
        ),
        # Each axis on its own: a resolved one is not replaced by the viewBox.
        pytest.param(
            _svg('width="100" viewBox="0 0 30 20"'), (100, 20), id="width-only"
        ),
        pytest.param(
            _svg('height="80" viewBox="0 0 30 20"'), (30, 80), id="height-only"
        ),
        # What CairoSVG cannot resolve it takes from the viewBox, so the image
        # still renders: a keyword, an upper-case unit, a zero, a space before
        # the unit. After a resolved length it ignores the rest.
        pytest.param(
            _svg('width="auto" height="50PX" viewBox="0 0 30 20"'),
            (30, 20),
            id="keyword-and-uppercase-unit",
        ),
        pytest.param(
            _svg('width="0" height="10 px" viewBox="0 0 30 20"'),
            (30, 20),
            id="zero-and-space-before-unit",
        ),
        pytest.param(_svg('width="9px 5" height="7"'), (9, 7), id="trailing-text"),
        # Neither resolvable -> None (skipped by the rasterizer).
        pytest.param(_svg(""), None, id="missing-dimensions"),
        pytest.param(_svg('width="-5" height="4"'), None, id="negative"),
        # Non-finite sizes used to escape as OverflowError / ValueError from
        # ceil() and fail the whole document.
        pytest.param(_svg('viewBox="0 0 inf 100"'), None, id="viewbox-inf"),
        pytest.param(_svg('viewBox="0 0 100 nan"'), None, id="viewbox-nan"),
        pytest.param(
            _svg(f'width="{"9" * 310}" viewBox="0 0 10 10"'), None, id="overflow"
        ),
    ],
)
def test_svg_dimensions_parsed_from_width_height_and_viewbox(svg, expected):
    assert md_parser._svg_pixel_dimensions(svg) == expected


def test_svg_oversized_canvas_rejected_before_render(monkeypatch):
    # A tiny SVG declaring a huge canvas is rejected on the pre-render pixel
    # budget, in the server: no rendering process may be started for it. One
    # huge axis is enough, the other coming from a small viewBox.
    spawn = Mock(side_effect=AssertionError("SVG rendering process started"))
    monkeypatch.setattr(svg_budget.subprocess, "Popen", spawn)
    big = _svg('width="10000000" viewBox="0 0 10 10"')
    assert md_parser._rasterize_svg(big, max_pixels=16_000_000) is None
    spawn.assert_not_called()


def test_base64_svg_decoded_and_rasterized(require_svg_rasterizer, svg_children):
    import base64 as _b64

    p = _make_parser()
    b64 = _b64.b64encode(_SVG_BYTES).decode()
    md = f"# H\n\n![x](data:image/svg+xml;base64,{b64})\n"
    _, warnings, meta = p._extract_text(md, bundle_root=None)
    # The document's rendering process must not outlive its parse.
    assert len(svg_children) == 1
    assert svg_children[0].poll() is not None
    (asset,) = meta["md_assets"].values()
    assert asset["fmt"] == "png"
    assert asset["data"].startswith(b"\x89PNG")
    (drawing,) = meta["md_drawings"].values()
    assert drawing["kind"] == "local"
    assert not warnings


def test_textpack_svg_file_rasterized_to_png(tmp_path: Path, require_svg_rasterizer):
    pack = tmp_path / "note.textpack"
    with zipfile.ZipFile(pack, "w") as zf:
        zf.writestr("text.markdown", "# N\n\n![logo](assets/logo.svg)\n")
        zf.writestr("assets/logo.svg", _SVG_BYTES)
    p = _make_parser()
    _, warnings, meta = p.extract(
        pack, parsed_dir=tmp_path, asset_dir=tmp_path, base_name="note"
    )
    (asset,) = meta["md_assets"].values()
    assert asset["fmt"] == "png"
    assert asset["data"].startswith(b"\x89PNG")
    # The on-disk name takes the rasterized extension.
    assert asset["suggested_name"] == "logo.png"
    assert not warnings


def test_host_is_public_rejects_internal(monkeypatch):
    monkeypatch.delenv("NATIVE_MD_IMAGE_ALLOWED_NON_PUBLIC_CIDRS", raising=False)
    assert _host_is_public("8.8.8.8") is True
    assert _host_is_public("127.0.0.1") is False
    assert _host_is_public("10.0.0.1") is False
    assert _host_is_public("169.254.0.1") is False
    assert _host_is_public("::1") is False
    # CGNAT 100.64.0.0/10 is not private/reserved in Python's flags but is not
    # globally routable — default-deny via is_global must still reject it.
    assert _host_is_public("100.64.0.1") is False
    # TEST-NET (192.0.2.0/24) is likewise non-global.
    assert _host_is_public("192.0.2.1") is False


def test_host_is_public_rejects_ipv6_transition_wrapped_internal(monkeypatch):
    # GHSA-vv3m-f8x4-7377: an internal IPv4 smuggled inside an IPv6 transition
    # wrapper must be judged by its embedded IPv4, not the wrapper's own
    # ``is_global``. On a NAT64/DNS64 host these literals route to the internal
    # target, so every wrapped form of a non-public IPv4 must be blocked.
    monkeypatch.delenv("NATIVE_MD_IMAGE_ALLOWED_NON_PUBLIC_CIDRS", raising=False)
    # 127.0.0.1 (loopback) via decoded wrappers whose literal is globally
    # routable (NAT64 well-known /96, IPv4-compatible) — blocked by the embedded
    # IPv4 — plus 6to4, blocked as a force-denied block.
    assert _host_is_public("64:ff9b::7f00:1") is False  # NAT64 well-known /96
    assert _host_is_public("::7f00:1") is False  # IPv4-compatible ::a.b.c.d
    assert _host_is_public("2002:7f00:1::") is False  # 6to4 2002::/16
    # IPv4-mapped form of the same loopback (already blocked pre-fix).
    assert _host_is_public("::ffff:7f00:1") is False
    # Cloud instance-metadata endpoint (169.254.169.254) via NAT64.
    assert _host_is_public("64:ff9b::a9fe:a9fe") is False
    # RFC1918 host (10.66.0.2) via NAT64 and via IPv4-compatible.
    assert _host_is_public("64:ff9b::a42:2") is False
    assert _host_is_public("::a42:2") is False


def test_host_is_public_rejects_6to4_block_even_wrapping_public(monkeypatch):
    # 6to4 (2002::/16) is not globally reachable per IANA and current CPython
    # classifies the whole block non-global. The guard must never be more
    # permissive than the stdlib, so decoding the embedded IPv4 must not
    # re-permit it: 2002::/16 is default-denied as a whole block — including a
    # 6to4 wrapper of a *public* IPv4 — regardless of interpreter. (RFC 7526
    # deprecated only the 6to4 anycast relay path, not the 2002::/16 prefix.)
    monkeypatch.delenv("NATIVE_MD_IMAGE_ALLOWED_NON_PUBLIC_CIDRS", raising=False)
    assert _host_is_public("2002:808:808::") is False  # 6to4 of public 8.8.8.8
    assert _host_is_public("2002:7f00:1::") is False  # 6to4 of loopback
    # Explicit opt-in for a legacy 6to4 deployment still works via the allowlist.
    monkeypatch.setenv("NATIVE_MD_IMAGE_ALLOWED_NON_PUBLIC_CIDRS", "2002::/16")
    assert _host_is_public("2002:808:808::") is True


def test_host_is_public_rejects_rfc8215_local_use_nat64_slash48(monkeypatch):
    # The RFC 8215 local-use NAT64 prefix 64:ff9b:1::/48 is technology-agnostic:
    # the embedded-IPv4 position is not guaranteed (RFC 8215 §5) and IANA marks
    # the whole /48 not-globally-reachable, so the entire block is default-denied
    # rather than decoded. A naive "low 32 bits" decode is a bypass — a proper
    # RFC 6052 §2.2 /48 encoding carries the IPv4 in bits 48-63 + 72-87, so the
    # low 32 bits are an attacker-chosen suffix.
    monkeypatch.delenv("NATIVE_MD_IMAGE_ALLOWED_NON_PUBLIC_CIDRS", raising=False)
    # RFC 6052 /48 encoding of 127.0.0.1 with a public-looking low-32 suffix
    # (8.8.8.8) — a low-32 decode would wrongly read it as public and pass.
    assert _host_is_public("64:ff9b:1:7f00:0:100:808:808") is False
    # RFC 6052 /48 encoding of a *public* address (8.8.8.8) is also denied:
    # a not-globally-reachable local-use block is off by default policy.
    assert _host_is_public("64:ff9b:1:808:8:800::") is False
    # The "low 32 bits" style literals in the same /48 are blocked too.
    assert _host_is_public("64:ff9b:1::7f00:1") is False
    assert _host_is_public("64:ff9b:1::808:808") is False


@pytest.mark.parametrize(
    "host",
    [
        "::ffff:0:7f00:1",  # 127.0.0.1 (loopback)
        "::ffff:0:a00:1",  # 10.0.0.1 (RFC1918)
        "::ffff:0:a9fe:a9fe",  # 169.254.169.254 (cloud metadata)
        "::ffff:0:808:808",  # 8.8.8.8 (public: the whole block is denied)
    ],
)
def test_host_is_public_rejects_ipv4_translated_siit_block(monkeypatch, host):
    # The RFC 2765 IPv4-translated SIIT prefix ::ffff:0:0:0/96 carries the IPv4
    # in the low 32 bits but is neither IPv4-mapped (``ipv4_mapped`` is None)
    # nor IPv4-compatible, and CPython classifies it globally routable. A host
    # whose SIIT translator still uses it would deliver the request to the
    # embedded IPv4, so the whole reserved block is default-denied.
    monkeypatch.delenv("NATIVE_MD_IMAGE_ALLOWED_NON_PUBLIC_CIDRS", raising=False)
    assert _host_is_public(host) is False


def test_ipv4_translated_siit_block_permitted_only_via_allowlist(monkeypatch):
    monkeypatch.setenv("NATIVE_MD_IMAGE_ALLOWED_NON_PUBLIC_CIDRS", "::ffff:0:0:0/96")
    assert _host_is_public("::ffff:0:808:808") is True
    # The IPv4-mapped form (a different prefix) is unaffected by the allowlist.
    assert _host_is_public("::ffff:7f00:1") is False


def test_rfc8215_slash48_permitted_only_via_allowlist(monkeypatch):
    # An operator running a genuine local NAT64 in 64:ff9b:1::/48 can still opt
    # in explicitly; nothing outside the configured block is affected.
    monkeypatch.setenv("NATIVE_MD_IMAGE_ALLOWED_NON_PUBLIC_CIDRS", "64:ff9b:1::/48")
    assert _host_is_public("64:ff9b:1::808:808") is True
    assert _host_is_public("64:ff9b:1:7f00:0:100:808:808") is True
    # The well-known /96 (a different prefix) is unaffected by the /48 allowlist.
    assert _host_is_public("64:ff9b::7f00:1") is False


def test_host_is_public_allows_genuine_and_nat64_wrapped_public(monkeypatch):
    # The fix must not create false positives: genuine global IPv6 and a NAT64
    # wrapper of a *public* IPv4 both resolve to a globally routable address and
    # must still be fetchable.
    monkeypatch.delenv("NATIVE_MD_IMAGE_ALLOWED_NON_PUBLIC_CIDRS", raising=False)
    assert _host_is_public("2606:4700:4700::1111") is True  # Cloudflare DNS
    assert _host_is_public("2001:4860:4860::8888") is True  # Google DNS
    assert _host_is_public("64:ff9b::808:808") is True  # NAT64 of 8.8.8.8


def test_unwrap_embedded_ipv4_isolated():
    from ipaddress import ip_address

    # Fixed-position wrappers decode to the embedded (non-global) IPv4.
    assert _unwrap_embedded_ipv4(ip_address("64:ff9b::7f00:1")) == ip_address(
        "127.0.0.1"
    )
    assert _unwrap_embedded_ipv4(ip_address("::7f00:1")) == ip_address("127.0.0.1")
    assert _unwrap_embedded_ipv4(ip_address("::ffff:7f00:1")) == ip_address("127.0.0.1")
    # NAT64 of a public IPv4 decodes to that public IPv4 (still global).
    assert _unwrap_embedded_ipv4(ip_address("64:ff9b::808:808")) == ip_address(
        "8.8.8.8"
    )
    # ``::`` and ``::1`` are not IPv4 wrappers — left untouched.
    assert _unwrap_embedded_ipv4(ip_address("::1")) == ip_address("::1")
    assert _unwrap_embedded_ipv4(ip_address("::")) == ip_address("::")
    # 6to4 (2002::/16) and the RFC 8215 local-use /48 are deliberately NOT decoded
    # here — they are force-denied as whole blocks at the guard instead, so the
    # helper returns them unchanged (decoding either could loosen the verdict).
    sixtofour = ip_address("2002:7f00:1::")
    assert _unwrap_embedded_ipv4(sixtofour) == sixtofour
    slash48 = ip_address("64:ff9b:1:7f00:0:100:808:808")
    assert _unwrap_embedded_ipv4(slash48) == slash48
    # Genuine global IPv6 and plain IPv4 pass through unchanged.
    genuine = ip_address("2606:4700:4700::1111")
    assert _unwrap_embedded_ipv4(genuine) == genuine
    assert _unwrap_embedded_ipv4(ip_address("8.8.8.8")) == ip_address("8.8.8.8")


def test_allowlist_permits_configured_non_public(monkeypatch):
    monkeypatch.setenv("NATIVE_MD_IMAGE_ALLOWED_NON_PUBLIC_CIDRS", "100.64.0.0/10")
    assert _host_is_public("100.64.0.1") is True
    # An address outside the allowlist is still rejected.
    assert _host_is_public("10.0.0.1") is False


def test_pin_socket_refuses_internal_host(monkeypatch):
    # The connection pins to the same resolution that authorised the host, so
    # an internal target cannot be reached even if it would resolve.
    monkeypatch.delenv("NATIVE_MD_IMAGE_ALLOWED_NON_PUBLIC_CIDRS", raising=False)
    with pytest.raises(OSError, match="non-public host"):
        _pin_socket("127.0.0.1", 80, None, None)


def test_redirect_to_non_public_host_blocked(monkeypatch):
    import email.message

    monkeypatch.delenv("NATIVE_MD_IMAGE_ALLOWED_NON_PUBLIC_CIDRS", raising=False)
    handler = md_parser._GuardedRedirectHandler()
    req = md_parser.urllib.request.Request("http://example.com/a")
    with pytest.raises(md_parser.urllib.error.HTTPError):
        handler.redirect_request(
            req, None, 302, "Found", email.message.Message(), "http://10.0.0.1/evil"
        )


def test_guarded_https_handler_open_does_not_raise_attribute_error(monkeypatch):
    # Regression: ``https_open`` must forward only the kwargs the stdlib handler
    # actually has on this Python version. On 3.12 ``HTTPSHandler`` has no
    # ``_check_hostname`` attribute, so a hard reference raised AttributeError
    # and every real download silently fell back to an external link.
    handler = md_parser._GuardedHTTPSHandler()
    captured: dict = {}

    def _fake_do_open(conn_cls, req, **kwargs):
        captured["conn_cls"] = conn_cls
        captured["kwargs"] = kwargs
        return "ok"

    monkeypatch.setattr(handler, "do_open", _fake_do_open)
    req = md_parser.urllib.request.Request("https://example.com/x.png")
    assert handler.https_open(req) == "ok"
    assert captured["conn_cls"] is md_parser._GuardedHTTPSConnection
    assert "context" in captured["kwargs"]


def test_build_guarded_opener_constructs_with_guarded_handlers():
    opener = md_parser._build_guarded_opener()
    handler_types = {type(h) for h in opener.handlers}
    assert md_parser._GuardedHTTPSHandler in handler_types
    assert md_parser._GuardedHTTPHandler in handler_types


def test_base64_image_decoded_to_asset():
    p = _make_parser()
    md = f"# H\n\n![x]({_PNG_B64})\n"
    blocks, warnings, meta = p._extract_text(md, bundle_root=None)
    assert len(meta["md_assets"]) == 1
    (asset,) = meta["md_assets"].values()
    assert asset["data"].startswith(b"\x89PNG")
    assert asset["fmt"] == "png"
    (drawing,) = meta["md_drawings"].values()
    assert drawing["kind"] == "local"
    assert not warnings


def test_base64_non_image_bytes_rejected():
    # ``data:image/png;base64,QUJD`` decodes to b"ABC" — declared PNG but not a
    # real image. Magic bytes are authoritative, so it must be skipped.
    p = _make_parser()
    md = "# H\n\n![x](data:image/png;base64,QUJD)\n"
    _, warnings, meta = p._extract_text(md, bundle_root=None)
    assert meta["md_drawings"] == {}
    assert meta["md_assets"] == {}
    assert warnings.get("images_skipped") == 1


def test_standalone_md_relative_image_is_skipped():
    p = _make_parser()
    blocks, warnings, meta = p._extract_text(
        "# H\n\n![x](assets/pic.png)\n", bundle_root=None
    )
    assert meta["md_drawings"] == {}
    assert warnings.get("images_skipped") == 1


def _write_textpack(path: Path, *, text: str, assets: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("text.markdown", text)
        for name, data in assets.items():
            zf.writestr(f"assets/{name}", data)


@pytest.mark.parametrize(
    ("destination", "expected_src", "expected_name", "expected_data"),
    [
        pytest.param(
            "assets/pic.png", "assets/pic.png", "pic.png", _PNG_BYTES, id="plain"
        ),
        # CommonMark decodes character references in a destination, so these
        # name R&D.png; reading the literal R&amp;D.png decoy is the old bug.
        pytest.param(
            "assets/R&amp;D.png",
            "assets/R&D.png",
            "R&D.png",
            _PNG_BYTES,
            id="named-entity",
        ),
        pytest.param(
            "assets/R&#x26;D.png",
            "assets/R&D.png",
            "R&D.png",
            _PNG_BYTES,
            id="numeric-entity",
        ),
        pytest.param(
            "assets/R%26D.png",
            "assets/R%26D.png",
            "R&D.png",
            _PNG_BYTES,
            id="percent-encoded",
        ),
        # Without a semicolon it is no reference: it must stay literal.
        pytest.param(
            "assets/R&ampD.png",
            "assets/R&ampD.png",
            "R&ampD.png",
            _SECOND_PNG_BYTES,
            id="semicolonless-literal",
        ),
        pytest.param(
            r"assets/plot\(1\).png",
            "assets/plot(1).png",
            "plot(1).png",
            _PNG_BYTES,
            id="backslash-escaped-parentheses",
        ),
        pytest.param(
            r"<assets/plot\(1\).png>",
            "assets/plot(1).png",
            "plot(1).png",
            _PNG_BYTES,
            id="angle-bracket-escaped-parentheses",
        ),
        pytest.param(
            "assets/plot(1).png",
            "assets/plot(1).png",
            "plot(1).png",
            _PNG_BYTES,
            id="plain-parentheses",
        ),
        pytest.param(
            "assets/plot%281%29.png",
            "assets/plot%281%29.png",
            "plot(1).png",
            _PNG_BYTES,
            id="percent-encoded-parentheses",
        ),
    ],
)
def test_textpack_file_reference_resolved(
    tmp_path: Path,
    destination: str,
    expected_src: str,
    expected_name: str,
    expected_data: bytes,
):
    pack = tmp_path / "note.textpack"
    _write_textpack(
        pack,
        text=f"# Note\n\n![pic]({destination})\n",
        assets={
            "pic.png": _PNG_BYTES,
            "R&D.png": _PNG_BYTES,
            "R&amp;D.png": _SECOND_PNG_BYTES,
            "R&ampD.png": _SECOND_PNG_BYTES,
            "plot(1).png": _PNG_BYTES,
        },
    )
    p = _make_parser()
    _, warnings, meta = p.extract(
        pack, parsed_dir=tmp_path, asset_dir=tmp_path, base_name="note"
    )
    (drawing,) = meta["md_drawings"].values()
    (asset,) = meta["md_assets"].values()
    assert drawing["src"] == expected_src
    assert asset["data"] == expected_data
    assert asset["suggested_name"] == expected_name
    assert not warnings


@pytest.mark.parametrize(
    "destination",
    [
        pytest.param(r"assets/\file.png", id="backslash-before-letter"),
        pytest.param(r"C:\Users\plot.png", id="windows-absolute-path"),
        pytest.param(r"assets/\\(1).png", id="escaped-backslash-before-paren"),
    ],
)
def test_textpack_backslash_paths_that_are_not_escapes_stay_unsafe(
    tmp_path: Path, destination: str
):
    # Each wrong decoder reads one of these real targets: replacing ``\\``
    # with ``/`` or deleting it gives assets/file.png, assets/(1).png or
    # C:/Users/plot.png.  Only valid Markdown escapes are decoded; the
    # remaining backslash must hit the unsafe-path guard.
    pack = tmp_path / "note.textpack"
    with zipfile.ZipFile(pack, "w") as zf:
        zf.writestr("text.markdown", f"# Note\n\n![plot]({destination})\n")
        zf.writestr("assets/file.png", _PNG_BYTES)
        zf.writestr("assets/(1).png", _PNG_BYTES)
        zf.writestr("C:/Users/plot.png", _PNG_BYTES)
    p = _make_parser()
    _, warnings, meta = p.extract(
        pack, parsed_dir=tmp_path, asset_dir=tmp_path, base_name="note"
    )
    assert meta["md_drawings"] == {}
    assert meta["md_assets"] == {}
    assert warnings.get("images_skipped") == 1


def test_textpack_escaped_angle_fallback_does_not_read_a_bare_path(tmp_path: Path):
    # The raw scanner can fall back to a bare source that starts with ``<``.
    # That fallback must not be angle-stripped and decoded into assets/a>b>c.png
    # when the first unescaped ``>`` is not the closing character.
    pack = tmp_path / "note.textpack"
    _write_textpack(
        pack,
        text="# Note\n\n![plot](<assets/a\\>b>c.png>)\n",
        assets={"a>b>c.png": _PNG_BYTES},
    )
    p = _make_parser()
    _, warnings, meta = p.extract(
        pack, parsed_dir=tmp_path, asset_dir=tmp_path, base_name="note"
    )
    assert meta["md_drawings"] == {}
    assert meta["md_assets"] == {}
    assert warnings.get("images_skipped") == 1


def test_textpack_file_reference_with_spaces_resolved(tmp_path: Path):
    """Typora-style path: spaces and parentheses, no angle brackets."""
    pack = tmp_path / "note.textpack"
    _write_textpack(
        pack,
        text="# Note\n\n![pic](assets/my shot (1).png)\n",
        assets={"my shot (1).png": _PNG_BYTES},
    )
    p = _make_parser()
    blocks, warnings, meta = p.extract(
        pack, parsed_dir=tmp_path, asset_dir=tmp_path, base_name="note"
    )
    (asset,) = meta["md_assets"].values()
    assert asset["data"] == _PNG_BYTES
    assert asset["suggested_name"] == "my shot (1).png"
    assert not warnings


def test_textpack_image_outside_assets_dir_is_resolved(tmp_path: Path):
    # Compatibility: a reference may point anywhere under the bundle root, not
    # only ``assets/`` — here ``media/pic.png`` and a root-level ``cover.png``.
    pack = tmp_path / "note.textpack"
    with zipfile.ZipFile(pack, "w") as zf:
        zf.writestr("text.markdown", "# N\n\n![a](media/pic.png)\n\n![b](cover.png)\n")
        zf.writestr("media/pic.png", _PNG_BYTES)
        zf.writestr("cover.png", _PNG_BYTES)
    p = _make_parser()
    _, warnings, meta = p.extract(
        pack, parsed_dir=tmp_path, asset_dir=tmp_path, base_name="note"
    )
    assert len(meta["md_drawings"]) == 2
    assert all(d["kind"] == "local" for d in meta["md_drawings"].values())
    # Same bytes → deduped to a single asset.
    assert len(meta["md_assets"]) == 1
    assert not warnings


def test_textpack_non_image_file_reference_is_skipped(tmp_path: Path):
    pack = tmp_path / "note.textpack"
    with zipfile.ZipFile(pack, "w") as zf:
        zf.writestr("text.markdown", "# N\n\n![x](assets/fake.png)\n")
        zf.writestr("assets/fake.png", b"this is not an image")
    p = _make_parser()
    _, warnings, meta = p.extract(
        pack, parsed_dir=tmp_path, asset_dir=tmp_path, base_name="note"
    )
    assert meta["md_drawings"] == {}
    assert warnings.get("images_skipped") == 1


def test_textpack_oversized_image_is_skipped(tmp_path: Path, monkeypatch):
    # A bundled asset larger than NATIVE_MD_IMAGE_MAX_BYTES is skipped before it
    # is read into memory (the per-file cap, separate from the zip-bomb total).
    monkeypatch.setenv("NATIVE_MD_IMAGE_MAX_BYTES", "16")
    pack = tmp_path / "big.textpack"
    with zipfile.ZipFile(pack, "w") as zf:
        zf.writestr("text.markdown", "# N\n\n![x](assets/big.png)\n")
        zf.writestr("assets/big.png", _PNG_BYTES)  # well over 16 bytes
    p = _make_parser()
    _, warnings, meta = p.extract(
        pack, parsed_dir=tmp_path, asset_dir=tmp_path, base_name="big"
    )
    assert meta["md_drawings"] == {}
    assert meta["md_assets"] == {}
    assert warnings.get("images_skipped") == 1


@pytest.mark.parametrize(
    "reference",
    [
        pytest.param("../../../etc/passwd", id="parent-traversal"),
        pytest.param(
            "assets/&#46;&#46;/secret.png", id="entity-encoded-parent-traversal"
        ),
        pytest.param(
            r"assets\/..\/secret.png", id="backslash-escaped-parent-traversal"
        ),
    ],
)
def test_textpack_traversal_reference_is_skipped(tmp_path: Path, reference: str):
    pack = tmp_path / "evil.textpack"
    # secret.png sits inside the bundle but outside assets/: an entity-encoded
    # ``assets/../secret.png`` must be rejected by the path check, not read.
    with zipfile.ZipFile(pack, "w") as zf:
        zf.writestr("text.markdown", f"# Evil\n\n![x]({reference})\n")
        zf.writestr("secret.png", _PNG_BYTES)
        zf.writestr("assets/pic.png", _PNG_BYTES)
    p = _make_parser()
    _, warnings, meta = p.extract(
        pack, parsed_dir=tmp_path, asset_dir=tmp_path, base_name="evil"
    )
    assert meta["md_drawings"] == {}
    assert warnings.get("images_skipped") == 1


def test_textpack_zip_bomb_entry_count_rejected(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(md_parser, "_TEXTPACK_MAX_ENTRIES", 3)
    pack = tmp_path / "bomb.textpack"
    with zipfile.ZipFile(pack, "w") as zf:
        zf.writestr("text.markdown", "# H\n")
        for i in range(10):
            zf.writestr(f"assets/f{i}.bin", b"x")
    p = _make_parser()
    with pytest.raises(RuntimeError, match="entries"):
        p.extract(pack, parsed_dir=tmp_path, asset_dir=tmp_path, base_name="bomb")


# --- remote download (monkeypatched urllib) --------------------------------


def _headers(content_type: str | None) -> http.client.HTTPMessage:
    # A real HTTPMessage, so get_content_type() applies the RFC 2045
    # "text/plain" default exactly as urllib's responses do; None omits the
    # header.
    headers = http.client.HTTPMessage()
    if content_type is not None:
        headers["Content-Type"] = content_type
    return headers


class _FakeResponse(io.BytesIO):
    def __init__(self, data: bytes, content_type: str | None) -> None:
        super().__init__(data)
        self.headers = _headers(content_type)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _patch_download(
    monkeypatch, *, data=_PNG_BYTES, content_type="image/png", host_public=True
):
    monkeypatch.setattr(md_parser, "_host_is_public", lambda host: host_public)

    class _Opener:
        def open(self, req, timeout=None):
            return _FakeResponse(data, content_type)

    # Patch our own seam rather than ``urllib.request.build_opener``: the
    # guarded opener is assembled by hand (no FTP/file/data handlers), so the
    # stdlib factory is no longer on the path.
    monkeypatch.setattr(md_parser, "_build_guarded_opener", lambda: _Opener())


def test_remote_image_dropped_when_download_disabled(monkeypatch):
    # With downloading explicitly disabled an external image is dropped entirely
    # — no drawing, no asset — so a doc whose only image is an external link
    # produces no drawings.json. (Downloading is ON by default.)
    monkeypatch.setenv("NATIVE_MD_IMAGE_DOWNLOAD_ENABLED", "false")
    p = _make_parser()
    _, warnings, meta = p._extract_text(
        "# H\n\n![x](http://host/y.png)\n", bundle_root=None
    )
    assert meta["md_drawings"] == {}
    assert meta["md_assets"] == {}
    assert warnings.get("images_external_dropped") == 1


@pytest.mark.parametrize(
    "content_type",
    [
        pytest.param("image/png", id="image"),
        # Absent or blank header: get_content_type() says "text/plain", which
        # must not reject the image before its magic bytes are checked.
        pytest.param(None, id="absent"),
        pytest.param("", id="blank"),
    ],
)
def test_remote_image_downloaded_when_enabled(monkeypatch, content_type):
    monkeypatch.setenv("NATIVE_MD_IMAGE_DOWNLOAD_ENABLED", "true")
    _patch_download(monkeypatch, content_type=content_type)
    p = _make_parser()
    _, warnings, meta = p._extract_text(
        "# H\n\n![x](http://host/y.png)\n", bundle_root=None
    )
    (drawing,) = meta["md_drawings"].values()
    assert drawing["kind"] == "local"
    (asset,) = meta["md_assets"].values()
    assert asset["data"] == _PNG_BYTES


@pytest.mark.parametrize(
    ("env_value", "expected_kinds", "warn_keys"),
    [
        pytest.param("ture", ["local"], {"NATIVE_MD_IMAGE_DOWNLOAD_ENABLED"}),
        pytest.param("n", [], set()),
        pytest.param("", [], set()),
    ],
)
def test_remote_image_download_env_bool(
    env_value, expected_kinds, warn_keys, monkeypatch, lightrag_log_records
):
    monkeypatch.setenv("NATIVE_MD_IMAGE_DOWNLOAD_ENABLED", env_value)
    _patch_download(monkeypatch)

    _, _, meta = _make_parser()._extract_text(
        "# H\n\n![x](http://host/y.png)\n", bundle_root=None
    )

    assert [
        drawing["kind"] for drawing in meta["md_drawings"].values()
    ] == expected_kinds
    bool_warnings = [
        record
        for record in lightrag_log_records
        if "is not a recognized boolean" in record.msg
    ]
    assert {record.args[0] for record in bool_warnings} == warn_keys
    assert len(bool_warnings) == len(warn_keys)


def test_remote_image_failure_kept_external_by_default(monkeypatch):
    monkeypatch.setenv("NATIVE_MD_IMAGE_DOWNLOAD_ENABLED", "true")
    monkeypatch.delenv("NATIVE_MD_IMAGE_DOWNLOAD_REQUIRED", raising=False)
    # An explicit text/plain is rejected, though it equals the RFC 2045 default
    # an absent header reports.
    _patch_download(monkeypatch, content_type="text/plain; charset=utf-8")
    p = _make_parser()
    _, warnings, meta = p._extract_text(
        "# H\n\n![x](http://host/y.png)\n", bundle_root=None
    )
    (drawing,) = meta["md_drawings"].values()
    assert drawing["kind"] == "external"
    assert warnings.get("images_download_failed") == 1


def test_remote_image_failure_raises_when_required(monkeypatch):
    monkeypatch.setenv("NATIVE_MD_IMAGE_DOWNLOAD_ENABLED", "true")
    monkeypatch.setenv("NATIVE_MD_IMAGE_DOWNLOAD_REQUIRED", "true")
    _patch_download(monkeypatch, content_type="text/html")
    p = _make_parser()
    with pytest.raises(Exception):
        p._extract_text("# H\n\n![x](http://host/y.png)\n", bundle_root=None)


def test_remote_image_private_host_blocked(monkeypatch):
    monkeypatch.setenv("NATIVE_MD_IMAGE_DOWNLOAD_ENABLED", "true")
    monkeypatch.delenv("NATIVE_MD_IMAGE_DOWNLOAD_REQUIRED", raising=False)
    _patch_download(monkeypatch, host_public=False)
    p = _make_parser()
    _, warnings, meta = p._extract_text(
        "# H\n\n![x](http://169.254.0.1/y.png)\n", bundle_root=None
    )
    (drawing,) = meta["md_drawings"].values()
    assert drawing["kind"] == "external"
    assert warnings.get("images_download_failed") == 1


_MD_TEXT = "# 标题\n\n正文 body\n"


@pytest.mark.parametrize(
    "data",
    # Codec selection is test_bom_selects_codec_and_is_dropped on the shared
    # decode_text_bytes; this is the .md path's wiring to it.
    [codecs.BOM_UTF8 + _MD_TEXT.encode("utf-8")],
    ids=["utf-8-bom"],
)
def test_md_bom_encodings_are_decoded(tmp_path: Path, data: bytes):
    source = tmp_path / "note.md"
    source.write_bytes(data)
    blocks, _, _ = _make_parser().extract(
        source, parsed_dir=tmp_path / "p", asset_dir=tmp_path / "a", base_name="note"
    )
    assert blocks[0]["heading"] == "标题"
    assert blocks[0]["content"] == _MD_TEXT.strip()


def test_md_decode_failure_has_the_legacy_message(tmp_path: Path):
    source = tmp_path / "note.md"
    source.write_bytes("中文".encode("gbk"))
    with pytest.raises(TextDecodeError) as exc_info:
        _make_parser().extract(
            source,
            parsed_dir=tmp_path / "p",
            asset_dir=tmp_path / "a",
            base_name="note",
        )
    message = str(exc_info.value)
    assert message.startswith("File is not valid UTF-8 encoded text")
    assert "Please convert it to UTF-8 before processing" in message


def test_textpack_utf16_text_is_decoded(tmp_path: Path):
    pack = tmp_path / "note.textpack"
    with zipfile.ZipFile(pack, "w") as zf:
        zf.writestr("text.markdown", codecs.BOM_UTF16_LE + _MD_TEXT.encode("utf-16-le"))
    blocks, _, _ = _make_parser().extract(
        pack, parsed_dir=tmp_path / "p", asset_dir=tmp_path / "a", base_name="note"
    )
    assert blocks[0]["content"] == _MD_TEXT.strip()
