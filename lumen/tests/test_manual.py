"""The bundled manual (lumen/static/manual): chapters parse, links resolve, example searches are
understood the way the manual says."""
import re
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from fastapi.testclient import TestClient

from lumen import intent
from lumen.server import app

MANUAL = Path(__file__).resolve().parents[1] / "lumen" / "static" / "manual"
CHAPTERS = ["01-getting-started", "02-emotion-movement-search", "03-xmp-and-external-editors",
            "04-studio-and-critique", "05-curation-and-zines", "06-faq"]
HEAD = re.compile(r"^(#{1,2}) (.+?)(?: \{#([\w-]+)\})?\s*$", re.M)
LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")


def text(ch):
    return (MANUAL / f"{ch}.md").read_text(encoding="utf-8")


def anchors(ch):
    return [m.group(3) for m in HEAD.finditer(text(ch)) if m.group(1) == "##"]


def test_the_app_lists_every_chapter():
    js = (MANUAL.parent / "app.js").read_text(encoding="utf-8")
    listed = re.search(r"const MANUAL = \[([^\]]+)\]", js).group(1)
    assert re.findall(r'"([\w-]+)"', listed) == CHAPTERS == sorted(p.stem for p in MANUAL.glob("*.md"))


def test_chapters_parse():
    for ch in CHAPTERS:
        heads = HEAD.findall(text(ch))
        assert heads[0][0] == "#" and sum(h[0] == "#" for h in heads) == 1, ch
        ids = anchors(ch)
        assert ids and all(ids) and len(ids) == len(set(ids)), (ch, ids)        # every section has a unique anchor
        assert text(ch).count("`") % 2 == 0 and text(ch).count("**") % 2 == 0, ch


def test_links_resolve():
    for ch in CHAPTERS:
        for label, href in LINK.findall(text(ch)):
            if href.startswith("#/search"):
                continue
            assert href.startswith("#"), href
            target, _, anchor = href[1:].partition("#")
            assert target in CHAPTERS, href
            assert not anchor or anchor in anchors(target), href
    js = (MANUAL.parent / "app.js").read_text(encoding="utf-8")
    for target in re.findall(r'helpQ\("([^"]+)"\)', js):                     # contextual "?" buttons
        ch, _, anchor = target.partition("#")
        assert ch in CHAPTERS and anchor in anchors(ch), target


def test_example_searches_mean_what_the_manual_says():
    examples = [unquote(parse_qs(urlparse(href[1:]).query)["q"][0])
                for ch in CHAPTERS for _, href in LINK.findall(text(ch)) if href.startswith("#/search")]
    assert len(examples) >= 8
    for q in examples:
        intent.parse(q)                                                         # every example is understood
    p = intent.parse("I want to find street photography that brings about melancholy")
    assert p["feelings"] == ["melancholy"] and p["style"] == ["street"] and p["conversational"]
    assert intent.parse("motion blur")["movement"] == "blur"
    assert intent.parse("a lone figure")["framing"] == ["solo_subject"]
    assert intent.parse("silhouette")["comp"] == ["silhouette"]
    assert intent.parse("black and white")["look"] == ["monochrome"]
    lit = intent.parse("a dog on the beach at sunset")
    assert lit["subject"] == "a dog on the beach at sunset" and not lit["conversational"]


def test_served_offline():
    with TestClient(app) as c:
        for ch in CHAPTERS:
            r = c.get(f"/manual/{ch}.md")
            assert r.status_code == 200 and r.text.startswith("# ")
