"""Exports: privacy-safe copies, alt text and captions, contact sheets and zine PDFs
(roadmap milestones 14 and 25).

Privacy levels for exported copies:
- "keep": the original file, byte for byte;
- "no_location": GPS removed from EXIF and XMP; everything else kept. JPEG pixels are not touched
  (the metadata segments are rewritten, the image data is copied as is);
- "none": all EXIF, XMP and IPTC removed (the colour profile is kept).
Files that can't be cleaned in place (HEIC, RAW, TIFF...) are exported as a high-quality JPEG
when their metadata has to go. A size limit (long edge in pixels) always re-encodes.
"""
import csv
import io
import os
import re
import zipfile

from PIL import Image, ImageDraw, ImageFont, ImageOps

from . import db, describe, raw

PRIVACY = ("keep", "no_location", "none")
GPS_IFD = 0x8825
_XMP_ID = b"http://ns.adobe.com/xap/1.0/\x00"
_GPS_XMP = [re.compile(rb'\s(?:exif|exifEX):GPS\w+="[^"]*"'),
            re.compile(rb"<(?:exif|exifEX):GPS(\w+)>.*?</(?:exif|exifEX):GPS\1>", re.S)]


# ------------------------------------------------------------------ metadata cleaning
def _segments(data: bytes):
    """Split a JPEG into (marker, segment bytes) up to the start of scan, and the rest."""
    if data[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG")
    out, i = [], 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            raise ValueError("bad JPEG marker")
        marker = data[i + 1]
        if marker == 0xFF:                  # fill byte
            i += 1
            continue
        if marker == 0xDA:                  # start of scan: everything after is image data
            return out, data[i:]
        n = int.from_bytes(data[i + 2:i + 4], "big")
        out.append((marker, data[i:i + 2 + n]))
        i += 2 + n
    raise ValueError("truncated JPEG")


def _exif_without_gps(payload: bytes):
    """EXIF APP1 payload ('Exif\\0\\0' + TIFF) with the GPS directory removed, or None if unreadable."""
    ex = Image.Exif()
    try:
        ex.load(payload)
        for ifd in (0x8769, 0xA005):      # read the sub-directories so they are written back out
            ex.get_ifd(ifd)
        if GPS_IFD in ex:
            del ex[GPS_IFD]
        return ex.tobytes()
    except Exception:
        return None


def _seg(marker, body):
    return bytes([0xFF, marker]) + (len(body) + 2).to_bytes(2, "big") + body


def clean_jpeg(data: bytes, privacy: str) -> bytes:
    """The same JPEG with location or all metadata removed; pixels untouched."""
    if privacy == "keep":
        return data
    segs, rest = _segments(data)
    out = [b"\xff\xd8"]
    for marker, s in segs:
        body = s[4:]
        if marker == 0xE1 and body.startswith(b"Exif\x00\x00"):
            if privacy == "none":
                continue
            cleaned = _exif_without_gps(body)
            if cleaned is None:
                continue                    # unreadable EXIF: drop rather than leak
            out.append(_seg(0xE1, cleaned if cleaned.startswith(b"Exif") else b"Exif\x00\x00" + cleaned))
        elif marker == 0xE1 and body.startswith(_XMP_ID):
            if privacy == "none":
                continue
            for rx in _GPS_XMP:
                body = rx.sub(b"", body)
            out.append(_seg(0xE1, body))
        elif marker == 0xE1:                 # extended XMP and others
            if privacy != "none":
                out.append(s)
        elif marker == 0xED and privacy == "none":   # IPTC / Photoshop
            continue
        elif marker == 0xEC and privacy == "none":   # Ducky
            continue
        elif marker == 0xFE and privacy == "none":   # comments
            continue
        else:
            out.append(s)
    out.append(rest)
    return b"".join(out)


def _open_any(path):
    if raw.is_raw(path):
        return raw.open_image(path)
    im = Image.open(path)
    try:
        import pillow_heif  # noqa: F401  (registered by the indexer on import)
    except Exception:
        pass
    return im


def reencode(path, privacy: str, max_edge=None) -> bytes:
    """A JPEG of the photo, upright, at most max_edge pixels on the long side, with the chosen metadata."""
    with _open_any(path) as src:
        exif = src.getexif()
        icc = src.info.get("icc_profile")
        im = ImageOps.exif_transpose(src).convert("RGB")
    if max_edge:
        im.thumbnail((max_edge, max_edge), Image.LANCZOS)
    kw = {"quality": 92 if max_edge else 95, "optimize": True}
    if icc:
        kw["icc_profile"] = icc
    if privacy != "none" and exif:
        exif[0x0112] = 1                      # already rotated
        if privacy == "no_location" and GPS_IFD in exif:
            del exif[GPS_IFD]
        try:
            exif.get_ifd(0x8769)
            kw["exif"] = exif.tobytes()
        except Exception:
            pass
    buf = io.BytesIO()
    im.save(buf, "JPEG", **kw)
    return buf.getvalue()


def file_for_export(path, privacy="keep", max_edge=None):
    """(file name, bytes) of one photo as it should be exported."""
    if privacy not in PRIVACY:
        raise ValueError(f"privacy must be one of {', '.join(PRIVACY)}")
    name = os.path.basename(path)
    ext = os.path.splitext(name)[1].lower()
    if privacy == "keep" and not max_edge:
        with open(path, "rb") as f:
            return name, f.read()
    if ext in (".jpg", ".jpeg") and not max_edge:
        with open(path, "rb") as f:
            data = f.read()
        try:
            return name, clean_jpeg(data, privacy)
        except ValueError:
            pass                                   # damaged or odd JPEG: re-encode instead
    if ext == ".png" and not max_edge:
        with Image.open(path) as im:                   # lossless: same pixels, no text or EXIF chunks
            im.load()
            buf = io.BytesIO()
            kw = {"icc_profile": im.info["icc_profile"]} if im.info.get("icc_profile") else {}
            im.save(buf, "PNG", optimize=True, **kw)
        return name, buf.getvalue()
    return os.path.splitext(name)[0] + ".jpg", reencode(path, privacy, max_edge)


# ------------------------------------------------------------------ alt text and captions
def _place(photo_id):
    from . import places

    r = db.one("SELECT place_city, place_region, place_country FROM photos WHERE id=?", (photo_id,))
    return places.label(r) if r else None


PEOPLE_TAGS = {"people", "a child", "a baby", "a couple", "a portrait", "a selfie"}
STYLE_LEAD = {"black & white": "Black-and-white photo of", "aerial": "Aerial photo of", "macro": "Close-up of",
              "long exposure": "Long-exposure photo of", "panorama": "Panorama of"}
NUMBERS = {1: "One person", 2: "Two people", 3: "Three people", 4: "Four people"}
ROLE_Z = {"subject": 2.0, "setting": 3.0, "activity": 2.5, "moment": 2.5, "style": 3.0}


def _people(photo_id):
    try:
        return db.one("SELECT COUNT(*) n FROM faces WHERE photo_id=? AND (kind IS NULL OR kind='human')", (photo_id,))["n"]
    except Exception:
        return 0


def alt_text(photo_id, with_place=True):
    """A one-sentence description for screen readers: who or what, doing what, where, when."""
    from . import deep

    from . import seen

    d = deep.get(photo_id)
    own = seen.caption(photo_id)
    if own:
        text = own                                        # the caption you wrote
    elif d and d.get("text"):
        first = re.split(r"(?<=[.!?])\s", d["text"].strip())[0]
        text = first if len(first) <= 220 else first[:217].rsplit(" ", 1)[0] + "…"
    else:
        best = {r: t for r, (t, z) in describe.best_by_role(photo_id, min(ROLE_Z.values())).items() if z >= ROLE_Z[r]}
        n = _people(photo_id)
        subject, activity = best.get("subject"), best.get("activity")
        if n:
            who = NUMBERS.get(n, "A group of people")
            if subject and subject not in PEOPLE_TAGS:
                who += f" with {subject}"
        elif subject:
            who = subject[0].upper() + subject[1:]
        else:
            who = "Someone" if activity else None
        words = [who] if who else []
        if activity and (n or who == "Someone" or (subject in PEOPLE_TAGS)):
            words.append(activity)
        setting = best.get("setting")
        if setting:
            prep = "on" if setting in describe.ON else "by" if setting in describe.BY else "in"
            words.append(f"{prep} {setting}" if words else f"A view of {setting}")
        if best.get("moment"):
            words.append(best["moment"])
        text = " ".join(words)
        style = best.get("style")
        if text and style in STYLE_LEAD:
            text = f"{STYLE_LEAD[style]} {text[0].lower() + text[1:]}"
        elif not text:
            text = STYLE_LEAD.get(style, "Photo").replace(" of", "") if style else "Photo"
        text = text.rstrip(".") + "."
    place = _place(photo_id) if with_place else None
    if place and place.split(",")[0].lower() not in text.lower():
        text = text[:-1] + f", in {place.split(',')[0]}."
    return text[0].upper() + text[1:]


def caption(photo_id, with_place=True):
    """A short caption for a print or a post: what, where and when."""
    from datetime import datetime

    r = db.one("SELECT taken_at, date_source FROM photos WHERE id=?", (photo_id,))
    info = describe.describe(photo_id) or {}
    what = (info.get("caption") or "").split(" · ")[0]
    bits = [what] if what else []
    place = _place(photo_id) if with_place else None
    if place:
        bits.append(place)
    if r and r["taken_at"] and r["date_source"] in ("camera", "filename"):
        bits.append(datetime.fromtimestamp(r["taken_at"]).strftime("%B %Y"))
    return " · ".join(bits)


# ------------------------------------------------------------------ zip export
def _rows(photo_ids):
    rows = {r["id"]: r for r in db.q(
        f"SELECT id, path, kind FROM photos WHERE id IN ({','.join('?' * len(photo_ids))})", list(photo_ids))}
    return [rows[i] for i in photo_ids if i in rows and os.path.exists(rows[i]["path"])]


def write_zip(fileobj, photo_ids, privacy="keep", max_edge=None, captions=False, numbered=False):
    """Write a zip of the photos (and captions.csv) to fileobj. Returns the number of photos written."""
    used, lines, n = set(), [], 0
    with zipfile.ZipFile(fileobj, "w", zipfile.ZIP_STORED) as z:    # photos are already compressed
        for k, r in enumerate(_rows(photo_ids)):
            if r["kind"] != "photo":
                if privacy != "keep" or max_edge:
                    continue                       # videos can't be cleaned here: leave them out
                name, data = os.path.basename(r["path"]), open(r["path"], "rb").read()
            else:
                try:
                    name, data = file_for_export(r["path"], privacy, max_edge)
                except Exception:
                    continue
            if numbered:
                name = f"{k + 1:03d} {name}"
            stem, ext = os.path.splitext(name)
            j = 1
            while name.lower() in used:
                name, j = f"{stem} ({j}){ext}", j + 1
            used.add(name.lower())
            z.writestr(name, data)
            n += 1
            if captions:
                lines.append((name, alt_text(r["id"], privacy == "keep"), caption(r["id"], privacy == "keep")))
        if captions and lines:
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(["file", "alt_text", "caption"])
            w.writerows(lines)
            z.writestr("captions.csv", "﻿" + buf.getvalue())     # BOM so Excel reads accents
    return n


# ------------------------------------------------------------------ PDFs
A4 = (1240, 1754)          # 150 dpi portrait
MARGIN = 70


def _font(size, bold=False):
    names = (["DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf", "Helvetica-Bold.ttf"] if bold
             else ["DejaVuSans.ttf", "Arial.ttf", "arial.ttf", "Helvetica.ttf"])
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def _picture(path, box):
    try:
        with _open_any(path) as im:
            im.draft("RGB", (box * 2, box * 2))
            im = ImageOps.exif_transpose(im).convert("RGB")
    except Exception:
        return None
    im.thumbnail((box, box), Image.LANCZOS)
    return im


def _fit_text(draw, text, font, width):
    if draw.textlength(text, font=font) <= width:
        return text
    while text and draw.textlength(text + "…", font=font) > width:
        text = text[:-1]
    return text + "…"


def contact_sheet(photo_ids, title="Contact sheet", cols=4, rows=5):
    """PDF bytes: numbered thumbnails with file names, cols x rows per A4 page."""
    items = [r for r in _rows(photo_ids) if r["kind"] == "photo"]
    per = cols * rows
    W, H = A4
    head = 110
    cw = (W - 2 * MARGIN) // cols
    ch = (H - 2 * MARGIN - head) // rows
    box = min(cw - 24, ch - 60)
    pages = []
    total = max(1, -(-len(items) // per))
    for p in range(total):
        page = Image.new("RGB", A4, "white")
        d = ImageDraw.Draw(page)
        d.text((MARGIN, MARGIN), title, fill="#111", font=_font(40, True))
        d.text((W - MARGIN, MARGIN + 14), f"{p + 1} / {total}", fill="#777", font=_font(22), anchor="ra")
        for k, r in enumerate(items[p * per:(p + 1) * per]):
            n = p * per + k
            x0 = MARGIN + (k % cols) * cw
            y0 = MARGIN + head + (k // cols) * ch
            im = _picture(r["path"], box)
            if im is not None:
                page.paste(im, (x0 + (cw - im.width) // 2, y0 + (box - im.height) // 2))
            label = f"{n + 1}  {os.path.basename(r['path'])}"
            d.text((x0 + cw // 2, y0 + box + 12), _fit_text(d, label, _font(18), cw - 10), fill="#333",
                   font=_font(18), anchor="ma")
        pages.append(page)
    buf = io.BytesIO()
    pages[0].save(buf, "PDF", resolution=150, save_all=True, append_images=pages[1:], title=title)
    return buf.getvalue()


def zine_pdf(photo_ids, title="Zine", with_captions=False):
    """PDF bytes: a title page, then one photo per page in the given order, page-numbered."""
    items = [r for r in _rows(photo_ids) if r["kind"] == "photo"]
    W, H = A4
    cover = Image.new("RGB", A4, "white")
    d = ImageDraw.Draw(cover)
    d.text((W // 2, H // 2 - 40), title, fill="#111", font=_font(64, True), anchor="mm")
    d.text((W // 2, H // 2 + 40), f"{len(items)} photographs", fill="#777", font=_font(26), anchor="mm")
    pages = [cover]
    box_w, box_h = W - 2 * MARGIN, H - 2 * MARGIN - 120
    for k, r in enumerate(items):
        page = Image.new("RGB", A4, "white")
        im = _picture(r["path"], max(box_w, box_h) * 2)
        if im is not None:
            im.thumbnail((box_w, box_h), Image.LANCZOS)
            page.paste(im, ((W - im.width) // 2, MARGIN + (box_h - im.height) // 2 + 30))
        d = ImageDraw.Draw(page)
        if with_captions:
            cap = caption(r["id"])
            if cap:
                d.text((W // 2, H - MARGIN - 50), _fit_text(d, cap, _font(22), box_w), fill="#555", font=_font(22), anchor="mm")
        d.text((W // 2, H - MARGIN), str(k + 1), fill="#999", font=_font(20), anchor="mm")
        pages.append(page)
    buf = io.BytesIO()
    pages[0].save(buf, "PDF", resolution=150, save_all=True, append_images=pages[1:], title=title)
    return buf.getvalue()
