"""Camera RAW files (CR2, CR3, NEF, ARW, DNG, RAF, ORF, RW2, ...).

Lumen shows and analyses the full-size JPEG preview that cameras embed in every RAW file: it is
fast to read and has the camera's own colours. If a file has no usable preview, the RAW data is
developed instead (at half size, which is plenty for previews and the models). Date, camera, lens
and GPS come from the RAW's own metadata. Your RAW files are only ever read.
"""
import io
from datetime import datetime

from PIL import Image, ImageOps

EXTENSIONS = {
    ".dng", ".cr2", ".cr3", ".crw", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".orf", ".rw2", ".raf", ".pef",
    ".srw", ".x3f", ".3fr", ".iiq", ".rwl", ".erf", ".kdc", ".dcr", ".mrw", ".mos", ".mef",
}
MIN_PREVIEW = 1000      # an embedded preview smaller than this (long edge) is a thumbnail: develop instead

try:
    import rawpy

    AVAILABLE = True
except Exception:          # not installed: RAW files are simply not picked up
    rawpy = None
    AVAILABLE = False


def is_raw(path: str) -> bool:
    return str(path).lower().endswith(tuple(EXTENSIONS))


# EXIF orientation -> PIL transpose, for previews that don't carry their own orientation.
_TRANSPOSE = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180, 4: Image.Transpose.FLIP_TOP_BOTTOM,
              5: Image.Transpose.TRANSPOSE, 6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
              8: Image.Transpose.ROTATE_90}


def _tags(path):
    import exifread

    with open(path, "rb") as f:
        return exifread.process_file(f, details=False)


def _first(tags, *names):
    for n in names:
        v = tags.get(n)
        if v is not None and str(v).strip() not in ("", "0", "None"):
            return v
    return None


def _ratio(x):
    return float(x.num) / float(x.den) if getattr(x, "den", 1) else 0.0


def _gps(tags, coord, ref):
    v, r = tags.get(f"GPS {coord}"), tags.get(f"GPS {ref}")
    try:
        d, m, s = (_ratio(x) for x in v.values)
    except Exception:
        return None
    deg = d + m / 60 + s / 3600
    return -deg if str(r).strip().upper() in ("S", "W") else deg


def metadata(path):
    """{taken_at, camera, lens, lat, lon, orientation}, each None when the file doesn't say."""
    try:
        tags = _tags(path)
    except Exception:
        tags = {}
    taken = None
    v = _first(tags, "EXIF DateTimeOriginal", "Image DateTimeOriginal", "EXIF DateTimeDigitized", "Image DateTime")
    if v is not None:
        try:
            taken = datetime.strptime(str(v).strip()[:19], "%Y:%m:%d %H:%M:%S").timestamp()
        except ValueError:
            pass
    make, model = str(_first(tags, "Image Make") or "").strip(), str(_first(tags, "Image Model") or "").strip()
    camera = model if make and model.lower().startswith(make.split()[0].lower()) else f"{make} {model}".strip()
    lens = str(_first(tags, "EXIF LensModel", "MakerNote LensModel", "MakerNote LensType") or "").strip() or None
    lat, lon = _gps(tags, "GPSLatitude", "GPSLatitudeRef"), _gps(tags, "GPSLongitude", "GPSLongitudeRef")
    if lat is None or lon is None or abs(lat) > 90 or abs(lon) > 180 or (abs(lat) < 1e-6 and abs(lon) < 1e-6):
        lat = lon = None
    orient = tags.get("Image Orientation")
    try:
        orient = int(orient.values[0]) if orient is not None else None
    except Exception:
        orient = None
    def num(*names):
        v = _first(tags, *names)
        try:
            x = _ratio(v.values[0]) if hasattr(v, "values") and hasattr(v.values[0], "den") else float(v.values[0] if hasattr(v, "values") else v)
        except Exception:
            return None
        return x if x and x > 0 else None

    iso = num("EXIF ISOSpeedRatings", "EXIF PhotographicSensitivity")
    return {"taken_at": taken, "camera": camera or None, "lens": lens, "lat": lat, "lon": lon, "orientation": orient,
            "exposure": num("EXIF ExposureTime"), "fnumber": num("EXIF FNumber"), "iso": int(iso) if iso else None,
            "focal35": num("EXIF FocalLengthIn35mmFilm") or num("EXIF FocalLength")}


def open_image(path, meta=None):
    """The RAW's picture as an oriented RGB PIL image: its embedded preview, or the developed RAW."""
    if not AVAILABLE:
        raise RuntimeError("RAW support needs the rawpy package (pip install rawpy)")
    with rawpy.imread(str(path)) as r:
        try:
            th = r.extract_thumb()
        except Exception:
            th = None
        if th is not None:
            if th.format == rawpy.ThumbFormat.JPEG:
                im = Image.open(io.BytesIO(th.data))
                im.load()
                has_own = im.getexif().get(0x0112) not in (None, 1)
                im = ImageOps.exif_transpose(im) if has_own else im
                if not has_own:
                    orient = (meta or {}).get("orientation") or {3: 3, 5: 8, 6: 6}.get(r.sizes.flip)
                    if orient in _TRANSPOSE:
                        im = im.transpose(_TRANSPOSE[orient])
            else:
                im = Image.fromarray(th.data)
            if max(im.size) >= MIN_PREVIEW:
                from . import pixels

                return pixels.to_srgb(im, im.info.get("icc_profile"))
        # No usable preview: develop it (LibRaw applies the camera's orientation itself).
        rgb = r.postprocess(half_size=True, use_camera_wb=True, output_bps=8, no_auto_bright=False)
    return Image.fromarray(rgb).convert("RGB")
