"""Open a photo the way you see it in your photo app: colour-managed, 16-bit files scaled properly,
and, in an Apple Photos library, the edited version rather than the untouched original.

Without this, a photo saved in a wide-gamut or Adobe RGB / ProPhoto profile (iPhones, Lightroom and
Capture One exports) is read as if it were sRGB, and an edit you made in Apple Photos (brighter,
cropped, straightened) is ignored: the preview looks darker or flatter than the photo.
"""
import io
import os
import re
from functools import lru_cache

from PIL import Image, ImageCms, ImageOps

# <library>.photoslibrary/originals/<X>/<UUID>.<ext>  ->  resources/renders/<X>/<UUID>_1_201_a.<ext>
_APPLE = re.compile(r"^(?P<lib>.+\.photoslibrary)[/\\]originals[/\\](?P<d>[^/\\]+)[/\\](?P<uuid>[^/\\.]+)\.[^/\\]+$", re.I)
RENDER_EXTS = (".jpeg", ".jpg", ".heic", ".png", ".tiff")


def edited_version(path: str):
    """The edited render Apple Photos keeps for an edited photo, or None."""
    m = _APPLE.match(path or "")
    if not m:
        return None
    folder = os.path.join(m["lib"], "resources", "renders", m["d"])
    for ext in RENDER_EXTS:
        p = os.path.join(folder, f"{m['uuid']}_1_201_a{ext}")
        if os.path.exists(p):
            return p
    return None


@lru_cache(maxsize=1)
def _srgb():
    return ImageCms.createProfile("sRGB")


@lru_cache(maxsize=64)
def _is_srgb(icc: bytes) -> bool:
    try:
        desc = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))) or ""
    except Exception:
        return True                                   # unreadable profile: leave the pixels alone
    return "srgb" in desc.lower().replace(" ", "") or "iec61966" in desc.lower()


def needs_profile(icc) -> bool:
    return bool(icc) and not _is_srgb(bytes(icc))


def to_srgb(im: Image.Image, icc) -> Image.Image:
    """Convert pixels in the embedded colour profile to sRGB (what previews and the image model expect)."""
    if not needs_profile(icc):
        return im if im.mode == "RGB" else im.convert("RGB")
    try:
        src = ImageCms.ImageCmsProfile(io.BytesIO(bytes(icc)))
        if im.mode not in ("RGB", "CMYK"):
            im = im.convert("RGB")
        return ImageCms.profileToProfile(im, src, _srgb(), outputMode="RGB",
                                         renderingIntent=ImageCms.Intent.PERCEPTUAL)
    except Exception:
        return im.convert("RGB")


def to_rgb8(im: Image.Image) -> Image.Image:
    """16-bit and float images to 8-bit RGB without clipping everything to white or black."""
    if im.mode in ("I;16", "I;16B", "I;16L", "I;16N", "I"):
        import numpy as np

        a = np.asarray(im, dtype=np.float32)
        top = 65535.0 if a.max() > 255 else 255.0
        return Image.fromarray((np.clip(a / top, 0, 1) * 255 + 0.5).astype(np.uint8)).convert("RGB")
    if im.mode == "F":
        import numpy as np

        a = np.asarray(im, dtype=np.float32)
        top = 1.0 if a.max() <= 1.0 else float(a.max())
        return Image.fromarray((np.clip(a / top, 0, 1) * 255 + 0.5).astype(np.uint8)).convert("RGB")
    return im


def open_rgb(path: str, draft=None) -> Image.Image:
    """The photo as shown: the edited version if there is one, oriented, colour-managed, 8-bit RGB."""
    path = edited_version(path) or path
    with Image.open(path) as im:
        icc = im.info.get("icc_profile")
        if draft:
            im.draft("RGB", draft)                    # fast JPEG decode at a smaller size
        im = ImageOps.exif_transpose(im)
        if getattr(im, "n_frames", 1) > 1:
            im.seek(0)
        im = to_rgb8(im)
        return to_srgb(im, icc)


def needs_redo(path: str) -> bool:
    """True when an earlier Lumen read this photo differently from how it looks (see module doc).
    Reads only the file header."""
    if edited_version(path):
        return True
    try:
        with Image.open(path) as im:
            return needs_profile(im.info.get("icc_profile")) or im.mode.startswith("I")
    except Exception:
        return False
