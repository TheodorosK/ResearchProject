"""HTTP API and static UI. Binds to localhost only: your photos stay on your machine."""
import io
import json
import re
import os
import platform
import string
import subprocess
import tempfile
import zipfile
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, UploadFile
from fastapi import Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from . import autostart, config, db, deep, describe, duplicates, facecheck, history, lan, marks, share, embedder, events, faces, jobs, ocr, places, quality, raw, rerank, search, signals, taste, exif, vibe, critique, insights, zine, export, echoes, look, calibration, seen, pixels
from .indexer import delete_photos, preview_path, subfolders_to_scan, switch_model, watcher, worker
from .vectors import index

STATIC = Path(__file__).parent / "static"
BROWSER_FRIENDLY = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".avif", ".bmp"}


@asynccontextmanager
async def lifespan(app):
    db.init()
    index.load(embedder.get().key)
    worker.start()
    deep.worker.start()
    if os.environ.get("LUMEN_WATCH", "1") != "0":
        watcher.start()
    if db.get_setting("lan") == "1":
        lan.start(app, config.PORT + 1)
    yield


app = FastAPI(title="Lumen", lifespan=lifespan)


@app.exception_handler(embedder.ModelUnavailable)
async def model_unavailable(request: Request, exc: embedder.ModelUnavailable):
    return JSONResponse({"detail": f"{exc} Lumen keeps trying; see Sources. Pages that need it will work once it loads."}, 503)


@app.middleware("http")
async def guard(request: Request, call_next):
    """Requests from other devices (phone access) need the PIN and can't do computer-only things."""
    if not lan.allowed_host(request.headers.get("host")):
        return JSONResponse({"detail": "Unknown host"}, 400)
    host = request.client.host if request.client else None
    if lan.is_remote(host):
        path = request.url.path
        if db.get_setting("lan") != "1":
            return JSONResponse({"detail": "Phone access is switched off"}, 403)
        if lan.local_only(request.method, path):
            return JSONResponse({"detail": "Only available on the computer running Lumen"}, 403)
        if not path.startswith(lan.PUBLIC) and not lan.valid_session(request.cookies.get("lumen_session")):
            if path.startswith("/api/"):
                return JSONResponse({"detail": "Sign in with your PIN"}, 401)
            return RedirectResponse("/login.html")
    return await call_next(request)


# ---------------------------------------------------------------- helpers
def hydrate(items):
    """Attach the fields the grid needs to a list of ids or ranked hits, preserving order."""
    if not items:
        return []
    hits = [i if isinstance(i, dict) else {"id": i} for i in items]
    ids = [h["id"] for h in hits]
    rows = {}
    for i in range(0, len(ids), 900):
        chunk = ids[i : i + 900]
        for r in db.q(
            f"SELECT id, path, width, height, taken_at, camera, folder_id, lat, lon, size, kind, duration, favorite, rating, pick, date_source, "
            f"place_city, place_region, place_country FROM photos "
            f"WHERE id IN ({','.join('?' * len(chunk))})",
            chunk,
        ):
            rows[r["id"]] = r
    out = []
    for h in hits:
        r = rows.get(h["id"])
        if r is None:
            continue
        out.append({
            **h,
            "name": os.path.basename(r["path"]),
            "w": r["width"] or 4,
            "h": r["height"] or 3,
            "taken_at": r["taken_at"],
            "camera": r["camera"],
            "folder_id": r["folder_id"],
            "lat": r["lat"],
            "lon": r["lon"],
            "size": r["size"],
            "dir": os.path.basename(os.path.dirname(r["path"])),
            "place": places.label(r),
            "kind": r["kind"],
            "duration": r["duration"],
            "date_source": r["date_source"],
            "fav": bool(r["favorite"]),
            "rating": r["rating"],
            "pick": r["pick"],
        })
    return out


def photo_or_404(photo_id: int):
    row = db.one("SELECT * FROM photos WHERE id=?", (photo_id,))
    if not row:
        raise HTTPException(404, "Photo not found")
    return row


def collection_or_404(cid: int):
    row = db.one("SELECT * FROM collections WHERE id=?", (cid,))
    if not row:
        raise HTTPException(404, "Collection not found")
    return row


def collection_photo_ids(c) -> list[int]:
    if c["kind"] == "smart":
        gone = taste.rejected_for(c["query"] or "")
        return [h["id"] for h in search.text_search(c["query"] or "", limit=500, min_z=search.TIER_GOOD, min_count=0)
                if h["id"] not in gone]
    return [
        r["photo_id"]
        for r in db.q(
            "SELECT photo_id FROM collection_items WHERE collection_id=? ORDER BY added_at DESC", (c["id"],)
        )
    ]


def collection_dict(c, with_preview=True):
    ids = collection_photo_ids(c)
    d = {k: c[k] for k in c.keys()}
    d["count"] = len(ids)
    if with_preview:
        cover = [c["cover_photo_id"]] if c["cover_photo_id"] in ids else []
        best = quality.sort_by_quality(ids[:500])
        d["preview_ids"] = (cover + [i for i in best if i not in cover])[:4]
    return d


def require_model():
    if embedder.get().loading:
        raise HTTPException(503, "Lumen is still downloading its understanding model (first run only). Try again in a minute.")


def _iso_day(value, name):
    if not value:
        return None
    try:
        datetime.fromisoformat(value)
    except ValueError:
        raise HTTPException(400, f"{name} should be a date like 2024-07-31")
    return value[:10]


def filters_from(folder_id=None, year_from=None, year_to=None, collection_id=None, camera=None, lens=None,
                 date_from=None, date_to=None):
    f = {"folder_id": folder_id, "year_from": year_from, "year_to": year_to, "collection_id": collection_id,
         "camera": camera, "lens": lens, "date_from": _iso_day(date_from, "date_from"),
         "date_to": _iso_day(date_to, "date_to")}
    return {k: v for k, v in f.items() if v}


# ---------------------------------------------------------------- status & settings
@app.get("/api/status")
def status():
    s = worker.status()
    s["folders"] = db.one("SELECT COUNT(*) n FROM folders")["n"]
    s["watching"] = watcher.state if watcher.state != "on" else f"on ({watcher.watching()} folders)"
    s["collections"] = db.one("SELECT COUNT(*) n FROM collections")["n"]
    from . import __version__

    s["version"] = __version__
    return s


@app.post("/api/index/pause")
def pause():
    worker.pause()
    return worker.status()


@app.post("/api/index/resume")
def resume():
    worker.resume()
    return worker.status()


@app.post("/api/index/retry-errors")
def retry_errors():
    with db.tx() as c:
        c.execute("UPDATE photos SET status='pending', width=NULL, error=NULL WHERE status='error'")
    worker.nudge()
    return worker.status()


@app.get("/api/settings")
def get_settings():
    return {
        "model": embedder.get().key,
        "models": [{"key": k, **{f: v[f] for f in ("label", "description")}} for k, v in config.MODELS.items()],
        "data_dir": str(config.HOME),
        "write_xmp": db.get_setting("write_xmp") == "1",
        "write_auto_keywords": db.get_setting("write_auto_keywords") == "1",
        "device": embedder.get().device,
        "device_setting": db.get_setting("device") or "auto",
        "accelerators": [label for provider, label in embedder.ACCELERATORS if provider in _providers()],
        "autostart": autostart.is_enabled(),
        "rerank": rerank.settings(),
        "taste": taste.status(),
    }


def _providers():
    try:
        import onnxruntime as ort

        return ort.get_available_providers()
    except Exception:
        return []


RERANK_MAX_TOP = rerank.MAX_TOP      # (SettingsIn has a field called rerank)


class SettingsIn(BaseModel):
    model: str | None = None
    write_xmp: bool | None = None
    write_auto_keywords: bool | None = None       # also write automatic tags as keywords (Lumen|...)
    device: str | None = None      # auto | cpu
    autostart: bool | None = None
    rerank: bool | None = None                                    # the "closer look" at top results
    rerank_url: str | None = Field(default=None, max_length=300)
    rerank_model: str | None = Field(default=None, max_length=120)
    rerank_top: int | None = Field(default=None, ge=1, le=RERANK_MAX_TOP)


@app.put("/api/settings")
def put_settings(body: SettingsIn):
    rewrite = False
    if body.write_xmp is not None:
        rewrite = body.write_xmp and db.get_setting("write_xmp") != "1" and db.get_setting("write_auto_keywords") == "1"
        db.set_setting("write_xmp", "1" if body.write_xmp else "0")
    if body.write_auto_keywords is not None:
        rewrite = rewrite or body.write_auto_keywords != (db.get_setting("write_auto_keywords") == "1")
        db.set_setting("write_auto_keywords", "1" if body.write_auto_keywords else "0")
    if rewrite and db.get_setting("write_xmp") == "1":
        # Bring every sidecar up to date (adds or removes the automatic keywords) in the background.
        n = db.one("SELECT COUNT(*) n FROM photos WHERE status='ready'")["n"]
        jobs.start("xmp", n, marks.write_all)
    if body.device in ("auto", "cpu") and body.device != (db.get_setting("device") or "auto"):
        db.set_setting("device", body.device)
        emb = embedder.get()
        if hasattr(emb, "_image"):  # reload on the chosen hardware next time it's needed
            emb._image = emb._text = None
    if body.rerank is not None:
        db.set_setting("rerank", "1" if body.rerank else "0")
    if body.rerank_url is not None:
        url = body.rerank_url.strip().rstrip("/")
        if url and not re.match(r"^https?://[^\s/]+", url):
            raise HTTPException(400, "The model server address should look like http://127.0.0.1:11434/v1")
        db.set_setting("rerank_url", url)
    if body.rerank_model is not None:
        db.set_setting("rerank_model", body.rerank_model.strip())
    if body.rerank_top is not None:
        db.set_setting("rerank_top", str(body.rerank_top))
    if body.autostart is not None:
        try:
            autostart.set_enabled(body.autostart)
        except OSError as e:
            raise HTTPException(500, f"Couldn't change start-up setting: {e}")
    if body.model is None:
        return get_settings()
    if body.model not in config.MODELS:
        raise HTTPException(400, "Unknown model")
    if body.model != embedder.get().key:
        try:
            switch_model(body.model)
        except RuntimeError as e:
            raise HTTPException(409, str(e))
    return get_settings()


# ---------------------------------------------------------------- folders
@app.get("/api/folders")
def list_folders():
    out = []
    for f in db.q("SELECT * FROM folders ORDER BY path"):
        counts = {
            r["status"]: r["n"]
            for r in db.q("SELECT status, COUNT(*) n FROM photos WHERE folder_id=? GROUP BY status", (f["id"],))
        }
        out.append({
            **{k: f[k] for k in f.keys()},
            "name": os.path.basename(f["path"].rstrip("/\\")) or f["path"],
            "exists": os.path.isdir(f["path"]),
            "blocked": _blocked(f["path"]),
            "photos": sum(counts.values()),
            "ready": counts.get("ready", 0),
            "pending": counts.get("pending", 0),
            "errors": counts.get("error", 0),
            "excluded": json.loads(f["excluded"] or "[]"),
        })
    return out


def _blocked(path):
    """A permission message if the OS won't let Lumen read the folder (e.g. macOS privacy), else None."""
    try:
        os.listdir(path)
        for sub in ("originals", "Masters"):
            if os.path.isdir(os.path.join(path, sub)):
                os.listdir(os.path.join(path, sub))
        return None
    except PermissionError:
        return _permission_hint()
    except OSError:
        return None


class FolderIn(BaseModel):
    path: str
    exclude: list[str] = Field(default_factory=list, max_length=5000)   # subfolders to leave out


class ExcludeIn(BaseModel):
    exclude: list[str] = Field(default_factory=list, max_length=5000)


def _clean_excludes(root: str, paths) -> list[str]:
    """Normalised subfolders of root, keeping only the top-most (a parent already covers its children)."""
    out = sorted({_norm(p) for p in paths if p and _inside(_norm(p), root) and _norm(p) != root}, key=len)
    top = []
    for p in out:
        if not any(_inside(p, t) for t in top):
            top.append(p)
    return top


def _norm(p: str) -> str:
    return os.path.normcase(os.path.abspath(os.path.expanduser(p.strip().strip('"'))))


def _inside(child: str, parent: str) -> bool:
    try:
        return os.path.commonpath([child, parent]) == parent
    except ValueError:  # different drives on Windows
        return False


@app.post("/api/folders")
def add_folder(body: FolderIn):
    path = _norm(body.path)
    if not os.path.isdir(path):
        raise HTTPException(400, "That folder doesn't exist or isn't reachable.")
    if _inside(path, _norm(str(config.HOME))):
        raise HTTPException(400, "That's Lumen's own data folder.")
    existing = db.q("SELECT id, path FROM folders")
    for f in existing:
        if _inside(path, _norm(f["path"])):
            raise HTTPException(409, f"Already included through “{f['path']}”.")
    excluded = _clean_excludes(path, body.exclude)
    with db.tx() as c:
        cur = c.execute("INSERT INTO folders(path, added_at, excluded) VALUES(?, ?, ?)",
                        (path, db.now(), json.dumps(excluded)))
        fid = cur.lastrowid
        # Adding a parent of existing folders absorbs them, keeping their indexed photos.
        for f in existing:
            if _inside(_norm(f["path"]), path):
                c.execute("UPDATE photos SET folder_id=? WHERE folder_id=?", (fid, f["id"]))
                c.execute("DELETE FROM folders WHERE id=?", (f["id"],))
    worker.request_scan()
    watcher.sync()
    return {"id": fid, "path": path, "excluded": excluded}


@app.put("/api/folders/{folder_id}/exclude")
def set_folder_excludes(folder_id: int, body: ExcludeIn):
    """Choose again which subfolders of a source are left out. Photos in newly unticked subfolders are
    forgotten (the files are not touched); newly ticked ones are scanned."""
    f = db.one("SELECT id, path FROM folders WHERE id=?", (folder_id,))
    if not f:
        raise HTTPException(404, "No such folder")
    excluded = _clean_excludes(_norm(f["path"]), body.exclude)
    with db.tx() as c:
        c.execute("UPDATE folders SET excluded=? WHERE id=?", (json.dumps(excluded), folder_id))
    if excluded:
        gone = [r["id"] for r in db.q("SELECT id, path FROM photos WHERE folder_id=?", (folder_id,))
                if any(_inside(_norm(r["path"]), e) for e in excluded)]
        delete_photos(gone)
    else:
        gone = []
    worker.request_scan()
    return {"excluded": excluded, "removed_photos": len(gone)}


@app.get("/api/fs/children")
def fs_children(path: str):
    """Subfolders of a folder for the subfolder chooser: name, photos directly inside, and whether it has
    subfolders of its own. Library caches and hidden folders are left out, as the scan does."""
    p = _norm(path)
    if not os.path.isdir(p):
        raise HTTPException(404, "Folder not found")
    try:
        names = sorted((e.name for e in os.scandir(p) if not e.name.startswith(".") and e.is_dir()), key=str.lower)
    except PermissionError:
        raise HTTPException(403, _permission_hint())
    out = []
    for name in subfolders_to_scan(p, names, str(config.HOME)):
        full = os.path.join(p, name)
        images, subdirs = 0, False
        try:
            with os.scandir(full) as it:
                for e in it:
                    if e.name.startswith("."):
                        continue
                    if e.is_dir():
                        subdirs = True
                    elif os.path.splitext(e.name)[1].lower() in config.MEDIA_EXTENSIONS:
                        images += 1
        except OSError:
            pass
        out.append({"name": name, "path": full, "images": images, "subdirs": subdirs})
    return {"path": p, "dirs": out}


@app.delete("/api/folders/{folder_id}")
def remove_folder(folder_id: int):
    ids = [r["id"] for r in db.q("SELECT id FROM photos WHERE folder_id=?", (folder_id,))]
    delete_photos(ids)
    with db.tx() as c:
        c.execute("DELETE FROM folders WHERE id=?", (folder_id,))
    watcher.sync()
    return {"removed_photos": len(ids)}


@app.post("/api/scan")
def rescan():
    worker.request_scan()
    return {"ok": True}


def _permission_hint():
    if platform.system() == "Darwin":
        return ("macOS is protecting this folder. Open System Settings → Privacy & Security → Full Disk Access, "
                "turn on the app you started Lumen from (Terminal, or Lumen itself), then restart Lumen.")
    return "No permission to open that folder"


def _roots():
    home = Path.home()
    roots = [{"name": "Home", "path": str(home)}]
    apple = home / "Pictures" / "Photos Library.photoslibrary"
    if apple.is_dir():
        roots.append({"name": "Apple Photos", "path": str(apple)})
    for name in ("Pictures", "Photos", "Desktop", "Downloads", "OneDrive/Pictures"):
        p = home / name
        if p.is_dir():
            roots.append({"name": name.split("/")[-1], "path": str(p)})
    if platform.system() == "Windows":
        roots += [{"name": f"{d}:", "path": f"{d}:\\"} for d in string.ascii_uppercase if os.path.isdir(f"{d}:\\")]
    else:
        for mnt in ("/Volumes", "/media", "/mnt", f"/media/{home.name}", f"/run/media/{home.name}"):
            if os.path.isdir(mnt):
                try:
                    roots += [
                        {"name": e.name, "path": e.path}
                        for e in os.scandir(mnt)
                        if e.is_dir() and not e.name.startswith(".")
                    ]
                except OSError:
                    pass
    return roots


@app.get("/api/fs")
def browse(path: str | None = None):
    """Directory listing for the folder picker. Only names of folders and counts of images, never contents."""
    p = _norm(path) if path else str(Path.home())
    if not os.path.isdir(p):
        raise HTTPException(404, "Folder not found")
    dirs, images = [], 0
    try:
        with os.scandir(p) as it:
            for e in it:
                if e.name.startswith("."):
                    continue
                try:
                    if e.is_dir():
                        lib = any(e.name.lower().endswith(s) for s in config.LIBRARY_ORIGINALS)
                        dirs.append({"name": e.name, "path": e.path, "library": lib})
                    elif os.path.splitext(e.name)[1].lower() in config.IMAGE_EXTENSIONS:
                        images += 1
                except OSError:
                    continue
    except PermissionError:
        raise HTTPException(403, _permission_hint())
    dirs.sort(key=lambda d: d["name"].lower())
    parent = os.path.dirname(p.rstrip("/\\")) if p.rstrip("/\\") else None
    return {"path": p, "parent": parent if parent and parent != p else None, "dirs": dirs,
            "images": images, "roots": _roots()}


# ---------------------------------------------------------------- photos
@app.get("/api/photos")
def list_photos(
    offset: int = 0, limit: int = Query(200, le=1000), folder_id: int | None = None,
    year: int | None = None, order: str = "newest", favorite: bool = False, min_rating: int = 0,
    tag: str | None = None, camera: str | None = None, lens: str | None = None,
    date_from: str | None = None, date_to: str | None = None, pick: int | None = Query(None, ge=-1, le=1),
    stacks: bool = False,
):
    """A page of the library. With stacks, bursts of near-identical shots show as their best frame."""
    where, args = ["status='ready'"], []
    if pick is not None:
        where.append("pick=?")
        args.append(pick)
    if camera:
        where.append("camera=?")
        args.append(camera)
    if lens:
        where.append("lens=?")
        args.append(lens)
    if date_from:
        where.append("taken_at >= ?")
        args.append(datetime.fromisoformat(_iso_day(date_from, "date_from")).timestamp())
    if date_to:
        where.append("taken_at < ?")
        args.append(datetime.fromisoformat(_iso_day(date_to, "date_to")).timestamp() + 86400)
    if favorite:
        where.append("favorite=1")
    if min_rating:
        where.append("rating>=?")
        args.append(min_rating)
    if tag:
        where.append("id IN (SELECT photo_id FROM photo_tags WHERE tag=?)")
        args.append(tag)
    if folder_id:
        where.append("folder_id=?")
        args.append(folder_id)
    if year:
        where.append("taken_at >= ? AND taken_at < ?")
        args += [datetime(year, 1, 1).timestamp(), datetime(year + 1, 1, 1).timestamp()]
    direction = "ASC" if order == "oldest" else "DESC"
    w = " AND ".join(where)
    total = db.one(f"SELECT COUNT(*) n FROM photos WHERE {w}", args)["n"]
    if order == "best":
        page = quality.sort_by_quality([r["id"] for r in db.q(f"SELECT id FROM photos WHERE {w}", args)])[offset:offset + limit]
    else:
        page = [r["id"] for r in db.q(f"SELECT id FROM photos WHERE {w} ORDER BY taken_at {direction}, id {direction} "
                                      f"LIMIT ? OFFSET ?", args + [limit, offset])]
    if stacks:
        items, folded = duplicates.stack(page)
        return {"total": total, "items": hydrate(items), "consumed": len(page), "folded": folded}
    return {"total": total, "items": hydrate(page), "consumed": len(page)}


class IdsIn(BaseModel):
    ids: list[int] = Field(max_length=2000)


@app.post("/api/photos/many")
def photos_many(body: IdsIn):
    """Grid items for a list of photo ids, in that order (e.g. the frames of a burst)."""
    return hydrate(body.ids)


@app.get("/api/gear")
def gear():
    """Cameras and lenses in the library, most used first, for the filters."""
    def counted(col):
        return [{"name": r["v"], "count": r["n"]} for r in db.q(
            f"SELECT {col} v, COUNT(*) n FROM photos WHERE status='ready' AND {col} IS NOT NULL AND {col} <> '' "
            f"GROUP BY {col} ORDER BY n DESC, v")]
    return {"cameras": counted("camera"), "lenses": counted("lens")}


@app.get("/api/years")
def years():
    rows = db.q(
        "SELECT CAST(strftime('%Y', taken_at, 'unixepoch', 'localtime') AS INTEGER) y, COUNT(*) n "
        "FROM photos WHERE status='ready' AND taken_at IS NOT NULL GROUP BY y ORDER BY y DESC"
    )
    return [{"year": r["y"], "count": r["n"]} for r in rows if r["y"]]


@app.get("/api/photos/{photo_id}")
def photo_detail(photo_id: int):
    r = photo_or_404(photo_id)
    cols = db.q(
        "SELECT c.id, c.name, c.emoji, c.color FROM collections c JOIN collection_items i ON i.collection_id=c.id "
        "WHERE i.photo_id=? ORDER BY c.name",
        (photo_id,),
    )
    try:
        size = os.path.getsize(r["path"])
    except OSError:
        size = r["size"]
    return {
        **hydrate([photo_id])[0],
        "path": r["path"],
        "folder": os.path.dirname(r["path"]),
        "size": size,
        "status": r["status"],
        "error": r["error"],
        "collections": [dict(c) for c in cols],
        "people": [_face_entry(p) for p in db.q(
            "SELECT f.id face_id, f.x, f.y, f.w, f.h, f.expr_probs, f.kind, f.species, f.sharp, f.eyes, p.id, p.name "
            "FROM faces f "
            "LEFT JOIN persons p ON p.id=f.person_id WHERE f.photo_id=? AND (p.hidden IS NULL OR p.hidden=0) "
            "ORDER BY f.x", (photo_id,))],
        "quality": quality.scores().get(photo_id, (None, None))[1],
        "text": ocr.text_of(photo_id),
        "seen": describe.describe(photo_id),
        "alt": export.alt_text(photo_id),
        "echoes": len(echoes.of_photo(photo_id)),
        "deep": deep.get(photo_id),
        "style": signals.spectrum(photo_id),
        "lineage": signals.lineage(photo_id),
        "lumen_tags": signals.tags(photo_id) + exif.tags(r) + look.tags(r["look"]),
        "lens": r["lens"],
        "settings": exif.describe(r),
        "tags": marks.tags_of(photo_id),
        "sharpness": r["sharpness"],
    }


def _face_entry(row):
    d = {k: row[k] for k in row.keys() if k not in ("expr_probs", "sharp", "eyes")}
    if row["kind"] == "person":
        d["focus"], d["eyes"] = facecheck.verdict(row["sharp"], row["eyes"])
    label, prob = faces.expression_of(row["expr_probs"])
    smile = faces.probability(row["expr_probs"], "happiness")
    if label and prob >= 0.5:
        d["expression"] = label
    elif smile >= 0.3:
        d["expression"] = "slight smile"
    else:
        d["expression"] = None
    d["expression_emoji"] = faces.EXPRESSION_EMOJI.get(d["expression"], "🙂" if d["expression"] else None)
    return d


@app.get("/api/photos/{photo_id}/preview")
def photo_preview(photo_id: int):
    p = preview_path(photo_id)
    if not p.exists():
        raise HTTPException(404, "Preview not ready yet")
    # Revalidate (a cheap 304) so a redrawn preview shows up straight away.
    return FileResponse(p, media_type="image/webp", headers={"Cache-Control": "no-cache"})


class SeenFixIn(BaseModel):
    tag: str = Field(min_length=1, max_length=60)
    verdict: int = Field(ge=-1, le=1)      # 1 it shows this, -1 it doesn't, 0 forget


class SeenCaptionIn(BaseModel):
    text: str = Field(default="", max_length=300)


@app.post("/api/photos/{photo_id}/seen")
def fix_seen(photo_id: int, body: SeenFixIn):
    """Correct 'What Lumen sees': add a tag, remove one (style labels as 'style:street'), or undo."""
    if not db.one("SELECT 1 FROM photos WHERE id=?", (photo_id,)):
        raise HTTPException(404, "No such photo")
    seen.set_fix(photo_id, body.tag, body.verdict)
    return {"seen": describe.describe(photo_id), "style": signals.spectrum(photo_id)}


@app.put("/api/photos/{photo_id}/seen/caption")
def fix_seen_caption(photo_id: int, body: SeenCaptionIn):
    """Your own description of the photo (empty to go back to Lumen's)."""
    if not db.one("SELECT 1 FROM photos WHERE id=?", (photo_id,)):
        raise HTTPException(404, "No such photo")
    seen.set_caption(photo_id, body.text)
    return {"seen": describe.describe(photo_id)}


@app.get("/api/photos/{photo_id}/original")
def photo_original(photo_id: int):
    r = photo_or_404(photo_id)
    path = r["path"]
    if not os.path.exists(path):
        raise HTTPException(410, "The original file has moved or been deleted")
    edited = pixels.edited_version(path)              # the photo as edited in Apple Photos
    if edited and os.path.splitext(edited)[1].lower() in BROWSER_FRIENDLY:
        return FileResponse(edited, headers={"Cache-Control": "private, max-age=3600"})
    if r["kind"] == "video" or (not edited and os.path.splitext(path)[1].lower() in BROWSER_FRIENDLY):
        return FileResponse(path, headers={"Cache-Control": "private, max-age=3600"})
    # HEIC/TIFF/RAW: browsers can't show these, so convert on the fly (colour-managed to sRGB).
    if raw.is_raw(path):
        im = raw.open_image(path, raw.metadata(path))
    else:
        im = pixels.open_rgb(path)
    im.thumbnail((2560, 2560))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return Response(buf.getvalue(), media_type="image/jpeg")


@app.get("/api/photos/{photo_id}/download")
def photo_download(photo_id: int):
    r = photo_or_404(photo_id)
    if not os.path.exists(r["path"]):
        raise HTTPException(410, "The original file has moved or been deleted")
    return FileResponse(r["path"], filename=os.path.basename(r["path"]))


@app.post("/api/photos/{photo_id}/open")
def photo_open(photo_id: int):
    """Open the file in its default app (for videos the browser can't play)."""
    path = photo_or_404(photo_id)["path"]
    system = platform.system()
    try:
        if system == "Darwin":
            subprocess.Popen(["open", path])
        elif system == "Windows":
            os.startfile(path)  # noqa: S606 - local app, user's own file
        else:
            subprocess.Popen(["xdg-open", path])
    except OSError as e:
        raise HTTPException(500, f"Couldn't open it: {e}")
    return {"ok": True}


@app.post("/api/photos/{photo_id}/reveal")
def photo_reveal(photo_id: int):
    """Open the photo's folder in Finder / Explorer / the file manager."""
    path = photo_or_404(photo_id)["path"]
    system = platform.system()
    try:
        if system == "Darwin":
            subprocess.Popen(["open", "-R", path])
        elif system == "Windows":
            subprocess.Popen(["explorer", "/select,", path])
        else:
            subprocess.Popen(["xdg-open", os.path.dirname(path)])
    except OSError as e:
        raise HTTPException(500, f"Couldn't open the file manager: {e}")
    return {"ok": True}


@app.get("/api/photos/{photo_id}/similar")
def photo_similar(photo_id: int, limit: int = 60):
    photo_or_404(photo_id)
    return hydrate(search.similar(photo_id, limit))


@app.get("/api/photos/{photo_id}/vibe")
def photo_vibe(photo_id: int, mode: str = "vibe_only", limit: int = Query(60, le=300)):
    """Photos with the same vibe (feeling, movement, framing, atmosphere); mode vibe_and_subject also
    asks that they look alike."""
    photo_or_404(photo_id)
    if mode not in ("vibe_only", "vibe_and_subject"):
        raise HTTPException(400, "mode must be vibe_only or vibe_and_subject")
    return hydrate(vibe.similar_vibe(photo_id, mode, limit))


@app.get("/api/insights")
def get_insights():
    """Your photographic signature, blind spots with photos from them, and hidden photo essays."""
    return {
        "signature": insights.signature(),
        "blind_spots": [{**b, "photos": hydrate(b.pop("photo_ids"))} for b in insights.blind_spots()],
        "essays": [{**e, "photos": hydrate(e["photo_ids"][:8])} for e in insights.essays()],
    }


class SequenceIn(BaseModel):
    photo_ids: list[int] = Field(min_length=2, max_length=60)
    arc: str = "smooth_flow"


@app.post("/api/sequence")
def sequence_photos(body: SequenceIn):
    """Order photos for a zine or series along an arc, with how smooth each step is."""
    try:
        order, smooth = zine.sequence(body.photo_ids, body.arc)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"items": hydrate(order), "smoothness": smooth}


class SmoothIn(BaseModel):
    photo_ids: list[int] = Field(min_length=2, max_length=60)


@app.post("/api/sequence/smoothness")
def sequence_smoothness(body: SmoothIn):
    """Smoothness of each step for an order you arranged yourself."""
    co = zine.coordinates(body.photo_ids)
    ids = [p for p in body.photo_ids if p in co]
    return {"smoothness": [zine.smoothness(co[a], co[b]) for a, b in zip(ids, ids[1:])]}


@app.get("/api/insights/map")
def get_insights_map():
    return insights.archive_map()


@app.get("/api/photos/{photo_id}/critique")
def photo_critique(photo_id: int):
    """Exposure, alignment, sharpness and edge checks, each with a concrete fix where there is one."""
    photo_or_404(photo_id)
    result = critique.of_photo(photo_id)
    if result is None:
        raise HTTPException(409, "This photo has no preview yet")
    return {"checks": result}


@app.get("/api/photos/{photo_id}/counterpoint")
def photo_counterpoint(photo_id: int, limit: int = Query(60, le=300)):
    """Photos of the same kind of subject or place with the opposite vibe: candidates for a diptych."""
    photo_or_404(photo_id)
    return hydrate(vibe.counterpoint(photo_id, limit))


class IdsIn(BaseModel):
    photo_ids: list[int] = Field(default_factory=list)


@app.post("/api/similar")
def similar_many(body: IdsIn):
    return hydrate(search.similar_to_many(body.photo_ids))


# ---------------------------------------------------------------- search & discovery
def _hex_param(v: str | None):
    import re

    return [h.lower() for h in (v or "").split(",") if re.fullmatch(r"#?[0-9a-fA-F]{6}", h.strip())][:5]


@app.post("/api/search/image")
async def search_by_image(file: UploadFile, limit: int = Query(200, le=1000)):
    """Find photos that look like an image you drop in (from anywhere, even the web)."""
    require_model()
    try:
        im = Image.open(io.BytesIO(await file.read()))
        im = ImageOps.exif_transpose(im).convert("RGB")
    except Exception:
        raise HTTPException(400, "That file isn't an image Lumen can read")
    im.thumbnail((config.PREVIEW_SIZE, config.PREVIEW_SIZE))
    v = embedder.get().embed_images([im])[0]
    ids, mat = index.snapshot()
    hits = search._rank(mat @ v, ids, limit, search.TIER_MAYBE, min_count=24) if len(ids) else []
    return {"items": hydrate(hits), "indexed": len(ids)}


def _ids_param(v: str | None):
    return [int(x) for x in (v or "").split(",") if x.strip().isdigit()][:200]


@app.get("/api/search")
def do_search(
    q: str = "", limit: int = Query(300, le=1000), folder_id: int | None = None,
    year_from: int | None = None, year_to: int | None = None, collection_id: int | None = None,
    sort: str = "relevance", like: str | None = None, dislike: str | None = None, colors: str | None = None,
    remember: bool = False, deep: bool = False, copies: bool | None = None,
    camera: str | None = None, lens: str | None = None, date_from: str | None = None, date_to: str | None = None,
    feel: str = "both", ignore: str | None = None, rejected: bool = False,
):
    require_model()
    ignored = tuple(x for x in (ignore or "").split(",") if x in ("feelings", "movement", "framing", "mood", "comp", "style"))
    if feel not in ("photo", "people", "both"):
        raise HTTPException(400, "feel must be photo, people or both")
    if remember and q.strip():
        history.record(q)
    like_ids, dislike_ids = _ids_param(like), _ids_param(dislike)
    hits = search.text_search(q, limit, sort=sort, filters=filters_from(folder_id, year_from, year_to, collection_id,
                                                                    camera, lens, date_from, date_to),
                              like=like_ids, dislike=dislike_ids, colors=_hex_param(colors), feel=feel,
                              ignore=ignored)
    # Photos you said 👎 to for this search stay out of it (unless you ask to see them).
    gone = taste.rejected_for(q) - set(like_ids)
    n_rejected = sum(1 for h in hits if h["id"] in gone)
    if gone and not rejected:
        hits = [h for h in hits if h["id"] not in gone]
    hidden = 0
    if not (copies if copies is not None else not config.COLLAPSE_COPIES):
        # The same picture saved several times would otherwise fill the top of the results.
        hits, hidden = duplicates.collapse(hits)
    looked = 0
    if deep and q.strip() and rerank.settings()["enabled"]:
        hits, looked = rerank.apply(hits, q)
    u = search._drop_slots(search.understand(q), ignored)
    label = u["expression"]
    expression = {"label": label, "emoji": faces.EXPRESSION_EMOJI[label], "everyone": u["everyone"]} if label else None
    return {"query": q, "parsed": {"positive": u["positive"], "negatives": u["negatives"], "people": u["people"],
                                   "phrases": u["phrases"], "colors": _hex_param(colors),
                                   "places": [p["label"] for p in u["places"]], "when": u["when"].label or None,
                                   "expression": expression, "tone": {-1: "dark", 1: "bright"}.get(u["tone"]),
                                   "feelings": u["feelings"], "feel": feel, "slots": u.get("slots"),
                                   "ignored": list(ignored),
                                   "tiers": {"best": search.TIER_BEST, "good": search.TIER_GOOD, "maybe": search.TIER_MAYBE,
                                             "part_spot_on": search.PART_SPOT_ON, "part_strong": search.PART_STRONG},
                                   "like": like_ids, "dislike": dislike_ids},
            "items": _with_copy_names(hydrate(hits)), "indexed": len(index), "deep": looked,
            "hidden_copies": hidden, "rejected": n_rejected}


def _with_copy_names(items):
    """Name the hidden copies of each result, so a copy can be recognised by its filename."""
    ids = [i for it in items for i in it.get("copies", [])]
    names = {}
    for k in range(0, len(ids), 900):
        chunk = ids[k : k + 900]
        for r in db.q(f"SELECT id, path FROM photos WHERE id IN ({','.join('?' * len(chunk))})", chunk):
            names[r["id"]] = os.path.basename(r["path"])
    for it in items:
        if it.get("copies"):
            it["copy_names"] = [names[i] for i in it["copies"] if i in names]
    return items


class CullIn(BaseModel):
    ids: list[int] = Field(min_length=1, max_length=5000)


@app.post("/api/cull/info")
def cull_info(body: CullIn):
    """What the culling view needs for a list of photos: each one's faces (box, focus, eyes,
    expression), its best-shot percentile, and which photos in the list are one moment (a burst or
    copies), with the best of them."""
    ids = list(dict.fromkeys(body.ids))
    wanted = set(ids)
    q = quality.scores()
    detail = quality.face_detail()
    faces_by = {}
    for k in range(0, len(ids), 900):
        chunk = ids[k : k + 900]
        for r in db.q(f"SELECT f.photo_id, f.x, f.y, f.w, f.h, f.sharp, f.eyes, f.expr_probs, p.name FROM faces f "
                      f"LEFT JOIN persons p ON p.id=f.person_id WHERE f.kind='person' "
                      f"AND f.photo_id IN ({','.join('?' * len(chunk))}) ORDER BY f.w DESC", chunk):
            focus, eyes = facecheck.verdict(r["sharp"], r["eyes"])
            label, prob = faces.expression_of(r["expr_probs"])
            faces_by.setdefault(r["photo_id"], []).append({
                "x": r["x"], "y": r["y"], "w": r["w"], "h": r["h"], "name": r["name"], "focus": focus, "eyes": eyes,
                "expression": label if label and prob >= 0.5 else None})
    groups = {}
    for kind in ("bursts", "duplicates"):
        for g in duplicates.find(kind):
            members = [p for p in g["photo_ids"] if p in wanted]
            if len(members) < 2:
                continue
            # For culling, "best" is the best-looking frame (faces included), whatever the group kind.
            best = max(members, key=lambda p: (q.get(p, (-99.0, 0))[0], -g["photo_ids"].index(p)))
            for p in members:
                groups[p] = {"key": g["key"], "size": len(members), "best": best, "kind": kind}
    out = []
    for pid in ids:
        fs = faces_by.get(pid, [])
        main = [f for f in fs if f["w"] >= max(quality.MAIN_FACE_SHARE * (fs[0]["w"] if fs else 0), quality.MIN_MAIN_FACE)]
        hints = []
        g = groups.get(pid)
        if g and g["best"] == pid:
            hints.append(f"Best of {g['size']}")
        if any(f["eyes"] and f["eyes"] != "eyes open" for f in main):
            hints.append("Eyes closed or looking down")
        if any(f["focus"] == "soft" for f in main):
            hints.append("Face soft")
        d = detail.get(pid)
        out.append({"id": pid, "quality": q.get(pid, (None, None))[1], "faces": fs, "group": g, "hints": hints,
                    "smile": round(d["smile"], 2) if d else None})
    return {"items": out}


class RerankIn(BaseModel):
    q: str = Field(min_length=1, max_length=300)
    ids: list[int] = Field(min_length=1, max_length=rerank.MAX_TOP)


class FeedbackIn(BaseModel):
    q: str = Field(max_length=300)
    photo_id: int
    verdict: int = Field(ge=-1, le=1)      # 1 = 👍, -1 = 👎, 0 = taken back


class FeedbackManyIn(BaseModel):
    q: str = Field(max_length=300)
    photo_ids: list[int] = Field(max_length=5000)
    verdict: int = Field(ge=-1, le=1)


@app.post("/api/feedback")
def search_feedback(body: FeedbackIn):
    """Remember a 👍/👎 on a search result, so Lumen can learn your taste from it."""
    if not db.one("SELECT 1 FROM photos WHERE id=?", (body.photo_id,)):
        raise HTTPException(404, "No such photo")
    taste.record_feedback(body.photo_id, body.q, body.verdict)
    return {"ok": True}


@app.post("/api/feedback/many")
def search_feedback_many(body: FeedbackManyIn):
    """👍/👎 several results of a search at once."""
    taste.record_feedback(body.photo_ids, body.q, body.verdict)
    return {"ok": True, "n": len(body.photo_ids)}


@app.get("/api/calibration")
def get_calibration():
    """How far each feeling has been adjusted to the results you approved."""
    return calibration.status()


@app.post("/api/calibration/reset")
def reset_calibration():
    """Go back to the feelings as learned from EmoSet; your 👍/👎 still count for best shots."""
    calibration.reset()
    return calibration.status()


class DeepQueueIn(BaseModel):
    folder_id: int | None = None
    collection_id: int | None = None
    photo_ids: list[int] | None = Field(default=None, max_length=100000)


@app.get("/api/deep")
def deep_status():
    return deep.worker.status()


@app.post("/api/deep/queue")
def deep_queue(body: DeepQueueIn):
    """Queue photos for a description: a folder, a collection, or a list of photos."""
    ids = set(body.photo_ids or [])
    if body.folder_id is not None:
        ids |= {r["id"] for r in db.q("SELECT id FROM photos WHERE folder_id=? AND status='ready'", (body.folder_id,))}
    if body.collection_id is not None:
        ids |= {r["photo_id"] for r in db.q("SELECT photo_id FROM collection_items WHERE collection_id=?",
                                            (body.collection_id,))}
    if not ids:
        raise HTTPException(400, "Nothing to describe: choose a folder, a collection or some photos")
    return {"added": deep.enqueue(sorted(ids)), **deep.worker.status()}


class DeepPauseIn(BaseModel):
    paused: bool


@app.post("/api/deep/pause")
def deep_pause(body: DeepPauseIn):
    deep.worker.paused = body.paused
    deep.worker.nudge()
    return deep.worker.status()


@app.post("/api/deep/clear")
def deep_clear():
    deep.clear_queue()
    return deep.worker.status()


@app.get("/api/rerank")
def rerank_status():
    return rerank.status()


@app.post("/api/search/rerank")
def start_rerank(body: RerankIn):
    """Have the vision-language model rate the top results of a search. Follow it with /api/jobs/{id},
    then ask /api/search again with deep=1."""
    st = rerank.status()
    if not st["available"]:
        raise HTTPException(409, st["detail"])
    ids = body.ids[: st["top"]]
    return {"job_id": jobs.start("rerank", len(ids), lambda progress: rerank.run(ids, body.q, progress)),
            "total": len(ids)}


class SearchMemoryIn(BaseModel):
    query: str = Field(min_length=1, max_length=200)
    pinned: bool = True


@app.get("/api/searches")
def remembered_searches(limit: int = Query(12, ge=1, le=50)):
    return history.items(limit)


@app.post("/api/searches/pin")
def pin_search(body: SearchMemoryIn):
    if not history.pin(body.query, body.pinned):
        raise HTTPException(400, "Empty search")
    return history.items()


@app.post("/api/searches/forget")
def forget_search(body: SearchMemoryIn):
    history.forget(body.query)
    return history.items()


@app.post("/api/searches/clear")
def clear_searches():
    history.clear()
    return history.items()


@app.get("/api/home")
def home():
    loading = embedder.get().loading
    groups = [] if loading else search.explore()
    mood_groups = [] if loading else search.moods()
    return {
        "suggestions": search.suggestions(),
        "history": history.items(),
        "on_this_day": hydrate(search.on_this_day()),
        "explore": [{**g, "photos": hydrate(g.pop("photo_ids"))} for g in (dict(g) for g in groups)],
        "moods": [{**g, "photos": hydrate(g.pop("photo_ids"))} for g in (dict(g) for g in mood_groups)],
        "best": [] if loading else hydrate(quality.best(18)),
        "recent": hydrate([r["id"] for r in db.q(
            "SELECT id FROM photos WHERE status='ready' ORDER BY id DESC LIMIT 12")]),
        "people": list_people()[:12],
        "pets": list_people(kind="pet")[:8],
        "memories": [] if loading else [_memory_card(m) for m in events.compute()[:10]],
        "tidy": duplicates.summary(),
        "places": db.one("SELECT COUNT(*) n FROM photos WHERE status='ready' AND lat IS NOT NULL")["n"],
    }


# ---------------------------------------------------------------- collections
class CollectionIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    emoji: str | None = None
    color: str | None = None
    description: str | None = None
    kind: str = "manual"
    query: str | None = None
    photo_ids: list[int] = Field(default_factory=list)


class CollectionPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    emoji: str | None = None
    color: str | None = None
    description: str | None = None
    query: str | None = None
    cover_photo_id: int | None = None


@app.get("/api/collections")
def list_collections():
    return [collection_dict(c) for c in db.q("SELECT * FROM collections ORDER BY updated_at DESC")]


@app.post("/api/collections")
def create_collection(body: CollectionIn):
    if body.kind not in ("manual", "smart"):
        raise HTTPException(400, "kind must be manual or smart")
    if body.kind == "smart" and not (body.query or "").strip():
        raise HTTPException(400, "A smart collection needs a description to search for")
    name = body.name.strip()
    if db.one("SELECT id FROM collections WHERE lower(name)=lower(?)", (name,)):
        raise HTTPException(409, f"You already have a collection called “{name}”.")
    t = db.now()
    with db.tx() as c:
        cid = c.execute(
            "INSERT INTO collections(name, emoji, color, description, kind, query, created_at, updated_at) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (name, body.emoji, body.color, body.description, body.kind, body.query, t, t),
        ).lastrowid
        if body.kind == "manual":
            c.executemany(
                "INSERT OR IGNORE INTO collection_items(collection_id, photo_id, added_at) VALUES(?,?,?)",
                [(cid, p, t) for p in body.photo_ids],
            )
    return collection_dict(collection_or_404(cid))


@app.get("/api/collections/{cid}")
def get_collection(cid: int):
    c = collection_or_404(cid)
    d = collection_dict(c, with_preview=False)
    d["items"] = hydrate(collection_photo_ids(c))
    return d


@app.patch("/api/collections/{cid}")
def update_collection(cid: int, body: CollectionPatch):
    collection_or_404(cid)
    fields = body.model_dump(exclude_unset=True)
    if "name" in fields:
        fields["name"] = fields["name"].strip()
        if db.one("SELECT id FROM collections WHERE lower(name)=lower(?) AND id<>?", (fields["name"], cid)):
            raise HTTPException(409, f"You already have a collection called “{fields['name']}”.")
    if fields:
        fields["updated_at"] = db.now()
        with db.tx() as c:
            c.execute(f"UPDATE collections SET {', '.join(f'{k}=?' for k in fields)} WHERE id=?",
                      [*fields.values(), cid])
    return collection_dict(collection_or_404(cid))


@app.delete("/api/collections/{cid}")
def delete_collection(cid: int):
    """Deletes the collection only. The photos themselves are never touched."""
    with db.tx() as c:
        c.execute("DELETE FROM collections WHERE id=?", (cid,))
    return {"ok": True}


@app.post("/api/collections/{cid}/photos")
def add_to_collection(cid: int, body: IdsIn):
    c = collection_or_404(cid)
    if c["kind"] == "smart":
        raise HTTPException(400, "Smart collections fill themselves from their description")
    t = db.now()
    with db.tx() as conn:
        before = conn.total_changes
        conn.executemany(
            "INSERT OR IGNORE INTO collection_items(collection_id, photo_id, added_at) "
            "SELECT ?, id, ? FROM photos WHERE id=?",
            [(cid, t, p) for p in body.photo_ids],
        )
        added = conn.total_changes - before
        conn.execute("UPDATE collections SET updated_at=? WHERE id=?", (t, cid))
    quality.invalidate()
    return {**collection_dict(collection_or_404(cid)), "added": added}


@app.post("/api/collections/{cid}/photos/remove")
def remove_from_collection(cid: int, body: IdsIn):
    collection_or_404(cid)
    with db.tx() as c:
        c.executemany("DELETE FROM collection_items WHERE collection_id=? AND photo_id=?",
                      [(cid, p) for p in body.photo_ids])
        c.execute("UPDATE collections SET updated_at=? WHERE id=?", (db.now(), cid))
    quality.invalidate()
    return collection_dict(collection_or_404(cid))


@app.post("/api/collections/{cid}/freeze")
def freeze_collection(cid: int):
    """Turn a smart collection into a regular one holding its current photos."""
    c = collection_or_404(cid)
    ids = collection_photo_ids(c)
    t = db.now()
    with db.tx() as conn:
        conn.execute("UPDATE collections SET kind='manual', updated_at=? WHERE id=?", (t, cid))
        conn.executemany("INSERT OR IGNORE INTO collection_items VALUES(?,?,?)", [(cid, p, t) for p in ids])
    return collection_dict(collection_or_404(cid))


def _safe_name(name, default):
    return "".join(ch for ch in name if ch.isalnum() or ch in " -_").strip() or default


def _zip_response(background, photo_ids, name, privacy="keep", max_edge=None, captions=False, numbered=False):
    if privacy not in export.PRIVACY:
        raise HTTPException(400, f"privacy must be one of {', '.join(export.PRIVACY)}")
    tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    try:
        export.write_zip(tmp, photo_ids, privacy, max_edge, captions, numbered)
    finally:
        tmp.close()
    background.add_task(os.unlink, tmp.name)
    return FileResponse(tmp.name, media_type="application/zip", filename=f"{_safe_name(name, 'photos')}.zip")


@app.get("/api/collections/{cid}/export")
def export_collection(cid: int, background: BackgroundTasks, privacy: str = "keep", max_edge: int | None = None,
                      captions: bool = False):
    c = collection_or_404(cid)
    return _zip_response(background, collection_photo_ids(c), c["name"], privacy, max_edge, captions)


class ExportIn(BaseModel):
    photo_ids: list[int] = Field(min_length=1, max_length=5000)
    privacy: str = "keep"                 # keep | no_location | none
    max_edge: int | None = Field(default=None, ge=320, le=12000)
    captions: bool = False                # add captions.csv with alt text and captions
    numbered: bool = False                # prefix files with their position (for a sequence)
    title: str = Field(default="Photos", max_length=120)


@app.post("/api/export")
def export_photos(body: ExportIn, background: BackgroundTasks):
    """A zip of the photos, with location or all metadata removed if asked, and optional captions."""
    return _zip_response(background, body.photo_ids, body.title, body.privacy, body.max_edge, body.captions, body.numbered)


@app.post("/api/export/contact-sheet")
def export_contact_sheet(body: ExportIn):
    data = export.contact_sheet(body.photo_ids[:600], body.title)
    return Response(data, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{_safe_name(body.title, "contact sheet")} - contact sheet.pdf"'})


@app.post("/api/export/zine")
def export_zine(body: ExportIn):
    data = export.zine_pdf(body.photo_ids[:200], body.title, body.captions)
    return Response(data, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{_safe_name(body.title, "zine")}.pdf"'})


@app.get("/api/echoes")
def list_echoes():
    """The same spots photographed again weeks, seasons or years apart."""
    return [{**s, "photos": hydrate(s["photo_ids"])} for s in echoes.series()]


@app.get("/api/photos/{photo_id}/echoes")
def photo_echoes(photo_id: int):
    photo_or_404(photo_id)
    found = echoes.of_photo(photo_id)
    items = {i["id"]: i for i in hydrate([e["id"] for e in found])}
    return [{**items[e["id"]], "echo": e} for e in found if e["id"] in items]


@app.get("/api/photos/{photo_id}/alt")
def photo_alt(photo_id: int):
    """Alt text and a caption for sharing, from what Lumen sees."""
    photo_or_404(photo_id)
    return {"alt": export.alt_text(photo_id), "caption": export.caption(photo_id)}


# ---------------------------------------------------------------- phone access
class LoginIn(BaseModel):
    pin: str


@app.post("/api/login")
def login(body: LoginIn, request: Request):
    host = request.client.host if request.client else "?"
    try:
        ok = lan.check_pin(body.pin.strip(), host)
    except PermissionError as e:
        raise HTTPException(429, str(e))
    if not ok:
        raise HTTPException(401, "That PIN isn't right")
    resp = JSONResponse({"ok": True})
    resp.set_cookie("lumen_session", lan.make_session(), max_age=lan.SESSION_DAYS * 86400,
                    httponly=True, samesite="lax")
    return resp


@app.get("/api/lan")
def lan_status():
    s = lan.status(config.PORT)
    import segno

    s["qr"] = segno.make(s["url"]).svg_inline(scale=5, dark="#111", light="#fff") if s["enabled"] else None
    return s


class LanIn(BaseModel):
    enabled: bool | None = None
    pin: str | None = None
    new_pin: bool = False


@app.post("/api/lan")
def lan_update(body: LanIn):
    shown = None
    try:
        if body.pin:
            shown = lan.set_pin(body.pin)
        elif body.new_pin or (body.enabled and not lan.pin_is_set()):
            shown = lan.set_pin()
    except ValueError as e:
        raise HTTPException(400, str(e))
    if body.enabled is not None:
        db.set_setting("lan", "1" if body.enabled else "0")
        if body.enabled:
            lan.start(app, config.PORT + 1)
        else:
            lan.stop()
    return {**lan_status(), "pin": shown}


# ---------------------------------------------------------------- favourites, ratings, tags
class MarksIn(BaseModel):
    photo_ids: list[int]
    favorite: bool | None = None
    rating: int | None = Field(default=None, ge=0, le=5)
    pick: int | None = Field(default=None, ge=-1, le=1)      # culling: 1 pick, -1 reject, 0 clear
    add_tags: list[str] = Field(default_factory=list)
    remove_tags: list[str] = Field(default_factory=list)


@app.post("/api/photos/marks")
def set_marks(body: MarksIn):
    marks.update(body.photo_ids[:5000], body.favorite, body.rating, body.add_tags, body.remove_tags, body.pick)
    return {"updated": len(body.photo_ids), "tags": marks.all_tags()}


@app.get("/api/tags")
def list_tags():
    return marks.all_tags()


# ---------------------------------------------------------------- people
class PersonPatch(BaseModel):
    name: str | None = Field(default=None, max_length=80)
    hidden: bool | None = None
    cover_face_id: int | None = None


class MergeIn(BaseModel):
    into: int
    person_ids: list[int]


def person_or_404(pid: int):
    row = db.one("SELECT * FROM persons WHERE id=?", (pid,))
    if not row:
        raise HTTPException(404, "Person not found")
    return row


def person_dict(p, count=None):
    if count is None:
        count = db.one("SELECT COUNT(DISTINCT photo_id) n FROM faces WHERE person_id=?", (p["id"],))["n"]
    species = None
    if p["kind"] == "pet":
        row = db.one("SELECT species, COUNT(*) n FROM faces WHERE person_id=? GROUP BY species ORDER BY n DESC",
                     (p["id"],))
        species = row["species"] if row else None
    return {"id": p["id"], "name": p["name"], "hidden": bool(p["hidden"]), "count": count,
            "face_id": faces.cover_face(p["id"]), "kind": p["kind"], "species": species}


@app.get("/api/people")
def list_people(hidden: bool = False, kind: str = "person"):
    rows = db.q(
        "SELECT p.*, COUNT(DISTINCT f.photo_id) n FROM persons p JOIN faces f ON f.person_id=p.id "
        "WHERE p.hidden=? AND p.kind=? GROUP BY p.id ORDER BY (p.name IS NULL OR p.name=''), n DESC",
        (int(hidden), kind),
    )
    return [person_dict(r, r["n"]) for r in rows]


@app.get("/api/people/{pid}")
def get_person(pid: int):
    d = person_dict(person_or_404(pid))
    d["items"] = hydrate(faces.person_photo_ids(pid))
    return d


@app.patch("/api/people/{pid}")
def update_person(pid: int, body: PersonPatch):
    person_or_404(pid)
    fields = body.model_dump(exclude_unset=True)
    if "name" in fields:
        fields["name"] = (fields["name"] or "").strip() or None
        if fields["name"] and db.one("SELECT id FROM persons WHERE lower(name)=lower(?) AND id<>?",
                                     (fields["name"], pid)):
            raise HTTPException(409, f"Someone is already called “{fields['name']}”. Merge them instead?")
    if "hidden" in fields:
        fields["hidden"] = int(fields["hidden"])
    if fields:
        with db.tx() as c:
            c.execute(f"UPDATE persons SET {', '.join(f'{k}=?' for k in fields)} WHERE id=?",
                      [*fields.values(), pid])
    return person_dict(person_or_404(pid))


@app.post("/api/people/merge")
def merge_people(body: MergeIn):
    """Fold several people into one: 'these are all Maria'."""
    target = person_or_404(body.into)
    # People merge with people, pets with pets.
    others = [p["id"] for p in db.q(
        f"SELECT id FROM persons WHERE kind=? AND id IN ({','.join('?' * len(body.person_ids))})",
        [target["kind"], *body.person_ids]) if p["id"] != body.into] if body.person_ids else []
    with db.tx() as c:
        name = target["name"]
        for p in others:
            row = c.execute("SELECT name FROM persons WHERE id=?", (p,)).fetchone()
            name = name or (row["name"] if row else None)
            c.execute("UPDATE faces SET person_id=? WHERE person_id=?", (body.into, p))
            c.execute("DELETE FROM persons WHERE id=?", (p,))
        c.execute("UPDATE persons SET name=? WHERE id=?", (name, body.into))
    return person_dict(person_or_404(body.into))


class FaceAnswerIn(BaseModel):
    face_ids: list[int]
    accept: bool


@app.get("/api/people/{pid}/suggestions")
def person_suggestions(pid: int):
    """Faces that might also be this person, for a yes/no from the user."""
    person_or_404(pid)
    return faces.suggestions(pid)


@app.post("/api/people/{pid}/faces")
def answer_suggestions(pid: int, body: FaceAnswerIn):
    """'Yes, that's them' adds the faces to this person; 'no' keeps them from being suggested again.
    Either way the answer is the user's, so automatic grouping leaves these faces alone."""
    p = person_or_404(pid)
    if not body.face_ids:
        return person_dict(p)
    marks = ",".join("?" * len(body.face_ids))
    with db.tx() as c:
        c.execute(f"UPDATE faces SET person_id=?, locked=1 WHERE person_id IS NULL AND kind=? AND id IN ({marks})",
                  [pid if body.accept else None, p["kind"], *body.face_ids])
    return person_dict(person_or_404(pid))


@app.post("/api/people/{pid}/remove-photos")
def remove_person_photos(pid: int, body: IdsIn):
    """'That's not them': detach this person from the given photos, and remember it."""
    person_or_404(pid)
    with db.tx() as c:
        c.executemany("UPDATE faces SET person_id=NULL, locked=1 WHERE person_id=? AND photo_id=?",
                      [(pid, ph) for ph in body.photo_ids])
        left = c.execute("SELECT COUNT(*) n FROM faces WHERE person_id=?", (pid,)).fetchone()["n"]
        if not left:
            c.execute("DELETE FROM persons WHERE id=?", (pid,))
    return {"remaining": left}


@app.get("/api/faces/{face_id}/thumb")
def face_thumb(face_id: int):
    p = faces.face_thumb_path(face_id)
    if not p.exists():
        raise HTTPException(404, "No thumbnail")
    return FileResponse(p, media_type="image/webp", headers={"Cache-Control": "public, max-age=604800"})


# ---------------------------------------------------------------- places
@app.get("/api/map")
def map_points():
    rows = db.q("SELECT id, lat, lon FROM photos WHERE status='ready' AND lat IS NOT NULL ORDER BY taken_at DESC")
    return {"points": [[r["id"], round(r["lat"], 6), round(r["lon"], 6)] for r in rows]}


@app.post("/api/photos/batch")
def photos_batch(body: IdsIn):
    """Grid data for a list of ids (e.g. the photos inside the map's current view)."""
    return hydrate(body.photo_ids[:1000])


@app.get("/api/places")
def list_places():
    return places.top_places(40)


# ---------------------------------------------------------------- memories (trips & events)
def _memory_card(m):
    return {k: v for k, v in m.items() if k != "photo_ids"} | {"covers": hydrate(m["cover_ids"])}


@app.get("/api/memories")
def list_memories(offset: int = 0, limit: int = Query(40, le=200), kind: str | None = None):
    ms = [m for m in events.compute() if not kind or m["kind"] == kind]
    return {"total": len(ms), "items": [_memory_card(m) for m in ms[offset : offset + limit]]}


@app.get("/api/memories/{key}")
def get_memory(key: str):
    m = events.get(key)
    if not m:
        raise HTTPException(404, "That memory no longer exists (the library changed)")
    return _memory_card(m) | {"items": hydrate(m["photo_ids"])}


@app.post("/api/memories/{key}/save")
def save_memory(key: str):
    """Keep a memory as a regular collection."""
    m = events.get(key)
    if not m:
        raise HTTPException(404, "That memory no longer exists")
    name, n = m["title"], 2
    while db.one("SELECT id FROM collections WHERE lower(name)=lower(?)", (name,)):
        name, n = f"{m['title']} ({n})", n + 1
    emoji = "🧳" if m["kind"] == "trip" else "✨"
    return create_collection(CollectionIn(name=name, emoji=emoji, description=m["when"], photo_ids=m["photo_ids"]))


# ---------------------------------------------------------------- tidy up
@app.get("/api/duplicates")
def get_duplicates(kind: str = "duplicates"):
    if kind not in ("duplicates", "bursts"):
        raise HTTPException(400, "kind must be duplicates or bursts")
    groups = duplicates.find(kind)
    return {"groups": [{**g, "photos": hydrate(g["photo_ids"])} for g in groups[:300]],
            "total_groups": len(groups), "summary": duplicates.summary()}


class KeyIn(BaseModel):
    key: str


@app.post("/api/duplicates/ignore")
def ignore_duplicates(body: KeyIn):
    duplicates.ignore(body.key)
    return {"ok": True}


@app.post("/api/photos/trash")
def trash_photos(body: IdsIn):
    """Move originals to the system Trash / Recycle Bin (recoverable) and forget them."""
    try:
        from send2trash import send2trash
    except ImportError:
        raise HTTPException(501, "Moving to the Trash needs the send2trash package: pip install send2trash")
    trashed, failed = [], []
    for pid in body.photo_ids:
        row = db.one("SELECT path FROM photos WHERE id=?", (pid,))
        if not row:
            continue
        try:
            if os.path.exists(row["path"]):
                send2trash(row["path"])
            trashed.append(pid)
        except OSError as e:
            failed.append({"id": pid, "error": str(e)})
    delete_photos(trashed)
    return {"trashed": len(trashed), "failed": failed}


# ---------------------------------------------------------------- copy to folder & jobs
class CopyIn(BaseModel):
    dest: str
    subfolder: str | None = None


@app.post("/api/collections/{cid}/copy")
def copy_collection(cid: int, body: CopyIn):
    c = collection_or_404(cid)
    dest = _norm(body.dest)
    if not os.path.isdir(dest):
        raise HTTPException(400, "That destination folder doesn't exist.")
    if body.subfolder and body.subfolder.strip():
        safe = "".join(ch for ch in body.subfolder.strip() if ch not in '<>:"/\\|?*').strip(" .")
        dest = os.path.join(dest, safe or "Lumen collection")
    ids = collection_photo_ids(c)
    rows = {r["id"]: r["path"] for r in db.q(
        f"SELECT id, path FROM photos WHERE id IN ({','.join('?' * len(ids))})", ids)} if ids else {}
    paths = [rows[i] for i in ids if i in rows]
    return {"job_id": jobs.copy_files(paths, dest), "dest": dest, "total": len(paths)}


class ShareIn(BaseModel):
    kind: str  # gallery | video


def _start_share(kind, photo_ids, title, description=None):
    if kind == "gallery":
        job = share.gallery(photo_ids, title, description)
    elif kind == "video":
        job = share.slideshow_video(photo_ids, title)
    else:
        raise HTTPException(400, "kind must be gallery or video")
    return {"job_id": job}


@app.post("/api/collections/{cid}/share")
def share_collection(cid: int, body: ShareIn):
    c = collection_or_404(cid)
    return _start_share(body.kind, collection_photo_ids(c), c["name"], c["description"])


@app.post("/api/memories/{key}/share")
def share_memory(key: str, body: ShareIn):
    m = events.get(key)
    if not m:
        raise HTTPException(404, "That memory no longer exists")
    return _start_share(body.kind, m["photo_ids"], m["title"], m["when"])


@app.get("/api/jobs/{job_id}/download")
def job_download(job_id: int, background: BackgroundTasks):
    j = jobs.get(job_id)
    if not j or j["state"] != "done" or not (j["result"] or {}).get("path"):
        raise HTTPException(404, "Nothing to download (yet)")
    path = j["result"]["path"]
    if not os.path.exists(path):
        raise HTTPException(410, "Already downloaded")
    background.add_task(os.unlink, path)
    return FileResponse(path, filename=j["result"]["filename"])


@app.get("/api/jobs/{job_id}")
def get_job(job_id: int):
    j = jobs.get(job_id)
    if not j:
        raise HTTPException(404, "Unknown job")
    return j


# ---------------------------------------------------------------- UI
class _AppFiles(StaticFiles):
    """The app's own pages, scripts and styles. The browser checks for a newer copy each time (a quick
    'not modified' when nothing changed), so after an update it never mixes old and new files."""

    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


app.mount("/", _AppFiles(directory=STATIC, html=True), name="static")
