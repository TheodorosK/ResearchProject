# PyInstaller spec for the Lumen desktop app.  Build from the `lumen/` folder:
#     pyinstaller packaging/lumen.spec
# Models are not bundled: they are downloaded on first run into ~/.lumen/models.
import re
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

HERE = Path(SPECPATH)
VERSION = re.search(r'__version__ = "([^"]+)"', (HERE.parent / "lumen" / "__init__.py").read_text()).group(1)

datas = [("../lumen/static", "lumen/static"), ("../lumen/data", "lumen/data")]
binaries = []
hiddenimports = collect_submodules("uvicorn") + collect_submodules("lumen") + ["pystray"]
for pkg in ("fastembed", "hf_xet", "rapidocr", "reverse_geocoder", "pillow_heif", "av", "onnxruntime", "segno", "rawpy", "exifread", "mediapipe"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

a = Analysis(["launch.py"], pathex=[".."], datas=datas, binaries=binaries, hiddenimports=hiddenimports,
             excludes=["tkinter", "matplotlib", "torch", "pytest", "skimage"])
pyz = PYZ(a.pure)
# UTF-8 mode: on Windows, libraries that open text files without naming an encoding (fastembed
# reads the model's tokenizer settings that way) would otherwise use cp1252 and fail to load the model.
exe = EXE(pyz, a.scripts, [("X utf8_mode=1", None, "OPTION")], exclude_binaries=True, name="Lumen", console=False,
          icon=str(HERE / ("icon.icns" if sys.platform == "darwin" else "icon.ico")))
coll = COLLECT(exe, a.binaries, a.datas, name="Lumen")
if sys.platform == "darwin":
    app = BUNDLE(coll, name="Lumen.app", bundle_identifier="com.lumen.photos", icon=str(HERE / "icon.icns"),
                 version=VERSION,
                 info_plist={"LSUIElement": True, "CFBundleShortVersionString": VERSION, "CFBundleVersion": VERSION,
                             "NSHumanReadableCopyright": "Lumen", "LSMinimumSystemVersion": "11.0"})
