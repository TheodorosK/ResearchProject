#!/bin/bash
# Build the Lumen Mac app and its installer (Lumen-<version>-macOS.dmg) on this Mac: the same steps
# as the GitHub build, for when GitHub has no Mac machine to spare.
#
#     bash packaging/build_mac.sh            (from the lumen folder), or double-click "Build Mac App.command"
#
# Needs Python 3.10 or newer from python.org or Homebrew, and an internet connection for the libraries.
# Takes about 10 minutes the first time. Nothing outside this folder is changed; your library is untouched.
set -euo pipefail

cd "$(dirname "$0")/.."                       # the lumen folder
ROOT="$(pwd)"
VENV="$ROOT/packaging/.build-venv"

say() { printf '\n\033[1m%s\033[0m\n' "$*"; }
fail() { printf '\n\033[31m%s\033[0m\n' "$*"; exit 1; }

[ "$(uname)" = "Darwin" ] || fail "This script builds the Mac app, so it has to run on a Mac."

PY=""
for c in python3.12 python3.13 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  open "https://www.python.org/downloads/macos/" || true
  fail "Lumen needs Python 3.10 or newer (the one built into macOS is too old). Install it from python.org (opening now) or with Homebrew (brew install python@3.12), then run this again."
fi

VERSION="$("$PY" -c 'import re; print(re.search(r"__version__ = \"([^\"]+)\"", open("lumen/__init__.py").read()).group(1))')"
say "Building Lumen $VERSION for Mac ($(uname -m)) with $("$PY" --version)"

say "1/5 Setting up the build tools (a few minutes the first time)…"
if [ ! -x "$VENV/bin/python" ]; then
  "$PY" -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --quiet --upgrade pip
"$VENV/bin/python" -m pip install --quiet -r requirements.txt pyinstaller pystray

say "2/5 Building Lumen.app…"
cd "$ROOT/packaging"
rm -rf build dist
"$VENV/bin/python" -m PyInstaller --noconfirm --log-level WARN lumen.spec
[ -d dist/Lumen.app ] || fail "The build didn't produce Lumen.app (see the messages above)."

say "3/5 Checking that the app starts…"
LUMEN_SMOKE_SEARCH=0 "$VENV/bin/python" smoke_test.py dist/Lumen.app/Contents/MacOS/Lumen \
  || fail "The app was built but didn't start (see the messages above)."

say "4/5 Signing the app (ad hoc, so macOS treats it as one app from an unidentified developer)…"
codesign --force --deep --sign - dist/Lumen.app
codesign --verify --deep --strict dist/Lumen.app

say "5/5 Making the installer…"
DMG="Lumen-$VERSION-macOS.dmg"
rm -rf dist/dmg "dist/$DMG"
mkdir dist/dmg
cp -R dist/Lumen.app dist/dmg/
ln -s /Applications dist/dmg/Applications
hdiutil create -quiet -volname "Lumen $VERSION" -srcfolder dist/dmg -ov -format UDZO "dist/$DMG"
rm -rf dist/dmg

say "Done: $ROOT/packaging/dist/$DMG"
echo "To install: quit Lumen (menu-bar ring → Quit), open the .dmg and drag Lumen into Applications."
echo "Built on this Mac, it opens without the 'Open Anyway' step. Your library in ~/.lumen is kept."
open -R "dist/$DMG" || true
