# Lumen: search your photos by describing them

Lumen is a local app that reads your photo and video folders, builds an understanding of every
picture with on-device AI models, and lets you find anything by describing it. You can type a word
("dogs"), a phrase ("golden hour at the beach"), a feeling ("moody and dark") or a memory ("Maria
smiling in Crete last summer"). Results can be gathered into collections, turned into slideshows,
and shared.

Your photos never leave your computer. The models run locally after a one-time download. The only
things fetched from the internet are those models and, on the *Places* page, the map tiles.

## Quick start

**Desktop app:** download the build for Windows, macOS or Linux from the *Build Lumen desktop app*
GitHub Action, unzip it, and double-click **Lumen**. It sits in the menu bar or system tray.

**From source** (Python 3.10+):

```bash
cd lumen
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m lumen                    # opens http://127.0.0.1:8765 in your browser
```

1. Click **Choose photo folders** and add as many folders as you like (subfolders are included,
   external drives work too).
2. Lumen scans them and starts learning. The first run downloads the models (~1.7 GB, once). You can
   search while it works, and results grow as indexing continues. New photos are picked up
   automatically while Lumen runs.
3. Search, select photos, and add them to collections.

Options: `python -m lumen --port 9000 --no-browser --lan --tray`.

## On a Mac

1. **Python 3.10 or newer.** The `python3` built into macOS is too old. Install it from
   [python.org](https://www.python.org/downloads/macos/), or with `brew install python@3.12`.
2. **Double-click `Lumen.command`** in this folder. The first run sets everything up (a few minutes),
   then Lumen opens in your browser. Keep the Terminal window open while you use it. Close it to stop
   Lumen. If macOS says the file can't be opened, right-click it and choose **Open**.
3. **Your Apple Photos library:** add it as a folder. *Apple Photos* is a shortcut in the folder
   picker. Lumen reads only the original photos inside it, not Photos' own thumbnails and caches.
   - macOS protects the library. If Lumen says it can't read it, open **System Settings → Privacy &
     Security → Full Disk Access**, turn on **Terminal** (or **Lumen**, for the desktop app), and
     restart Lumen.
   - With **iCloud Photos → Optimize Mac Storage**, most originals live only in iCloud, and Lumen can
     index only what's on the Mac. Choose **Download Originals to this Mac** in Photos' settings if
     you have the space, or export the photos you care about to a folder.
4. **Speed:** on Apple Silicon, Lumen uses the Neural Engine/GPU through Core ML automatically. *Sources →
   This computer* shows what it's using.

## Searching

| Type | Finds |
|---|---|
| `golden hour at the beach` | anything you can describe, in ~100 languages (`ηλιοβασίλεμα στη θάλασσα`) |
| `moody and dark`, `cinematic street photography` | moods and styles |
| `Maria smiling`, `everyone laughing at dinner` | named people, and their actual expressions |
| `Luna in the snow` | named pets |
| `beach in Crete`, `dinner in Thessaloniki`, `Κρήτη` | places, from GPS, offline |
| `summer 2019`, `last Christmas`, `June`, `the 90s`, `πέρσι` | dates; `morning`/`at night`/`weekend` nudge the ranking |
| `"taverna"`, `receipt total` | text written *in* the photo (signs, menus, tickets, screenshots) |
| `#holidays`, `my favourites` | your own tags and favourites |
| `beach -people`, `-"red car"` | leave things out |

**Feelings.** Describe a feeling in your own words, in English or Greek: *melancholy*, *I am sad*,
*photos that feel hopeful*, *street photography that brings about melancholy*, *μελαγχολία*. Lumen
takes the conversation out of the request and also looks for what that feeling tends to look like
in a photograph (for melancholy: a lone figure on an empty street on a grey day, muted colours,
a pensive portrait), keeping the rest of what you asked for. Twelve feelings are covered: melancholy,
sadness, joy, awe, calm, excitement, fear, anger, disgust, love, nostalgia and hope.
When a search names a subject *and* a feeling (*street photography* + *melancholy*), each part is
also scored on its own, and a photo is **Spot on** only when both match: a melancholic beach
with no street, or a cheerful street scene, stays *Strong* or *Possible*. Each result says why it
matched (*Looks like street photography · Strongly melancholic · Sad faces · In Crete*), on the
tile's tooltip and in the viewer.

A **Feeling in: the photo · people · both** switch on the results chooses where the feeling must be:
the mood of the whole picture (no people needed), the faces of the people in it (only photos with
people, ranked by the expression Lumen reads on each face), or either.
Measured on EmoSet (photos labelled with the emotion they evoke, a held-out set of 1,266 photos,
32 searches): the share of right photos among the top 25 rose from 38% to 56%. Awe improved most
(42% → 97%); anger did not improve (41% → 40%).
For the whole-photo mood Lumen also uses **emotion prototypes**: what photos labelled with an
emotion have in common, learned from EmoSet photos (`tools/build_emotion_prototypes.py`,
`lumen/data/emotion_prototypes.npz`) and mixed in equally. Checked on a different collection,
Emotion6 (594 photos, 20 searches, photos the prototypes never saw): right photos among the top 25
were 49% before feeling search, 60% with the descriptions, and 72% with the prototypes too
(SigLIP 2 Large: 53%, 63%, 76%).
EmoSet's licence is for non-commercial research as far as we know: check it before distributing
Lumen. Prototypes exist per image model; a model without them uses the descriptions alone.

You can combine all of these: "Maria and Nikos at the beach in Crete summer 2019 -boats". You can
also search **by picture** (📷 next to the search box, or drop any image onto Lumen) and **by
colour** (🎨). If a search isn't quite right, press **👍 / 👎** on a few results and Lumen steers
towards what you mean.

Searches you run are remembered on the home page (🕘). Press **Pin search** on a results page to keep one
there (📌), or ✕ to forget it. Only searches you submit are saved, not Explore or mood cards.

The same picture saved more than once is shown once, with a ×3 badge. *N copies hidden · show* reveals them all.

Results come in *Spot on*, *Strong* and *Possible* tiers. *Best looking first* sorts each tier by
photo quality. Videos are searched frame by frame: a match opens at the moment that fits.

## A closer look (optional)

Lumen's image model sees a photo as one overall impression, so "a dog on the beach" can put any
dog first. With **Closer look** switched on (*Sources → Closer look*), a **✨ Look closer** button
appears on search results. It has a vision-language model look at the top 12 photos one by one,
rate how well each fits your words, and re-order them. The chip *Top 12 re-ordered* undoes it.

- It only ever looks at the top results of a search you press it on. Indexing is not affected.
- Each rating is remembered, so the same search is instant the next time.
- The model runs in a separate program on your computer. The simplest is [Ollama](https://ollama.com):
  install it, then run `ollama pull qwen2.5vl:7b` (about 6 GB; `qwen2.5vl:3b` is lighter). LM Studio
  and llama.cpp's `llama-server` work too: any OpenAI-compatible address can be set in the panel.
- Expect seconds per photo. `python tools/bench_speed.py --closer-look` measures it on your computer.
- Measured with Qwen2.5-VL-7B (Q4) on Flickr captions, top 5 of the base model: of 15 searches where
  the right photo was in the top 5 but not first, it moved 10 to first place; of 15 already right, it
  kept 14. The 3B model was not better than no closer look (it fixed 2 and broke 2 of 30). A small
  sample, on a CPU, served by llama.cpp rather than Ollama.

## Deep understanding (optional)

The same vision-language model can **describe the photos you choose**, once each: who is in them,
what they are doing together, expressions and emotions, colours and light, the setting, the mood.
The description is shown in the viewer and matched against your searches, so *two people laughing
together*, *a tender moment* or *a child alone, a little sad* find photos by what is going on in them.

- It is slow (seconds per photo on a Mac, about a minute on a plain CPU), so it never runs on its
  own. Queue a folder in *Sources → Deep understanding*, or press **✨ Describe** on a collection or
  on a selection of photos. Start with a few hundred photos you care about.
- It works in the background, can be paused, and continues where it stopped. If the model server
  isn't running it waits and says so.
- Photos without a description are found as before; described ones get an extra boost when their
  description fits the search.
- **Measured so far, no clear gain.** With Qwen2.5-VL-7B describing 52 Flickr photos, searches such as
  *people playing together*, *a child*, *a quiet calm moment* (judged against the photos' human
  captions) ranked the right photos above the others 84.5% of the time with the image model alone and
  83.7–85.2% with descriptions added, which is within noise. Descriptions alone did worse (74%). The
  test is small and its labels are literal captions that rarely mention feelings, so it can't show
  whether moods and emotions improve. Try it on a folder you know and judge with
  `tools/score_searches.py` before describing your whole library.

## Your taste

Lumen learns what you like from favourites, 4–5 star ratings, photos you put in collections and
👍/👎 on search results (1–2 stars and 👎 count against). From ten liked photos it shapes *Best
shots* and nudges every search. From twenty it also trains a small model on your examples, and
uses it only if it ranks examples it hasn't seen better than the simple average of what you like.
*Sources → This computer → Your taste* says which is in use and how it scored. Everything is
computed on this computer in milliseconds.

## Measuring it on your own photos

Two small tools in `tools/` tell you how Lumen does on *your* library and *your* computer.

**How good are the results?** Write the searches you care about and the photo you'd want first:

```
# my-searches.txt
a dog on the beach => IMG_2887.jpeg
golden hour => R0005726.JPG, IMG_3657.jpeg
```

With Lumen running, `python tools/score_searches.py my-searches.txt` prints where each expected
photo landed and a summary (how often first, in the top 5, top 10). Add `--deep` to score the closer
look as well, and `--compare scores-earlier.json` to see what a change did. Twenty to thirty searches
give a number you can trust.

**How fast is it?** `python tools/bench_speed.py` times each model on the GPU/Neural Engine and on
the CPU: photos per second, the time to index 10,000 photos, and how long a search takes. Use
`--folder` to time it on your own photos.

## Everything else

- **Memories.** Lumen cuts your library into events and joins days away from home into trips:
  "Trip to Chania · 12–15 Jul 2023", "Christmas in Paris", "Birthday with Nikos". Each one can
  be played as a slideshow, shared, or saved as a collection.
- **Slideshows.** Any collection, memory or search plays full-screen with slow zooms and crossfades.
- **Collections.** Named, with an icon and colour.
  - *Hand-picked*: your selection is kept as you move between searches.
  - *Smart*: they fill themselves from a description.
  - Pick a cover, remove photos with undo, **copy the originals to a folder**, or download a zip.
- **Share.** Turn a collection or memory into a **web gallery** (a zip with a page you can send or
  upload anywhere) or a **slideshow video** (1080p MP4 that plays on any phone or TV).
- **People & pets.** Faces, cats and dogs are recognised and grouped. Name them once, then use the
  names in searches. You can merge groups (*Same as…*), correct mistakes (*Not them*), or hide strangers.
- **What Lumen sees.** The viewer shows a short description and tags ("A dog on the beach at sunset ·
  golden light"). Any text found in the photo can be copied.
- **Culling.** Press **✓ Cull** on search results, a collection, a memory or the Library to go
  through those photos full screen with the keyboard: **P** pick, **X** reject, **U** unflag, **0–5**
  stars, **←/→** move (picking or rejecting moves on), **C** compare two side by side (**Shift+C**
  four), **Z** zoom into every face from the full-resolution photo, **F** filter picked / rejected /
  unflagged, **Esc** close. Lumen marks the *best of* each burst, *face soft* and *eyes closed or
  looking down*, but never flags anything itself. Picks and rejects are kept; the Library filters by
  them (*✓ Picked*, *✕ Rejected*).
- **Faces in best shots.** Every face is checked once for focus (detail in the face itself, so a
  sharp background with a soft subject is caught) and for open eyes (MediaPipe). A main face with
  eyes closed counts against a photo, a sharp face for it, a smile a little. Bursts therefore keep
  the frame where everyone's eyes are open and in focus, and the viewer says *face soft* or
  *eyes closed or looking down* under each face. "Or looking down": a downward glance lowers the
  lids like a blink, and MediaPipe can't tell them apart. Measured: of 400 faces with closed eyes it
  caught 92%, it flagged none of 400 open-eyed ones, and flagged 11% of real candid faces (Flickr),
  nearly all genuinely looking down. Needs the `mediapipe` package; without it, focus is still checked.
- **Best shots.** A quality score combines the image model's sense of a good photo with measured focus
  and exposure. Once you have about ten favourites or 4–5 star photos, it also learns **your taste**.
- **Favourites, ratings and tags.** ♥, ★1–5 and your own #tags, on one photo or a whole selection.
  Optionally they are written to **XMP sidecars** (`IMG_0001.xmp`) so Lightroom, Bridge, Capture One
  and digiKam see them. Sidecars those apps already wrote are read in.
- **Places.** A map with photo-thumbnail clusters, place names in the viewer, and shortcuts to your
  most-visited places.
- **Tidy up.** Finds duplicates (including resized copies) and bursts of similar shots, with the best
  one pre-selected. Removals go to the system Trash.
- **Phone access.** Turn it on in *Sources* to browse and search from phones and tablets on your Wi-Fi.
  Scan the QR code and enter the PIN. Phones can't browse your computer's folders, delete photos or
  change settings.
- **Switching models** (*Settings*) downloads and loads the new model first. Search keeps using the
  current one meanwhile, and if the download fails nothing changes and *Sources* says why.
- **Start with my computer**, **GPU acceleration**, and live folder watching are switches in *Sources*.

Keyboard: `/` search · `←` `→` browse · `Space` pause a slideshow · `Esc` close or clear the selection ·
`Shift`+click to select a range · `Ctrl`/`⌘`+click to start selecting.

## Large libraries (10k–100k+)

- Indexing is incremental and resumable. Only new or changed files are processed, and deleted ones
  are dropped. Folder watching catches changes while Lumen runs.
- You can pause and resume. Progress, speed and time left are shown in the top bar.
- On a modern laptop CPU, SigLIP 2 manages about 5–15 photos/s, and CLIP ViT-B/32 is about twice as fast.
- **SigLIP 2 Large** is an optional model in *Settings*. On 300 Flickr photos with 1,500 captions
  (`tools/compare_models.py`) it puts the right photo first 86.6% of the time against 84.3% for
  base, but indexes roughly 4x slower on a CPU (about 3 vs 12 photos/s). The even larger So400m
  scored 86.9% at about 2 photos/s, so it isn't offered. The int8 exports lose accuracy (Large,
  82.7%) or break entirely (So400m, 6% on 1,000 photos), so only fp16 is used. Not measured on
  Apple Silicon/Core ML.
- **GPU acceleration** is used automatically when ONNX Runtime has one:
  - **Apple Silicon:** Core ML. It's included in the standard `onnxruntime` on macOS.
  - **NVIDIA:** run `pip uninstall onnxruntime && pip install onnxruntime-gpu`. Needs CUDA 12 and cuDNN 9.
  - **Windows, any GPU:** run `pip uninstall onnxruntime && pip install onnxruntime-directml`.

  If an accelerator fails, Lumen falls back to the CPU on its own.
- The slower extras only run where they're useful:
  - text recognition, on photos that look like they contain text (`LUMEN_OCR=all|off`). It reads
    Latin-script languages, Chinese and Japanese out of the box, and Greek once a ~10 MB model has
    downloaded on first use (`LUMEN_OCR_GREEK=0` skips it). Searches ignore case and accents, so
    "καλημερα" finds "Καλημέρα";
  - the pet detector, on photos that look like they show a cat or a dog (`LUMEN_PETS=all|off`).
- Libraries indexed by an older version get a quick catch-up pass rather than a full re-index.
- **Formats:**
  - photos: JPEG, PNG, WebP, HEIC/HEIF (iPhone), AVIF, TIFF, BMP, GIF;
  - camera RAW: CR2, CR3, NEF, ARW, DNG, RAF, ORF, RW2, PEF and more, through the full-size
    preview the camera embeds (or the developed RAW if there is none). RAW+JPEG pairs are
    recognised as copies: search shows one, *Tidy up* keeps the RAW, and the `.xmp` sidecar is
    the RAW's;
  - videos: MP4, MOV, M4V, 3GP, WebM, MKV, AVI, MTS.

  Browsers play H.264/HEVC/VP9. Other formats open in your video player.

## Where things are stored

Everything Lumen writes goes to `~/.lumen` (override with `LUMEN_HOME`):

| Path | What |
|---|---|
| `lumen.db` | SQLite: folders, photo metadata, embeddings, faces, collections, text found in photos |
| `previews/` | 512 px WebP smart previews, and `previews/faces/` face and pet thumbnails |
| `models/` | the downloaded models: the image/text model, plus `faces/` (YuNet, SFace, FER+, YOLOX) |

Lumen never modifies or moves your photos. It removes one only when you choose *Move to Trash* in
*Tidy up*, and that goes to the system Trash. With XMP sidecars switched on, it writes `.xmp` files
next to photos, never into them. Set `LUMEN_FACES=0` to switch face and pet recognition off.

## How it works

```
folders ──scan/watch──▶ new/changed files ──▶ decode + EXIF/GPS + 512px preview ──▶ image embedding ──▶ SQLite
                                 │                       ├─ faces → fingerprint, expression, people
                                 │                       ├─ focus, exposure, palette, difference hash
                videos ──────────┘ frames every 5 s      └─ later: places, text (OCR), pets, XMP import

query ──▶ who / where / when / "text" / #tags taken out as filters
      ──▶ the rest → text embedding ──▶ cosine vs. photos and video frames
      ──▶ robust z-score vs. the library + quality, expression, text, colour and 👍/👎 nudges ──▶ tiers
```

| Module | Does |
|---|---|
| `indexer.py` | background worker: scan, previews, EXIF/GPS, batched embedding, catch-up passes |
| `embedder.py` | [fastembed](https://github.com/qdrant/fastembed) (ONNX Runtime, no PyTorch) wrappers, GPU selection |
| `vectors.py` | the in-memory embedding matrix (100k photos ≈ 300 MB, a search takes milliseconds) |
| `search.py` | query understanding and ranking, relevance feedback, Explore themes, moods |
| `dates.py`, `places.py` | dates in queries; offline reverse geocoding ([GeoNames](https://www.geonames.org/) via `reverse_geocoder`) |
| `faces.py`, `pets.py` | [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) faces, [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) fingerprints, [FER+](https://github.com/onnx/models/tree/main/validated/vision/body_analysis/emotion_ferplus) expressions, [YOLOX](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox) cats and dogs, incremental grouping |
| `quality.py`, `colors.py`, `describe.py` | best-shot score and personal taste, colour palettes, zero-shot tags and captions |
| `ocr.py` | [RapidOCR](https://github.com/RapidAI/RapidOCR) text recognition with SQLite FTS5 search |
| `events.py` | memories: events by time gaps, trips away from home, titles |
| `duplicates.py` | difference hashes + locality-sensitive hashing, confirmed by the image model; bursts |
| `marks.py` | favourites, ratings, tags, XMP sidecars |
| `share.py`, `jobs.py` | web gallery and H.264 slideshow export; background jobs |
| `lan.py` | phone access: second listener, PIN (PBKDF2), signed session cookies, rate limiting |
| `deep.py`, `taste.py` | descriptions of chosen photos by a vision-language model and their use in search; your taste, learned from what you like |
| `rerank.py`, `history.py` | the closer look (vision-language re-ranking of the top results); remembered searches |
| `watcher.py`, `autostart.py`, `tray.py` | live folder watching, start with the computer, tray icon |
| `server.py`, `static/` | FastAPI JSON API (localhost only, unless phone access is on) and the no-build UI |

Bundled: [Leaflet](https://leafletjs.com) and Leaflet.markercluster (BSD-2 / MIT). Map tiles are ©
OpenStreetMap contributors, © CARTO.

**Known limits.**
- Text recognition reads print well; handwriting and decorative lettering only partly. If the
  Greek model can't be downloaded (offline), Lumen reads without it and tries again next start,
  then re-reads photos that already have text.
- Place names come from the nearest town, which can be a suburb. Searching for the city's name
  still works.
- Pets are told apart by appearance, so two similar-looking dogs may share a group until you split them.

## Desktop app

`packaging/lumen.spec` builds a double-click app with [PyInstaller](https://pyinstaller.org)
(`pyinstaller packaging/lumen.spec` from this folder). The GitHub workflow
`.github/workflows/lumen-desktop.yml` builds Windows, macOS and Linux versions. Run it by hand or push
a `lumen-v*` tag. The macOS app isn't notarised. The first time, open it once, then go to **System
Settings → Privacy & Security** and click **Open Anyway** (on macOS 15 and later, right-click → Open no
longer works). If macOS says Lumen is damaged, run `xattr -dr com.apple.quarantine /Applications/Lumen.app`
in Terminal. Lumen has no Dock icon: it lives in the menu bar and opens in your browser.

**Building the Mac installer on your own Mac.** When GitHub has no Mac machine available, double-click
**`Build Mac App.command`** in this folder (or run `bash packaging/build_mac.sh`). It needs Python 3.10
or newer and takes about 10 minutes the first time. It builds `Lumen.app`, checks that it starts, signs
it ad hoc and writes `packaging/dist/Lumen-<version>-macOS.dmg`, then shows it in Finder. An app built
on your own Mac opens without the Open Anyway step.

## Development

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

The tests use a deterministic stand-in embedder (`LUMEN_EMBEDDER=fake`), so they run offline without
downloading a model. The face, expression and pet tests need the four small models (YuNet, SFace,
FER+, YOLOX) in a folder: `LUMEN_TEST_FACE_MODELS=/path/to/folder python -m pytest tests`. Without
them, those tests are skipped.
