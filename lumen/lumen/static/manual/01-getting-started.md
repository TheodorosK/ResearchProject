# Getting started

Lumen finds photos by what is in them and how they feel. Everything runs on your computer: your photos and what Lumen learns about them never leave it.

## Adding your photos {#adding}

Open **Sources** and choose **Add folders**. Subfolders are included, and you can add as many folders as you like, on internal or external drives. Lumen keeps watching them: new, moved and deleted photos are picked up on their own.

Supported: JPEG, PNG, HEIC, AVIF, WebP, TIFF, GIF, videos, and RAW files from most cameras (CR2, CR3, NEF, ARW, RAF, ORF, RW2, DNG and more). Lumen never changes your originals.

## How indexing works {#indexing}

Each photo is read once:

- a small preview (512 px) is made, so the library stays browsable even when a drive is unplugged;
- the image model turns the picture into a vector, which is what searches are compared with;
- the date, camera, lens, exposure and GPS position are read from the file;
- faces, sharpness, exposure, colours and composition are measured.

RAW files are read through the JPEG preview the camera embedded in them, which is fast and looks like what the camera showed. A RAW and the JPEG shot with it are recognised as one picture.

Indexing runs in the background. You can search while it works; results improve as it goes.

## Choosing a model {#models}

**Settings → Understanding model** offers:

- **SigLIP 2** (the default): multilingual, fast and good at most searches.
- **SigLIP 2 Large**: a little sharper on subtle searches, much slower to index.

Switching is safe: the current model keeps working until the new one has gone through your whole library.

## External drives and offline use {#offline}

When a drive is unplugged, its photos stay in your library with their previews, tags and ratings. Opening the full-size original needs the drive back.

## Using Lumen from your phone {#phone}

**Settings → Phone access** lets a phone on the same Wi-Fi browse and search your library, protected by a PIN. Nothing goes through the internet.
