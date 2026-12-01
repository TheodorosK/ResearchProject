# Sidecars, keywords and other apps

## XMP sidecars {#sidecars}

When **Settings → Write ratings & tags to XMP sidecars** is on, Lumen writes favourites, ratings and your tags to an `.xmp` file next to each photo, the standard Lightroom, Capture One, Bridge and darktable read. Your originals are never modified.

A RAW and the JPEG shot with it share the RAW's sidecar, as Lightroom expects.

## Automatic keywords {#auto-keywords}

**Also write automatic tags as keywords** adds what Lumen sees (beach, sunset, dog), plus movement, framing, atmosphere, composition, colour and camera labels, as keywords grouped under `Lumen|` in the keyword hierarchy, for example `Lumen|comp:reflection` or `Lumen|color:monochrome`. They are kept apart from your own keywords: Lumen never reads them back as your tags, and switching the option off removes only them.

## Editing in another app {#editors}

**Open** in the viewer opens the original in your computer's default app. Lumen watches your folders, so an edited or exported file is picked up on its own.

## Exporting {#export}

Select photos (or open a collection) and choose **Export**:

- **Keep everything**: exact copies.
- **Remove location**: GPS is taken out of the EXIF and XMP; camera, date and keywords stay. JPEG pixels are not re-encoded.
- **Remove all metadata**: no location, camera, date or keywords.

You can also resize (4096, 2048 or 1080 px) and add `captions.csv` with alt text and a caption for every photo. **Contact sheet PDF** makes printable proof sheets.
