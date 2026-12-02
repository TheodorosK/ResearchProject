# Questions and answers

## Does anything leave my computer? {#privacy}

No. Indexing, search, faces and everything Lumen learns run locally. Downloads happen only to fetch the image models the first time (and Qwen through Ollama, if you use Closer look). Phone access works only on your own network. Exports keep or remove location exactly as you choose.

## How does Lumen learn my taste? {#taste}

From photos you favourite, rate 4–5 stars, put in collections, or mark 👍 in a search, and from 👎. **Sources** (the settings below your folders) shows what it has learned and how well it predicts your choices on photos it hasn't seen. It shapes Best shots and nudges every search a little. To unlearn something, remove the favourite, rating or 👍/👎.

Feelings are calibrated too: approving results of a search that names a feeling (👍, a favourite, 4–5 stars or adding them to a collection) nudges what that feeling looks like to Lumen toward your choices, by at most 20%. **Sources → Your feelings** shows how far each one has moved, and **Reset taste calibration** puts them back to what Lumen learned from labelled photos, without touching your ratings or 👍/👎.

## Do I need to re-index after switching models? {#reindex}

Lumen does it for you, in the background, and keeps the old model working until the new one is done. Nothing else needs re-indexing: tags, ratings, collections and faces stay.

## A search finds the wrong things. What can I do? {#wrong-results}

- Open a result to see **why it matched**; drop a part with the × on its pill.
- Use 👍/👎 on a few results: the list adjusts immediately. Select several and choose **👎 Not a match** to remove them from this search for good.
- If a photo is described wrongly, correct it under **What Lumen sees** in the viewer.
- Describe what you see rather than what you know ("two people laughing at a table" rather than "Nick's birthday").
- Try **Closer look** for a slower, more careful check of the top results.

## Keyboard shortcuts {#shortcuts}

- `/` search from anywhere
- `?` or `F1` open this help
- `Esc` close the viewer or a dialog, or clear the selection
- `←` `→` previous and next photo in the viewer
- In **Cull**: `P` `X` `U`, `0`–`5`, `C`, `Z`, `F`, `?` (see [Culling](#05-curation-and-zines#culling))

## Where are my files? {#files}

Your photos stay where they are. Lumen's own data (previews, the index, settings) is in the hidden `.lumen` folder in your user folder; deleting it only makes Lumen start over.
