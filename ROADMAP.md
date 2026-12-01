# Lumen roadmap

The specification below (Milestones 1–26) is the plan for Lumen 1.0, before the Mac and Windows
installers. This table tracks where each milestone stands. Numbers in the specification (weights,
thresholds, temperatures) are starting points: where a labelled test set exists, they are replaced
by measured values, and the change is noted here and in the README.

Status: ✅ done · 🟡 partly done (what exists is named) · ⬜ not started · 💤 later · ❌ dropped

**Plan (2026-12-01):** build the milestones that can be built and tested now, then release **0.9** as
Mac and Windows installers for hands-on testing before the next phase. Milestone 22 (redesign)
follows feedback on 0.9. **0.9 status:** 17 of 24 planned milestones done, 5 partly done, 2 not started (21 and 22).

| # | Milestone | Status | In Lumen 0.9 / notes |
|---|---|---|---|
| 1 | Query parsing, contrastive emotions, multi-signal tiers | ✅ | Conversational clean-up keeps literal queries intact; subject, feeling, movement (explicit and implied), framing, atmosphere, composition, genre and colour slots (English and Greek); mean-centred EmoSet prototypes (49% → 72% on Emotion6); Spot on needs every part to match on its own. Weights are measured rather than the fixed 45/40/15. |
| 2 | Scale: 50k+ libraries | 🟡 | In-memory vectors, cached scores; 50k-photo benchmark 11–36 ms per search. Missing: separate background tag phase with versioning (tags are computed with the photo instead). |
| 3 | Tiered results UI and transparency | ✅ | Tiers, intent pills with ×, tier filter, reasons and per-part match bars. |
| 4 | Evaluation harness | ✅ | `tests/evals` (30 cases, parser 100%), `tools/run_search_eval.py` (MRR, NDCG@5, tiers, weight sweep), scale bench, Emotion6 and genre evaluations. |
| 5 | EXIF fusion (shutter, focal length, time) | ✅ | Exposure, focal length and hour read; bounded tie-breaker only when the search asks for what they support. |
| 6 | "More with this vibe" and live sliders | ✅ | Vibe signature (Emotion6: 52% vs 48% same emotion in top 10), vibe only / vibe and subject, live sliders. |
| 7 | Personal taste calibration of emotions | ✅ | Approvals from feeling searches nudge each feeling, 5% each, capped at 20%; drift shown on Sources with a reset. Stored as 👍/👎 rather than a separate offsets table. |
| 8 | Living albums and zine sequencer | 🟡 | Sequencer (smooth flow, rising, calm resolution; smoothness bars; drag; zine PDF, numbered zip). Smart collections fill themselves. Missing: auto-sync after tagging, `Lumen|Album:` keyword. |
| 9 | Composition and colour-harmony search | ✅ | Measured on pixels: monochrome (incl. toned), high-contrast B&W, muted, vibrant, complementary, plain/open frame; zero-shot silhouette, reflection, frame within frame, leading lines, symmetry; parser and bounded boost. |
| 10 | Decisive moment and burst culling | 🟡 | Burst stacks in the Library with badge, best frame by faces (focus, eyes, smile) and sharpness, culling view with compare and face zoom. Missing: emotional peak and subject separation scores; bursts use 2 min / 0.90 similarity rather than 3 s. |
| 11 | Photographic DNA analytics | ✅ | Insights: signature of loved photos, feeling × movement map, blind spots with unrated good photos. |
| 12 | Visual counterpoint and diptychs | ✅ | Counterpoint search and diptych layout. |
| 13 | Field notes and voice memos | ❌ | Dropped (decision, 2026-12-01). |
| 14 | Contact sheet / zine PDF, alt text | ✅ | Contact sheet and zine PDFs, alt text in the viewer, captions.csv on export. |
| 15 | Photo critique and recommendations | ✅ | Exposure, tilt (with agreement test), shake, edges; advice and preview of straightening and crops. |
| 16 | Style spectrum | ✅ | Spectrum over ten genres; street, cinematic, fine art and landscape learned from Unsplash photographers' own labels (street top-50 precision 14% → 34% on held-out photographers). |
| 17 | Visual lineage | ✅ | Five visual traditions (not photographers). |
| 18 | Visual echoes across time | ✅ | GPS ≤ 50 m, ≥ 14 days, adaptive similarity bar; viewer section, Insights shelf, wipe and crossfade. Missing: compass direction (not stored). |
| 19 | Emergent photo essays | ✅ | Clustering by look and feeling across ≥ 3 days, titled, save or sequence. |
| 20 | Mood-to-develop XMP recipes | 💤 | Future feature, not for now (decision, 2026-12-01). |
| 21 | RAW-vs-edit drift | ⬜ | RAW+JPEG pairs are recognised. Next phase. |
| 22 | Design system and three workspaces | ⬜ | After feedback on 0.9. |
| 23 | External editor round-trip and watcher | 🟡 | Live folder watching; "open in default app". Missing: XMP-change sync, preferred editor. Next phase. |
| 24 | Offline archive mode, drive resilience | 🟡 | 512 px previews work offline. Missing: volume tracking, 1600 px previews. Next phase. |
| 25 | Static exhibition export | ✅ | Web gallery, privacy-safe export (lossless GPS removal or all metadata), sequence exports. |
| 26 | Help centre and manual | ✅ | Six-chapter offline manual, searchable drawer (`?` / F1), contextual help, tests for links and examples. |

### Genre evaluation (Unsplash Lite, 2026-12-01)

**Data.** 24,291 photos from Unsplash Lite (Unsplash licence) by several thousand photographers.
Labels are human: a photographer's own keyword, or a user collection title (`tools/build_genre_set.py`).
**Method.** Photographers are split in two by a hash of their username; prototypes (mean of positives
minus mean of all) are learned on one half and scored on the other, so no test photographer is seen
in training (`tools/genre_eval.py`). Unlabelled photos count as wrong, so precision is a lower bound.
The Large model was evaluated on a 13,420-photo subset (all labelled photos plus 5,000 others).

| Genre | Model | Text query AP / P@50 | Prototype AP / P@50 | Shipped mix AP / P@50 |
|---|---|---|---|---|
| Street | Base | 0.110 / 0.14 | 0.184 / 0.28 | 0.183 / 0.34 (0.75) |
| Street | Large | 0.261 / 0.48 | 0.318 / 0.50 | 0.328 / 0.50 (0.75) |
| Cinematic | Base | 0.024 / 0.04 | 0.045 / 0.08 | 0.038 / 0.08 (0.75) |
| Cinematic | Large | 0.053 / 0.10 | 0.064 / 0.14 | 0.069 / 0.14 (0.75) |
| Fine art | Base | 0.037 / 0.14 | 0.183 / 0.32 | 0.133 / 0.28 (0.50) |
| Fine art | Large | 0.060 / 0.18 | 0.324 / 0.44 | 0.234 / 0.36 (0.50) |
| Landscape | Base | 0.550 / 0.72 | 0.561 / 0.74 | ≈0.56 / 0.74 (0.50) |
| Landscape | Large | 0.763 / 0.84 | 0.786 / 0.90 | 0.784 / 0.86 (0.50) |

**Biases.** The prototypes learn the Unsplash community's idea of each genre: street leans to moody
night-city scenes, cinematic to lone silhouettes at dusk, fine art to floral still lifes. Fine art is
therefore mixed at 0.5 rather than 0.75, trading some measured precision for less "flowers". Cinematic
remains weak with both models; it is more a grade than a subject.

---

# Master Engineering Specification: Lumen Intelligent Search, Scaling & Curation Engine (Milestones 1–16)

## Context & Vision
We are building **Lumen**, a local-first, emotionally and artistically intelligent photography search, critique, and curation engine supporting RAW/DNG and JPEG libraries (50,000+ photos) with non-destructive `.xmp` sidecars under an isolated `Lumen|` namespace.

When a user searches with abstract, conversational intent—such as *"I want to find street photography photos that bring about melancholy?"*—Lumen must:
1. Decompose conversational queries into structured slots (`subject`, `emotion`, `movement`, `composition`, `style`, `modifiers`) while keeping literal queries (e.g., *"a dog on the beach"*) completely untouched.
2. Score images across **Domain/Subject**, **Contrastive EmoSet Emotions**, **Kinetic Movement & Framing**, **Compositional Geometry**, **EXIF Camera Telemetry**, and **`Lumen|` XMP Sidecar Tags**.
3. Classify results into **Strong Matches** and **Potential Matches** using dynamic Z-score calibration, complete with human-readable explanations, interactive mixing sliders, personal taste adaptation, multi-style percentage spectrums, best-practice critique recommendations, decisive-moment burst culling, visual counterpoint pairing, living smart albums, and narrative zine sequencing.

**Execution Rule:** Inspect the existing codebase first (query parser, EmoSet embedding pipeline, `Lumen|` XMP sidecar reader/writer, RAW/DNG loader, SQLite/vector layer, and frontend gallery/lightbox components). Implement and commit **one milestone at a time**, running `pytest` after each milestone to guarantee zero regressions across XMP sidecar handling and RAW/DNG support.

---

# Part I: Core Emotion, Movement & Tiered Search Engine (Milestones 1–4)

## Milestone 1: Context-Aware Query Parsing, Contrastive Emotions & Multi-Signal Scoring

### 1.1 Context-Aware Conversational Query Parser
- **Preserve Literal Queries:** Do NOT strip articles (`a`, `an`, `the`) or prepositions unless conversational framing (e.g., `"I want to find"`, `"photos that bring about"`, `"show me"`) or a recognized emotion/mood word is detected. `"a dog on the beach"` must pass through unaltered.
- **Structured Slot Extraction:** For conversational/emotional queries, strip filler phrases and leftover state-of-being words (`"I am"`, `"feeling"`, `"that bring about"`) and output:
  - `subject_query`: Core scene/genre (e.g., `"street photography"`).
  - `emotion`: Normalized target emotion (e.g., `"melancholy"`).
  - `movement`: Explicit movement if stated (e.g., `"running"`, `"walking away"`), or `implied_movements` inferred from the emotion profile (e.g., `melancholy` -> `["still", "slow_walk", "walking_away"]`).
  - `modifiers`: Handle compound nuances (e.g., `"chaotic"` overrides movement to `dynamic`; `"nostalgic"` blends `sadness` + `contentment`).

### 1.2 Contrastive EmoSet Centroids
- Update the EmoSet centroid generation script to compute the global mean across all embedded EmoSet images (`mu_global`).
- Subtract `mu_global` from each emotion category mean before L2-normalizing so centroids capture pure emotional direction rather than generic scene noise:
  ```text
  v_emotion = normalize(mu_emotion - mu_global)
  ```

### 1.3 Movement, Framing & Atmosphere Signals in `Lumen|` XMP Sidecars
- Extend the background tagging pipeline (writing under the isolated `Lumen|` XMP namespace so user keywords never leak or loop back) to index kinetic and spatial cues during ingestion:
  - **Motion:** `motion:still`, `motion:slow_walk`, `motion:dynamic`, `motion:blur`
  - **Framing/Isolation:** `framing:solo_subject`, `framing:crowd`, `framing:empty_scene`, `framing:negative_space`
  - **Atmosphere:** `mood:overcast`, `mood:rain`, `mood:low_key`, `mood:golden_hour`
- Ensure RAW+JPEG pairs share a single `.xmp` sidecar without duplicate background tagging jobs.

### 1.4 Multi-Signal Composite Scoring & Dynamic Z-Score Tiering
- Compute a composite score blending `domain_score` (45%), `emotion_score` (40%, boosted by matching `Lumen|` mood tags), and `movement_score` (15%, boosted by solo-subject isolation for quiet emotions).
- Normalize raw cosine similarities against library distribution stats (`z = (s - mean) / std`) rather than hardcoding model-specific cosine cutoffs:
  - **Strong Match:** High alignment across both subject and emotion (`z_domain >= 1.2` and `z_emotion >= 1.2`).
  - **Potential Match:** High composite score (`z_total >= 1.0`) OR very strong emotion match (`z_emotion >= 1.8`) with partial domain overlap (e.g., a rainy empty street with no people for `"melancholy street photography"`).
- Attach human-readable `match_reasons` to every ranked result (e.g., `["Matches 'street photography'", "Strong melancholy tone", "Single isolated subject"]`).

---

## Milestone 2: Performance & Scaling for 50,000+ RAW/JPEG Libraries

### 2.1 Indexed Two-Stage Retrieval & Cached Normalization Stats
- Replace linear full-library cosine scans with an indexed local vector store (`sqlite-vec`, `FAISS`, or `LanceDB` matching our stack) for **< 50ms** query latency.
- **Two-Stage Retrieval:** Fetch top `K = 300` candidates using a fast blended vector (`0.55 * subject_vec + 0.45 * emotion_vec`), then run full multi-signal composite scoring and Z-score tiering on those 300 candidates.
- Cache rolling `(mean, std)` distribution stats per signal in SQLite metadata so Z-score calibration requires zero extra vector passes at query time.

### 2.2 Two-Phase Ingestion Pipeline
- **Phase 1 (Immediate — High Priority):** Extract the **embedded JPEG preview** from RAW files (`.dng`, `.cr2`, `.nef`, `.arw`) whenever available (falling back to full sensor demosaic only when no preview exists), compute the base embedding, and insert into the vector index immediately.
- **Phase 2 (Background Queue — Low Priority):** Batch-process zero-shot movement, framing, and mood tags (`motion:*`, `framing:*`, `mood:*`), write to `Lumen|` XMP sidecars, and update the SQLite tag cache. Automatically throttle background workers during active user searches or full-res RAW renders.

### 2.3 Incremental XMP & File Sync
- Track `(file_mtime, file_size, xmp_mtime)` and a `lumen_tag_version` integer per asset/pair in SQLite. Skip unchanged files/sidecars on startup and only backfill photos when `lumen_tag_version < CURRENT_TAG_VERSION`.

---

## Milestone 3: Frontend UI/UX for Tiered Matches & Search Transparency

### 3.1 Parsed Intent Pill Bar
- For conversational/emotional queries, render a compact, dismissible bar below the search box showing interpreted chips (**Subject**, **Emotion**, **Movement**). Clicking `×` on any chip clears that constraint and immediately re-runs the search. Keep this bar hidden for literal queries.

### 3.2 Two-Tier Results Grid
- Render **Strong Matches** at the top (`Strong Matches (N)`), followed by a clean visual divider and **Potential Matches** (`Potential Matches (M)` with subtitle *"Matches the mood or setting closely, with partial overlap"*).
- Add a quick filter toggle (`All` | `Strong Only` | `Potential Only`). If `Strong Matches` is empty, promote `Potential Matches` to the top with a helpful note. Keep flat grid rendering for literal queries.

### 3.3 Non-Intrusive Match Explanations
- **Card Hover Badge:** Show a subtle corner pill on thumbnail hover summarizing the top match reason (e.g., `Strong melancholy tone`).
- **Photo Inspector / Lightbox Panel:** Add an **"AI Match Breakdown"** section showing visual bars/pills for **Subject**, **Emotion**, and **Movement**, the full `match_reasons` list, and contributing `Lumen|` sidecar tags visually separated from user keywords.

---

## Milestone 4: Search Accuracy Evaluation Harness & Benchmarks

### 4.1 Curated Evaluation Suite (`tests/evals/search_eval_cases.json`)
Create 25–30 annotated test queries across 5 categories:
1. **Conversational Emotion + Domain** (`"I want to find street photography photos that bring about melancholy?"`)
2. **Literal & Article-Sensitive Queries** (`"a dog on the beach"`, `"the old red car"`)
3. **Explicit Movement & Compound Modifiers** (`"chaotic street photography"`, `"joyful stillness"`)
4. **Pure Emotion Queries** (`"photos that feel nostalgic"`)
5. **Adversarial / Opposite-Concept Traps** (`"empty street at night"` vs. crowded daylight street photos)

### 4.2 Evaluation Runner & Weight Sweep (`tests/evals/run_search_eval.py`)
- Compute **Parser Slot Accuracy (%)**, **Tier Precision/Recall** (`strong` vs. `potential`), and **MRR / NDCG@5**, printing a CLI summary table by category.
- Support a `--sweep` flag to test candidate weights `(w_domain, w_emotion, w_movement)` and Z-score cutoffs `(z_strong, z_potential)`.
- Include scale benchmark `tests/test_search_scale.py` verifying **< 50ms** query latency on 50,000 synthetic embeddings.

---

# Part II: EXIF Fusion, Interactive Exploration & Living Curation (Milestones 5–8)

## Milestone 5: EXIF & Camera Metadata Fusion for Movement and Mood

### 5.1 Extract Photographic Signals During Phase 1 Ingestion
Normalize three camera telemetry signals from RAW/JPEG EXIF into SQLite and `Lumen|` XMP tags:
- **Shutter Speed (`ExposureTime`):** `> 1/15s` -> boost `motion:blur` / nocturnal mood (`exif:long_exposure`); `< 1/1000s` -> boost frozen action (`exif:fast_shutter`).
- **Focal Length (`FocalLengthIn35mmFilm` or `FocalLength`):** `<= 35mm` + `framing:solo_subject` -> boost isolation/negative space (`exif:wide_isolation`); `>= 85mm` -> boost portrait compression (`exif:telephoto`).
- **Time of Day (`DateTimeOriginal`):** Late night (`22:00–04:30`) -> nocturnal solitude modifier (`exif:late_night`).

### 5.2 Bounded EXIF Tie-Breaker Scoring
- Apply small, bounded EXIF modifiers (`+0.03` to `+0.08`) in `LumenEmotionMovementScorer` when camera telemetry corroborates the requested movement or emotion, gracefully handling files missing EXIF metadata.

---


Milestone 6: "More With This Vibe" & Real-Time Interactive Mixing Sliders


6.1 Emotion-Movement Projection Search ("More With This Vibe")

• Implement find_similar_vibe(photo_id, mode="vibe_only" | "vibe_and_subject"):
	• Compute the source photo's Vibe Signature Vector (dot products across all contrastive EmoSet centroids + movement prototypes + Lumen| mood/framing tags).
	• Retrieve library photos with the closest Vibe Signature (optionally excluding bursts within 5 minutes) so a rainy commuter shot in one city surfaces similarly melancholic, still scenes elsewhere.

6.2 Client-Side Interactive Mood & Movement Sliders (< 1ms Re-Ranking)

• When a conversational/emotion search is active, display three compact sliders next to the Parsed Intent Pill Bar:
	• Emotion Intensity (0.0 Neutral <-> 1.0 Deep Emotion)
	• Movement / Energy (-1.0 Stillness <-> +1.0 Dynamic Chaos)
	• Subject Strictness (0.0 Loose Vibe <-> 1.0 Strict Subject Match)
• Return the top 300 candidates with their component scores (domain_score, emotion_score, movement_score, stillness_score, dynamic_score) to the frontend so dragging sliders recalculates composite scores and updates Strong/Potential tiers in < 1ms without backend round-trips.

Milestone 7: Personal Taste Calibration (Implicit Feedback Loop)


7.1 Per-Library Emotion Centroid Adaptation

• Store a user_emotion_offsets table in SQLite (emotion_name, offset_vector, sample_count).
• When a user stars, favorites, or promotes a Potential Match into an album from an emotion search result, nudge that emotion's active centroid toward the approved photo's normalized embedding using a conservative learning rate (alpha = 0.05, capped at max drift 0.20 from the base contrastive EmoSet vector):text
v_personalized = normalize((1 - beta) * v_emoset + beta * v_user_mean)
• Provide a "Reset Taste Calibration" control in settings to revert to baseline EmoSet vectors anytime.

Milestone 8: Smart Living Albums & Narrative Zine Sequencer



8.1 Smart Living Albums ("Living Mood Boards")

• Add a smart_albums SQLite table storing (id, name, raw_query, parsed_slots_json, min_tier, auto_write_xmp).
• Auto-Sync Hook: At the end of Phase 2 background tagging for newly imported photos, evaluate active Smart Albums against new embeddings/tags and auto-populate matches.
• Optional XMP Portability: When auto_write_xmp is enabled, write Lumen|Album:<Name> into the shared .xmp sidecar so collections travel across external editors.

8.2 Narrative Sequence & Zine Builder

• Add a "Sequence Series / Zine" tool when 4–30 photos are selected:
	• Implement sequence_photos(photo_ids, arc="rising" | "calm_resolution" | "smooth_flow") using each photo's (emotion_score, movement_score, brightness/contrast) coordinates to build coherent emotional arcs or minimize jarring visual/emotional jumps between adjacent frames.
	• Render a horizontal Filmstrip / Spread Preview with transition smoothness indicators, drag-and-drop manual reordering, and sequence export numbering.

Part III: Market-Defining Artistic & Editorial Intelligence (Milestones 9–16)


Milestone 9: Compositional & Visual Geometry Search


9.1 Geometric & Color Harmony Tagging (Lumen| XMP Namespace)

Extend Phase 2 background ingestion to compute lightweight, deterministic computer-vision + zero-shot compositional signals under Lumen|:
• Negative Space Ratio: Compute foreground/salient-subject area vs. frame area; tag comp:heavy_negative_space when empty/low-entropy region >= 65% of frame.
• Framing & Geometry: Zero-shot + edge/symmetry scoring for comp:silhouette, comp:reflection, comp:frame_within_frame (doorways/windows), and comp:leading_lines.
• Color Harmony: Extract dominant LAB/HSV palette clusters to tag color:monochrome, color:muted_tones, color:high_contrast_bw, and color:complementary.

9.2 Query Parser & Scorer Integration

• Update LumenQueryParser to extract compositional modifiers (e.g., "minimalist", "silhouette", "negative space", "reflection", "black and white").
• Add a composition_score boost in LumenEmotionMovementScorer so queries like "minimalist silhouette with heavy negative space" or "melancholy reflections through a window" surface geometrically accurate frames in Strong Matches.

Milestone 10: "Decisive Moment" & Burst Culling Assistant


10.1 Burst Grouping & Peak Scoring

• Burst Detection: Group consecutive assets captured within <= 3.0 seconds (using DateTimeOriginal + sub-second EXIF tags where available, respecting RAW+JPEG pairs as single logical shots).
• Decisive Moment Score: Score each frame in a burst across three signals:
	1. Emotional Peak: Max projection score on the burst's dominant EmoSet emotion vector.
	2. Subject Separation: Penalize overlapping person bounding boxes (IoU overlap) and reward clean figure-ground isolation.
	3. Kinetic Clarity: Sharpness/focus score on the primary subject combined with intentional stride/gesture posture.

10.2 Burst Stack UI & One-Click Cull

• Collapse burst sequences into a stack card in the gallery with a badge (Burst • 12 frames) and highlight the top 1–2 Decisive Moment Picks with a subtle star/crown indicator.
• Add a side-by-side Burst Compare View allowing rapid arrow-key comparison and one-click rejection/archiving of non-picks.

Milestone 11: Personal Style & Blind-Spot Analytics ("Photographic DNA")


11.1 Archive Style Aggregation Engine

Build a local analytics service (compute_photographic_dna()) aggregating embeddings, Lumen| XMP tags, focal lengths, shutter speeds, and capture hours across rated/starred photos vs. the full archive:
• Visual Signature Report: Identify top recurring combinations (e.g., "68% of your starred street frames are shot at 28mm–35mm during overcast/blue hour with framing:solo_subject").
• Emotion & Movement Distribution: Plot the user's archive across a 2D map (Stillness vs. Dynamic Motion × Melancholy/Serenity vs. Joy/Tension).
• Creative Blind-Spot & Hidden Gems Finder: Detect under-represented quadrants (e.g., high-energy golden hour or tight telephoto portraits) and surface 12 overlooked unstarred photos from the user's archive that break their usual pattern.

11.2 Photographic DNA Dashboard View

• Add a clean Insights / DNA tab in the frontend presenting visual breakdowns, lens-to-mood correlations, and a clickable "Explore Your Blind Spots" curated strip.

Milestone 12: Visual Counterpoint & Diptych Pairing Engine


12.1 Counterpoint Retrieval (find_visual_counterpoint(photo_id))

• Complement "More With This Vibe" by computing an Inverted Vibe Vector:
	• Keep the source photo's Domain/Subject vector (subject_vec) fixed (e.g., urban street, coastal, portrait).
	• Invert its Contrastive Emotion and Movement projections (e.g., chaotic + dynamic + warm daylight <-> still + solitary + blue-hour melancholy).
• Rank library photos that share the setting/context while delivering maximum emotional and kinetic contrast.

12.2 Side-by-Side Diptych Studio

• Add a "Find Visual Counterpoint / Pair Diptych" action in the photo inspector.
• Render an interactive Side-by-Side Diptych Preview (configurable border width, aspect ratio, and swap left/right order) so photographers can test two-frame exhibition/carousel pairings and save them as a paired collection.

Milestone 13: Local Field Notes & Voice Memo Indexing


13.1 Offline Transcription & XMP Storage

• Allow attaching text field notes or short audio voice memos (.wav, .m4a, .mp3) to individual photos or shoot sessions.
• Transcribe audio locally using an offline Whisper runtime (faster-whisper or whisper.cpp bindings, gracefully optional if not installed).
• Store notes/transcripts in SQLite FTS5 and write them to Lumen|FieldNote inside the .xmp sidecar so personal context stays portable with the RAW/JPEG file.

13.2 Hybrid Memory + Visual Search

• Include Lumen|FieldNote FTS5/embedding matches in the search pipeline so personal recall queries (e.g., "that rainy afternoon in Athens testing the 35mm") combine diary memory with visual mood scoring.

Milestone 14: Contact Sheet, Zine PDF & Photographer-Grade Caption Exporter


14.1 Structured Print & Zine Export (export_zine_pdf())

• From any Smart Album, Diptych, or Sequenced Series (Milestone 8.2), generate a print-ready PDF Contact Sheet or Zine Layout (using reportlab or weasyprint):
	• Include high-resolution rendered previews (developing RAWs cleanly via our RAW pipeline), sequence numbers, optional EXIF technical notes (35mm • f/2.8 • 1/60s), and emotional arc annotations.

14.2 Non-Cheesy Photographer Metadata & Alt-Text Generator

• Using deterministic templates + optional local LLM phrasing grounded strictly in Lumen| XMP tags (mood:*, comp:*, motion:*, lens, location/date), generate:
	• Accessible Alt-Text describing subject, lighting, and composition accurately.
	• Minimalist Technical/Series Notes for portfolio websites, exhibitions, or social posts without generic AI clichés.

Milestone 15: Photographic Critique & Actionable Recommendations Engine


15.1 Technical, Optical & Compositional Audit (critique_photo())

Build a deterministic + embedding-assisted critique analyzer (backend/critique.py) that inspects luminance histograms, edge geometry, subject saliency, and EXIF metadata without cloud dependencies:
• Exposure & Tonal Balance: Detect unintended highlight clipping (> 98% luminance across non-specular areas) or crushed shadow loss while respecting intentional comp:silhouette or mood:low_key tags.
• Horizon & Vertical Alignment: Detect subtle unintentional tilts (1.2° to 4.5° off horizontal/vertical axes) and calculate the exact straightening angle in degrees.
• Shutter Speed & Shake Check: Compare ExposureTime against FocalLengthIn35mmFilm (1 / focal_length rule) alongside edge-sharpness metrics to distinguish intentional motion:blur from accidental camera shake.
• Border Distraction & Figure-Ground Separation: Flag bright highlights or cropped figures intersecting the outer 4% frame margin, and check luminance contrast between the primary subject and immediate background.

15.2 Actionable Recommendations & Crop Suggestions

• Generate concise, constructive recommendations paired with concrete edits (e.g., suggested straighten angle, normalized [x, y, w, h] crop box to eliminate edge distractions, or exposure/ISO advice for future shots).
• Cache critique summaries in SQLite (photo_critiques table) on demand or during Phase 2 background indexing, without altering user keywords in .xmp sidecars.

15.3 Critique Panel UI in Photo Inspector

• Add a "Photo Critique & Edit Suggestions" collapsible section in the lightbox inspector showing:
	• Clean status pills (Exposure, Alignment, Sharpness, Edge Cleanliness).
	• Actionable recommendation cards with a "Preview Suggested Crop / Straighten" toggle overlay directly on the image.

Milestone 16: Multi-Style Photography Percentage Mapping ("Style Spectrum")


16.1 Contrastive Style Prototype Centroids

• Define calibrated contrastive text/image centroids for 10 photographic genres (street, documentary, fine_art_minimalist, architectural, environmental_portrait, landscape, night_noir, abstract, still_life, action).
• Apply global mean subtraction (v_style = normalize(mu_style - mu_global)) so style vectors measure pure stylistic cues rather than generic camera artifacts.

16.2 Temperature-Scaled Percentage Distribution (compute_style_spectrum())

• Compute similarity scores across all 10 style centroids, apply temperature-calibrated softmax (T = 0.07, tuned on our evaluation set), and normalize into integer percentages summing to 100% (storing top styles >= 5% in SQLite and Lumen|StyleSpectrum in .xmp sidecars).
• Support compound style queries in LumenQueryParser (e.g., "minimalist street photography" or "architectural night shots" boost images scoring high on both style axes).

16.3 Style Spectrum Bar & Multi-Style Filter UI

• Inspector Visualization: Display a sleek horizontal segmented bar + percentage legend in the Photo Inspector (e.g., Street 42% • Minimalist 28% • Architectural 18% • Noir 12%).
• Library Filter: Allow clicking any style badge (or combining two styles like Street + Minimalist) to filter the gallery by style percentage thresholds.

Final Verification Checklist (Milestones 1–16)

• Part I (M1–M4): Conversational parser, contrastive EmoSet centroids, Z-score strong/potential tiering, 50k+ search benchmark (< 50ms), and eval suite pass under pytest.
• Part II (M5–M8): EXIF tie-breakers, "More with this vibe", < 1ms client slider re-ranking, bounded personal taste drift, Smart Living Albums, and Zine Sequencer pass under pytest.
• Part III (M9–M16): Compositional tagging, burst decisive-moment culling, Photographic DNA analytics, Visual Counterpoint diptychs, offline Whisper field notes, PDF zine export, test_critique.py, and test_style_spectrum.py pass under pytest.
• Data Integrity: All derived metadata stays strictly isolated under Lumen| in .xmp sidecars, RAW+JPEG pairs share one sidecar cleanly, and zero regressions occur across existing RAW/DNG and XMP test suites.


# Phase 4 Master Specification: Studio-Grade Visual Lineage, Temporal Echoes & Non-Destructive XMP Workflows (Milestones 17–21)

## Context & Vision
Building on Milestones 1–16, **Phase 4** elevates Lumen into a category-defining creative studio and archive co-pilot by bridging semantic emotion search directly into **art-historical visual traditions**, **temporal re-photography**, **automatic photo-essay discovery**, **non-destructive Camera Raw XMP color-grade recipes**, and **RAW-vs-Edit emotional drift auditing**.

**Execution Rule:** Inspect existing `Lumen|` XMP sidecar handlers, RAW/JPEG pair resolution, EXIF/GPS parsers, vector clustering utilities, and frontend lightbox/inspector views before implementing. Build and commit **one milestone at a time**, running `pytest` after each milestone to ensure zero regressions across RAW/DNG and `.xmp` sidecar workflows.

---

## Milestone 17: Visual Lineage & Aesthetic Tradition Resonance

### 17.1 Contrastive Visual Tradition Prototypes
- Define calibrated contrastive prototypes (using global mean subtraction `v_tradition = normalize(mu_tradition - mu_global)`) representing classic photographic visual languages rather than individual living artists:
  - `lineage:chiaroscuro` (dramatic light/shadow beams, high contrast, backlit silhouettes)
  - `lineage:layered_reflections` (glass reflections, rain-streaked windows, muted color depth)
  - `lineage:decisive_geometry` (human figures aligned with architectural lines and repeating patterns)
  - `lineage:new_topographics` (deadpan, objective urban/suburban landscapes, flat light, quiet structure)
  - `lineage:nocturne_cinema` (cinematic night lighting, wet asphalt, tungsten/neon color contrast)

### 17.2 Inspector Resonance & Portfolio Filtering
- Store top tradition resonances (`>= 0.15` calibrated score) in SQLite and `Lumen|VisualLineage` in `.xmp` sidecars.
- Display subtle aesthetic lineage pills in the Photo Inspector alongside the Style Spectrum, and allow filtering the gallery by visual lineage to assemble cohesive fine-art portfolios.

---

## Milestone 18: "Visual Echoes" Across Time (Temporal Re-Photography Matcher)

### 18.1 Spatial + Structural + Temporal Pairing Engine (`find_visual_echoes()`)
- Identify pairs or series of photos depicting the **same physical spot or framing** across different seasons, times of day, or years:
  - Filter candidate pairs where GPS distance `<= 50m` (and `GPSImgDirection` within `±35°` when compass EXIF exists) AND capture timestamps are separated by `>= 14 days`.
  - Score structural alignment using base image embedding cosine similarity (`>= 0.78`) + edge/horizon layout correlation so two shots of the exact same street corner in summer daylight vs. winter fog are linked even when lighting and weather differ dramatically.

### 18.2 Temporal Echoes Shelf & Before/After Wipe Viewer
- Surface discovered pairs in a **"Visual Echoes Across Time"** smart collection and show an **"Echoes (N)"** badge in the Photo Inspector.
- Render an interactive **Split-Screen Wipe / Crossfade Slider** in the lightbox so photographers can scrub smoothly between past and present frames of the same location.

---

## Milestone 19: Emergent Photo-Essay & Hidden Monograph Discovery

### 19.1 Unsupervised Aesthetic Graph Clustering (`discover_visual_threads()`)
- Run a periodic background clustering job (using HDBSCAN or Leiden community detection over normalized **Vibe Signature + Style Spectrum + Compositional Geometry** vectors) across ungrouped/unstarred library photos.
- Extract coherent clusters of **8–25 images** that share strong emotional, tonal, and compositional DNA across different shoot dates.
- Auto-generate a descriptive working title from each cluster's dominant `Lumen|` tags (e.g., *"Solitary Figures • Wet Reflections • 35mm (14 frames)"*).

### 19.2 "Hidden Series in Your Archive" Shelf
- Display discovered photo-essay candidates in a dedicated shelf on the **Insights / DNA** view, allowing one-click promotion into a **Smart Living Album** or **Zine Sequencer** (Milestone 8.2).

---

## Milestone 20: Non-Destructive XMP "Mood-to-Develop" Grade Recipes

### 20.1 Semantic Mood-to-Parametric Tone Mapping
- Map target emotions and visual moods to conservative, non-destructive Camera Raw / Lightroom / Darktable XMP develop parameters (`crs:Saturation`, `crs:Vibrance`, `crs:Contrast2012`, `crs:Highlights2012`, `crs:Shadows2012`, `crs:SplitToningShadowHue`, `crs:GrainAmount`):
  - Example (`melancholy` / `noir`): Desaturate `-18`, lift blacks slightly `+8`, cool shadow split-tone, soft highlight roll-off `-20`.
  - Example (`serenity` / `nostalgic`): Warm highlight tint, muted contrast `-10`, gentle highlight compression.

### 20.2 Safe Sidecar Writing & In-App Preview
- Add a **"Preview / Export Mood Grade to XMP"** action on RAW files (especially **Potential Matches** that look flat straight out of camera).
- Write develop tags safely alongside the `Lumen|` namespace—or export a non-destructive virtual copy `.xmp`—only when explicitly triggered by the user, never overwriting existing user-edited `crs:*` develop settings without confirmation.

---

## Milestone 21: RAW-vs-Edit Emotional Drift & Restraint Audit

### 21.1 Paired Original vs. Export Comparison (`audit_edit_drift()`)
- Automatically detect when an edited JPEG/TIFF export shares a base filename or EXIF `DocumentID` with a source RAW/DNG file in the library.
- Compare the **embedded RAW camera preview** against the **edited export** across:
  - **Emotional Shift:** Delta across contrastive EmoSet centroids (e.g., *"Edit shifted mood from `Serenity (64%)` to `Tension (71%)`"*).
  - **Tonal & Color Restraint:** Quantify contrast expansion, highlight/shadow clipping deltas, and saturation spikes to warn against accidental over-processing.

### 21.2 Edit Drift Badge in Photo Inspector
- Display a concise **"Edit Impact Summary"** card when inspecting paired RAW + edited exports, helping photographers maintain consistent emotional restraint across an entire series or zine.

---

## Final Verification Checklist (Milestones 17–21)
- [ ] Unit and integration tests pass under `pytest` (`test_visual_lineage.py`, `test_visual_echoes.py`, `test_essay_discovery.py`, `test_xmp_develop_recipes.py`, `test_edit_drift.py`).
- [ ] XMP develop recipe writer preserves existing user `crs:*` tags unless explicitly confirmed and keeps `Lumen|` tags isolated.
- [ ] 50,000-photo search latency remains **< 50ms** with zero regressions across Milestones 1–16.

## Milestone 22: Studio-Grade Design System & Three-Workspace UI/UX Architecture

### 22.1 Calibrated Darkroom Design Tokens & Typography
- Implement a neutral, color-accurate dark theme (`#0E0E10` primary canvas, `#161619` surface, `#242429` subtle 1px borders, `#F4F4F6` primary text) to eliminate color-cast bias during photo evaluation.
- Configure typography tokens: geometric sans (`Inter`/`Geist`) for controls, tabular monospace (`JetBrains Mono`) for EXIF telemetry, Z-scores, and Style Spectrum percentages, and editorial serif (`Newsreader`) for Smart Albums, Emergent Photo Essays, and Zine titles.

### 22.2 Three-Workspace Navigation (`Explore` | `Studio` | `Curate & DNA`)
- **Workspace 1 — Explore & Search:**
  - Floating command-bar search (`Cmd/Ctrl+K`) with integrated **Parsed Intent Pill Bar** and `<1ms` **Mood/Movement/Strictness Sliders** featuring smooth FLIP layout transitions when cards move between **Strong Matches** and **Potential Matches**.
  - Toggle between **Uncropped Masonry** (preserving original aspect ratios and negative space) and **Contact Sheet Grid** with burst stack badges.
- **Workspace 2 — Darkroom & Critique Studio:**
  - Distraction-free Loupe canvas with interactive SVG overlays for **Critique Crop/Straighten Guides**, **Border Distraction Highlights**, and **Split-Screen Wipe Sliders** (for *Visual Echoes Across Time* and *RAW-vs-Edit Drift*).
  - Tabbed right-hand Inspector (`Vibe & Style`, `Critique`, `Echoes & Drift`, `Notes & XMP`) using progressive disclosure so no panel feels cluttered.
- **Workspace 3 — Light-Table Zine Sequencer & DNA Observatory:**
  - Horizontal two-page spread filmstrip with live **Emotional Arc Sparklines** and transition-smoothness indicators between adjacent frames.
  - Interactive 2D **Photographic DNA** quadrant map (`Stillness <-> Dynamic` × `Melancholy <-> Joy`) + **Hidden Photo Essays** shelf.

### 22.3 Keyboard-First Darkroom Shortcuts & Verification
- Add global shortcuts (`1/2/3` workspace switch, `C` critique crop preview, `\` hold-to-compare RAW vs. edit, `V` visual counterpoint, `B` burst compare view) with a `?` shortcut cheat-sheet modal.
- Verify responsive layout behavior, keyboard accessibility, and smooth rendering on 50,000-photo virtualized grids.

## Milestone 23: External Editor Round-Trip & Live File-System Watcher

### 23.1 Live Folder & Sidecar Watcher (`watchdog`)
- Monitor watched library directories for `.xmp` modifications and new JPEG/TIFF exports alongside existing RAW files.
- Automatically trigger incremental XMP sync and **Edit Drift Audits** (Milestone 21) within 1 second of external edits without interrupting active UI interactions.

### 23.2 External Editor Launcher (`Cmd/Ctrl + E`)
- Allow configuring a preferred external RAW editor (Lightroom, Capture One, Darktable, Photoshop) in settings and opening the active RAW/DNG file directly from the Darkroom Studio.

---

## Milestone 24: Offline Archive Mode & Multi-Volume Drive Resilience

### 24.1 Volume-UUID Tracking & Offline Preview Cache
- Track storage roots by volume UUID + relative path so external SSDs and NAS shares reconnect cleanly regardless of mount point changes.
- Cache lightweight WebP/JPEG studio previews (`1600px` long edge) locally so full search, Critique overlays, Style Spectrums, and Zine Sequencing work seamlessly even when external RAW drives are unplugged.

---

## Milestone 25: Self-Contained Static Exhibition & Portfolio Bundle Exporter

### 25.1 Zero-Dependency Web Exhibition Export
- Export any **Zine Sequence**, **Diptych Collection**, or **Smart Album** into a clean, standalone static site folder (`index.html`, `styles.css`, `viewer.js`, `images/`).
- Features neutral darkroom presentation, keyboard navigation, optional EXIF/Style Spectrum footnotes, and automatic stripping of private GPS coordinates or internal field notes unless explicitly opted in.

## Milestone 26: Built-In Help Center, Interactive User Manual & Searchable FAQs

### 26.1 Structured Markdown Documentation & Searchable Knowledge Base
- Create an offline-first documentation directory (`docs/manual/`) bundled directly into the app so help is always available with zero internet connection:
  - `01-getting-started.md`: Importing RAW/DNG & JPEG folders, how two-phase indexing works, and external drive offline mode.
  - `02-emotion-movement-search.md`: How conversational queries work vs. literal searches, understanding **Strong vs. Potential Matches**, and using the `<1ms` Mood/Movement sliders.
  - `03-xmp-and-external-editors.md`: How `Lumen|` XMP sidecars stay isolated from user keywords, RAW+JPEG shared sidecars, Mood-to-Develop recipes, and Lightroom/Capture One round-tripping.
  - `04-studio-and-critique.md`: Reading the **Style Spectrum**, **Visual Lineage**, **Critique Crop/Tilt overlays**, **Visual Echoes Across Time**, and **Edit Drift Audits**.
  - `05-curation-and-zines.md`: Decisive-Moment burst culling, Photographic DNA blind spots, Zine sequencing arcs, PDF export, and static web exhibition bundles.
  - `06-faq.md`: Concise answers to common questions (privacy/local-only processing, resetting personal taste calibration, re-indexing after model updates, keyboard shortcuts).

### 26.2 Contextual Help Drawer & Keyboard Shortcut Cheat Sheet (`?` / `F1`)
- **Slide-Over Help Drawer (`?` or `F1`):** Render a clean, darkroom-styled Help Center drawer with instant client-side full-text search across all User Manual chapters and FAQs, clickable table of contents, and interactive query examples users can click to run immediately in the search bar.
- **Contextual `?` Tooltips:** Place subtle `?` info triggers next to complex panels (**Z-Score Tiering**, **Style Spectrum**, **Photographic DNA**, **Taste Calibration**) that jump directly to the relevant User Manual section inside the drawer.

### 26.3 Verification
- Add tests verifying all bundled manual/FAQ Markdown files parse cleanly, internal anchor links resolve, and interactive sample queries in the manual match valid `LumenQueryParser` inputs.
