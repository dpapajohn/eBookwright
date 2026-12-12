# eBookwright

**eBookwright** (`ebookwright.py`) turns photos of a physical book into a clean, well-formatted, standards-compliant **EPUB 3** (with EPUB 2 NCX compatibility) running **100% locally** on your own computer via [Ollama](https://ollama.com/), Pillow, NumPy, and OpenCV.

No cloud API keys, no per-page fees, and your book photos never leave your machine.

---

## Quick Start (Step-by-Step Setup)

If you just want to digitize a book right away, follow these five steps.

### 1. Install Ollama and Download the Local AI Models
Install [Ollama](https://ollama.com/download) for your OS and make sure the Ollama background service is running (`ollama serve` if it isn't started automatically).

Then pull the models eBookwright uses:

```bash
ollama pull glm-ocr        # Fast dedicated vision-OCR model (~1.8 GB) — reads page text
ollama pull llama3.1       # Local text model (~4.9 GB) — cleans OCR artifacts & detects title/author
ollama pull qwen3-vl:8b    # Vision model (~6.2 GB) — detects front/back covers (and optional italic OCR)
```

> **Tip:** If you are short on disk space or VRAM, `qwen3-vl:8b` is optional—eBookwright will automatically fall back to an offline cover-detection heuristic if `qwen3-vl:8b` is not installed.

### 2. Clone the Repository & Install Python Dependencies
Requires **Python 3.9+**:

```bash
git clone https://github.com/dpapajohn/eBookwright.git
cd eBookwright
pip install -r requirements.txt
```

*(What this installs: `pillow` for core image handling, plus `numpy` and `opencv-python-headless` for perspective cover cropping and multi-cover glare fusion. If OpenCV is omitted, eBookwright still runs and falls back to Pillow border cropping.)*

### 3. Photograph Your Book
Drop all your photos into one folder (for example, `./book_photos/`).

- **Sorting:** eBookwright sorts images alphabetically by filename, so phone camera timestamps (`PXL_...`, `IMG_...`) work out of the box.
- **Single pages or two-page spreads:** You can shoot one page per photo, two pages per photo, or mix both in the same folder—eBookwright automatically rotates sideways shots and splits two-page spreads down the spine.
- **Retakes & duplicates:** If a photo came out cut off or blurry, just snap it again right after; eBookwright detects duplicates and keeps the fuller transcription.
- **Covers:** Feel free to take multiple photos of the front cover (even at both the beginning and end of the session) and a photo of the back cover. eBookwright will merge the front covers for higher quality and exclude the back cover from the story text.

### 4. Run eBookwright
Run a quick sanity check on the first 10 photos first, or run the full folder:

```bash
# Quick 10-photo test run
python3 ebookwright.py ./book_photos --max-pages 10 -o sample.epub

# Full book run (auto-detects title, author, covers, spreads, and chapters)
python3 ebookwright.py ./book_photos
```

Your finished `.epub` file will be saved in the current directory as `Title-AuthorLastname,AuthorFirstname.epub` (for example, `Ringworld-Niven,Larry.epub`, or wherever `-o` points), ready to open in Calibre, Apple Books, Kobo, Kindle, or KOReader.

### 5. Interrupting & Resuming Long Scans
A 350-page novel takes roughly **45–75 minutes** on a mid-range GPU (e.g., 12 GB VRAM). Every page's OCR result, cover classification, and cleanup output is saved incrementally in `<input_dir>/.ebookwright_cache/`. If you press `Ctrl+C` or reboot, re-running the exact same command picks up right where it left off without re-processing completed pages.

---

## How eBookwright Works Under the Hood

eBookwright processes a folder of raw handheld camera photos through a **five-stage pipeline** designed specifically for real-world paperback and hardcover scanning edge cases:

```
Raw Photos ──▶ [1. Prep & Split] ──▶ [2. Local OCR] ──▶ [3. Covers, Dedup & Meta] ──▶ [4. LLM Cleanup] ──▶ [5. Recovery & EPUB 3]
                  • EXIF fix           • glm-ocr          • Low-text cover check         • llama3.1           • Printed TOC parse
                  • Bookend covers     • or qwen3-vl:8b   • OpenCV SIFT cover fusion     • Rejoin hyphens     • Trailing ad filter
                  • Auto-rotate        • Page cache       • Retake deduplication         • Strip slivers      • Missing-chapter top-crop
                  • Spine gutter cut                      • Title/Author inference       • Keep subtitles     • Stitch & validate EPUB
```

### Stage 1: Image Preparation, Cover Triage, Orientation & Spine Splitting

1. **EXIF Normalization:** Applies camera EXIF rotation tags via Pillow so pixels match how the photo actually looks.
2. **Full-Page Illustration Pass-Through:** Any filename containing `_map`, `_fig`, `_illus`, or `_plate` (e.g., `045_middle_earth_map.jpg`) bypasses OCR completely and is queued as an embedded full-page `<figure>` at its exact reading-order spot.
3. **4-Class Bookend Cover Classification (`qwen3-vl:8b`):**
   - Naive color/brightness heuristics break on minimalist white or cream covers, while a binary "cover vs. not cover" prompt often misclassifies interior title pages as covers.
   - eBookwright sends fast **384px thumbnails** of the first 3 and last 3 photos to `qwen3-vl:8b` with a **4-class JSON prompt**:
     - `front_cover` — queued for cover generation (and never split as a spread or dumped into chapter prose).
     - `back_cover` — excluded from chapter prose so marketing blurbs and ISBN barcodes don't get appended to the final chapter.
     - `title_page` — kept as front matter for metadata extraction.
     - `text_page` — normal interior page.
   - Results are cached in `page_class_cache_*.json`. If `qwen3-vl:8b` is unavailable, eBookwright falls back to an HSV color/brightness heuristic.
4. **Automatic Sideways Orientation Detection (`--rotate auto`):**
   - Phone cameras held flat over a desk often save photos rotated 90° sideways.
   - Rather than running expensive OCR twice, eBookwright uses **directional-squash line periodicity**: it squashes the inner 70% of the page horizontally into 12 vertical strips (preserving horizontal text-line stripes while blurring out individual letter stems) and compares its high-frequency line contrast against a vertical squash. If vertical line bands dominate by >15%, the photo is rotated 90° counter-clockwise.
5. **Off-Center Spine Gutter Detection & Splitting (`--split-spreads auto`):**
   - Handheld two-page spreads almost never have the book spine dead-center at 50% (a thumb holding the left edge often shifts the spine to 57%–63%), and uneven desk-lamp lighting breaks simple brightness-valley detectors.
   - Instead, eBookwright computes **high-frequency vertical text-stroke density** (`|px[x, y] - px[x, y-3]| > 25`) across the middle band of the image. Smooth shadows, bright hands, and uneven lighting produce near-zero stroke density, while both pages of printed text produce dense blocks separated by a sharp low-stroke gutter right along the spine.
   - This also distinguishes real two-page spreads from sparse sideways single pages (like Title or Copyright pages), which lack dense text blocks on both halves and are rotated upright rather than falsely split.
   - Spreads are sliced at the detected spine with a **~2.2% safety overlap** so slight camera tilt never clips letters near the crease.
6. **Single-Page Margin Sliver Cropping (`trim_adjacent_page_sliver`):**
   - Single-page handheld shots frequently include a 15%–25% sliver of the adjacent page peeking in across the spine. Left uncropped, `glm-ocr` faithfully reads those cut-off words as garbled fragments (`"But it found a tr..."`).
   - eBookwright runs the same vertical text-stroke density detector on the outer left (10%–34%) and right (66%–92%) bands of single-page photos and crops off peeking slivers **before OCR**, while leaving clean single pages untouched.

### Stage 2: Local Vision OCR

Each prepared page is sent to Ollama's `/api/chat` endpoint at `temperature: 0.0`:

- **`glm-ocr` *(default)*:** Uses its native `"Text Recognition:"` prompt. At ~0.9B parameters it runs at ~180 tokens/sec on a 12 GB GPU (~3–8s/page), achieves **99.5%–100%** literal word accuracy on spine-split pages, and almost never drops lines.
- **`qwen3-vl:8b`:** Runs with an expanded **16K context window** (`num_ctx: 16384`, `num_predict: 8192`) so high-res vision tokens plus its internal reasoning fit comfortably. Better at preserving `*italics*` and ignoring margin slivers, at the cost of much slower runtime (~70–130s/page).
- Duplicate front covers are skipped during OCR (only the first cover is read as a metadata hint). Every completed page is written immediately to `ocr_cache_<model>.json`.

### Stage 3: Mid-Sequence Covers, OpenCV Multi-Cover Fusion, Deduplication & Metadata

1. **Mid-Sequence Cover Catcher:** To catch duplicate covers or stray back covers anywhere in the middle of a batch without running `qwen3-vl:8b` on hundreds of pages, eBookwright only screens single pages that weren't already checked as bookends AND have **<500 OCR characters** (or cover keywords like `U.S. $`, `ISBN`, `Cover printed in`), while skipping chapter starts, Tables of Contents, and copyright pages.
2. **OpenCV + NumPy Cover Generation & Multi-Cover Fusion (`--merge-covers`):**
   When one or more `front_cover` photos are found and OpenCV + NumPy are installed:
   - **Perspective Rectification (`crop_book_rect_cv`):** Uses OpenCV `GrabCut` (seeded from outer border background + central foreground) and `minAreaRect` + `getPerspectiveTransform` to cleanly isolate the rectangular book cover and remove desks, keyboards, and countertops.
   - **Automatic Best-Reference Scoring (`score_cover_cv`):** Ranks all cropped cover candidates by `megapixels^1.1 × Laplacian_sharpness^0.5 × portrait_bonus × glare_penalty`, picking the sharpest, highest-resolution, upright shot as the base reference.
   - **SIFT + RANSAC Alignment:** If 2+ front-cover photos exist, extracts up to 4,000 SIFT keypoints per image, filters matches with Lowe's ratio test (`0.72`), and fits a perspective homography via RANSAC (`>= 30` inliers required). This accurately aligns retakes even if rotated 90°, scaled differently, or shot on a completely different table.
   - **LAB Color Normalization:** Matches each warped cover's median and interquartile range in CIELAB space (excluding blown-out glare pixels) to the reference so warm desk light and cool overhead light blend seamlessly.
   - **Alignment-Gated Denoising & Glare Suppression:**
     - Pixels where aligned shots agree tightly (`<14` LAB luminance diff) are weighted-averaged with the reference to reduce sensor grain—while disagreeing pixels (e.g., from slight paperback curl) fall back to the reference to guarantee **zero ghosting**.
     - Bright specular glare patches on the reference (`L > 160` and noticeably brighter than another aligned shot) are smoothly patched with the **darkest aligned cover pixel** using a Gaussian-feathered blend mask.
3. **Retake Deduplication (`deduplicate_pages`):** Compares each text page against the previous 4 kept pages using `difflib.SequenceMatcher` and extracted running page numbers. If text similarity exceeds 62% (or >35% with an identical printed page number), eBookwright keeps whichever transcription is longer—automatically discarding cut-off first takes in favor of fuller retakes.
4. **Automatic Metadata Inference (`infer_metadata`):** If `--title` or `--author` are omitted, feeds the first front-matter/cover pages to `llama3.1` to extract clean JSON `{"title", "author"}`, with a regex fallback (`Copyright © YYYY by ...`, `By ...`).

### Stage 4: TOC-Aware Deterministic Cleanup, Cross-Page Sliver Filtering & Surgical `llama3.1` Hyphen Cleanup

Rather than asking an 8B LLM to rewrite all 400 words of every page from scratch (which is slow and risks dropped periods, dropped quotes, word hallucinations, or conversational chatter), eBookwright keeps `glm-ocr`'s untouched punctuation and prose and cleans in three surgical steps:

1. **TOC-Aware Deterministic Cleanup (`heuristic_cleanup` + `preserve_chapter_subtitles`):**
   - Strips standalone page numbers, running book-title headers, numbered all-caps headers, and **unnumbered all-caps running chapter headers** matched against the parsed Table of Contents and chapter subtitles—while strictly protecting any subtitle directly beneath `CHAPTER N` (even if it matches the book title).
   - Rejoins explicit end-of-line hyphens (`-\n`).
2. **Cross-Page Margin Sliver Filter (`strip_cross_page_slivers`):**
   - As a backup net to image-level sliver cropping, compares trailing blocks on Page *N* against Page *N+1* (and leading blocks against Page *N−1*) to drop truncated neighbor-page fragments deterministically.
3. **Book-Corpus + Conservative Surgical `llama3.1` Hyphen Cleanup (`surgical_hyphen_cleanup`):**
   - Scans the entire book to use the author's own spelling as ground truth:
     - **Auto-join:** If a hyphenated token's joined form (e.g., `bugproof`, `Gummidgy`) already appears unhyphenated elsewhere in the book, join it deterministically.
     - **Auto-keep:** If a hyphenated token appears 2+ times across the book (e.g., `twenty-four`, `Speaker-To-Animals`, `Khazad-dûm`), keep its hyphen deterministically.
     - **Conservative `llama3.1` JSON check (when `--cleanup` is enabled):** Only the remaining single-occurrence ambiguous hyphenated words (with brief surrounding context) are sent in batches of 25 via Ollama's Structured JSON Output (`HYPHEN_DECISION_SCHEMA`, cached in `hyphen_cache_*.json`), joining only obvious mid-word line-wrap breaks (`extermi-nation`, `Gum-midgy`) and keeping genuine compounds.
   - **Hard safety invariant:** Python *only* removes hyphens on verified tokens—making dropped periods, dropped quotation marks, word hallucinations, and LLM chatter mathematically impossible while running **~30× faster** (~30–60 seconds for a 340-page book instead of ~40 minutes).

### Stage 5: Missing-Chapter Recovery, Ad Filtering, Stitching & EPUB 3 Packaging

1. **Printed Table of Contents Parsing (`parse_printed_toc`):** Parses any front-matter `TABLE OF CONTENTS` (including wrapped multi-line titles) into `{chapter_num: (title, page_num)}` to cross-check subtitles and assist chapter recovery.
2. **Trailing Publisher Ad Removal (`strip_trailing_publisher_ads`):** Scans backward from the end of the book (past trailing covers) and strips paperback mail-order coupon/advertisement pages matching ≥2 unmistakable signatures (`Available at your bookstore`, `MAIL SALES`, `Send check or money order`, `Allow at least N weeks for delivery`, `use this coupon`, `postage and handling`, `C.O.D.`, `Zip Code`).
3. **Missing-Chapter Gap Recovery (`recover_missing_chapters`):** Small OCR models occasionally skip a floating centered `CHAPTER N` heading sitting above a large blank top margin. eBookwright inspects the numbered chapters found; if it spots a numerical gap (e.g., `Chapter 15` followed directly by `Chapter 17`), it prioritizes short chapter-opening pages (<1,650 chars) or printed-TOC page matches in that span, crops just the **top 42%** of each candidate image, and re-runs fast OCR (`top_crop_cache_*.json`) to recover the dropped chapter heading and subtitle.
4. **Chapter Splitting & Cross-Page Stitching (`split_into_chapters`, `stitch_paragraphs`):**
   - Scans every block on every page so chapter starts on unsplit spreads still split cleanly.
   - Keeps pre-Chapter-1 blurbs in front matter rather than generating a bogus extra Chapter 1.
   - Joins sentences and hyphenated words broken across page turns when the previous page ends without terminal punctuation and the next starts lowercase.
5. **Typography & Validated EPUB 3 Output (`build_epub`):**
   - Converts straight quotes to typographic curly quotes (`“ ”`, `‘ ’`), `--` to em-dashes (`—`), `*italics*` to `<em>`, and `* * *` to centered scene breaks, while safely XML-escaping `<`, `>`, `&`.
   - Packages a standard EPUB 3 + EPUB 2 NCX archive (`mimetype` uncompressed first, `META-INF/container.xml`, `OEBPS/content.opf`, `toc.xhtml`, `toc.ncx`, `style.css`, `cover.jpg`/`cover.xhtml`, chapters, and embedded figures) and validates every internal XML/XHTML file with `xml.etree.ElementTree`.

---

## Real-World Scanning Problems & How eBookwright Solves Them

Photographing a physical paperback with a phone is messy. Below are real failure modes encountered while digitizing a 340-page mass-market paperback—and the exact mechanisms eBookwright uses to overcome each one.

### 1. Peeking Adjacent-Page Margin Slivers

**The problem:** When photographing one page at a time, 15%–25% of the neighboring page across the spine almost always sneaks into the edge of the frame. Dedicated OCR models like `glm-ocr` faithfully read those cut-off edges, injecting garbled fragments like `"But it found a tr"`, `"To explore w"`, or `"Happy two h"` into the middle of the page's prose.

![Adjacent-page margin sliver cropped before OCR](docs/images/margin_sliver_crop.jpg)

**How eBookwright solves it (two-layer defense):**
1. **Image-level pre-OCR cropping (`trim_adjacent_page_sliver`):** Before OCR ever runs, eBookwright computes the **vertical text-stroke density** across the outer left (10%–34%) and right (66%–92%) bands of single-page photos. When it sees text strokes separated by a sharp zero-stroke spine gutter (as at `87%` above), it trims off the peeking neighbor page cleanly while leaving clean single-page photos untouched.
2. **Cross-page text sliver safety net (`strip_cross_page_slivers`):** If any stray edge fragment still slips past image cropping (for instance, inside a spread's 2.2% spine overlap), eBookwright compares short trailing blocks on Page *N* against Page *N+1* (and leading blocks against Page *N−1*) and deterministically drops any truncated fragment whose prefixes/suffixes match the adjacent page.

---

### 2. Off-Center Two-Page Spreads, Thumbs & Uneven Lighting

**The problem:** Holding a paperback open flat with one hand shifts the book spine far away from the image midpoint (often to 57%–63%). A naive 50% split slices straight through printed text, while a simple brightness-valley detector gets fooled by shadows, desk lamps, or a thumb holding the margin.

![Off-center two-page spread split via vertical text-stroke density](docs/images/offcenter_spine_split.jpg)

**How eBookwright solves it:**
- **Sideways auto-rotation (`detect_sideways`):** Phone photos taken flat over a desk are rotated 90° CCW first using directional-squash line periodicity.
- **Text-stroke density spine detection (`find_spine_x`):** Instead of looking at raw brightness, eBookwright measures high-frequency vertical pixel transitions (`|px[x, y] - px[x, y-3]| > 25`). Smooth thumbs, desks, and shadows contribute near-zero vertical strokes, whereas the two printed pages form two dense plateaus separated by a razor-sharp valley right at the spine crease (`60%` above).
- **2.2% safety overlap:** Each half is sliced with a small overlap across the crease so slight book curvature never clips letters near the inner margin.

---

### 3. Glossy Cover Glare, Crooked Angles & Cluttered Desks

**The problem:** Glossy paperback covers reflect overhead lights, and handheld photos often include desks, keyboards, or countertops—and you might snap extra cover retakes at both the beginning and end of a session at different orientations.

![Three handheld cover photos fused via OpenCV GrabCut and SIFT/RANSAC](docs/images/multi_cover_fusion.jpg)

**How eBookwright solves it:**
1. **4-class cover triage (`qwen3-vl:8b`):** Distinguishes `front_cover`, `back_cover`, `title_page`, and `text_page` on the bookends (plus any low-text mid-sequence candidates), so back covers never leak blurbs/barcodes into the last chapter and interior title pages aren't mistaken for covers.
2. **OpenCV perspective extraction (`crop_book_rect_cv`):** Uses `GrabCut` + `minAreaRect` + `getPerspectiveTransform` to isolate and deskew the rectangular cover from the background.
3. **SIFT + RANSAC alignment & glare suppression (`fuse_covers_cv`):** Ranks covers by sharpness/resolution/glare, warps all retakes onto the best reference (even sideways shots from the end of the session), matches color in CIELAB space, averages tightly agreeing pixels to reduce noise with zero ghosting, and patches blown-out specular glare spots using darker aligned shots.

---

### 4. Dropped Chapter Headings Above Large Whitespace

**The problem:** Mass-market paperbacks often print `CHAPTER 16 / The Map Room` centered in the upper third of the page above generous blank whitespace. Compact vision-OCR models occasionally skip straight down to the body paragraph, silently merging Chapter 16 into Chapter 15.

![Missing chapter 16 heading recovered via top-42% crop re-OCR](docs/images/missing_chapter_top_crop.jpg)

**How eBookwright solves it (`recover_missing_chapters`):**
- After OCR, eBookwright checks the sequence of detected chapter numbers (cross-referenced against any parsed printed `TABLE OF CONTENTS`).
- Whenever it detects a numerical gap (e.g., Chapter 15 followed directly by Chapter 17), it prioritizes short chapter-opening pages (<1,650 chars) or TOC page-number matches in that span and re-OCRs just the **top 42%** of each candidate image—where the heading dominates the frame and `glm-ocr` reads `CHAPTER 16 / The Map Room` reliably.

---

### 5. Avoiding Missing Periods, Hallucinations & LLM Chatter

**The problem:** Sending full 400-word OCR pages to a local 8B LLM (`llama3.1`) to "clean up" introduces subtle but painful reading defects:
- **Dropped punctuation:** The LLM occasionally drops periods or quotation marks across long paragraphs (in testing, dropping >50% of periods on 12 pages and >50% of quotes on 20 pages).
- **Word hallucinations & chatter:** Small models sometimes alter sci-fi/fantasy terms (`kzinti` → `kzin-ti`, `That` → `Na`) or prepend conversational notes (`"Here is the cleaned page text:"`, `"Note: I removed the running header."`).

**How eBookwright solves it (Book-Corpus + Surgical Hyphen Cleanup):**
Instead of rewriting whole pages, eBookwright keeps `glm-ocr`'s untouched punctuation and prose and cleans hyphenated words through a **4-tier surgical pipeline** (`surgical_hyphen_cleanup`):

| Tier | Rule | Example | Outcome |
|---|---|---|---|
| **1. Corpus auto-join** | Joined word appears unhyphenated elsewhere in the same book | `bug-proof` (book also has `bugproof`) | **Auto-join** → `bugproof` |
| **2. Corpus auto-keep** | Hyphenated form repeats 2+ times across the book | `twenty-four`, `Speaker-To-Animals` | **Auto-keep** |
| **3. Compound & stutter guard** | Stutters (`Ye-es`, `N-no`), known compound prefixes/suffixes (`cold-blooded`, `self-conscious`), or both halves appear independently ≥2 times in the book | `cold-blooded`, `two-hundred`, `Ye-es` | **Auto-keep** |
| **4. Conservative `llama3.1` JSON** | Only remaining 1-off syllable-split candidates (~40 words/book) sent in batches of 25 via Structured JSON Schema | `con-tagious`, `thick-ening`, `Gum-midgy` | **Join** syllable breaks, **keep** compounds |

Because Python *only* removes hyphens on verified tokens, **dropped periods, dropped quotes, word hallucinations, and LLM chatter are mathematically impossible**, and the entire book's cleanup pass completes in **~10–30 seconds** instead of 40+ minutes.

### 6. Unnumbered Running Headers & Single-Newline Dialogue

- **TOC-aware header stripping:** Mass-market paperbacks alternate the book title (`RINGWORLD`) and chapter title (`AND HIS MOTLEY CREW`) at the top of pages—sometimes without a page number when the corner is curved or shadowed. eBookwright cross-references the parsed printed Table of Contents and detected chapter subtitles to strip unnumbered all-caps running headers while strictly preserving real subtitles directly beneath `CHAPTER N`.
- **Single-newline dialogue preservation:** When OCR outputs rapid back-and-forth dialogue separated by single line breaks (`\n`) rather than blank lines (`\n\n`), `split_into_chapters` detects quoted speaker turns (`"..."\n"..."` and short quoted utterances) so dialogue stays cleanly split into separate paragraphs instead of collapsing into a wall of text.

---

## Usage Examples

```bash
python3 ebookwright.py <input_dir> [options]
```

**1. Recommended default (fast, full cleanup, auto title/author/covers/splitting):**
```bash
python3 ebookwright.py ./book_photos
```

**2. Explicit title, author, and output filename:**
```bash
python3 ebookwright.py ./book_photos \
  --title "My Book Title" \
  --author "Author Name" \
  -o ./my_book.epub
```

**3. Italic-aware OCR with `qwen3-vl:8b` (best for shorter books or heavy italics):**
```bash
python3 ebookwright.py ./book_photos \
  --ocr-model qwen3-vl:8b \
  --cleanup \
  --split-spreads auto
```

**4. Fast draft without `llama3.1` cleanup (deterministic regex cleanup only):**
```bash
python3 ebookwright.py ./book_photos \
  --ocr-model glm-ocr \
  --no-cleanup \
  -o fast_draft.epub
```

**5. Books with heavy diacritics (Tolkien / Elvish / Old English / multilingual):**
```bash
python3 ebookwright.py ./book_photos \
  --ocr-model glm-ocr \
  --cleanup \
  --diacritics \
  --max-image-size 2400
```

**6. Pick the single sharpest cover without OpenCV multi-cover merging:**
```bash
python3 ebookwright.py ./book_photos --no-merge-covers
```

---

## Choosing the Right Parameters

### `--ocr-model`: `glm-ocr` vs. `qwen3-vl:8b`

| Criterion | `glm-ocr` *(default)* | `qwen3-vl:8b` |
|---|---|---|
| **Speed (12 GB GPU, e.g., RX 6700 XT)** | **~3–12s / page** (~180 tok/s) — full 350-page book OCR in ~30–60 min | **~70–130s / page** (~53 tok/s, due to internal reasoning) — best for shorter books |
| **Literal text accuracy** | **99.5%–100%** on spine-split pages; almost never drops lines | **98%–100%** on flat single pages; occasionally drops a line on tilted spreads |
| **Italics (`*word*`)** | Plain text only (no italics) | Partially preserved on clear single pages |
| **Margin slivers** | Reads stray text from adjacent pages (stripped by `--cleanup`) | Naturally ignores most margin slivers |
| **Best for** | **Whole-book digitization**, fast turnaround, highest literal accuracy | Short works or pages where preserving italics matters most |

### `--cleanup` vs. `--no-cleanup` (`llama3.1`)

- **Use `--cleanup` *(default)*:** Strongly recommended with `glm-ocr`. Runs deterministic TOC-aware running-header stripping, cross-page margin-sliver filtering, book-corpus hyphen resolution, and a fast (~10–30s total) surgical `llama3.1` JSON pass on remaining 1-off syllable-split candidates (`con-tagious`, `thick-ening`, `Gum-midgy`)—without ever rewriting full pages or risking dropped periods/quotes.
- **Use `--no-cleanup`:** Skips the `llama3.1` surgical hyphen pass while still running deterministic header/sliver/book-corpus cleanup—ideal if you don't have `llama3.1` installed or want an instant draft.

### `--split-spreads`: `auto` | `always` | `never`

- **`auto` *(default)*:** Automatically splits landscape two-page spreads along the spine while leaving single pages (covers, title pages, copyright pages, single-page chapters) untouched.
- **`always`:** Forces every non-cover image to split into Left + Right halves.
- **`never`:** Disables splitting completely (use when every photo is already a single page).

### `--rotate`: `auto` | `0` | `90` | `180` | `270`

- **`auto` *(default)*:** Automatically rotates sideways text photos 90° counter-clockwise.
- **`0` / `90` / `180` / `270`:** Overrides auto-detection if your entire batch was shot at one fixed angle (degrees counter-clockwise).

### `--title`, `--author`, `--cover`, `--cover-detector`, `--merge-covers`

- **`--title` / `--author`:** Optional; auto-inferred from front matter if omitted. Pass them explicitly if your scan starts mid-book or you want specific capitalization.
- **`--cover-detector`:** Defaults to `qwen3-vl:8b` (auto-falls back to `heuristic` if not pulled).
- **`--merge-covers` / `--no-merge-covers`:** Defaults to `--merge-covers` (OpenCV SIFT alignment + glare suppression across all detected front covers). Pass `--no-merge-covers` to use only the single highest-scoring cropped cover, `--cover path/to/img.jpg` to force a specific file, or `--no-cover` to omit the cover.

---

## Photography Tips for Best Results

- **Lighting:** Even, diffuse lighting beats a single bright lamp directly overhead (less glossy cover glare and fewer deep spine shadows).
- **Flatness & focus:** Hold the book reasonably flat and keep text sharp—tiny accents (`é` vs. `ë` vs. `ê`) are only a few pixels wide on mass-market paperbacks.
- **Keep margins clean:** Avoid letting thumbs cover text (holding the outer paper margin is fine—the spine splitter ignores hands on the edge).
- **Retakes:** If a photo is blurred or cut off at the bottom, just take another shot immediately. Don't worry about deleting the bad take; eBookwright's deduplicator keeps the fuller version automatically.

---

## Diacritics & Special Characters (Tolkien, Elvish, Multilingual Books)

For books with accented Latin characters (`á, é, í, ó, ú, ä, ë, ö, â, ê, î, ô, û, ā, ē, ī, ō, ū`) or Old English letters (`þ, ð, æ`):

1. Pass **`--diacritics`** and raise **`--max-image-size 2400`** so small diacritical marks aren't softened by downscaling and `llama3.1` never normalizes fictional/foreign spellings to ASCII (*Fëanor*, *Khazad-dûm*, *Lórien*, *Aulë*).
2. Shoot in crisp focus with even lighting—image sharpness has the biggest impact on distinguishing `é`, `ê`, and `ë`.

---

## Maps, Runes (Dwarvish / Elvish Script), and Illustrations

- **Full-page maps, plates, and illustrations:** Include `_map`, `_fig`, `_illus`, or `_plate` in the filename (e.g., `20261206_234500_middle_earth_map.jpg`). eBookwright skips OCR on that file and embeds it directly as a full-page `<figure>` at that exact spot in the EPUB.
- **Inline graphics mixed with text on the same page** (e.g., a 2-line Dwarvish Cirth rune inscription or the One Ring Tengwar verse mid-paragraph):
  - Neither local nor cloud OCR can convert Tengwar/Cirth into portable e-reader text (Tengwar isn't in standard Unicode, so e-readers can't render it without embedded custom fonts—official e-books embed cropped images instead).
  - eBookwright does not yet run a separate figure-bounding-box layout detector to auto-clip mid-page drawings.
  - **Workaround:** Crop any inline rune inscription or small diagram into its own image file named with `_fig` placed right after the page where it appears (e.g., `..._a_fig.jpg`), and eBookwright will embed it cleanly in reading order.

---

## Hardware & Performance Notes

- **GPU strongly recommended:** Ollama runs automatically on NVIDIA (CUDA), Apple Silicon (Metal), and AMD (ROCm / Vulkan).
  - *AMD Linux tip:* On some RDNA2 GPUs (e.g., RX 6700 XT / Navi 22), if Ollama falls back to CPU, setting `HSA_OVERRIDE_GFX_VERSION=10.3.0` for ROCm or enabling Ollama's Vulkan backend restores full GPU speed.
- **Typical throughput (AMD RX 6700 XT, 12 GB VRAM):**
  - `glm-ocr`: ~175–190 tok/s (~3–12s per page)
  - Surgical `llama3.1` hyphen pass: ~10–30s for an entire 340-page novel (only ~30–50 ambiguous 1-off tokens queried in 2 JSON batches)
  - `qwen3-vl:8b` cover classification (384px thumbnail): ~3–6s per bookend image
  - Full 340-page novel (`glm-ocr` + surgical `llama3.1` + 3-cover OpenCV fusion): **~30–50 minutes** end-to-end; subsequent rebuilds from `.ebookwright_cache/` take **<1 minute**.

---

## All CLI Options

```
positional arguments:
  input_dir             Directory containing photographed book pages (sorted by filename).

options:
  --ocr-model {glm-ocr,qwen3-vl:8b}
                        Local Ollama vision model for OCR (default: glm-ocr).
  --cleanup, --no-cleanup
                        Run a post-OCR cleanup pass with llama3.1 (default: --cleanup).
  --cleanup-model MODEL Ollama text model for cleanup & metadata inference (default: llama3.1).
  --split-spreads {auto,always,never}
                        Split two-page spreads along the book spine (default: auto).
  --rotate {auto,0,90,180,270}
                        Rotate pages counter-clockwise before OCR/splitting (default: auto).
  --title TITLE         Book title (auto-detected from front matter if omitted).
  --author AUTHOR       Author name (auto-detected from front matter if omitted).
  --cover PATH          Explicit cover image file path.
  --no-cover            Do not embed a cover image.
  --cover-detector MODE Cover/back-cover classifier: 'qwen3-vl:8b' (default, auto-fallback) or 'heuristic'.
  --merge-covers, --no-merge-covers
                        Align & fuse multiple front-cover photos via OpenCV+NumPy (default: --merge-covers).
  -o, --output PATH     Output .epub file path.
  --work-dir PATH       Cache directory for prepared images & OCR JSON (default: <input_dir>/.ebookwright_cache).
  --max-image-size INT  Max pixel dimension before OCR (default: 1800; try 2400 for diacritics/tiny print).
  --diacritics          Reinforce strict preservation of accented/special characters.
  --max-pages INT       Limit processing to the first N source images.
  --ollama-url URL      Ollama server URL (default: http://localhost:11434).
```

---

## Running Tests

`test_ebookwright.py` includes **28 unit and integration tests** backed by 14 self-contained fixture photographs in `test_data/` (preserving original `YYYYMMDD_HHMMSSmmm` timestamp prefixes with descriptive suffixes for each edge case):

- **25 fast offline tests (~8 seconds, CPU-only, no Ollama required):** single-page margin-sliver cropping, cross-page text sliver stripping, book-corpus + surgical conservative `llama3.1` hyphen cleanup, TOC-aware unnumbered running-header stripping, single-newline dialogue preservation, dropped-period/quote rejection, smart quotes & XML escaping, structured JSON cleanup & `"notes"` discarding, source-grounded LLM chatter stripping, collapsed-paragraph rejection, `Title-AuthorLastname,AuthorFirstname.epub` naming, cross-page paragraph stitching, cut-off retake deduplication, mid-page chapter splitting & front-matter blurb handling, chapter subtitle restoration, wrapped TOC parsing, trailing publisher-ad filtering, `_map`/`_fig` tags, cover heuristic fallback, sideways orientation detection, 9-photo off-center spine splitting, and **3-cover OpenCV SIFT homography + glare fusion**.
- **3 live Ollama tests (skipped automatically if Ollama isn't running):** 4-class `qwen3-vl:8b` front/back cover classification, top-crop missing-chapter recovery, and full end-to-end EPUB build + cache resume.

```bash
# Run all 28 tests (requires running Ollama with glm-ocr, qwen3-vl:8b, llama3.1)
python3 -m unittest -v test_ebookwright.py

# Run the 25 fast offline unit tests only (~8 seconds)
EBOOKWRIGHT_SKIP_OLLAMA=1 python3 -m unittest -v test_ebookwright.py
```

---

## Docker & CI/CD

### Build & Run Locally with Docker
If you prefer not to install OpenCV/NumPy into your host Python environment:

```bash
docker build -t ebookwright:local .

# Run the 25 practical offline unit tests inside the container
docker run --rm -e EBOOKWRIGHT_SKIP_OLLAMA=1 ebookwright:local \
  python3 -m unittest -v test_ebookwright.py

# Convert a local folder of book photos using Ollama running on the host
docker run --rm --add-host=host.docker.internal:host-gateway \
  -v /path/to/book_photos:/data \
  -v /path/to/output:/out \
  ebookwright:local \
  python3 ebookwright.py /data -o /out/book.epub \
  --ollama-url http://host.docker.internal:11434
```

### GitHub Actions Pipeline
`.github/workflows/ci.yml` automatically runs on pull requests from **`dev` → `main`**:
1. Builds the Docker image with BuildKit and GitHub Actions layer caching (`cache-from: type=gha`).
2. Smoke-tests `python3 ebookwright.py --help` inside the container.
3. Runs the 25 practical offline unit tests (`EBOOKWRIGHT_SKIP_OLLAMA=1`) inside the container (skipping the 3 live-Ollama GPU tests cleanly).
