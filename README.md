# eBookwright (`ebookwright.py`)

Convert photos of physical book pages into a clean, validated **EPUB 3** (with EPUB 2 NCX compatibility) using 100% local Ollama vision and language models—no cloud APIs or per-page fees required.

## Features

- **Local Vision OCR:** Choose between `glm-ocr` (blazingly fast, ~3–6s/page on a mid-range GPU) and `qwen3-vl:8b` (larger multimodal model with italic/layout awareness).
- **Automatic Orientation & Spine Splitting:** Detects sideways text photos automatically, finds the dark book-spine crease on two-page spreads, and slices them cleanly into left and right single pages before OCR.
- **Duplicate / Retake Handling:** Automatically detects cut-off retakes or accidental duplicate photos and keeps the fuller transcription.
- **Automatic Metadata Detection:** If `--title` and/or `--author` are omitted, infers them from the photographed cover, title page, and copyright page.
- **Optional `llama3.1` Cleanup Pass:** Rejoins line-break hyphenation (`Gum-midgy` → `Gummidgy`), removes stray margin slivers from adjacent pages, and strips running page headers/numbers without altering the author's prose.
- **Resumable Processing:** Intermediate crops and per-page OCR/cleanup outputs are cached in `.ebookwright_cache/` so long 300+ page scans can be interrupted and resumed without re-running completed pages.
- **Full-Page Maps & Illustrations:** Any image whose filename contains `_map`, `_fig`, `_illus`, or `_plate` is embedded directly as a full-page graphic at its exact reading-order position instead of being OCR'd.

---

## Prerequisites

1. **Python 3.9+**, **Pillow**, and (for multi-cover perspective alignment & glare-removal fusion) **NumPy** + **OpenCV**:
   ```bash
   pip install -r requirements.txt
   ```
   *(If `opencv-python-headless` isn't installed, `ebookwright.py` still works and falls back to Pillow border cropping.)*
2. **Ollama** installed and running (`ollama serve`, usually running as a background service on `http://localhost:11434`).
3. **Pull the models you plan to use:**
   ```bash
   ollama pull glm-ocr        # Fast dedicated OCR model (~1.8 GB)
   ollama pull llama3.1       # Recommended for --cleanup and auto title/author (~4.9 GB)
   ollama pull qwen3-vl:8b    # Optional: larger VLM with italic & complex layout support (~6.2 GB)
   ```

---

## Usage

```bash
python3 ebookwright.py <input_dir> [options]
```

### Quick Examples

**1. Fast whole-book scan (recommended default)**
Uses `glm-ocr` + auto spine-splitting + `llama3.1` cleanup + auto-detected title & author:
```bash
python3 ebookwright.py ./book_photos
```

**2. Specify title, author, and output path explicitly**
```bash
python3 ebookwright.py ./book_photos \
  --title "My Book Title" \
  --author "Author Name" \
  -o ./my_book.epub
```

**3. Use `qwen3-vl:8b` (best when italics or complex layouts matter)**
```bash
python3 ebookwright.py ./book_photos \
  --ocr-model qwen3-vl:8b \
  --cleanup \
  --split-spreads auto
```

**4. Maximum speed, raw OCR with deterministic heuristic cleanup (skip `llama3.1`)**
```bash
python3 ebookwright.py ./book_photos \
  --ocr-model glm-ocr \
  --no-cleanup \
  -o fast_draft.epub
```

**5. Tolkien / fantasy / multilingual books with heavy diacritics**
Uses higher image resolution (`2400px`) and strict diacritic preservation:
```bash
python3 ebookwright.py ./book_photos \
  --ocr-model glm-ocr \
  --cleanup \
  --diacritics \
  --max-image-size 2400
```

**6. Quick test on just the first 10 photos before running a full book**
```bash
python3 ebookwright.py ./book_photos --max-pages 10 -o sample.epub
```

---

## Choosing the Right Parameters

### `--ocr-model`: `glm-ocr` vs `qwen3-vl:8b`

| Criterion | `glm-ocr` *(default)* | `qwen3-vl:8b` |
|---|---|---|
| **Speed (RX 6700 XT / 12 GB GPU)** | **~3–8 sec / page** (~180 tok/s) — a 350-page book takes ~20–30 min | **~70–130 sec / page** (~53 tok/s, due to internal reasoning) — best for shorter books/chapters |
| **Literal text accuracy** | **99.5%–100%** on spine-split pages; almost never drops lines | **98%–100%** on flat single pages; occasionally drops a line on heavily curved/tilted spreads |
| **Italics (`*word*`)** | Not preserved (outputs plain text) | Partially preserved on clear single pages |
| **Margin slivers** | Faithfully OCRs stray text peeking in from adjacent pages (fixed by `--cleanup`) | Naturally ignores most margin slivers |
| **Best for** | **Whole-book digitization**, fast turnaround, highest literal fidelity | Short works, heavily formatted front matter, or pages where italics matter |

### `--cleanup` vs `--no-cleanup` (`llama3.1`)

- **Use `--cleanup` *(default)* when:**
  - Using `glm-ocr` (highly recommended!). `glm-ocr` leaves line-break hyphens intact (`Gum-midgy`, `bug-proof`) and reads tiny slivers of the neighboring page margin; `llama3.1` cleanly rejoins broken words and strips margin noise while preserving the author's exact prose.
  - Your photos have running headers or stray page numbers that vary across chapters.
- **Use `--no-cleanup` when:**
  - You want the absolute fastest run (~2× faster overall) and don't mind occasional line-break hyphens.
  - You want 100% raw OCR output untouched by a second language model (for example, to proofread manually in Sigil or Calibre).
  - Note: Even with `--no-cleanup`, `ebookwright.py` still runs a fast deterministic Python pass to strip obvious page numbers, running headers, and simple line-break hyphens.

### `--split-spreads`: `auto` | `always` | `never`

- **`auto` *(default)*:** Rotates sideways pages upright, detects landscape spreads with a dark spine crease, and splits them cleanly down the gutter. Single-page photos (like Chapter 1 or Title/Copyright pages) are left intact.
- **`always`:** Forces every non-cover image to split into Left + Right pages (useful if every photo in your folder is a two-page spread and lighting is very flat with minimal spine shadow).
- **`never`:** Disables splitting completely (use if all photos are single pages, or if you want to feed unsplit spreads directly to `glm-ocr`).

### `--rotate`: `auto` | `0` | `90` | `180` | `270`

- **`auto` *(default)*:** Uses directional line-periodicity analysis to detect sideways text and rotate 90° counter-clockwise automatically.
- **`0` / `90` / `180` / `270`:** Overrides auto-detection if your entire batch was photographed at one fixed angle (degrees counter-clockwise).

### `--title` and `--author`

- **Optional.** If omitted, `ebookwright.py` reads the first several pages (cover, title page, copyright page) and uses `llama3.1` (with a regex fallback) to infer the title and author automatically.
- Pass `--title` and `--author` explicitly if your scan starts mid-book (no title/copyright page) or you want exact formatting (e.g., `"The Lord of the Rings"` instead of `"THE LORD OF THE RINGS"`).

---

## Diacritics & Special Characters (Tolkien, Elvish, Multilingual Books)

If you are scanning Tolkien (*The Silmarillion*, *The Lord of the Rings*, *Unfinished Tales*) or non-English literature containing accented Latin characters (`á, é, í, ó, ú, ä, ë, ö, â, ê, î, ô, û, ā, ē, ī, ō, ū`) or Old English letters (`þ, ð, æ`):

1. **Use `--diacritics` and raise `--max-image-size 2400`:**
   - On paperback print, an acute accent (`é`), circumflex (`ê`), and diaeresis (`ë`) can differ by only 2–3 pixels. Keeping higher resolution (`2400` instead of `1800`) preserves those marks cleanly before OCR.
   - `--diacritics` instructs both `qwen3-vl:8b` and the `llama3.1` cleanup pass to preserve every accent and fictional spelling verbatim (e.g., *Fëanor*, *Eärendil*, *Khazad-dûm*, *Lórien*, *Aulë*) rather than "correcting" them to plain ASCII.
2. **Photo quality matters most for diacritics:**
   - Shoot in bright, even lighting with crisp focus, and keep pages as flat as possible.
3. **Model tradeoff:**
   - `glm-ocr` reads crisp diacritics reliably at high resolution (`--max-image-size 2400`).
   - `qwen3-vl:8b` also leverages its pretraining knowledge of well-known names (like Tolkien's), which helps when a paperback accent mark is slightly faint or smudged—at the cost of much slower runtime.

---

## Maps, Runes (Dwarvish / Cirth, Elvish / Tengwar), and Illustrations

### What `ebookwright.py` handles automatically today
- **Full-page maps, diagrams, and illustrations:** If you include `_map`, `_fig`, `_illus`, or `_plate` in the filename (for example, `PXL_20261206_234500_map.jpg` or `012_middle_earth_fig.jpg`), `ebookwright.py` skips OCR on that file and embeds it directly as a full-page `<figure>` image at that exact spot in the EPUB.
- **Book covers & back covers (multi-cover fusion):** `ebookwright.py` classifies bookend photos (first 3 & last 3) plus any low-text mid-sequence pages (`< 500` chars) with **`qwen3-vl:8b`** into 4 classes (`front_cover`, `back_cover`, `title_page`, `text_page`). Back covers are automatically excluded from story prose. When multiple front-cover photos exist (e.g., retakes at the start and end of a scan) and `--merge-covers` is enabled *(default)*, `ebookwright.py` uses **OpenCV + NumPy**:
  1. Perspective-crops every cover via GrabCut + minimum-area rectangle fitting.
  2. Picks the sharpest, largest-in-frame, least-glare cover as the reference.
  3. Aligns all duplicate front-cover photos onto the reference via SIFT + RANSAC homography (even if rotated 90° or shot on a different surface), matches color/exposure in LAB space, and applies alignment-gated denoising + glare-masked highlight suppression.
  *(Use `--no-merge-covers` to keep only the single best cropped cover, or `--cover path/to/cover.jpg` / `--no-cover` to override.)*

### What `ebookwright.py` does *not* handle automatically
- **Inline graphics mixed with text on the same page** (such as a two-line Dwarvish Cirth rune inscription, the One Ring Tengwar verse, or a small sketch embedded mid-chapter):
  - **Why OCR can't turn runes into text:** Tengwar (Elvish script) is not in standard Unicode, and Cirth/runes vary by font—even if transcribed, standard e-readers (Kindle, Kobo, Apple Books) cannot display them without custom embedded fonts. Official e-books embed them as **cropped images**.
  - **Why auto-cropping inline graphics isn't built in yet:** Pure vision-OCR models like `glm-ocr` output text, not pixel bounding boxes for illustrations. Automatically clipping a mid-page rune inscription requires an additional document layout detector (such as DocLayout-YOLO, Surya, or Marker) to detect figure bounding boxes, mask them out of the page, crop them, and insert an `<img>` tag between the surrounding paragraphs.
  - **Practical workaround today:** Crop any inline rune inscription or small map manually into its own image file named with `_fig` (ordered right after the page where it appears, e.g. `PXL_..._a_fig.jpg`), and `ebookwright.py` will embed it cleanly in the EPUB flow.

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

`test_ebookwright.py` uses self-contained fixture photos in `test_data/` (keeping original `YYYYMMDD_HHMMSSmmm` timestamp prefixes for chronological sorting, with descriptive suffixes for each edge case) and tests cover vs. warm cream paper detection, 4-class `qwen3-vl:8b` cover/back-cover classification, OpenCV 3-cover SIFT fusion, sideways orientation, off-center spine splitting, cut-off duplicate retake handling, Chapter 16 top-crop gap recovery, chapter subtitle preservation, trailing publisher-ad filtering, curly quotes, printed TOC parsing, and `_map` illustration tags:

```bash
# Run all unit + live Ollama integration tests
python3 -m unittest -v test_ebookwright.py

# Run fast unit tests only (skip live Ollama integration test)
EBOOKWRIGHT_SKIP_OLLAMA=1 python3 -m unittest -v test_ebookwright.py
```

---

## Docker & CI/CD

### Build & Test Locally with Docker
```bash
docker build -t ebookwright:local .

# Run the 15 practical offline unit tests inside the container
docker run --rm -e EBOOKWRIGHT_SKIP_OLLAMA=1 ebookwright:local \
  python3 -m unittest -v test_ebookwright.py

# Run ebookwright against a local book photo folder using host Ollama
docker run --rm --add-host=host.docker.internal:host-gateway \
  -v /path/to/book_photos:/data \
  -v /path/to/output:/out \
  ebookwright:local \
  python3 ebookwright.py /data -o /out/book.epub \
  --ollama-url http://host.docker.internal:11434
```

### GitHub Actions Pipeline
`.github/workflows/ci.yml` automatically triggers on pull requests from **`dev` → `main`**, builds the Docker image with BuildKit layer caching, smoke-tests the CLI, and runs the 15 practical offline unit tests (`EBOOKWRIGHT_SKIP_OLLAMA=1`) inside the container.


