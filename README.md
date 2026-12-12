# eBookwright

**eBookwright** turns phone photos of a physical book into a clean, readable **EPUB** ebook (compatible with Kindle, Kobo, Apple Books, Calibre, and KOReader)—running **100% locally** on your own computer.

No cloud accounts, no per-page fees, and your book photos never leave your machine.

---

## Real-World Problems eBookwright Solves

Photographing a paperback on your desk is messy: pages peek in from across the crease, your thumb shifts the spine off-center, glossy covers catch lamp glare, and small AI models love to drop punctuation or sneak chatty notes into the text. Here is how eBookwright handles each one automatically.

### 1. Peeking Neighbor Pages (Margin Slivers)

When you shoot one page at a time, a strip of the neighboring page across the spine almost always sneaks into the edge of the photo. Standard text-recognition tools faithfully read those cut-off edges, injecting garbled fragments like `"But it found a tr"` or `"Happy two h"` into the middle of your chapter.

![Adjacent-page margin sliver cropped before OCR](docs/images/margin_sliver_crop.jpg)

**How eBookwright fixes it:** Before reading the text, eBookwright measures where printed ink drops to zero along the spine crease (at `87%` above) and trims the peeking edge off automatically—while leaving clean single-page shots untouched. As a second safety net, it also compares adjacent pages after reading them and drops any remaining cut-off edge fragments that belong to the next or previous page.

---

### 2. Off-Center Two-Page Spreads & Thumbs in the Frame

Holding an open paperback flat with one hand almost always puts your **thumb or fingers in the margin of the photo**—shifting the book spine far away from the middle of the frame (often to 57%–63%) and adding bright skin tones and shadows that fool traditional brightness-based page splitters. Meanwhile, simply slicing photos down the exact 50% midpoint cuts straight through printed words.

![Off-center two-page spread split via vertical text-stroke density](docs/images/offcenter_spine_split.jpg)

**How eBookwright fixes it:** Instead of looking at brightness or paper edges, eBookwright measures where crisp printed letter strokes appear across the photo (shown in the blue graph above). Because your thumb on the margin, smooth desk surfaces, and uneven lamp shadows contain almost no fine letter strokes, eBookwright completely ignores your hand and locks onto the sharp valley right down the real book crease (`60%` above). Each half is then sliced with a small ~2% safety overlap so curved inner margins never clip letters, and the OCR ignores the thumb sitting in the blank margin.

---

### 3. Crooked Covers, Desk Clutter & Glossy Glare

Handheld cover shots usually capture your desk or countertop, might be taken at an angle or sideways, and often have bright overhead reflections on glossy paperbacks.

![Three handheld cover photos fused via OpenCV GrabCut and SIFT/RANSAC](docs/images/multi_cover_fusion.jpg)

**How eBookwright fixes it:** Snap as many cover photos as you like—even one at the beginning and an extra retake at the end of your session. eBookwright automatically finds the front cover photos, crops away the desk background, fits all four edges independently to straighten 3D camera tilt, lines all the cover shots up on top of each other, and blends them together to reduce grain and patch out shiny glare spots.

Even a slight phone tilt turns a rectangular book into a trapezoid (narrower at the top than the bottom). A standard rigid rectangle crop leaves a wedge of desk peeking into the top-left corner—whereas fitting all four edges independently pulls every corner of the book flush to the edges of the image:

![Before and after cover perspective correction: rigid rectangle vs. 4-edge trapezoid fit](docs/images/cover_perspective_comparison.jpg)

#### Optional Cover Restoration (`--enhance-cover`, off by default)
Old mass-market paperbacks often look faded, grainy, or scuffed even after glare removal. If you want a fresher look, eBookwright offers an opt-in `--enhance-cover` flag (defaulting to `none` so your original cover stays untouched unless you ask for it):
- **`--enhance-cover restore` *(fast, zero extra downloads)*:** Runs a 100% local OpenCV color/contrast/sharpness restoration (~2s on CPU)—deepening faded blacks, reviving muted inks, smoothing paper grain, and sharpening text **without ever altering a single letter or brushstroke**.
- **`--enhance-cover ai` *(100% local gentle AI via `stable-diffusion.cpp` + FLUX.2-Klein-4B)*:** Runs a conservative, conservation-focused 4-step **FLUX.2-Klein-4B** pass directly on your local GPU via Vulkan/ROCm/CUDA/Metal (~30s on an AMD RX 6700 XT) to repair torn sticker scuffs, dust specks, and creases while preserving the authentic muted vintage palette and original typography. Automatically falls back to `restore` if `sd-cli` / weights aren't installed.
- **`--enhance-cover ai+restore` *(best of both worlds)*:** Runs the conservative local AI pass first to repair physical damage authentically, then layers deterministic OpenCV sharpness and contrast restoration on top.

![Four-way 100% local cover restoration comparison: none vs. restore vs. ai vs. ai+restore](docs/images/cover_enhance_comparison.jpg)

---

### 4. Missing Chapter Headings Above Blank Space

Many paperbacks print a chapter title (`CHAPTER 16 / The Map Room`) floating above a wide empty margin at the top of the page. Fast text-recognition models occasionally skip right over that floating heading and jump straight to the first paragraph—silently merging two chapters together.

![Missing chapter 16 heading recovered via top-42% crop re-OCR](docs/images/missing_chapter_top_crop.jpg)

**How eBookwright fixes it:** After reading the book, eBookwright checks the chapter numbering (and cross-checks against the book's printed Table of Contents). Whenever it spots a missing number—like jumping from Chapter 15 straight to Chapter 17—it zooms in on just the top 42% of the likely pages in between and re-reads the header area, recovering the missing chapter cleanly.

---

### 5. Clean Prose Without Missing Periods, Hallucinations, or AI Chatter

A common pitfall when using local AI to "clean up" scanned pages is asking a language model to rewrite every page from scratch. Even good local models occasionally drop periods and quotation marks, alter unusual sci-fi/fantasy names (`kzinti` → `kzin-ti`), or slip chatty notes like `"Here is the cleaned page text:"` right into the novel.

**How eBookwright fixes it:** eBookwright keeps the original punctuation and wording untouched and only performs targeted fixes:
- **Strips page clutter automatically:** Removes printed page numbers, running headers (`RINGWORLD`, `AND HIS MOTLEY CREW`), and paperback mail-order ads at the back of the book—while protecting real chapter subtitles.
- **Keeps dialogue readable:** Preserves back-and-forth quoted dialogue as separate paragraphs instead of squashing it into a wall of text.
- **Smart hyphen cleanup (4-step check):** Instead of rewriting whole pages, eBookwright compares hyphenated words across the entire book:
  1. If the author writes the unhyphenated word elsewhere (`bugproof`, `Gummidgy`), it joins `bug-proof` / `Gum-midgy` automatically.
  2. If a hyphenated word appears 2+ times (`twenty-four`, `Speaker-To-Animals`), it keeps the hyphen automatically.
  3. Common compounds and stutters (`cold-blooded`, `self-conscious`, `Ye-es`) are kept automatically.
  4. Only the few remaining one-off guesses (~40 words across an entire 340-page novel) are sent to `llama3.1` as a quick yes/no checklist—so dropped periods, altered words, and AI chatter simply cannot happen.

---

## How We Test It (With Visual Examples)

eBookwright ships with **31 automated tests** backed by **14 real paperback photos** in [`test_data/`](test_data/). Every pull request runs the **28 fast offline tests** automatically inside Docker so fixes stay fixed.

### Visual Test Examples

#### Automatic Sideways Photo Rotation
Phones held flat over a book frequently save photos rotated 90° sideways. `test_sideways_orientation_detection_on_single_pages_and_spreads` verifies that eBookwright detects the line direction and turns sideways pages upright automatically without wasting extra AI calls.

![Sideways phone photo automatically rotated 90 degrees upright](docs/images/test_sideways_rotation.jpg)

#### Cut-Off Retake Deduplication
If your hand slips and cuts off the bottom of a page, just snap it again right after. `test_deduplicate_replaces_cutoff_retake_with_fuller_page` verifies that eBookwright spots the duplicate retake and automatically keeps the fuller, more complete page.

![Cut-off first photo automatically replaced by fuller retake](docs/images/test_cutoff_retake_dedup.jpg)

#### 4-Class Page Sorting (Front Cover vs. Back Cover vs. Title Page vs. Story)
A simple "cover or not?" check often confuses sparse interior title pages with covers—or appends the back cover's marketing blurb and barcode onto the end of the final chapter. `test_qwen_four_class_cover_and_back_cover_detection` verifies that all four page types are routed cleanly.

![Four-class page sorting test across real front cover, back cover, title page, and story page photos](docs/images/test_four_class_triage.jpg)

### What Else the Test Suite Checks

| Area | Example Real-World Bug Tested | How We Verify It |
|---|---|---|
| **Photo Prep & Splitting** | Peeking neighbor pages, sideways shots, off-center spines (57%–63%), and mixed single/spread batches | Runs on real fixture photos in `test_data/` and asserts exact trim/split boundaries without clipping clean pages |
| **Cover Cleanup** | Combining 3 different cover photos (landscape desk, portrait with glare, sideways end-of-session retake) | Verifies OpenCV aligns and blends all 3 shots cleanly into a single upright cover |
| **Punctuation & Quote Safety** | Curly quotes turning into ugly `&quot;` code, XML special characters (`<`, `>`, `&`), or an AI dropping periods/quotes | Tests HTML/XML output directly and checks that any cleanup pass dropping periods or quotes is rejected |
| **AI Chatter & Hyphens** | Chatty `"Note: ..."` lines, collapsed dialogue paragraphs, and over-joining real compounds (`cold-blooded`, `Ye-es`) | Feeds real failure snippets through cleanup and verifies only genuine line-wrap breaks (`Gum-midgy` → `Gummidgy`) are joined |
| **Book & Chapter Structure** | Wrapped multi-line Tables of Contents, unnumbered running headers, chapter titles matching the book title (`Chapter 8: Ringworld`), cross-page sentence breaks, and back-of-book mail-order coupons | Asserts clean chapter splits, preserved subtitles, stitched sentences, and stripped trailing ads |
| **Live AI Integration** *(3 tests)* | 4-class cover detection, Chapter 16 top-crop recovery, and full end-to-end EPUB build + resume from cache | Runs locally whenever Ollama is running (automatically skipped in CPU-only CI environments) |

---

## How It Works (The 5-Step Overview)

```
Book Photos ──▶ 1. Prep & Split ──▶ 2. Read Text (OCR) ──▶ 3. Covers & Retakes ──▶ 4. Clean Text ──▶ 5. Build EPUB
```

1. **Prep & Split:** Fixes camera orientation, sets aside covers and full-page illustrations, splits two-page spreads down the crease, and trims peeking neighbor-page slivers.
2. **Read Text Locally:** Uses a fast local vision-OCR model (`glm-ocr`) to transcribe every page—saving progress after each page so you can pause and resume anytime.
3. **Covers, Retakes & Metadata:** Merges multiple front-cover photos into one clean cover, removes duplicate/cut-off retakes, and auto-detects the book's Title and Author from the front pages.
4. **Clean Text Safely:** Strips running headers, page numbers, and stray edge fragments, then runs the 4-step book-corpus + surgical hyphen pass without rewriting your prose.
5. **Recover Chapters & Build EPUB:** Recovers any skipped chapter headers, removes trailing publisher ads, stitches sentences across page turns, adds proper curly quotes and em-dashes, and outputs a validated EPUB file named `Title-AuthorLastname,AuthorFirstname.epub`.

<details>
<summary><strong>Under the hood: Technical architecture & algorithms (for developers)</strong></summary>

- **Sideways orientation detection (`detect_sideways`):** Squashes the inner 70% of a page horizontally into 12 vertical strips vs. vertically into 12 horizontal strips to compare line-band periodicity; rotates 90° CCW when vertical line contrast exceeds horizontal by >15%.
- **Vertical text-stroke density (`find_spine_x`, `trim_adjacent_page_sliver`):** Measures high-frequency vertical pixel differences (`|px[x, y] - px[x, y-3]| > 25`) across the central band to locate both two-page spine valleys (with 2.2% crop overlap) and single-page adjacent margin slivers (left 10%–34%, right 66%–92%).
- **Cover triage (`classify_page_kind`, `screen_low_text_for_covers`):** Sends 384px thumbnails of the first 3 and last 3 photos (plus any mid-sequence single pages with <500 OCR characters or cover keywords like `ISBN` / `U.S. $`) to `qwen3-vl:8b` with a 4-class JSON prompt (`front_cover`, `back_cover`, `title_page`, `text_page`), with an offline HSV heuristic fallback.
- **OpenCV multi-cover fusion (`crop_book_rect_cv`, `_fit_quad_from_contour_cv`, `fuse_covers_cv`):** Isolates the book via `GrabCut`, fits independent robust Huber lines to all 4 edges and intersects them to recover the true perspective trapezoid (correcting 3D keystone tilt, not just rotation), warps via `getPerspectiveTransform`, ranks candidates by `megapixels^1.1 × Laplacian_sharpness^0.5 × portrait_bonus × glare_penalty`, aligns retakes via SIFT (4,000 keypoints, Lowe ratio `0.72`) + RANSAC homography (`>= 30` inliers), normalizes color in CIELAB space, averages tightly agreeing pixels (`<14` LAB L diff) for zero-ghosting denoising, and patches specular glare (`L > 160`) using Gaussian-feathered darkest aligned pixels.
- **Retake deduplication (`deduplicate_pages`):** Compares each page against the previous 4 kept pages with `difflib.SequenceMatcher` (>62% similarity, or >35% with matching printed page number) and retains whichever transcription is longer.
- **Surgical cleanup (`heuristic_cleanup`, `strip_cross_page_slivers`, `surgical_hyphen_cleanup`):** Uses parsed TOC titles to strip unnumbered all-caps running headers while preserving subtitles beneath `CHAPTER N`; filters neighbor-matching sliver blocks deterministically; resolves hyphens via corpus frequency + `_is_obvious_compound_or_stutter` + batched Structured JSON Schema (`HYPHEN_DECISION_SCHEMA`) calls to `llama3.1` cached in `hyphen_cache_v2_*.json`.
- **Gap recovery & EPUB packaging (`recover_missing_chapters`, `build_epub`):** On chapter-number gaps, prioritizes TOC page matches and short (<1,650 char) pages, re-OCRs the top 42% (`top_crop_cache_*.json`), filters trailing publisher ads (`>= 2` ad signatures), preserves single-newline dialogue turns, formats typographic quotes/em-dashes with `html.escape(text, quote=False)`, and validates every internal XML/XHTML file with `xml.etree.ElementTree`.

</details>

---

## Quick Start (Step-by-Step Setup)

### One-Command Linux Setup (Idempotent)
On Linux, you can set up everything automatically with [`setup_local.sh`](setup_local.sh)—it auto-detects whether you have a discrete GPU or a **16 GB RAM CPU-only** machine, creates a `.venv`, installs Python packages, installs/verifies Ollama, pulls the right models for your hardware, and safely skips anything already installed so it can be re-run anytime:

```bash
git clone https://github.com/dpapajohn/eBookwright.git
cd eBookwright
./setup_local.sh                  # Auto-detects GPU vs 16 GB CPU-only + pulls matching models
./setup_local.sh --profile cpu    # Force lightweight 16 GB RAM CPU-only setup (glm-ocr + llama3.2)
./setup_local.sh --with-ai-cover  # Optional: also install sd-cli + FLUX.2-Klein-4B (Q8_0 on GPU, Q4_0 on CPU)
```

*(Prefer manual setup or running on macOS/Windows? Follow the five steps below.)*

### 1. Install Ollama and Download the Local AI Models
Install [Ollama](https://ollama.com/download) for your operating system (macOS, Windows, or Linux) and make sure it is running. Then open a terminal and download the models eBookwright uses:

```bash
ollama pull glm-ocr        # Fast OCR model (~1.8 GB) — reads the text on each page
ollama pull llama3.1       # Text model (~4.9 GB) — detects title/author & fixes tricky hyphens
ollama pull qwen3-vl:8b    # Vision model (~6.2 GB) — spots front & back covers (optional)
```

> **Short on disk space?** `qwen3-vl:8b` is optional—if it isn't installed, eBookwright automatically falls back to a built-in cover detector.

### 2. Download eBookwright & Install Python Packages
Requires **Python 3.9+**:

```bash
git clone https://github.com/dpapajohn/eBookwright.git
cd eBookwright
pip install -r requirements.txt
```

### 3. Photograph Your Book
Take photos of your book and drop them into a single folder (for example, `./book_photos/`).
- **Phone timestamps work automatically:** Photos are processed in alphabetical filename order (`PXL_...`, `IMG_...`).
- **One page or two pages at a time:** Shoot single pages, two-page spreads, or mix both in the same folder.
- **Mistakes are fine:** If a shot looks blurry or cut off, just snap it again right after—no need to delete the bad take.
- **Covers:** Feel free to snap a few photos of the front cover (and the back cover if you want); eBookwright handles them automatically.

### 4. Run eBookwright
Try a quick 10-photo sample first, then run your full folder:

```bash
# Quick 10-photo sanity check
python3 ebookwright.py ./book_photos --max-pages 10 -o sample.epub

# Full book run (auto-detects title, author, covers, spreads, and chapters)
python3 ebookwright.py ./book_photos
```

Your finished ebook is saved in the current folder as `Title-AuthorLastname,AuthorFirstname.epub` (for example, `Ringworld-Niven,Larry.epub`), ready to copy onto your e-reader.

### 5. Pausing & Resuming Long Books
A full 350-page paperback takes roughly **30–50 minutes** on a modern graphics card (GPU). Every finished page is saved in `<input_dir>/.ebookwright_cache/`, so if you press `Ctrl+C` or close your laptop, re-running the exact same command picks up right where you left off.

---

## Photography Tips for Best Results

- **Use even lighting:** Soft room light or daylight works much better than a single bright lamp directly overhead (less glossy cover glare and softer spine shadows).
- **Keep text sharp:** Hold the page reasonably flat and let your camera focus—small accents (`é` vs. `ë`) are only a few pixels wide on small paperback print.
- **Keep fingers off the words:** Holding the outer blank edge of the book is completely fine—eBookwright ignores thumbs in the margins.

---

## Common Options & Special Books

### Everyday Examples

```bash
# 1. Set a custom title, author, and output filename
python3 ebookwright.py ./book_photos --title "My Book" --author "Jane Doe" -o my_book.epub

# 2. Fast draft without calling llama3.1 (still cleans headers, slivers, and obvious hyphens)
python3 ebookwright.py ./book_photos --no-cleanup -o draft.epub

# 3. Preserve italics (slower, best for shorter books or chapters heavy in italics)
python3 ebookwright.py ./book_photos --ocr-model qwen3-vl:8b

# 4. Use only the single sharpest cover photo without merging multiple covers
python3 ebookwright.py ./book_photos --no-merge-covers

# 5. Revive a faded paperback cover with local OpenCV restoration (off by default)
python3 ebookwright.py ./book_photos --enhance-cover restore

# 6. 100% local gentle AI cover restoration via FLUX.2-Klein-4B (`stable-diffusion.cpp`)
python3 ebookwright.py ./book_photos --enhance-cover ai

# 7. Conservative AI damage repair + OpenCV sharpness/contrast layered on top
python3 ebookwright.py ./book_photos --enhance-cover ai+restore
```

### Books with Accents & Fantasy Languages (Tolkien, Elvish, Multilingual)
For books with accented letters (`á, é, ë, û, ā`) or Old English characters (`þ, ð, æ`), pass `--diacritics` and bump `--max-image-size 2400` so tiny accent marks stay crisp and spellings like *Fëanor*, *Khazad-dûm*, and *Lórien* are preserved:

```bash
python3 ebookwright.py ./book_photos --diacritics --max-image-size 2400
```

### Maps, Drawings & Runes
- **Full-page maps or illustrations:** Add `_map`, `_fig`, `_illus`, or `_plate` anywhere in the photo's filename (for example, `20261206_234500_middle_earth_map.jpg`). eBookwright skips text recognition on that photo and embeds it directly as a full-page illustration in reading order.
- **Small drawings or runes mid-page** (like Dwarvish Cirth or Elvish Tengwar inscriptions): Crop the drawing into its own image file named with `_fig` right after that page's filename (for example, `..._a_fig.jpg`) so it appears cleanly right after the surrounding text.

---

## Advanced Reference (CLI, Local AI Cover Setup, Hardware, Tests & Docker)

<details>
<summary><strong>Setting up 100% local AI cover restoration (`--enhance-cover ai` via stable-diffusion.cpp + FLUX.2-Klein-4B)</strong></summary>

`--enhance-cover ai` runs **FLUX.2-Klein-4B** locally on Linux (AMD Vulkan/ROCm, NVIDIA CUDA), Windows, or macOS via [`stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp) (~6.7 GB total, ungated open weights, ~30–40s per cover on a 12 GB GPU):

```bash
# 1. Download the prebuilt Linux Vulkan binary (or grab the Windows/macOS zip from GitHub Releases)
mkdir -p ~/.local/share/ebookwright/sd-cpp ~/.local/share/ebookwright/models
curl -fL -o /tmp/sd-vulkan.zip \
  "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1226-8dfbec8/sd-master-8dfbec8-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip"
unzip -o /tmp/sd-vulkan.zip -d ~/.local/share/ebookwright/sd-cpp
chmod +x ~/.local/share/ebookwright/sd-cpp/sd-cli

# 2. Download the three open FLUX.2-Klein-4B model files (~6.7 GB total)
MDIR="$HOME/.local/share/ebookwright/models"
curl -fL -o "$MDIR/flux2-vae.safetensors" \
  "https://huggingface.co/Comfy-Org/flux2-klein-4B/resolve/main/split_files/vae/flux2-vae.safetensors"
curl -fL -o "$MDIR/Qwen3-4B-Q4_K_M.gguf" \
  "https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf"
curl -fL -o "$MDIR/flux-2-klein-4b-Q8_0.gguf" \
  "https://huggingface.co/leejet/FLUX.2-klein-4B-GGUF/resolve/main/flux-2-klein-4b-Q8_0.gguf"

# 3. Run eBookwright with --enhance-cover ai (auto-detects sd-cli & models!)
python3 ebookwright.py ./book_photos --enhance-cover ai
```

</details>

<details>
<summary><strong>Choosing between OCR models (glm-ocr vs. qwen3-vl:8b) & Hardware notes</strong></summary>

| Criterion | `glm-ocr` *(default)* | `qwen3-vl:8b` |
|---|---|---|
| **Speed (12 GB GPU, e.g., RX 6700 XT)** | **~3–12s / page** — full 350-page book in ~30–50 min | **~70–130s / page** — best for shorter books |
| **Literal accuracy** | **99.4%–99.6%+** vs. cloud baselines; almost never drops lines | **98%–100%** on flat single pages |
| **Italics (`*word*`)** | Plain text only | Partially preserved on clear single pages |
| **Best for** | **Whole-book digitization** | Short works where italics matter most |

- **No GPU? (16 GB RAM CPU-only fallback):** eBookwright auto-detects CPU-only machines (`--profile auto`, or force with `--profile cpu`) and automatically switches to lightweight defaults—`glm-ocr` (0.9B) + `llama3.2` (3B, ~2 GB) + offline cover detection (0 GB) + `Q4_0` FLUX.2 (~2.5 GB) if `--enhance-cover ai` is used. Slower than a GPU, but runs reliably inside 16 GB RAM without out-of-memory crashes.
- **GPU strongly recommended:** Ollama runs automatically on NVIDIA (CUDA), Apple Silicon (Metal), and AMD (ROCm / Vulkan). On some Linux AMD RDNA2 cards (e.g., RX 6700 XT), setting `HSA_OVERRIDE_GFX_VERSION=10.3.0` for ROCm or enabling Ollama's Vulkan backend restores full GPU speed.
- **Typical throughput (AMD RX 6700 XT, 12 GB VRAM):** `glm-ocr` ~180 tok/s; surgical `llama3.1` hyphen pass ~10–30s for a whole novel; cached rebuilds **<1 minute**.

</details>

<details>
<summary><strong>All CLI Options</strong></summary>

```
positional arguments:
  input_dir             Directory containing photographed book pages (sorted by filename).

options:
  --profile {auto,gpu,cpu}
                        Hardware compute profile (default: auto). 'gpu' uses llama3.1 + qwen3-vl:8b + Q8_0 FLUX.2;
                        'cpu' uses 16 GB RAM CPU-safe defaults (llama3.2 + heuristic cover detection + Q4_0 FLUX.2).
  --ocr-model {glm-ocr,qwen3-vl:8b}
                        Local Ollama vision model for OCR (default: glm-ocr).
  --cleanup, --no-cleanup
                        Run surgical llama3.1 hyphen cleanup (default: --cleanup).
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
  --enhance-cover {none,restore,ai,ai+restore}
                        Optional restoration for faded covers (default: none). 'restore' runs fast OpenCV
                        color/contrast/sharpness restoration; 'ai' runs conservative local FLUX.2-Klein-4B via
                        stable-diffusion.cpp; 'ai+restore' layers OpenCV sharpness/contrast on top of 'ai'.
  --sd-cli PATH         Path to stable-diffusion.cpp `sd-cli` binary (auto-detected in ~/.local/share/ebookwright/sd-cpp or PATH).
  --sd-models-dir PATH  Directory containing FLUX.2-Klein-4B GGUF, VAE, and Qwen3-4B weights (default: ~/.local/share/ebookwright/models).
  --cover-ai-model MODEL
                        Fallback Ollama image-editing model if sd-cli isn't installed (default: x/flux2-klein:4b).
  -o, --output PATH     Output .epub file path.
  --work-dir PATH       Cache directory for prepared images & OCR JSON (default: <input_dir>/.ebookwright_cache).
  --max-image-size INT  Max pixel dimension before OCR (default: 1800; try 2400 for diacritics/tiny print).
  --diacritics          Reinforce strict preservation of accented/special characters.
  --max-pages INT       Limit processing to the first N source images.
  --ollama-url URL      Ollama server URL (default: http://localhost:11434).
```

</details>

<details>
<summary><strong>Running Tests Locally, Docker Usage & GitHub Actions CI</strong></summary>

### Run Unit Tests Locally
```bash
# Run all 31 tests (requires running Ollama with glm-ocr, qwen3-vl:8b, llama3.1)
python3 -m unittest -v test_ebookwright.py

# Run the 28 fast offline unit tests only (~10 seconds, CPU-only)
EBOOKWRIGHT_SKIP_OLLAMA=1 python3 -m unittest -v test_ebookwright.py
```

### Build & Run with Docker
If you prefer not to install OpenCV/NumPy into your host Python environment:

```bash
docker build -t ebookwright:local .

# Run the 28 practical offline unit tests inside the container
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

### GitHub Actions CI Pipeline
`.github/workflows/ci.yml` automatically runs on pull requests from **`dev` → `main`**:
1. Builds the Docker image.
2. Smoke-tests `python3 ebookwright.py --help` inside the container.
3. Runs the 28 offline unit tests (`EBOOKWRIGHT_SKIP_OLLAMA=1`) inside the container.

</details>
