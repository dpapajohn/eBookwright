#!/usr/bin/env python3
"""
eBookwright — Convert photos of physical book pages into a formatted EPUB using local Ollama models.

Supports:
  - Local vision OCR via `glm-ocr` (fast, ~3-6s/page) or `qwen3-vl:8b` (italics/layout-aware)
  - 4-class VLM cover/back-cover detection (`front_cover`, `back_cover`, `title_page`, `text_page`)
    on bookends (first/last photos) and low-text pages anywhere in the sequence
  - Multi-cover alignment & glare-masked fusion using OpenCV + NumPy (SIFT homography + LAB
    color matching + alignment-gated denoising & highlight suppression)
  - Automatic sideways rotation detection and two-page spread splitting along the book spine
  - Duplicate / cut-off retake detection and removal
  - Automatic Title & Author inference from front matter when not provided
  - Optional `llama3.1` cleanup pass (rejoins broken hyphens, strips margin slivers & headers)
  - Resumable caching so large books can be interrupted and resumed safely
  - Full-page map/illustration embedding via filename tags (*_map, *_fig, *_illus, *_plate)
  - Validated EPUB 3 + EPUB 2 (NCX) output with clean serif typography
"""

import argparse
import base64
import difflib
import html
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

try:
    from PIL import Image, ImageOps
except ImportError:
    sys.exit("Error: Pillow is required. Install it with: pip install pillow")

try:
    import cv2
    import numpy as np
    HAS_CV2 = True
except ImportError:
    cv2 = None  # type: ignore
    np = None  # type: ignore
    HAS_CV2 = False


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
ILLUS_RE = re.compile(r"(_map|_fig|_illus|_plate)(?:[._-]|$)", re.IGNORECASE)
CHAPTER_HEAD_RE = re.compile(
    r"^\s*(?:CHAPTER|PART|BOOK)\s+([0-9]+|[IVXLCDM]+|ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN|"
    r"ELEVEN|TWELVE|THIRTEEN|FOURTEEN|FIFTEEN|SIXTEEN|SEVENTEEN|EIGHTEEN|NINETEEN|TWENTY|"
    r"PROLOGUE|EPILOGUE)\b[:.\-\s]*(.*)$",
    re.IGNORECASE,
)
PROLOGUE_RE = re.compile(
    r"^\s*(PROLOGUE|EPILOGUE|FOREWORD|PREFACE|INTRODUCTION|AFTERWORD|APPENDIX(?:\s+[A-Z0-9]+)?)\s*$",
    re.IGNORECASE,
)
COVER_TEXT_HINT_RE = re.compile(
    r"(?:U\.S\.\s*\$\d|Canada\s*\$\d|Cover\s+printed\s+in|ISBN\s+[\d\-X]{10,})",
    re.IGNORECASE,
)
PUBLISHER_AD_SIGNALS = [
    re.compile(r"available at your bookstore", re.IGNORECASE),
    re.compile(r"\bmail\s+sales\b", re.IGNORECASE),
    re.compile(r"send check or money order", re.IGNORECASE),
    re.compile(r"allow at least \d+ weeks for delivery", re.IGNORECASE),
    re.compile(r"use this coupon", re.IGNORECASE),
    re.compile(r"postage and handling", re.IGNORECASE),
    re.compile(r"\bC\.?O\.?D\.?'?s?\b", re.IGNORECASE),
    re.compile(r"\bZip Code\b", re.IGNORECASE),
]


@dataclass
class PreparedPage:
    page_id: str
    source_file: str
    source_path: str
    side: str  # "single", "left", "right", "cover", "back_cover", "illustration"
    image_path: str
    sliver_trimmed: Optional[str] = None


# ---------------------------------------------------------------------------
# Cover Classification (4-Class Qwen VLM + Offline Heuristic Fallback)
# ---------------------------------------------------------------------------

def _is_likely_cover_heuristic(im: Image.Image) -> bool:
    """
    Offline fallback heuristic when no VLM cover detector is available:
    book covers typically have dark artwork and/or non-cream colors compared to
    bright warm-lit book paper.
    """
    small = im.convert("RGB")
    small.thumbnail((160, 160))
    hsv = small.convert("HSV")
    w, h = hsv.size
    px = hsv.load()
    pts = [
        px[x, y]
        for y in range(int(h * 0.2), int(h * 0.8))
        for x in range(int(w * 0.2), int(w * 0.8))
    ]
    n = max(1, len(pts))
    mean_val = sum(p[2] for p in pts) / n
    dark_frac = sum(1 for p in pts if p[2] < 120) / n
    # Cool/vivid hues outside cream/yellow paper (H in 0..255; warm paper sits ~15..45)
    non_paper_color = sum(1 for p in pts if p[1] > 40 and (p[0] > 55 or p[0] < 10)) / n
    return dark_frac > 0.15 or non_paper_color > 0.08 or mean_val < 150


def classify_page_with_qwen(
    im: Image.Image,
    ollama_url: str,
    model: str = "qwen3-vl:8b",
) -> Optional[str]:
    """
    Classify a book photograph into one of 4 categories using qwen3-vl:8b on a 512px thumbnail:
      - "front_cover": exterior front cover of a closed book
      - "back_cover": exterior back cover of a closed book (blurb/barcode/ISBN on outside)
      - "title_page": interior title page printed on plain paper inside an open book
      - "text_page": any other interior page (blurb, copyright, TOC, story text)

    Returns the category string on success, or None if unavailable/unparseable.
    """
    thumb = im.convert("RGB")
    thumb.thumbnail((384, 384), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    prompt = (
        "Classify this photograph of a book into EXACTLY ONE category:\n"
        '- "front_cover": the exterior FRONT COVER of a closed book '
        "(artwork/title/author/price/publisher logo on the outside front).\n"
        '- "back_cover": the exterior BACK COVER of a closed book '
        "(outside back with barcode, ISBN, or marketing blurb).\n"
        '- "title_page": an INTERIOR title page printed on plain paper inside an open book '
        "(showing title/author/publisher on a plain paper page).\n"
        '- "text_page": any other interior page of an open book '
        "(inside blurb, copyright, table of contents, or story text).\n"
        'Reply ONLY with JSON: {"kind": "front_cover" | "back_cover" | "title_page" | "text_page"}.'
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt, "images": [b64]}],
        "stream": False,
        "options": {"temperature": 0.0, "num_ctx": 8192, "num_predict": 2048},
    }
    url = ollama_url.rstrip("/") + "/api/chat"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data.get("message", {}).get("content", "").strip()
        m = re.search(r"\{.*?\}", content, re.DOTALL)
        if not m:
            return None
        kind = str(json.loads(m.group(0)).get("kind", "")).strip().lower()
        if kind in ("front_cover", "back_cover", "title_page", "text_page"):
            return kind
        if kind == "cover":
            return "front_cover"
        return None
    except Exception:
        return None


def classify_page_kind(
    im: Image.Image,
    ollama_url: Optional[str] = None,
    cover_detector: str = "qwen3-vl:8b",
) -> Tuple[str, str]:
    """
    Classify a candidate image as front_cover / back_cover / title_page / text_page.
    Returns (kind, method_used).
    """
    if cover_detector != "heuristic" and ollama_url:
        verdict = classify_page_with_qwen(im, ollama_url, model=cover_detector)
        if verdict is not None:
            return verdict, cover_detector
        print(
            f"  Note: Page classification via {cover_detector} unavailable; falling back to heuristic.",
            flush=True,
        )
    return ("front_cover" if _is_likely_cover_heuristic(im) else "text_page"), "heuristic"


def is_likely_cover(
    im: Image.Image,
    ollama_url: Optional[str] = None,
    cover_detector: str = "qwen3-vl:8b",
) -> Tuple[bool, str]:
    """Convenience wrapper returning (is_front_cover, method_used)."""
    kind, method = classify_page_kind(im, ollama_url=ollama_url, cover_detector=cover_detector)
    return kind == "front_cover", method


# ---------------------------------------------------------------------------
# Cover Cropping, Quality Scoring, and OpenCV+NumPy Multi-Cover Fusion
# ---------------------------------------------------------------------------

def crop_cover_pillow(im: Image.Image, out_path: Path) -> Path:
    """Pillow-only fallback cover border cropper when OpenCV is not installed."""
    rgb = im.convert("RGB")
    w, h = rgb.size
    small = rgb.copy()
    small.thumbnail((400, 400))
    sw, sh = small.size
    px = small.load()

    bg_samples = [px[5, sh // 2], px[sw - 6, sh // 2], px[sw // 2, 5]]
    bg_r = sum(c[0] for c in bg_samples) / len(bg_samples)
    bg_g = sum(c[1] for c in bg_samples) / len(bg_samples)
    bg_b = sum(c[2] for c in bg_samples) / len(bg_samples)

    def dist(c):
        return abs(c[0] - bg_r) + abs(c[1] - bg_g) + abs(c[2] - bg_b)

    col_scores = [
        sum(1 for y in range(int(sh * 0.15), int(sh * 0.85)) if dist(px[x, y]) > 70) / (sh * 0.7)
        for x in range(sw)
    ]
    row_scores = [
        sum(1 for x in range(int(sw * 0.15), int(sw * 0.85)) if dist(px[x, y]) > 70) / (sw * 0.7)
        for y in range(sh)
    ]

    xs = [x for x, s in enumerate(col_scores) if s > 0.35]
    ys = [y for y, s in enumerate(row_scores) if s > 0.35]
    if xs and ys and (xs[-1] - xs[0]) > sw * 0.45 and (ys[-1] - ys[0]) > sh * 0.55:
        x0 = int(xs[0] / sw * w)
        x1 = int(xs[-1] / sw * w)
        y0 = int(ys[0] / sh * h)
        y1 = int(ys[-1] / sh * h)
        cropped = rgb.crop((x0, y0, x1, y1))
    else:
        cropped = rgb

    cropped.thumbnail((1200, 1800), Image.Resampling.LANCZOS)
    cropped.save(out_path, "JPEG", quality=90)
    return out_path


def _load_bgr(path: Path) -> "np.ndarray":
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def _order_quad_pts(pts: "np.ndarray") -> "np.ndarray":
    """Order 4 2D points as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype=np.float32,
    )


def _fit_quad_from_contour_cv(contour: "np.ndarray") -> "np.ndarray":
    """
    Fit a true 4-corner perspective quadrilateral (trapezoid) to a book-cover contour
    by fitting independent robust Huber straight lines to each of the 4 sides (ignoring
    the outer 12% near rounded corners) and intersecting adjacent lines.

    Unlike `cv2.minAreaRect`, which forces parallel sides and can only correct in-plane
    rotation, this corrects 3D perspective tilt (keystoning) so all 4 cover corners map
    flush to the 4 corners of the output image. Falls back safely to `minAreaRect` if
    sanity checks (convexity, angles, area) fail.
    """
    rect = cv2.minAreaRect(contour)
    box = _order_quad_pts(cv2.boxPoints(rect))  # TL, TR, BR, BL

    pts = contour.reshape(-1, 2).astype(np.float32)
    dense: List["np.ndarray"] = []
    n = len(pts)
    for i in range(n):
        p0, p1 = pts[i], pts[(i + 1) % n]
        steps = max(1, int(round(float(np.linalg.norm(p1 - p0)))))
        for k in range(steps):
            dense.append(p0 + (p1 - p0) * (k / steps))
    if len(dense) < 32:
        return box
    dense_pts = np.array(dense, dtype=np.float32)

    edges = [(box[0], box[1]), (box[1], box[2]), (box[2], box[3]), (box[3], box[0])]  # T, R, B, L
    edge_buckets: List[List["np.ndarray"]] = [[] for _ in range(4)]

    for pt in dense_pts:
        best_e, best_d, best_t = -1, 1e9, 0.0
        for ei, (a, b) in enumerate(edges):
            ab = b - a
            ab_len2 = float(np.dot(ab, ab)) + 1e-6
            t = float(np.dot(pt - a, ab) / ab_len2)
            proj = a + np.clip(t, 0.0, 1.0) * ab
            d = float(np.linalg.norm(pt - proj))
            if d < best_d:
                best_d, best_e, best_t = d, ei, t
        # Exclude outer 12% near rounded/worn paperback corners
        if 0.12 <= best_t <= 0.88:
            edge_buckets[best_e].append(pt)

    lines: List[Tuple[float, float, float, float]] = []
    for ei in range(4):
        if len(edge_buckets[ei]) < 8:
            return box
        arr = np.array(edge_buckets[ei], dtype=np.float32)
        vx, vy, x0, y0 = cv2.fitLine(arr, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((float(vx), float(vy), float(x0), float(y0)))

    def _intersect(l1, l2):
        vx1, vy1, x1, y1 = l1
        vx2, vy2, x2, y2 = l2
        det = vx1 * (-vy2) - vy1 * (-vx2)
        if abs(det) < 1e-5:
            return None
        t = ((x2 - x1) * (-vy2) - (y2 - y1) * (-vx2)) / det
        return np.array([x1 + t * vx1, y1 + t * vy1], dtype=np.float32)

    # Intersections: TL = L∩T, TR = T∩R, BR = R∩B, BL = B∩L
    corners = [
        _intersect(lines[3], lines[0]),
        _intersect(lines[0], lines[1]),
        _intersect(lines[1], lines[2]),
        _intersect(lines[2], lines[3]),
    ]
    if any(c is None for c in corners):
        return box

    quad = _order_quad_pts(np.array(corners, dtype=np.float32))
    if not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
        return box

    q_area = float(cv2.contourArea(quad))
    c_area = float(cv2.contourArea(contour))
    if not (0.85 * c_area <= q_area <= 1.15 * c_area):
        return box

    for i in range(4):
        v1 = quad[(i - 1) % 4] - quad[i]
        v2 = quad[(i + 1) % 4] - quad[i]
        cos_a = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6))
        ang = float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))
        if not (74.0 <= ang <= 106.0):
            return box

    return quad


def crop_book_rect_cv(bgr: "np.ndarray") -> "np.ndarray":
    """
    Isolate and perspective-rectify a photographed book cover using OpenCV GrabCut
    and robust 4-edge quadrilateral fitting (correcting both rotation and 3D keystone tilt).
    """
    h, w = bgr.shape[:2]
    scale = 500.0 / max(h, w)
    sw, sh = max(20, int(w * scale)), max(20, int(h * scale))
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)

    mask = np.full((sh, sw), cv2.GC_PR_FGD, dtype=np.uint8)
    bx, by = max(4, int(sw * 0.03)), max(4, int(sh * 0.03))
    mask[:by, :] = cv2.GC_BGD
    mask[-by:, :] = cv2.GC_BGD
    mask[:, :bx] = cv2.GC_BGD
    mask[:, -bx:] = cv2.GC_BGD
    mask[int(sh * 0.35) : int(sh * 0.65), int(sw * 0.35) : int(sw * 0.65)] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(small, mask, None, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    k = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return bgr
    c = max(cnts, key=cv2.contourArea)
    area_frac = cv2.contourArea(c) / max(1, sw * sh)
    if area_frac < 0.15 or area_frac > 0.96:
        return bgr

    ordered = _fit_quad_from_contour_cv(c) / scale
    w_top = np.linalg.norm(ordered[1] - ordered[0])
    w_bot = np.linalg.norm(ordered[2] - ordered[3])
    h_left = np.linalg.norm(ordered[3] - ordered[0])
    h_right = np.linalg.norm(ordered[2] - ordered[1])
    out_w = int(round((w_top + w_bot) / 2))
    out_h = int(round((h_left + h_right) / 2))
    if out_w < 200 or out_h < 200:
        return bgr

    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(ordered, dst)
    warped = cv2.warpPerspective(bgr, M, (out_w, out_h), flags=cv2.INTER_LANCZOS4)
    mx, my = max(2, int(out_w * 0.012)), max(2, int(out_h * 0.012))
    return warped[my : out_h - my, mx : out_w - mx]


def score_cover_cv(bgr: "np.ndarray") -> float:
    """Rank cropped cover candidates by resolution, sharpness, portrait orientation, and low glare."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (500, max(10, int(500 * h / max(1, w)))))
    sharp = float(cv2.Laplacian(small, cv2.CV_64F).var())
    hsv = cv2.cvtColor(cv2.resize(bgr, (400, max(10, int(400 * h / max(1, w))))), cv2.COLOR_BGR2HSV)
    glare_frac = float(np.mean((hsv[:, :, 2] > 235) & (hsv[:, :, 1] < 35)))
    area_mp = (w * h) / 1_000_000.0
    portrait_bonus = 1.25 if h > w else 0.85
    return (area_mp ** 1.1) * (max(1.0, sharp) ** 0.5) * portrait_bonus * max(0.25, 1.0 - glare_frac * 4.0)


def enhance_cover_cv(bgr: "np.ndarray") -> "np.ndarray":
    """
    Deterministic local vintage-paperback cover restoration (OpenCV + NumPy).
    Revives faded contrast, blacks, ink vibrancy, and typography sharpness while
    removing paper/sensor grain—without ever altering original lettering or artwork.
    """
    clean = cv2.fastNlMeansDenoisingColored(
        bgr, None, h=4, hColor=4, templateWindowSize=7, searchWindowSize=21
    )

    lab = cv2.cvtColor(clean, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    # Gently recover faded black point & white point without crushing shadows
    p_lo, p_hi = np.percentile(l_ch, [1.5, 99.2])
    if p_hi - p_lo > 40.0:
        l_stretched = np.clip((l_ch - p_lo) / (p_hi - p_lo) * 242.0 + 6.0, 0.0, 255.0)
        l_ch = 0.65 * l_stretched + 0.35 * l_ch

    # Subtle local micro-contrast via CLAHE on luminance
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_ch.astype(np.uint8)).astype(np.float32)
    l_ch = np.clip(0.55 * l_clahe + 0.45 * l_ch, 0.0, 255.0)

    # Natural ink vibrance boost in CIELAB chroma channels
    a_ch = np.clip((a_ch - 128.0) * 1.18 + 128.0, 0.0, 255.0)
    b_ch = np.clip((b_ch - 128.0) * 1.15 + 128.0, 0.0, 255.0)

    restored = cv2.cvtColor(
        np.stack([l_ch, a_ch, b_ch], axis=-1).astype(np.uint8), cv2.COLOR_LAB2BGR
    )

    # Crisp unsharp mask for cover lettering and fine illustration lines
    blur = cv2.GaussianBlur(restored, (0, 0), sigmaX=1.4)
    return cv2.addWeighted(restored, 1.38, blur, -0.38, 0)


DEFAULT_SD_CLI_DIR = Path.home() / ".local" / "share" / "ebookwright" / "sd-cpp"
DEFAULT_SD_MODELS_DIR = Path.home() / ".local" / "share" / "ebookwright" / "models"

COVER_AI_RESTORE_PROMPT = (
    "Subtle, faithful conservation cleanup of this photographed vintage paperback book cover: "
    "repair physical surface wear such as scuffs, torn sticker damage, creases, dust specks, "
    "and flatten any vertical spine-hinge crease or curved spine edge along the left border so "
    "the cover lies completely flat, while gently cleaning up camera grain. Preserve the authentic "
    "muted vintage color palette, natural tones, warm lettering, and soft contrast of the original "
    "print—do not oversaturate colors, do not crush shadows to pure black, and keep the exact "
    "original artwork, layout, and every single letter of text unchanged."
)


def detect_hardware_profile() -> Tuple[str, str]:
    """
    Auto-detect whether this machine has a capable GPU (>=6 GB VRAM or Apple Silicon)
    or should use the lightweight 16 GB RAM CPU-only profile.
    Returns (profile, reason) where profile is 'gpu' or 'cpu'.
    """
    import platform

    # 1) Apple Silicon unified memory
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "gpu", "Apple Silicon GPU"

    # 2) NVIDIA GPU via nvidia-smi (>= 6 GB VRAM)
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            if out.returncode == 0 and out.stdout.strip():
                line = out.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in line.split(",")]
                vram_mb = int(float(parts[1])) if len(parts) >= 2 else 0
                if vram_mb >= 5800:
                    return "gpu", f"{parts[0]} ({vram_mb // 1024} GB VRAM)"
        except Exception:
            pass

    # 3) Linux AMD / discrete GPU via sysfs VRAM (>= 6 GB) or vulkaninfo discrete GPU
    for vram_file in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_total")):
        try:
            vram_gb = int(vram_file.read_text().strip()) / (1024 ** 3)
            if vram_gb >= 5.5:
                return "gpu", f"Discrete GPU ({vram_gb:.0f} GB VRAM)"
        except Exception:
            pass

    if shutil.which("vulkaninfo"):
        try:
            out = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True, timeout=5)
            if out.returncode == 0 and "PHYSICAL_DEVICE_TYPE_DISCRETE_GPU" in out.stdout:
                m = re.search(r"deviceName\s*=\s*(.+)", out.stdout)
                name = m.group(1).strip() if m else "Discrete Vulkan GPU"
                return "gpu", name
        except Exception:
            pass

    # 4) Fallback: CPU-only profile (report system RAM if readable)
    ram_gb = 0.0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                ram_gb = int(line.split()[1]) / (1024 * 1024)
                break
    except Exception:
        pass
    ram_note = f" ({ram_gb:.0f} GB RAM)" if ram_gb > 0 else ""
    return "cpu", f"CPU-only{ram_note}"


def _list_ollama_models(ollama_url: Optional[str]) -> Set[str]:
    """Return set of installed Ollama model names (both full and base without :latest)."""
    if not ollama_url:
        return set()
    try:
        url = ollama_url.rstrip("/") + "/api/tags"
        with urllib.request.urlopen(url, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        names: Set[str] = set()
        for m in data.get("models", []):
            n = str(m.get("name", "")).strip()
            if n:
                names.add(n)
                if n.endswith(":latest"):
                    names.add(n[:-7])
        return names
    except Exception:
        return set()


def resolve_profile_defaults(
    requested_profile: str,
    cleanup_model: Optional[str],
    cover_detector: Optional[str],
    ollama_url: Optional[str] = None,
) -> Tuple[str, str, str, str]:
    """
    Resolve hardware profile ('gpu' vs 'cpu') and apply appropriate default models
    with automatic fallback if a heavier GPU model is not installed.
    Returns (active_profile, profile_reason, resolved_cleanup_model, resolved_cover_detector).
    """
    if requested_profile == "auto":
        active_profile, reason = detect_hardware_profile()
    else:
        active_profile = requested_profile
        reason = f"explicit --profile {requested_profile}"

    installed = _list_ollama_models(ollama_url)

    if cleanup_model:
        resolved_cleanup = cleanup_model
    elif active_profile == "cpu":
        resolved_cleanup = "llama3.2"
    else:
        # On GPU prefer llama3.1, but fall back gracefully to llama3.2 if only llama3.2 is pulled
        if installed and "llama3.1" not in installed and "llama3.2" in installed:
            resolved_cleanup = "llama3.2"
        else:
            resolved_cleanup = "llama3.1"

    if cover_detector:
        resolved_cover = cover_detector
    elif active_profile == "cpu":
        resolved_cover = "heuristic"
    else:
        if installed and "qwen3-vl:8b" not in installed:
            resolved_cover = "heuristic"
        else:
            resolved_cover = "qwen3-vl:8b"

    return active_profile, reason, resolved_cleanup, resolved_cover


def _find_sdcpp_setup(
    sd_cli: Optional[Path] = None,
    sd_models_dir: Optional[Path] = None,
    prefer_q4: bool = False,
) -> Optional[Tuple[Path, Path, Path, Path]]:
    """
    Locate local `sd-cli` (stable-diffusion.cpp) and FLUX.2-Klein-4B weights
    (diffusion model, VAE, Qwen3-4B text encoder). Returns
    (sd_cli_path, diffusion_model_path, vae_path, llm_path) or None if incomplete.
    """
    cli_path: Optional[Path] = None
    if sd_cli and Path(sd_cli).is_file():
        cli_path = Path(sd_cli)
    else:
        for cand in [DEFAULT_SD_CLI_DIR / "sd-cli", Path(shutil.which("sd-cli") or "")]:
            if cand.name and cand.is_file():
                cli_path = cand
                break
    if not cli_path:
        return None

    mdir = Path(sd_models_dir) if sd_models_dir else DEFAULT_SD_MODELS_DIR
    if not mdir.is_dir():
        return None

    def _pick(patterns: List[str]) -> Optional[Path]:
        for pat in patterns:
            matches = sorted(mdir.glob(pat))
            if matches:
                return matches[0]
        return None

    diff_pats = (
        ["flux-2-klein-4b-Q4_0.gguf", "flux-2-klein-4b*.gguf", "flux-2-klein-4b*.safetensors"]
        if prefer_q4
        else ["flux-2-klein-4b-Q8_0.gguf", "flux-2-klein-4b*.gguf", "flux-2-klein-4b*.safetensors"]
    )
    diff_m = _pick(diff_pats)
    vae_m = _pick(["flux2-vae.safetensors", "flux2_ae.safetensors", "*flux2*vae*.safetensors"])
    llm_m = _pick(["Qwen3-4B-Q4_K_M.gguf", "Qwen3-4B*.gguf", "qwen_3_4b*.safetensors"])
    if not (diff_m and vae_m and llm_m):
        return None
    return cli_path, diff_m, vae_m, llm_m


def enhance_cover_sdcpp_ai(
    bgr: "np.ndarray",
    sd_cli: Optional[Path] = None,
    sd_models_dir: Optional[Path] = None,
    prefer_q4: bool = False,
) -> Tuple["np.ndarray", bool]:
    """
    100% local generative AI cover restoration via `stable-diffusion.cpp` (`sd-cli`)
    running FLUX.2-Klein-4B (4-step reference image editing via Vulkan/ROCm/CUDA/Metal/CPU).
    Runs natively on Linux AMD GPUs as well as NVIDIA/Apple/CPU without MLX.
    Returns (restored_bgr, used_ai_bool).
    """
    setup = _find_sdcpp_setup(sd_cli=sd_cli, sd_models_dir=sd_models_dir, prefer_q4=prefer_q4)
    if not setup:
        return bgr, False
    cli_path, diff_m, vae_m, llm_m = setup

    h, w = bgr.shape[:2]
    scale = min(1.0, 1024.0 / max(h, w))
    req_w = max(256, int(round(w * scale / 16.0)) * 16)
    req_h = max(256, int(round(h * scale / 16.0)) * 16)

    with tempfile.TemporaryDirectory(prefix="ebookwright_sd_") as tmp:
        in_jpg = Path(tmp) / "in_cover.jpg"
        out_png = Path(tmp) / "out_cover.png"
        cv2.imwrite(str(in_jpg), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])

        cmd = [
            str(cli_path),
            "--diffusion-model", str(diff_m),
            "--vae", str(vae_m),
            "--llm", str(llm_m),
            "-r", str(in_jpg),
            "-p", COVER_AI_RESTORE_PROMPT,
            "-W", str(req_w),
            "-H", str(req_h),
            "--cfg-scale", "1.0",
            "--sampling-method", "euler",
            "--steps", "4",
            "--seed", "42",
            "--offload-to-cpu",
            "-o", str(out_png),
        ]
        env = os.environ.copy()
        ld_prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{cli_path.parent}:{ld_prev}" if ld_prev else str(cli_path.parent)
        try:
            res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=360)
            if res.returncode != 0 or not out_png.exists():
                return bgr, False
            decoded = cv2.imread(str(out_png), cv2.IMREAD_COLOR)
            if decoded is None or decoded.shape[0] < 200 or decoded.shape[1] < 200:
                return bgr, False
            in_ar = w / max(1, h)
            out_ar = decoded.shape[1] / max(1, decoded.shape[0])
            if abs(in_ar - out_ar) / max(in_ar, 1e-4) > 0.20:
                return bgr, False
            if decoded.shape[:2] != (h, w):
                decoded = cv2.resize(decoded, (w, h), interpolation=cv2.INTER_LANCZOS4)
            return decoded, True
        except Exception:
            return bgr, False


def enhance_cover_ollama_ai(
    bgr: "np.ndarray",
    ollama_url: str,
    model: str = "x/flux2-klein:4b",
) -> Tuple["np.ndarray", bool]:
    """
    Experimental local generative AI cover restoration via an Ollama image-editing model
    (e.g., x/flux2-klein:4b). Falls back safely to deterministic `enhance_cover_cv` if the
    model is not installed, returns no image, or fails aspect-ratio sanity checks.
    Returns (restored_bgr, used_ai_bool).
    """
    h, w = bgr.shape[:2]
    # Keep dimensions divisible by 16 and capped around 1024px for local VRAM safety
    scale = min(1.0, 1024.0 / max(h, w))
    req_w = max(256, int(round(w * scale / 16.0)) * 16)
    req_h = max(256, int(round(h * scale / 16.0)) * 16)
    resized = cv2.resize(bgr, (req_w, req_h), interpolation=cv2.INTER_AREA)
    ok_enc, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok_enc:
        return enhance_cover_cv(bgr), False

    b64_in = base64.b64encode(buf.tobytes()).decode("utf-8")
    payload = {
        "model": model,
        "prompt": COVER_AI_RESTORE_PROMPT,
        "images": [b64_in],
        "width": req_w,
        "height": req_h,
        "stream": False,
    }
    url = ollama_url.rstrip("/") + "/api/generate"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        b64_out = data.get("image") or (data.get("images")[0] if data.get("images") else None)
        if not b64_out or not isinstance(b64_out, str):
            return enhance_cover_cv(bgr), False
        raw_bytes = base64.b64decode(b64_out)
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if decoded is None or decoded.shape[0] < 200 or decoded.shape[1] < 200:
            return enhance_cover_cv(bgr), False
        # Verify aspect ratio wasn't distorted wildly
        in_ar = w / max(1, h)
        out_ar = decoded.shape[1] / max(1, decoded.shape[0])
        if abs(in_ar - out_ar) / max(in_ar, 1e-4) > 0.20:
            return enhance_cover_cv(bgr), False
        if decoded.shape[:2] != (h, w):
            decoded = cv2.resize(decoded, (w, h), interpolation=cv2.INTER_LANCZOS4)
        return decoded, True
    except Exception:
        return enhance_cover_cv(bgr), False


def build_best_cover(
    cover_paths: List[Path],
    out_path: Path,
    merge_covers: bool = True,
    enhance_cover: str = "none",
    ollama_url: Optional[str] = None,
    cover_ai_model: str = "x/flux2-klein:4b",
    sd_cli: Optional[Path] = None,
    sd_models_dir: Optional[Path] = None,
    prefer_q4: bool = False,
) -> Tuple[Optional[Path], Dict]:
    """
    Generate the cleanest cover JPEG from one or more photographed front covers.

    When OpenCV + NumPy are installed:
      1. Perspective-crops every candidate cover via GrabCut + minAreaRect.
      2. Scores all candidates to choose the sharpest, highest-res reference shot.
      3. If >=2 covers and merge_covers=True: aligns all other shots onto the reference
         via SIFT + RANSAC homography, matches LAB color/exposure, and performs
         alignment-gated denoising + glare-masked highlight suppression.

    Returns (out_path, metadata_dict).
    """
    if not cover_paths:
        return None, {"count": 0}

    if not HAS_CV2:
        # Pillow fallback: choose largest image file as best candidate
        best_p = max(cover_paths, key=lambda p: p.stat().st_size)
        im = ImageOps.exif_transpose(Image.open(best_p))
        crop_cover_pillow(im, out_path)
        return out_path, {"count": len(cover_paths), "merged": 1, "method": "pillow", "ref": best_p.name}

    raws = [_load_bgr(p) for p in cover_paths]
    crops = [crop_book_rect_cv(b) for b in raws]
    scores = [score_cover_cv(c) for c in crops]
    ref_idx = int(np.argmax(scores))
    ref = crops[ref_idx].copy()

    # If the winning cropped cover itself is sideways (landscape), rotate upright
    if ref.shape[1] > ref.shape[0] * 1.15:
        ref = cv2.rotate(ref, cv2.ROTATE_90_COUNTERCLOCKWISE)

    scale_r = min(1.0, 1800.0 / max(ref.shape[:2]))
    if scale_r < 1.0:
        ref = cv2.resize(
            ref,
            (int(ref.shape[1] * scale_r), int(ref.shape[0] * scale_r)),
            interpolation=cv2.INTER_AREA,
        )

    aligned_list = [ref]
    valid_masks = [np.ones(ref.shape[:2], dtype=np.float32)]
    aligned_sources = [cover_paths[ref_idx].name]

    if merge_covers and len(raws) > 1:
        sift = cv2.SIFT_create(nfeatures=4000)
        ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        kp_ref, des_ref = sift.detectAndCompute(ref_gray, None)
        bf = cv2.BFMatcher(cv2.NORM_L2)

        if des_ref is not None and len(kp_ref) >= 20:
            for i, cand_raw in enumerate(raws):
                if i == ref_idx:
                    continue
                ch, cw = cand_raw.shape[:2]
                sc_c = min(1.0, 2000.0 / max(ch, cw))
                cand = (
                    cv2.resize(cand_raw, (int(cw * sc_c), int(ch * sc_c)), interpolation=cv2.INTER_AREA)
                    if sc_c < 1.0
                    else cand_raw
                )
                kp_c, des_c = sift.detectAndCompute(cv2.cvtColor(cand, cv2.COLOR_BGR2GRAY), None)
                if des_c is None or len(kp_c) < 20:
                    continue
                matches = bf.knnMatch(des_c, des_ref, k=2)
                good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.72 * n.distance]
                if len(good) < 25:
                    continue
                src_pts = np.float32([kp_c[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp_ref[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.0)
                inliers = int(mask.sum()) if mask is not None else 0
                if H is None or inliers < 30:
                    continue

                warped = cv2.warpPerspective(cand, H, (ref.shape[1], ref.shape[0]), flags=cv2.INTER_LANCZOS4)
                vmask = cv2.erode(
                    cv2.warpPerspective(
                        np.ones(cand.shape[:2], dtype=np.float32),
                        H,
                        (ref.shape[1], ref.shape[0]),
                        flags=cv2.INTER_NEAREST,
                    ),
                    np.ones((7, 7), np.uint8),
                )

                # LAB robust median/IQR color matching on valid non-glare pixels
                ref_lab = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)
                w_lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB).astype(np.float32)
                ok = (vmask > 0.5) & (ref_lab[:, :, 0] < 235) & (w_lab[:, :, 0] < 235)
                if ok.sum() > 1000:
                    for ch_i in range(3):
                        r_med = np.median(ref_lab[:, :, ch_i][ok])
                        w_med = np.median(w_lab[:, :, ch_i][ok])
                        r_iqr = (
                            np.percentile(ref_lab[:, :, ch_i][ok], 75)
                            - np.percentile(ref_lab[:, :, ch_i][ok], 25)
                            + 1e-4
                        )
                        w_iqr = (
                            np.percentile(w_lab[:, :, ch_i][ok], 75)
                            - np.percentile(w_lab[:, :, ch_i][ok], 25)
                            + 1e-4
                        )
                        gain = np.clip(r_iqr / w_iqr, 0.75, 1.35)
                        w_lab[:, :, ch_i] = np.clip((w_lab[:, :, ch_i] - w_med) * gain + r_med, 0, 255)
                    warped = cv2.cvtColor(w_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

                aligned_list.append(warped)
                valid_masks.append(vmask)
                aligned_sources.append(cover_paths[i].name)

    if len(aligned_list) > 1:
        ref_l = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
        stack = np.stack([a.astype(np.float32) for a in aligned_list], axis=0)
        l_stack = np.stack(
            [cv2.cvtColor(a, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32) for a in aligned_list],
            axis=0,
        )
        m_stack = np.stack(valid_masks, axis=0)

        # 1) Alignment-gated noise reduction (avoids ghosting if slight curl exists)
        weights = np.zeros_like(m_stack)
        weights[0] = 1.6
        for k in range(1, len(aligned_list)):
            agree = np.clip(1.0 - (np.abs(l_stack[k] - ref_l) - 6.0) / 14.0, 0.0, 1.0)
            weights[k] = m_stack[k] * agree * 0.75
        denoised = np.sum(stack * weights[:, :, :, None], axis=0) / np.maximum(
            1e-5, np.sum(weights, axis=0)[:, :, None]
        )

        # 2) Glare suppression: replace bright specular highlights with darkest aligned pixel
        l_masked = np.where(m_stack > 0.5, l_stack, 999.0)
        darkest_idx = np.argmin(l_masked, axis=0)
        hh, ww = np.indices(ref.shape[:2])
        darkest_bgr = stack[darkest_idx, hh, ww]
        darkest_l = l_stack[darkest_idx, hh, ww]
        ref_hsv = cv2.cvtColor(ref, cv2.COLOR_BGR2HSV)
        glare_raw = ((ref_l - darkest_l) > 14.0) & (ref_l > 160.0) & (ref_hsv[:, :, 1] < 95)
        glare_mask = cv2.GaussianBlur(glare_raw.astype(np.float32), (21, 21), 0)
        fused = np.clip(
            denoised * (1.0 - glare_mask[:, :, None]) + darkest_bgr * glare_mask[:, :, None],
            0,
            255,
        ).astype(np.uint8)
        method = "opencv_sift_fusion"
    else:
        fused = ref
        method = "opencv_single"

    enhanced_used = "none"
    if enhance_cover == "restore":
        fused = enhance_cover_cv(fused)
        enhanced_used = "restore"
    elif enhance_cover in ("ai", "ai+restore"):
        fused_sd, used_sd = enhance_cover_sdcpp_ai(
            fused, sd_cli=sd_cli, sd_models_dir=sd_models_dir, prefer_q4=prefer_q4
        )
        if used_sd:
            fused = fused_sd
            enhanced_used = "ai_sdcpp"
        elif ollama_url:
            fused, used_ollama = enhance_cover_ollama_ai(fused, ollama_url, model=cover_ai_model)
            enhanced_used = "ai_ollama" if used_ollama else "restore_fallback"
        else:
            fused = enhance_cover_cv(fused)
            enhanced_used = "restore_fallback"
        # Optional: layer deterministic OpenCV sharpness/contrast on top of the conservative AI pass
        if enhance_cover == "ai+restore" and enhanced_used.startswith("ai_"):
            fused = enhance_cover_cv(fused)
            enhanced_used += "+restore"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), fused, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return out_path, {
        "count": len(cover_paths),
        "merged": len(aligned_list),
        "method": method,
        "enhanced": enhanced_used,
        "ref": cover_paths[ref_idx].name,
        "sources": aligned_sources,
        "size": (int(fused.shape[1]), int(fused.shape[0])),
    }


# ---------------------------------------------------------------------------
# Page Orientation and Spine Splitting
# ---------------------------------------------------------------------------

def detect_sideways(im: Image.Image) -> bool:
    """
    Detect whether printed text lines run vertically (sideways, needing 90 deg CCW rotation)
    using directional-squash line periodicity.
    """
    g = im.convert("L")
    g.thumbnail((480, 480))
    w, h = g.size
    g = g.crop((int(w * 0.15), int(h * 0.15), int(w * 0.85), int(h * 0.85)))
    gw, gh = g.size

    h_squash = g.resize((12, gh), Image.Resampling.BILINEAR)
    hpx = h_squash.load()
    h_score = sum(
        (hpx[x, y + 2] - hpx[x, y]) ** 2
        for x in range(12)
        for y in range(gh - 2)
    ) / max(1, 12 * gh)

    v_squash = g.resize((gw, 12), Image.Resampling.BILINEAR)
    vpx = v_squash.load()
    v_score = sum(
        (vpx[x + 2, y] - vpx[x, y]) ** 2
        for y in range(12)
        for x in range(gw - 2)
    ) / max(1, 12 * gw)

    return v_score > h_score * 1.15


def find_spine_x(im: Image.Image, require_valley: bool = False) -> Optional[int]:
    """
    Locate the vertical book spine gutter inside a two-page spread image using
    high-frequency vertical text-stroke density (immune to hands/desk margins and
    uneven lighting across left vs. right pages).
    """
    g = im.convert("L")
    w_orig = g.width
    g.thumbnail((900, 900))
    w, h = g.size
    px = g.load()
    y0, y1 = int(h * 0.18), int(h * 0.82)
    step = 2
    n_rows = max(1, (y1 - y0 - 3) // step)

    stroke = [
        sum(1 for y in range(y0 + 3, y1, step) if abs(px[x, y] - px[x, y - 3]) > 25) / n_rows
        for x in range(w)
    ]

    win = max(5, int(w * 0.015))
    sm = [
        sum(stroke[max(0, x - win) : min(w, x + win + 1)]) / (min(w, x + win + 1) - max(0, x - win))
        for x in range(w)
    ]

    lo, hi = int(w * 0.35), int(w * 0.70)
    best_x = min(range(lo, hi), key=lambda x: sm[x])
    g_val = sm[best_x]

    left_start = int(w * 0.18)
    left_end = max(left_start + 1, best_x - win)
    right_start = min(w - 1, best_x + win)
    right_end = max(right_start + 1, int(w * 0.88))

    left_avg = sum(sm[left_start:left_end]) / (left_end - left_start)
    right_avg = sum(sm[right_start:right_end]) / (right_end - right_start)

    scaled_x = int(best_x * (w_orig / w))
    if not require_valley:
        return scaled_x
    if min(left_avg, right_avg) > 0.12 and g_val < min(left_avg, right_avg) * 0.85:
        return scaled_x
    return None


def trim_adjacent_page_sliver(im: Image.Image) -> Tuple[Image.Image, Optional[str]]:
    """
    Detect and crop off a narrow peeking sliver of the neighboring book page on
    the far left (10%-34%) or far right (66%-92%) of a single-page photograph
    using vertical text-stroke density. Leaves clean single pages untouched.
    Returns (possibly_cropped_image, trim_note_or_None).
    """
    g = im.convert("L")
    w_orig, h_orig = g.size
    g.thumbnail((900, 900))
    w, h = g.size
    px = g.load()
    y0, y1 = int(h * 0.15), int(h * 0.85)
    step = 2
    n_rows = max(1, (y1 - y0 - 3) // step)

    stroke = [
        sum(1 for y in range(y0 + 3, y1, step) if abs(px[x, y] - px[x, y - 3]) > 25) / n_rows
        for x in range(w)
    ]
    win = max(4, int(w * 0.015))
    sm = [
        sum(stroke[max(0, x - win) : min(w, x + win + 1)]) / (min(w, x + win + 1) - max(0, x - win))
        for x in range(w)
    ]

    left_cut, right_cut = 0, w_orig
    notes: List[str] = []

    # Check left sliver zone (10%..34%)
    l_lo, l_hi = int(w * 0.10), int(w * 0.34)
    lx = min(range(l_lo, l_hi), key=lambda x: sm[x])
    l_sliver_end = max(int(w * 0.02) + 1, lx - win)
    l_sliver = sum(sm[int(w * 0.02) : l_sliver_end]) / max(1, l_sliver_end - int(w * 0.02))
    l_main = sum(sm[lx + win : int(w * 0.85)]) / max(1, int(w * 0.85) - (lx + win))
    if l_sliver > 0.09 and l_main > 0.15 and sm[lx] < min(l_sliver, l_main) * 0.65:
        left_cut = int(lx * (w_orig / w))
        notes.append(f"L@{lx/w*100:.0f}%")

    # Check right sliver zone (66%..92%)
    r_lo, r_hi = int(w * 0.66), int(w * 0.92)
    rx = min(range(r_lo, r_hi), key=lambda x: sm[x])
    r_main_end = max(int(w * 0.20) + 1, rx - win)
    r_main = sum(sm[int(w * 0.20) : r_main_end]) / max(1, r_main_end - int(w * 0.20))
    r_sliver = sum(sm[rx + win : int(w * 0.98)]) / max(1, int(w * 0.98) - (rx + win))
    if r_sliver > 0.09 and r_main > 0.15 and sm[rx] < min(r_sliver, r_main) * 0.65:
        right_cut = int(rx * (w_orig / w))
        notes.append(f"R@{rx/w*100:.0f}%")

    if left_cut > 0 or right_cut < w_orig:
        if (right_cut - left_cut) > w_orig * 0.50:
            return im.crop((left_cut, 0, right_cut, h_orig)), ",".join(notes)
    return im, None


def prepare_images(
    input_dir: Path,
    work_dir: Path,
    rotate_mode: str,
    split_mode: str,
    max_image_size: int,
    explicit_cover: Optional[Path],
    no_cover: bool,
    max_pages: Optional[int],
    ollama_url: Optional[str] = None,
    cover_detector: str = "qwen3-vl:8b",
    bookend_check: int = 3,
) -> Tuple[List[Path], List[PreparedPage], Dict[str, str]]:
    """
    Orient, scale, and (if applicable) spine-split all images into work_dir/prepared.
    Also classifies bookend photos (first `bookend_check` and last `bookend_check`)
    to detect duplicate front covers and back covers before OCR.

    Returns (front_cover_paths, prepared_pages, class_cache).
    """
    prep_dir = work_dir / "prepared"
    prep_dir.mkdir(parents=True, exist_ok=True)
    class_cache_file = work_dir / f"page_class_cache_{cover_detector.replace(':', '_')}.json"
    class_cache: Dict[str, str] = json.loads(class_cache_file.read_text()) if class_cache_file.exists() else {}

    raw_files = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if max_pages:
        raw_files = raw_files[:max_pages]
    if not raw_files:
        sys.exit(f"Error: No image files found in {input_dir}")

    front_cover_paths: List[Path] = []
    if not no_cover and explicit_cover is not None:
        front_cover_paths.append(explicit_cover.resolve())

    # Indices of bookend images to classify upfront for front/back covers
    total = len(raw_files)
    bookend_indices: Set[int] = set()
    if not no_cover and explicit_cover is None and bookend_check > 0:
        for i in range(1, min(bookend_check, total) + 1):
            bookend_indices.add(i)
        for i in range(max(1, total - bookend_check + 1), total + 1):
            bookend_indices.add(i)

    prepared: List[PreparedPage] = []
    for idx, src in enumerate(raw_files, 1):
        with Image.open(src) as raw_im:
            im = ImageOps.exif_transpose(raw_im).copy()

        # Explicit full-page illustration/map files (*_map, *_fig, *_illus, *_plate)
        if ILLUS_RE.search(src.stem):
            illus_im = im.convert("RGB")
            illus_im.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
            out_p = prep_dir / f"{idx:04d}_illus.jpg"
            illus_im.save(out_p, "JPEG", quality=90)
            prepared.append(PreparedPage(f"{idx:04d}_illus", src.name, str(src), "illustration", str(out_p)))
            print(f"[{idx}/{total}] {src.name} -> full-page illustration", flush=True)
            continue

        # Bookend cover / back-cover classification
        if idx in bookend_indices:
            if src.name in class_cache:
                kind, det_method = class_cache[src.name], f"{cover_detector} (cached)"
            else:
                kind, det_method = classify_page_kind(im, ollama_url=ollama_url, cover_detector=cover_detector)
                class_cache[src.name] = kind
                class_cache_file.write_text(json.dumps(class_cache, indent=2))

            if kind == "front_cover":
                front_cover_paths.append(src)
                cov_ocr = im.convert("RGB")
                cov_ocr.thumbnail((max_image_size, max_image_size), Image.Resampling.LANCZOS)
                out_p = prep_dir / f"{idx:04d}_cover.jpg"
                cov_ocr.save(out_p, "JPEG", quality=90)
                prepared.append(PreparedPage(f"{idx:04d}_cover", src.name, str(src), "cover", str(out_p)))
                print(f"[{idx}/{total}] {src.name} -> front_cover via {det_method}", flush=True)
                continue
            if kind == "back_cover":
                prepared.append(PreparedPage(f"{idx:04d}_back", src.name, str(src), "back_cover", ""))
                print(f"[{idx}/{total}] {src.name} -> back_cover via {det_method} (excluded from prose)", flush=True)
                continue

        # Apply rotation
        rotated_by_auto = False
        if rotate_mode == "auto":
            if detect_sideways(im):
                im = im.rotate(90, expand=True)
                rotated_by_auto = True
        elif rotate_mode != "0":
            im = im.rotate(int(rotate_mode), expand=True)

        im = im.convert("RGB")
        ar = im.width / max(1, im.height)
        spine: Optional[int] = None
        if split_mode == "always":
            work_im = im.copy()
            work_im.thumbnail((max_image_size * 2, max_image_size * 2), Image.Resampling.LANCZOS)
            spine = find_spine_x(work_im, require_valley=False) or (work_im.width // 2)
            is_spread = True
        elif split_mode == "auto" and ar > 1.05:
            work_im = im.copy()
            work_im.thumbnail((max_image_size * 2, max_image_size * 2), Image.Resampling.LANCZOS)
            spine = find_spine_x(work_im, require_valley=True)
            if spine is not None:
                is_spread = True
            else:
                is_spread = False
                if rotate_mode == "auto" and not rotated_by_auto:
                    im = im.rotate(90, expand=True)
        else:
            is_spread = False

        if is_spread:
            overlap = max(24, work_im.width // 45)
            left_im = work_im.crop((0, 0, min(work_im.width, spine + overlap), work_im.height))
            right_im = work_im.crop((max(0, spine - overlap), 0, work_im.width, work_im.height))
            left_im.thumbnail((max_image_size, max_image_size), Image.Resampling.LANCZOS)
            right_im.thumbnail((max_image_size, max_image_size), Image.Resampling.LANCZOS)

            left_path = prep_dir / f"{idx:04d}_L.jpg"
            right_path = prep_dir / f"{idx:04d}_R.jpg"
            left_im.save(left_path, "JPEG", quality=92)
            right_im.save(right_path, "JPEG", quality=92)
            prepared.append(PreparedPage(f"{idx:04d}_L", src.name, str(src), "left", str(left_path)))
            prepared.append(PreparedPage(f"{idx:04d}_R", src.name, str(src), "right", str(right_path)))
            print(
                f"[{idx}/{total}] {src.name} -> spread split at {spine/work_im.width*100:.0f}% (L + R)",
                flush=True,
            )
        else:
            im, trim_note = trim_adjacent_page_sliver(im)
            im.thumbnail((max_image_size, max_image_size), Image.Resampling.LANCZOS)
            out_p = prep_dir / f"{idx:04d}_S.jpg"
            im.save(out_p, "JPEG", quality=92)
            prepared.append(
                PreparedPage(f"{idx:04d}_S", src.name, str(src), "single", str(out_p), sliver_trimmed=trim_note)
            )
            suffix = f" (trimmed sliver {trim_note})" if trim_note else ""
            print(f"[{idx}/{total}] {src.name} -> single page{suffix}", flush=True)

    return front_cover_paths, prepared, class_cache


# ---------------------------------------------------------------------------
# Ollama API Helpers (OCR, Cleanup, Metadata Inference)
# ---------------------------------------------------------------------------

def ollama_chat(
    ollama_url: str,
    model: str,
    prompt: str,
    image_path: Optional[str] = None,
    num_ctx: int = 8192,
    num_predict: int = 4096,
    timeout: int = 300,
    system_prompt: Optional[str] = None,
    response_format: Optional[Dict] = None,
) -> str:
    messages: List[Dict] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    msg: Dict = {"role": "user", "content": prompt}
    if image_path is not None:
        with open(image_path, "rb") as f:
            msg["images"] = [base64.b64encode(f.read()).decode("utf-8")]
    messages.append(msg)

    payload: Dict = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        },
    }
    if response_format is not None:
        payload["format"] = response_format
    url = ollama_url.rstrip("/") + "/api/chat"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        sys.exit(
            f"Error: Could not reach Ollama at {ollama_url} ({e}).\n"
            f"Make sure Ollama is running and `{model}` is pulled (`ollama pull {model}`)."
        )
    return data.get("message", {}).get("content", "").strip()


def ocr_page(ollama_url: str, model: str, image_path: str, diacritics: bool) -> str:
    if model == "glm-ocr":
        return ollama_chat(
            ollama_url,
            model,
            prompt="Text Recognition:",
            image_path=image_path,
            num_ctx=8192,
            num_predict=4096,
        )

    extra = (
        " Carefully preserve EVERY diacritic, accent mark, and special character verbatim "
        "(such as á, é, í, ó, ú, ä, ë, ö, â, ê, î, ô, û, ā, ē, ī, ō, ū, þ, ð, æ)."
        if diacritics
        else ""
    )
    prompt = (
        "Transcribe all printed text on this book page verbatim. "
        "Preserve paragraph breaks, chapter titles, and scene breaks (* * *). "
        "Wrap italicized words in *asterisks*. "
        "Join words hyphenated across line breaks. "
        "Ignore any partial sliver of an adjacent page peeking in at the edge."
        f"{extra} Output ONLY the transcribed text."
    )
    return ollama_chat(
        ollama_url,
        model,
        prompt=prompt,
        image_path=image_path,
        num_ctx=16384,
        num_predict=8192,
        timeout=360,
    )


CLEANUP_JSON_SCHEMA: Dict = {
    "type": "object",
    "properties": {
        "notes": {"type": "string"},
        "cleaned_text": {"type": "string"},
    },
    "required": ["notes", "cleaned_text"],
}


def _word_set(text: str) -> Set[str]:
    """Return normalized lowercase words, including de-hyphenated joins from line breaks."""
    joined = re.sub(r"([A-Za-z])-\s*([a-z])", r"\1\2", text)
    words = set(re.findall(r"[a-z0-9']+", text.lower()))
    words.update(re.findall(r"[a-z0-9']+", joined.lower()))
    return words


def strip_ungrounded_llm_chatter(raw_text: str, cleaned_text: str, book_title: str = "") -> str:
    """
    Layer 2 guardrail: strip any leading or trailing LLM commentary/preamble/postscript
    (e.g. 'Here is the cleaned page text:', 'Note: I corrected...') that is not grounded
    in the raw OCR source text, plus stray standalone running-header lines matching book_title.
    """
    raw_words = _word_set(raw_text)
    if not raw_words:
        return cleaned_text.strip()

    title_upper = book_title.upper().strip()
    lines = [ln.rstrip() for ln in cleaned_text.strip().splitlines()]

    def is_ungrounded_chatter(line: str, is_edge: bool) -> bool:
        st = line.strip()
        if not st:
            return False
        # Never strip genuine chapter headings
        if CHAPTER_HEAD_RE.match(st) or PROLOGUE_RE.match(st) or st in ("* * *", "***", "---"):
            return False
        # Strip stray standalone running header at top/bottom (e.g. "RINGWORLD")
        if is_edge and title_upper and re.match(
            rf"^(?:\d{{1,4}}\s+)?{re.escape(title_upper)}(?:\s+\d{{1,4}})?$", st, re.I
        ):
            return True
        # Common explicit LLM meta-chatter preambles/postscripts
        if re.match(
            r"^(?:here(?:'s| is) the (?:cleaned|corrected|transcribed)|note:|i (?:have )?(?:cleaned|corrected|removed|rejoined|fixed)|cleaned (?:page )?text:)",
            st,
            re.I,
        ):
            return True
        # Source-grounding check on leading/trailing lines
        if is_edge:
            wds = re.findall(r"[a-z0-9']+", st.lower())
            if len(wds) >= 3:
                overlap = sum(1 for w in wds if w in raw_words) / len(wds)
                if overlap < 0.35:
                    return True
        return False

    # Trim ungrounded lines from top
    while lines:
        if not lines[0].strip():
            lines.pop(0)
            continue
        if is_ungrounded_chatter(lines[0], is_edge=True):
            lines.pop(0)
            continue
        break

    # Trim ungrounded lines from bottom
    while lines:
        if not lines[-1].strip():
            lines.pop()
            continue
        if is_ungrounded_chatter(lines[-1], is_edge=True):
            lines.pop()
            continue
        break

    return "\n".join(lines).strip()


def validate_cleaned_page(raw_text: str, cleaned_text: str, book_title: str = "") -> str:
    """
    Layers 2 & 3 guardrail: strip any ungrounded chatter, restore dropped chapter
    subtitles, and verify paragraph structure & textual fidelity against raw OCR.
    Falls back cleanly to deterministic heuristic_cleanup if the LLM collapsed
    paragraphs or drifted too far from the source text.
    """
    fallback = preserve_chapter_subtitles(raw_text, heuristic_cleanup(raw_text, book_title))
    if not cleaned_text or not cleaned_text.strip():
        return fallback

    scrubbed = strip_ungrounded_llm_chatter(raw_text, cleaned_text, book_title)
    scrubbed = preserve_chapter_subtitles(raw_text, scrubbed)
    if not scrubbed:
        return fallback

    # Guard 1: length sanity check
    if len(scrubbed) < len(raw_text) * 0.45 or len(scrubbed) > len(raw_text) * 1.35:
        return fallback

    # Guard 2: paragraph-collapse check (catches LLM flattening dialogue into 1 run-on paragraph)
    raw_paras = [p for p in re.split(r"\n\s*\n", fallback.strip()) if p.strip()]
    clean_paras = [p for p in re.split(r"\n\s*\n", scrubbed.strip()) if p.strip()]
    if len(raw_paras) >= 4 and len(clean_paras) < max(2, int(len(raw_paras) * 0.55)):
        return fallback

    # Guard 3: punctuation-preservation check (catches LLMs stripping periods or quotes)
    raw_periods = fallback.count(".")
    clean_periods = scrubbed.count(".")
    if raw_periods >= 6 and clean_periods < raw_periods * 0.75:
        return fallback
    raw_quotes = fallback.count('"') + fallback.count("“") + fallback.count("”")
    clean_quotes = scrubbed.count('"') + scrubbed.count("“") + scrubbed.count("”")
    if raw_quotes >= 4 and clean_quotes < raw_quotes * 0.75:
        return fallback

    # Guard 4: source-grounding fidelity check (allows legitimately removing margin slivers
    # while rejecting paraphrasing or hallucinated text)
    raw_words = _word_set(raw_text)
    clean_words = re.findall(r"[a-z0-9']+", scrubbed.lower())
    if clean_words and raw_words:
        grounded_frac = sum(1 for w in clean_words if w in raw_words) / len(clean_words)
        if grounded_frac < 0.88:
            return fallback

    return scrubbed


def cleanup_with_llama(
    ollama_url: str,
    cleanup_model: str,
    raw_text: str,
    book_title: str,
    diacritics: bool,
) -> str:
    """
    Use llama3.1 with grammar-constrained Structured JSON Output (Layer 1) plus
    source-grounded chatter stripping & fidelity guardrails (Layers 2-3) to fix
    OCR artifacts without altering prose or leaking conversational chatter.
    """
    if not raw_text.strip() or len(raw_text.strip()) < 40:
        return raw_text.strip()

    diacritic_note = (
        "- Preserve ALL diacritics, accents, and non-English/fictional spellings exactly (e.g., Fëanor, Khazad-dûm, Lórien). NEVER strip accents.\n"
        if diacritics
        else "- Keep fictional/proper names and unusual spellings intact.\n"
    )
    system_prompt = (
        "You are a precision OCR post-processor for book pages.\n"
        f"Book title (for stripping running headers): {book_title or 'Unknown'}\n\n"
        "Respond with a JSON object containing two fields:\n"
        '1. "notes": brief private scratchpad of edits made (discarded by caller).\n'
        '2. "cleaned_text": ONLY the cleaned book page text—NEVER include preambles, commentary, or notes here.\n\n'
        "STRICT RULES FOR cleaned_text:\n"
        "- Do NOT summarize, paraphrase, add, or rewrite any sentences.\n"
        "- PRESERVE all paragraph breaks (blank lines between paragraphs, especially dialogue).\n"
        "- Rejoin words split by line-break hyphens (e.g. 'bug-proof' -> 'bugproof' if hyphenated across a line, 'Gum-midgy' -> 'Gummidgy'). Keep genuine compound hyphens.\n"
        "- Remove any garbled partial-line fragments from an adjacent page margin peeking into the edge.\n"
        "- Remove running page headers (like the book title or chapter title repeated at the very top) and standalone page numbers, EXCEPT ALWAYS KEEP real 'CHAPTER N' headings AND the chapter title/subtitle line immediately beneath 'CHAPTER N' (even if the chapter title is identical to the book title!).\n"
        "- Preserve scene breaks (* * *), dialogue quotes, and any *italics*.\n"
        f"{diacritic_note}"
    )
    resp = ollama_chat(
        ollama_url,
        cleanup_model,
        prompt=raw_text,
        system_prompt=system_prompt,
        response_format=CLEANUP_JSON_SCHEMA,
        num_ctx=8192,
        num_predict=4096,
    )

    cleaned = ""
    try:
        parsed = json.loads(resp)
        if isinstance(parsed, dict):
            cleaned = str(parsed.get("cleaned_text", "")).strip()
    except json.JSONDecodeError:
        # Fallback if a custom model ignored JSON formatting
        cleaned = resp

    return validate_cleaned_page(raw_text, cleaned, book_title)


def preserve_chapter_subtitles(raw_text: str, cleaned_text: str) -> str:
    """
    Safeguard against LLM or heuristic cleanup accidentally stripping a chapter's
    subtitle right below 'CHAPTER N' (e.g., when a chapter's title matches
    the book's own title). Restores the subtitle from raw_text if it was dropped.
    """
    raw_blocks = [b.strip() for b in re.split(r"\n\s*\n", raw_text.strip()) if b.strip()]
    clean_blocks = [b.strip() for b in re.split(r"\n\s*\n", cleaned_text.strip()) if b.strip()]
    if not raw_blocks or not clean_blocks:
        return cleaned_text

    # Map normalized "CHAPTER N" -> subtitle from raw_text
    raw_subtitles: Dict[str, str] = {}
    for i, blk in enumerate(raw_blocks):
        m = CHAPTER_HEAD_RE.match(blk)
        if m and not m.group(2).strip() and i + 1 < len(raw_blocks):
            cand_sub = raw_blocks[i + 1].strip()
            if len(cand_sub) < 80 and not cand_sub.endswith(".") and "\n" not in cand_sub:
                raw_subtitles[f"chapter {m.group(1).lower()}"] = cand_sub

    if not raw_subtitles:
        return cleaned_text

    out_blocks: List[str] = []
    i = 0
    while i < len(clean_blocks):
        blk = clean_blocks[i]
        out_blocks.append(blk)
        m = CHAPTER_HEAD_RE.match(blk)
        if m and not m.group(2).strip():
            key = f"chapter {m.group(1).lower()}"
            expected_sub = raw_subtitles.get(key)
            if expected_sub:
                next_blk = clean_blocks[i + 1] if i + 1 < len(clean_blocks) else ""
                if next_blk.lower() != expected_sub.lower():
                    # Check that next_blk looks like body prose (meaning subtitle was dropped)
                    if len(next_blk) >= 80 or next_blk.endswith(".") or not next_blk:
                        out_blocks.append(expected_sub)
        i += 1
    return "\n\n".join(out_blocks)


def parse_printed_toc(records: List[Dict]) -> Dict[int, Tuple[str, Optional[int]]]:
    """
    Parse a printed Table of Contents page in the front matter (if present) into
    {chapter_number: (chapter_title, printed_page_num_or_None)}.
    """
    toc_map: Dict[int, Tuple[str, Optional[int]]] = {}
    for rec in records[:15]:
        txt = rec.get("raw_text", "")
        if "TABLE OF CONTENTS" not in txt.upper() and not re.search(r"^\s*CONTENTS\s*$", txt, re.I | re.M):
            continue
        # Join wrapped title lines (lines not starting with a chapter number)
        raw_lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        merged_lines: List[str] = []
        for ln in raw_lines:
            if re.match(r"^(?:TABLE OF CONTENTS|CONTENTS|CHAPTER)\b", ln, re.I):
                continue
            if re.match(r"^\d{1,3}[.)\s]", ln):
                merged_lines.append(ln)
            elif merged_lines:
                merged_lines[-1] += " " + ln
        for ln in merged_lines:
            m = re.match(r"^(\d{1,3})\s*[.)]?\s+(.+?)(?:\s*\.{2,}\s*|\s+)(\d{1,4})?\s*$", ln)
            if m:
                num = int(m.group(1))
                title = re.sub(r"\s*\.{2,}\s*$", "", m.group(2)).strip()
                pg = int(m.group(3)) if m.group(3) else None
                if title and num not in toc_map:
                    toc_map[num] = (title.title() if title.isupper() else title, pg)
        if toc_map:
            break
    return toc_map


def is_publisher_ad_page(text: str) -> bool:
    """Detect paperback publisher mail-order advertisement / order-coupon pages."""
    if not text.strip():
        return False
    hits = sum(1 for rx in PUBLISHER_AD_SIGNALS if rx.search(text))
    return hits >= 2


def strip_trailing_publisher_ads(pages: List[Dict]) -> List[Dict]:
    """Remove trailing paperback mail-order ad pages at the very end of the book (ignoring trailing covers)."""
    drop_indices: Set[int] = set()
    for idx in range(len(pages) - 1, -1, -1):
        rec = pages[idx]
        if rec["side"] in ("cover", "back_cover"):
            continue
        if rec["side"] == "illustration":
            break
        txt = rec.get("raw_text", "") or rec.get("clean_text", "")
        if is_publisher_ad_page(txt):
            print(f"  Trailing publisher ad page excluded: {rec['page_id']} ({rec['source_file']})", flush=True)
            drop_indices.add(idx)
        else:
            break
    return [p for i, p in enumerate(pages) if i not in drop_indices]


def _chapter_number_from_text(text: str) -> List[int]:
    """Return all integer chapter numbers announced as headings inside a page's text."""
    nums: List[int] = []
    for blk in re.split(r"\n\s*\n", text.strip()):
        blk = blk.strip()
        if not blk or len(blk) >= 90 or blk.startswith(('"', "“", "'", "‘")):
            continue
        m = CHAPTER_HEAD_RE.match(blk)
        if m and m.group(1).isdigit():
            nums.append(int(m.group(1)))
    return nums


def ocr_top_crop(ollama_url: str, model: str, image_path: str, diacritics: bool) -> str:
    """Run OCR on just the top 42% of a page to recover chapter headings skipped above whitespace."""
    with Image.open(image_path) as im:
        top = im.convert("RGB").crop((0, 0, im.width, max(100, int(im.height * 0.42))))
        buf = io.BytesIO()
        top.save(buf, format="JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    prompt = "Text Recognition:" if model == "glm-ocr" else (
        "Transcribe the chapter heading and opening lines at the top of this page verbatim. Output ONLY the text."
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt, "images": [b64]}],
        "stream": False,
        "options": {"temperature": 0.0, "num_ctx": 8192, "num_predict": 1024},
    }
    url = ollama_url.rstrip("/") + "/api/chat"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("message", {}).get("content", "").strip()


def recover_missing_chapters(
    pages: List[Dict],
    toc_map: Dict[int, Tuple[str, Optional[int]]],
    work_dir: Path,
    ollama_url: Optional[str],
    ocr_model: str,
    diacritics: bool,
) -> List[Dict]:
    """
    Detect numerical gaps in the chapter sequence (e.g., Chapter 15 followed directly
    by Chapter 17) and recover dropped chapter headings by re-OCR'ing the top 42% of
    candidate pages in the gap span (prioritizing short chapter-opener pages or pages
    matching the printed TOC page number).
    """
    if not ollama_url:
        return pages

    # Map chapter number -> index in `pages`
    ch_positions: Dict[int, int] = {}
    for idx, rec in enumerate(pages):
        if rec["side"] in ("cover", "back_cover", "illustration"):
            continue
        txt = rec.get("clean_text") or rec.get("raw_text", "")
        if "TABLE OF CONTENTS" in txt.upper():
            continue
        for num in _chapter_number_from_text(txt):
            if num not in ch_positions:
                ch_positions[num] = idx

    if len(ch_positions) < 2:
        return pages

    max_ch = max(max(ch_positions.keys()), max(toc_map.keys()) if toc_map else 0)
    missing = [n for n in range(1, max_ch + 1) if n not in ch_positions]
    if not missing:
        return pages

    top_cache_file = work_dir / f"top_crop_cache_{ocr_model.replace(':', '_')}.json"
    top_cache: Dict[str, str] = json.loads(top_cache_file.read_text()) if top_cache_file.exists() else {}

    for target in missing:
        prev_nums = [n for n in ch_positions if n < target]
        next_nums = [n for n in ch_positions if n > target]
        lo_idx = ch_positions[max(prev_nums)] + 1 if prev_nums else 0
        hi_idx = ch_positions[min(next_nums)] if next_nums else len(pages)
        if lo_idx >= hi_idx:
            continue

        expected_pg = toc_map.get(target, ("", None))[1]

        # Rank candidate pages in [lo_idx, hi_idx) — chapter openers have top whitespace (fewer chars)
        candidates: List[Tuple[int, int]] = []
        for idx in range(lo_idx, hi_idx):
            rec = pages[idx]
            if rec["side"] in ("cover", "back_cover", "illustration") or not rec.get("image_path"):
                continue
            raw_txt = rec.get("raw_text", "")
            pg_num = extract_page_number(raw_txt)
            # Priority 0: exact TOC printed page match; Priority 1: short page (<1650 chars); Priority 2: all others
            if expected_pg is not None and pg_num == expected_pg:
                prio = 0
            elif len(raw_txt) < 1650:
                prio = 1
            else:
                prio = 2
            candidates.append((prio, idx))
        candidates.sort(key=lambda t: (t[0], len(pages[t[1]].get("raw_text", ""))))

        print(f"  Detected missing Chapter {target}; inspecting {min(len(candidates), 8)} candidate page(s)...", flush=True)
        recovered = False
        for _, idx in candidates[:8]:
            rec = pages[idx]
            pid = rec["page_id"]
            if pid in top_cache:
                top_txt = top_cache[pid]
            else:
                try:
                    top_txt = ocr_top_crop(ollama_url, ocr_model, rec["image_path"], diacritics)
                except Exception:
                    continue
                top_cache[pid] = top_txt
                top_cache_file.write_text(json.dumps(top_cache, indent=2))

            top_blocks = [b.strip() for b in re.split(r"\n\s*\n", top_txt.strip()) if b.strip()]
            for bi, blk in enumerate(top_blocks):
                m = CHAPTER_HEAD_RE.match(blk)
                if m and m.group(1).isdigit() and int(m.group(1)) == target:
                    subtitle = m.group(2).strip()
                    if not subtitle and bi + 1 < len(top_blocks):
                        nxt = top_blocks[bi + 1].strip()
                        if len(nxt) < 80 and not nxt.endswith("."):
                            subtitle = nxt
                    header_prefix = f"CHAPTER {target}\n\n{subtitle}\n\n" if subtitle else f"CHAPTER {target}\n\n"
                    rec["raw_text"] = header_prefix + rec.get("raw_text", "").lstrip()
                    if rec.get("clean_text") is not None:
                        rec["clean_text"] = header_prefix + rec["clean_text"].lstrip()
                    ch_positions[target] = idx
                    print(
                        f"    Recovered Chapter {target}"
                        + (f": {subtitle}" if subtitle else "")
                        + f" on {pid} ({rec['source_file']})",
                        flush=True,
                    )
                    recovered = True
                    break
            if recovered:
                break

    return pages


HYPHEN_DECISION_SCHEMA: Dict = {
    "type": "object",
    "properties": {
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "token": {"type": "string"},
                    "action": {"type": "string", "enum": ["join", "keep"]},
                },
                "required": ["token", "action"],
            },
        }
    },
    "required": ["decisions"],
}


def heuristic_cleanup(
    raw_text: str,
    book_title: str = "",
    chapter_titles: Optional[Set[str]] = None,
) -> str:
    """
    Deterministic page cleanup: strips running headers (book title, known chapter
    titles from TOC, numbered all-caps headers), standalone page numbers, and
    rejoins explicit end-of-line hyphens (-\\n) while preserving 100% of prose
    punctuation and chapter subtitles right below 'CHAPTER N'.
    """
    lines = raw_text.splitlines()
    title_upper = book_title.upper().strip()
    ch_title_set = {t.upper().strip() for t in (chapter_titles or set()) if t.strip()}
    out_lines: List[str] = []
    prev_was_chapter_head = False

    for i, ln in enumerate(lines):
        st = ln.strip()
        if not st:
            out_lines.append(ln)
            continue

        # Preserve chapter heading and the subtitle line immediately underneath it
        m_ch = CHAPTER_HEAD_RE.match(st)
        if m_ch and len(st) < 90 and not st.startswith(('"', "“", "'", "‘")):
            out_lines.append(ln)
            prev_was_chapter_head = not bool(m_ch.group(2).strip())
            continue
        if prev_was_chapter_head:
            out_lines.append(ln)
            prev_was_chapter_head = False
            continue

        # Strip standalone page numbers at very top/bottom
        if (i < 2 or i >= len(lines) - 2) and re.match(r"^\d{1,4}$", st):
            continue
        # Strip running header containing book title (+ optional page number)
        if title_upper and re.match(
            rf"^(?:\d{{1,4}}\s+)?{re.escape(title_upper)}(?:\s+\d{{1,4}})?$", st, re.I
        ):
            if i < 3 or re.search(r"\d", st) or st.isupper():
                continue
        # Strip all-caps running chapter header matching parsed TOC/chapter titles (even without page num)
        st_no_num = re.sub(r"^\d{1,4}\s+|\s+\d{1,4}$", "", st).strip()
        if st.isupper() and st_no_num in ch_title_set:
            continue
        # Strip any numbered all-caps running header (e.g. "AND HIS MOTLEY CREW 17" or "16 RINGWORLD")
        if re.match(r"^[A-Z][A-Z\s'\-]{3,}\s+\d{1,4}$", st):
            continue
        if re.match(r"^\d{1,4}\s+[A-Z][A-Z\s'\-]{3,}$", st):
            continue
        out_lines.append(ln)

    text = "\n".join(out_lines).strip()
    # Rejoin explicit end-of-line hyphens (word-\nword -> wordword)
    text = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", text)
    return text


def _is_neighbor_sliver_block(block: str, neighbor_text: str) -> bool:
    """Return True if a trailing/leading block is a truncated adjacent-page margin sliver."""
    st = block.strip()
    if not st or not neighbor_text.strip():
        return False
    if CHAPTER_HEAD_RE.match(st) or PROLOGUE_RE.match(st):
        return False

    b_words = re.findall(r"[a-z]{2,}", st.lower())
    if len(b_words) < 3:
        return False
    n_words = set(re.findall(r"[a-z]{2,}", neighbor_text.lower()))
    if not n_words:
        return False

    n_toks = re.sub(r"[^a-z\s]", " ", neighbor_text.lower()).split()
    n_bigrams = {(n_toks[i], n_toks[i + 1]) for i in range(len(n_toks) - 1)}

    prefix_or_exact = 0
    truncated_hits = 0
    for w in b_words:
        if w in n_words:
            prefix_or_exact += 1
        elif len(w) >= 3 and any(
            (nw.startswith(w) or (len(w) >= 4 and nw.endswith(w))) and len(nw) > len(w)
            for nw in n_words
        ):
            prefix_or_exact += 1
            truncated_hits += 1
    word_match = prefix_or_exact / len(b_words)

    b_toks = re.sub(r"[^a-z\s]", " ", st.lower()).split()
    stop_bi = {
        ("of", "the"), ("in", "the"), ("to", "the"), ("on", "the"), ("at", "the"),
        ("and", "the"), ("for", "the"), ("he", "was"), ("it", "was"), ("in", "a"),
    }
    sig_bi = [(b_toks[i], b_toks[i + 1]) for i in range(len(b_toks) - 1) if (b_toks[i], b_toks[i + 1]) not in stop_bi]
    bi_match = sum(1 for bg in sig_bi if bg in n_bigrams) / max(1, len(sig_bi))

    # High bigram + word/prefix match, OR multiple truncated word fragments matching neighbor
    return (bi_match >= 0.25 and word_match >= 0.72) or (truncated_hits >= 2 and word_match >= 0.72)


def strip_cross_page_slivers(pages: List[Dict]) -> List[Dict]:
    """
    Backup text-level safety net: strip trailing fragments on page N that are truncated
    margin slivers of page N+1, and leading fragments that are slivers of page N-1.
    """
    text_indices = [
        i for i, p in enumerate(pages)
        if p["side"] not in ("cover", "back_cover", "illustration") and p.get("clean_text", "").strip()
    ]
    orig_texts = {i: pages[i]["clean_text"] for i in text_indices}
    stripped_total = 0

    for pos, idx in enumerate(text_indices):
        blocks = [b.strip() for b in re.split(r"\n\s*\n", orig_texts[idx].strip()) if b.strip()]
        if len(blocks) <= 1:
            continue
        changed = False

        # Check trailing blocks against next page
        if pos + 1 < len(text_indices):
            nxt_txt = orig_texts[text_indices[pos + 1]]
            while len(blocks) > 1 and _is_neighbor_sliver_block(blocks[-1], nxt_txt):
                blocks.pop()
                stripped_total += 1
                changed = True

        # Check leading blocks against previous page
        if pos - 1 >= 0:
            prev_txt = orig_texts[text_indices[pos - 1]]
            while len(blocks) > 1 and _is_neighbor_sliver_block(blocks[0], prev_txt):
                blocks.pop(0)
                stripped_total += 1
                changed = True

        if changed:
            pages[idx]["clean_text"] = "\n\n".join(blocks)

    if stripped_total:
        print(f"  Stripped {stripped_total} cross-page margin sliver block(s).", flush=True)
    return pages


HYPHEN_COMPOUND_PREFIXES = {
    "self", "half", "non", "ex", "near", "all", "well", "ill", "mid", "sub", "pre", "post",
    "anti", "semi", "multi", "quasi", "pseudo", "co", "by", "re", "un", "over", "under", "out",
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred", "thousand",
    "first", "second", "third", "fourth", "fifth", "tenth", "double", "triple", "single",
    "high", "low", "long", "short", "full", "wide", "deep", "hard", "soft", "cold", "hot",
    "dark", "light", "bright", "black", "white", "red", "blue", "green", "gray", "grey", "silver", "gold",
}
HYPHEN_COMPOUND_SUFFIXES = {
    "looking", "sounding", "tasting", "smelling", "feeling", "acting", "making", "getting",
    "winning", "sending", "turning", "glowing", "shining", "using", "sleeping", "moving",
    "colored", "shaped", "sized", "covered", "haired", "eyed", "legged", "handed", "fingered",
    "toothed", "headed", "necked", "armed", "sided", "ended", "blooded", "minded", "hearted",
    "powered", "built", "made", "born", "bred", "based", "laden", "dulled", "induced", "tapered",
    "equipped", "knobbed", "maned", "curled", "drawn", "circuited", "lit", "burnt", "struck",
    "like", "style", "type", "free", "proof", "wide", "deep", "high", "long", "old", "odd",
    "conscious", "confident", "hour", "year", "inch", "foot", "pound", "story", "day", "night",
    "and", "or", "to", "of", "for", "from", "on", "off", "in", "out", "up", "down", "than", "a",
}


def _is_obvious_compound_or_stutter(tok: str, corpus_words: Counter) -> bool:
    """Return True if a hyphenated token is clearly a stutter, compound, or two standalone corpus words."""
    parts = tok.split("-")
    if len(parts) != 2:
        return True
    left, right = parts[0].lower(), parts[1].lower()
    # Single-letter prefix (X-rays, E-flat, a-quarter) or stutter/elongation (N-no, Ah-h, Ye-es, U-u, k-k)
    if len(left) == 1 or len(right) == 1:
        return True
    if len(left) <= 2 and (right.startswith(left) or left.startswith(right) or left == right):
        return True
    if len(right) <= 2 and (left.endswith(right) or right == left):
        return True
    if len(left) <= 2 and len(right) <= 2 and left[-1] == right[0]:
        return True
    if left in HYPHEN_COMPOUND_PREFIXES or right in HYPHEN_COMPOUND_SUFFIXES:
        return True
    # Both halves appear independently >=2 times in the book's own vocabulary -> compound, not syllable break
    if len(left) >= 3 and len(right) >= 3 and corpus_words.get(left, 0) >= 2 and corpus_words.get(right, 0) >= 2:
        return True
    return False


def _query_llama_hyphens(
    ollama_url: str,
    cleanup_model: str,
    batch: List[Tuple[str, str]],
    diacritics: bool,
) -> Dict[str, str]:
    """Ask llama3.1 conservatively whether each single-occurrence hyphenated word should join or keep."""
    system_prompt = (
        "You are an expert book copyeditor resolving OCR line-wrap hyphens.\n"
        "For each hyphenated token and its brief context, choose:\n"
        '- "join": ONLY when the hyphen splits ONE single standard closed word across a syllable break '
        'where at least one half is NOT a standalone English word '
        '(e.g., "con-tagious" -> join, "thick-ening" -> join, "xeno-phobic" -> join, '
        '"extermi-nation" -> join, "Gum-midgy" -> join).\n'
        '- "keep": for ALL compound words, compound adjectives/modifiers, two-word inventions, '
        'stutters, or hyphenated proper names '
        '(e.g., "bark-brown", "comic-book", "ship-slippers", "orange-furred", "orchid-thing", '
        '"Wind-borne", "Finagle-sired", "Speaker-To-Animals", "Khazad-dûm").\n'
        'Be STRICTLY CONSERVATIVE: if both halves are recognizable words or it is a hyphenated compound '
        'or modifier, ALWAYS choose "keep".\n'
        "Respond strictly matching the JSON schema."
    )
    if diacritics:
        system_prompt += "\nBe extra careful with fantasy/foreign proper names containing diacritics—keep legitimate name hyphens."

    lines = [f'{i + 1}. token="{tok}" | context="{ctx}"' for i, (tok, ctx) in enumerate(batch)]
    resp = ollama_chat(
        ollama_url,
        cleanup_model,
        prompt="\n".join(lines),
        system_prompt=system_prompt,
        response_format=HYPHEN_DECISION_SCHEMA,
        num_ctx=4096,
        num_predict=2048,
    )
    out: Dict[str, str] = {}
    try:
        parsed = json.loads(resp)
        for item in parsed.get("decisions", []):
            tok = str(item.get("token", "")).strip()
            act = str(item.get("action", "")).strip().lower()
            if tok and act in ("join", "keep"):
                out[tok] = act
    except Exception:
        pass
    return out


def surgical_hyphen_cleanup(
    pages: List[Dict],
    ollama_url: Optional[str],
    cleanup_model: str,
    work_dir: Path,
    diacritics: bool,
    use_llm: bool = True,
) -> Tuple[List[Dict], Dict[str, int]]:
    """
    Nearly infallible hyphen cleanup combining book-wide corpus consistency,
    deterministic English compound/stutter guards, and conservative surgical llama3.1 decisions:
      1. Book-corpus auto-join: if `tok.replace('-', '')` already appears unhyphenated
         elsewhere in the book (and is at least as frequent as the hyphenated form), join it.
      2. Book-corpus auto-keep: if `tok` appears hyphenated 2+ times across the book,
         it is almost certainly a real compound/proper noun -> keep it.
      3. Deterministic compound/stutter guard: if `tok` is a stutter (`Ye-es`), known English
         compound prefix/suffix (`cold-blooded`, `self-conscious`, `two-hundred`), or both
         halves appear independently >=2 times in the book -> auto-keep.
      4. Remaining single-occurrence syllable-split candidates -> conservative batched llama3.1
         JSON classification (join vs. keep).
      5. Hard invariant: replacements ONLY remove the hyphen from matched tokens,
         making dropped periods, dropped quotes, word hallucinations, and LLM chatter
         mathematically impossible.
    """
    text_pages = [
        p for p in pages
        if p["side"] not in ("cover", "back_cover", "illustration") and p.get("clean_text", "").strip()
    ]
    unhyphenated_counts: Counter = Counter()
    corpus_words: Counter = Counter()
    hyphenated_counts: Counter = Counter()
    hyphenated_lower_counts: Counter = Counter()
    token_contexts: Dict[str, str] = {}

    hy_rx = re.compile(r"\b([A-Za-z]+-[a-z]+)\b")
    word_rx = re.compile(r"\b([A-Za-z]{2,})\b")

    for p in text_pages:
        txt = p["clean_text"]
        for w in word_rx.findall(txt):
            wl = w.lower()
            corpus_words[wl] += 1
            if len(wl) >= 4:
                unhyphenated_counts[wl] += 1
        for m in hy_rx.finditer(txt):
            tok = m.group(1)
            hyphenated_counts[tok] += 1
            hyphenated_lower_counts[tok.lower()] += 1
            if tok not in token_contexts:
                s = max(0, m.start() - 35)
                e = min(len(txt), m.end() + 35)
                token_contexts[tok] = re.sub(r"\s+", " ", txt[s:e]).strip()

    joins: Dict[str, str] = {}
    ambiguous: List[Tuple[str, str]] = []
    stats = {"corpus_joined": 0, "corpus_kept": 0, "llm_joined": 0, "llm_kept": 0}

    for tok, hy_cnt in sorted(hyphenated_counts.items()):
        joined = tok.replace("-", "")
        unhy_cnt = unhyphenated_counts.get(joined.lower(), 0)
        total_hy_cnt = hyphenated_lower_counts[tok.lower()]
        # Rule 1: Author uses the unhyphenated word elsewhere in the book
        if unhy_cnt > 0 and (total_hy_cnt == 1 or unhy_cnt >= total_hy_cnt * 2):
            joins[tok] = joined
            stats["corpus_joined"] += 1
        # Rule 2: Hyphenated form repeats across the book (case-insensitively) -> genuine compound/name
        elif total_hy_cnt >= 2:
            stats["corpus_kept"] += 1
        # Rule 3: Obvious English compound, stutter, or two standalone book-vocabulary words -> keep
        elif _is_obvious_compound_or_stutter(tok, corpus_words):
            stats["corpus_kept"] += 1
        # Rule 4: Single-occurrence ambiguous syllable-split candidate -> ask llama3.1 conservatively
        else:
            ambiguous.append((tok, token_contexts[tok]))

    if use_llm and ollama_url and ambiguous:
        hy_cache_file = work_dir / f"hyphen_cache_v2_{cleanup_model.replace(':', '_')}.json"
        hy_cache: Dict[str, str] = json.loads(hy_cache_file.read_text()) if hy_cache_file.exists() else {}

        to_query = [(t, c) for t, c in ambiguous if t not in hy_cache]
        batch_size = 25
        for i in range(0, len(to_query), batch_size):
            batch = to_query[i : i + batch_size]
            decisions = _query_llama_hyphens(ollama_url, cleanup_model, batch, diacritics)
            for tok, _ in batch:
                hy_cache[tok] = decisions.get(tok, "keep")
            hy_cache_file.write_text(json.dumps(hy_cache, indent=2))

        for tok, _ in ambiguous:
            if hy_cache.get(tok) == "join":
                joins[tok] = tok.replace("-", "")
                stats["llm_joined"] += 1
            else:
                stats["llm_kept"] += 1

    # Apply ONLY verified hyphen-removal replacements (strict invariant)
    if joins:
        pat = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(joins.keys(), key=len, reverse=True)) + r")\b")
        for p in text_pages:
            p["clean_text"] = pat.sub(lambda m: joins[m.group(1)], p["clean_text"])

    return pages, stats


def infer_metadata(
    ollama_url: str,
    cleanup_model: str,
    front_texts: List[str],
    fallback_title: str,
) -> Tuple[str, str]:
    """Infer (title, author) from front matter pages using llama3.1 with regex fallback."""
    combined = "\n\n---\n\n".join(t[:1200] for t in front_texts[:8] if t.strip())
    title, author = "", ""

    if combined:
        prompt = (
            "Extract the book title and author name from these OCR'd front-matter/cover pages.\n"
            'Return ONLY a JSON object with keys "title" and "author" (strings). '
            "Do not include publisher names, series names, or awards.\n\n"
            f"{combined[:5000]}"
        )
        try:
            resp = ollama_chat(ollama_url, cleanup_model, prompt=prompt, num_ctx=4096, num_predict=150)
            m = re.search(r"\{.*\}", resp, re.DOTALL)
            if m:
                parsed = json.loads(m.group(0))
                title = str(parsed.get("title", "")).strip()
                author = str(parsed.get("author", "")).strip()
        except Exception:
            pass

        if not author:
            m = re.search(r"Copyright\s*(?:©|\(c\))?\s*\d{4}\s+by\s+([A-Z][A-Za-z.\s'-]{2,40})", combined)
            if not m:
                m = re.search(r"\bBy\s+([A-Z][A-Za-z.\s'-]{2,40})", combined)
            if m:
                author = m.group(1).strip().rstrip(".,;")

    if not title:
        title = fallback_title
    if not author:
        author = "Unknown Author"
    return title, author


# ---------------------------------------------------------------------------
# Mid-Sequence Cover Catcher, Deduplication, Chapter Splitting & Stitching
# ---------------------------------------------------------------------------

def screen_low_text_for_covers(
    records: List[Dict],
    front_cover_paths: List[Path],
    class_cache: Dict[str, str],
    work_dir: Path,
    ollama_url: Optional[str],
    cover_detector: str,
    no_cover: bool,
    low_text_threshold: int = 500,
) -> Tuple[List[Dict], List[Path]]:
    """
    Efficiently catch duplicate front covers or back covers anywhere in the middle
    of the photo sequence by only sending low-text (<500 chars) or cover-hinted
    pages (that weren't already classified as bookends) to qwen3-vl:8b.
    """
    if no_cover:
        return records, front_cover_paths

    class_cache_file = work_dir / f"page_class_cache_{cover_detector.replace(':', '_')}.json"
    known_covers: Set[str] = {str(p.resolve()) for p in front_cover_paths}
    checked_sources: Set[str] = set(class_cache.keys())
    out_records: List[Dict] = []

    for rec in records:
        if rec["side"] in ("cover", "back_cover", "illustration"):
            out_records.append(rec)
            continue

        txt = rec.get("raw_text", "").strip()
        src_name = rec["source_file"]
        src_path = Path(rec["source_path"])
        is_candidate = (
            rec["side"] == "single"
            and src_name not in checked_sources
            and (len(txt) < low_text_threshold or bool(COVER_TEXT_HINT_RE.search(txt)))
            and not CHAPTER_HEAD_RE.match(txt)
            and "TABLE OF CONTENTS" not in txt.upper()
            and not re.search(r"Copyright\s*(?:©|\(c\))|All rights reserved", txt, re.I)
        )
        if is_candidate and src_path.exists():
            with Image.open(src_path) as raw_im:
                im = ImageOps.exif_transpose(raw_im).copy()
            kind, method = classify_page_kind(im, ollama_url=ollama_url, cover_detector=cover_detector)
            class_cache[src_name] = kind
            checked_sources.add(src_name)
            class_cache_file.write_text(json.dumps(class_cache, indent=2))
            if kind == "front_cover":
                if str(src_path.resolve()) not in known_covers:
                    front_cover_paths.append(src_path)
                    known_covers.add(str(src_path.resolve()))
                rec["side"] = "cover"
                print(f"  Mid-sequence cover detected via {method}: {src_name}", flush=True)
            elif kind == "back_cover":
                rec["side"] = "back_cover"
                print(f"  Mid-sequence back cover excluded via {method}: {src_name}", flush=True)
        out_records.append(rec)

    return out_records, front_cover_paths


def extract_page_number(text: str) -> Optional[int]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None
    for candidate in (lines[0], lines[-1]):
        m = re.match(r"^(\d{1,4})(?:\s+[A-Z][A-Z\s'\-]+)?$", candidate)
        if m:
            return int(m.group(1))
        m = re.match(r"^[A-Z][A-Z\s'\-]+\s+(\d{1,4})$", candidate)
        if m:
            return int(m.group(1))
    return None


def deduplicate_pages(items: List[Dict]) -> List[Dict]:
    """Remove duplicate/retake pages (keeping the longer, more complete transcription)."""
    kept: List[Dict] = []
    for item in items:
        if item["side"] in ("cover", "back_cover", "illustration"):
            kept.append(item)
            continue

        txt = item["raw_text"].strip()
        if not txt:
            continue

        is_dup = False
        for back in range(1, min(4, len(kept)) + 1):
            prev = kept[-back]
            if prev["side"] in ("cover", "back_cover", "illustration"):
                continue
            p_txt = prev["raw_text"].strip()
            p_num = extract_page_number(p_txt)
            c_num = extract_page_number(txt)
            sim = difflib.SequenceMatcher(None, p_txt[:1200].lower(), txt[:1200].lower()).ratio()
            if sim > 0.62 or (p_num is not None and p_num == c_num and sim > 0.35):
                is_dup = True
                if len(txt) > len(p_txt):
                    print(
                        f"  Duplicate detected: replacing {prev['source_file']} ({prev['side']}) "
                        f"with fuller retake {item['source_file']} ({item['side']}) [sim={sim:.2f}]",
                        flush=True,
                    )
                    kept[-back] = item
                else:
                    print(
                        f"  Duplicate detected: skipping {item['source_file']} ({item['side']}) "
                        f"[duplicate of {prev['source_file']}, sim={sim:.2f}]",
                        flush=True,
                    )
                break
        if not is_dup:
            kept.append(item)
    return kept


def stitch_paragraphs(blocks_a: List[str], blocks_b: List[str]) -> List[str]:
    """Join a sentence split across a page boundary when appropriate."""
    if not blocks_a or not blocks_b:
        return blocks_a + blocks_b
    last = blocks_a[-1].rstrip()
    nxt = blocks_b[0].lstrip()
    if last == "* * *" or nxt == "* * *" or nxt.startswith("@@IMG:"):
        return blocks_a + blocks_b
    ends_sentence = bool(re.search(r'[.!?"”\'’:\])]$', last))
    starts_continuation = bool(re.match(r"^[a-z,;]", nxt))
    if (not ends_sentence) and starts_continuation:
        if last.endswith("-"):
            merged = last[:-1] + nxt
        else:
            merged = last + " " + nxt
        return blocks_a[:-1] + [merged] + blocks_b[1:]
    return blocks_a + blocks_b


def split_into_chapters(
    pages: List[Dict],
    toc_map: Optional[Dict[int, Tuple[str, Optional[int]]]] = None,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Separate front matter from body chapters (excluding front/back covers).
    Returns (front_matter_pages, chapters).
    """
    chapters: List[Dict] = []
    front_matter: List[Dict] = []
    current: Optional[Dict] = None

    for item in pages:
        if item["side"] in ("cover", "back_cover"):
            continue
        if item["side"] == "illustration":
            token = f"@@IMG:{item['image_path']}@@{item['source_file']}"
            if current is None:
                front_matter.append(item)
            else:
                current["blocks"].append(token)
            continue

        text = item["clean_text"].strip()
        if not text:
            continue

        # Split into paragraph blocks; also preserve single-newline dialogue paragraphs
        # (e.g., when glm-ocr emits consecutive dialogue turns separated by \n instead of \n\n)
        raw_blocks: List[str] = []
        for chunk in re.split(r"\n\s*\n", text):
            chunk = chunk.strip()
            if not chunk:
                continue
            sub_lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
            if len(sub_lines) >= 2 and any(
                re.search(r'[.!?]["”\']?$', sub_lines[k]) and re.match(r'^["“]', sub_lines[k + 1])
                for k in range(len(sub_lines) - 1)
            ):
                cur_para = sub_lines[0]
                for nxt_ln in sub_lines[1:]:
                    if re.search(r'[.!?]["”\']?$', cur_para) and (
                        re.match(r'^["“]', nxt_ln)
                        or re.search(r'["”]$', cur_para)
                        or len(cur_para) > 75
                    ):
                        raw_blocks.append(cur_para)
                        cur_para = nxt_ln
                    else:
                        cur_para = cur_para + " " + nxt_ln
                raw_blocks.append(cur_para)
            else:
                raw_blocks.append(re.sub(r"\s*\n\s*", " ", chunk).strip())
        if not raw_blocks:
            continue

        first_up = raw_blocks[0].upper()
        if "TABLE OF CONTENTS" in first_up or first_up == "CONTENTS":
            front_matter.append(item)
            continue

        # Scan all blocks so mid-page chapter headings (e.g. on unsplit spreads) also split cleanly
        idx_b = 0
        pending_blocks: List[str] = []

        def flush_pending(blocks_to_flush: List[str]) -> None:
            if not blocks_to_flush:
                return
            if current is None:
                front_matter.append({**item, "clean_text": "\n\n".join(blocks_to_flush)})
            else:
                current["blocks"] = stitch_paragraphs(current["blocks"], blocks_to_flush)

        while idx_b < len(raw_blocks):
            blk = raw_blocks[idx_b]
            m_ch = CHAPTER_HEAD_RE.match(blk)
            m_pro = PROLOGUE_RE.match(blk) if idx_b == 0 else None
            # Avoid false chapter splits inside narrative dialogue/long sentences
            if (m_ch and len(blk) < 90 and not blk.startswith(('"', "“", "'", "‘"))) or m_pro:
                flush_pending(pending_blocks)
                pending_blocks = []

                heading = blk.strip()
                subtitle = ""
                ch_num_int: Optional[int] = int(m_ch.group(1)) if (m_ch and m_ch.group(1).isdigit()) else None
                idx_b += 1
                if m_ch and m_ch.group(2).strip():
                    heading = f"Chapter {m_ch.group(1)}"
                    subtitle = m_ch.group(2).strip()
                elif idx_b < len(raw_blocks) and len(raw_blocks[idx_b]) < 80 and not raw_blocks[idx_b].endswith("."):
                    subtitle = raw_blocks[idx_b].strip()
                    idx_b += 1

                # Fill missing subtitle from printed Table of Contents if available
                if not subtitle and toc_map and ch_num_int is not None and ch_num_int in toc_map:
                    subtitle = toc_map[ch_num_int][0]

                current = {
                    "heading": heading.title() if heading.isupper() else heading,
                    "subtitle": subtitle,
                    "blocks": [],
                }
                chapters.append(current)
            else:
                pending_blocks.append(blk)
                idx_b += 1

        flush_pending(pending_blocks)

    if not chapters and front_matter:
        all_blocks: List[str] = []
        for item in front_matter:
            if item["side"] == "illustration":
                all_blocks.append(f"@@IMG:{item['image_path']}@@{item['source_file']}")
            else:
                rb = [
                    re.sub(r"\s*\n\s*", " ", b).strip()
                    for b in re.split(r"\n\s*\n", item["clean_text"].strip())
                    if b.strip()
                ]
                all_blocks = stitch_paragraphs(all_blocks, rb)
        chapters.append({"heading": "Text", "subtitle": "", "blocks": all_blocks})
        front_matter = []

    return front_matter, chapters


# ---------------------------------------------------------------------------
# EPUB 3 + NCX Builder
# ---------------------------------------------------------------------------

CSS = """body {
  font-family: Georgia, "Times New Roman", serif;
  line-height: 1.5;
  margin: 1em 1.2em;
  color: #111;
}
h1, h2, h3 {
  font-weight: normal;
  text-align: center;
  page-break-after: avoid;
}
h1.book-title {
  font-size: 2.2em;
  letter-spacing: 0.1em;
  margin-top: 2.5em;
  margin-bottom: 0.4em;
}
p.author {
  text-align: center;
  font-size: 1.3em;
  text-indent: 0;
  margin-bottom: 3em;
}
h2.chapter-num {
  font-size: 0.95em;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  margin-top: 2.2em;
  margin-bottom: 0.3em;
}
h1.chapter-title {
  font-size: 1.55em;
  margin-top: 0;
  margin-bottom: 1.6em;
}
p {
  text-indent: 1.5em;
  margin: 0 0 0.25em 0;
  text-align: justify;
}
p.first {
  text-indent: 0;
}
p.scene-break {
  text-indent: 0;
  text-align: center;
  margin: 1.2em 0;
  letter-spacing: 0.2em;
}
div.cover, figure.illus {
  text-align: center;
  margin: 1em 0;
  padding: 0;
}
div.cover img, figure.illus img {
  max-width: 100%;
  max-height: 95vh;
}
nav#toc ol {
  list-style-type: none;
  padding-left: 0;
}
nav#toc li {
  margin: 0.45em 0;
}
"""


def smart_format_inline(text: str) -> str:
    text = text.replace("--", "—")
    escaped = html.escape(text, quote=False)
    escaped = re.sub(r"\*([^*\n]+)\*", r"<em>\1</em>", escaped)
    escaped = re.sub(r'(^|[\s(\[—])"', r"\1“", escaped)
    escaped = escaped.replace('"', "”")
    escaped = re.sub(r"(^|[\s(\[—])'", r"\1‘", escaped)
    escaped = escaped.replace("'", "’")
    return escaped


def xhtml_page(title: str, body: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE html>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="en" lang="en">\n'
        "<head>\n"
        '  <meta charset="UTF-8"/>\n'
        f"  <title>{html.escape(title)}</title>\n"
        '  <link rel="stylesheet" type="text/css" href="style.css"/>\n'
        "</head>\n"
        "<body>\n"
        f"{body}\n"
        "</body>\n"
        "</html>\n"
    )


def format_epub_filename(title: str, author: str) -> str:
    """
    Format default EPUB filename as: Title-AuthorLastname,AuthorFirstname.epub
    Examples:
      ("RINGWORLD", "Larry Niven") -> "Ringworld-Niven,Larry.epub"
      ("The Hobbit", "J. R. R. Tolkien") -> "The_Hobbit-Tolkien,J.R.R.epub"
    """
    clean_title = title.strip()
    if clean_title.isupper():
        clean_title = clean_title.title()
    clean_title = re.sub(r"[^A-Za-z0-9._\s-]+", "", clean_title).strip()
    clean_title = re.sub(r"\s+", "_", clean_title) or "Book"

    clean_author = re.sub(r"[^A-Za-z0-9.,\s'-]+", "", author or "").strip()
    if not clean_author or clean_author.lower() == "unknown author":
        return f"{clean_title}-Unknown.epub"

    if "," in clean_author:
        last, first = [p.strip() for p in clean_author.split(",", 1)]
        last_tok = re.sub(r"\s+", "", last)
        first_tok = re.sub(r"\s+", "", first).rstrip(".")
        author_part = f"{last_tok},{first_tok}" if first_tok else last_tok
    else:
        parts = clean_author.split()
        if len(parts) == 1:
            author_part = parts[0]
        else:
            last_tok = parts[-1]
            first_tok = "".join(parts[:-1]).rstrip(".")
            author_part = f"{last_tok},{first_tok}"

    return f"{clean_title}-{author_part}.epub"


def build_epub(
    out_epub: Path,
    title: str,
    author: str,
    cover_path: Optional[Path],
    chapters: List[Dict],
) -> None:
    book_id = f"urn:uuid:{uuid.uuid4()}"
    manifest_items: List[str] = [
        '<item id="style" href="style.css" media-type="text/css"/>',
        '<item id="toc" href="toc.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
        '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>',
        '<item id="titlepage" href="titlepage.xhtml" media-type="application/xhtml+xml"/>',
    ]
    spine_items: List[str] = []
    extra_images: List[Tuple[str, str]] = []
    xhtml_files: Dict[str, str] = {}

    if cover_path and cover_path.exists():
        manifest_items.append('<item id="cover-image" href="cover.jpg" media-type="image/jpeg" properties="cover-image"/>')
        manifest_items.append('<item id="cover" href="cover.xhtml" media-type="application/xhtml+xml"/>')
        spine_items.append('<itemref idref="cover" linear="no"/>')
        xhtml_files["cover.xhtml"] = xhtml_page(
            "Cover",
            f'  <div class="cover"><img src="cover.jpg" alt="{html.escape(title)}"/></div>',
        )

    spine_items.extend(['<itemref idref="titlepage"/>', '<itemref idref="toc"/>'])
    xhtml_files["titlepage.xhtml"] = xhtml_page(
        title,
        f'  <h1 class="book-title">{html.escape(title)}</h1>\n'
        f'  <p class="author">{html.escape(author)}</p>',
    )

    toc_links: List[str] = ['      <li><a href="titlepage.xhtml">Title Page</a></li>']
    ncx_points: List[str] = [
        '    <navPoint id="navPoint-1" playOrder="1">\n'
        '      <navLabel><text>Title Page</text></navLabel>\n'
        '      <content src="titlepage.xhtml"/>\n'
        "    </navPoint>"
    ]

    img_counter = 0
    for idx, ch in enumerate(chapters, 1):
        ch_id = f"ch{idx:03d}"
        ch_href = f"{ch_id}.xhtml"
        label = f"{ch['heading']}: {ch['subtitle']}" if ch["subtitle"] else ch["heading"]

        body_parts: List[str] = ['  <section epub:type="chapter">']
        if ch["subtitle"]:
            body_parts.append(f'    <h2 class="chapter-num">{html.escape(ch["heading"])}</h2>')
            body_parts.append(f'    <h1 class="chapter-title">{html.escape(ch["subtitle"])}</h1>')
        else:
            body_parts.append(f'    <h1 class="chapter-title">{html.escape(ch["heading"])}</h1>')

        after_break = True
        for b in ch["blocks"]:
            if b.startswith("@@IMG:"):
                _, rest = b.split("@@IMG:", 1)
                img_disk, alt_name = rest.split("@@", 1)
                img_counter += 1
                img_href = f"images/illus_{img_counter:03d}.jpg"
                manifest_items.append(f'<item id="img{img_counter:03d}" href="{img_href}" media-type="image/jpeg"/>')
                extra_images.append((img_href, img_disk))
                body_parts.append(
                    f'    <figure class="illus"><img src="{img_href}" alt="{html.escape(alt_name)}"/></figure>'
                )
                after_break = True
            elif b in ("* * *", "***", "---"):
                body_parts.append('    <p class="scene-break">*&#160;&#160;&#160;*&#160;&#160;&#160;*</p>')
                after_break = True
            else:
                cls = ' class="first"' if after_break else ""
                body_parts.append(f"    <p{cls}>{smart_format_inline(b)}</p>")
                after_break = False

        body_parts.append("  </section>")
        xhtml_files[ch_href] = xhtml_page(label, "\n".join(body_parts))
        manifest_items.append(f'<item id="{ch_id}" href="{ch_href}" media-type="application/xhtml+xml"/>')
        spine_items.append(f'<itemref idref="{ch_id}"/>')
        toc_links.append(f'      <li><a href="{ch_href}">{html.escape(label)}</a></li>')
        order = idx + 1
        ncx_points.append(
            f'    <navPoint id="navPoint-{order}" playOrder="{order}">\n'
            f"      <navLabel><text>{html.escape(label)}</text></navLabel>\n"
            f'      <content src="{ch_href}"/>\n'
            "    </navPoint>"
        )

    xhtml_files["toc.xhtml"] = xhtml_page(
        "Table of Contents",
        '  <nav epub:type="toc" id="toc">\n'
        "    <h1>Table of Contents</h1>\n"
        "    <ol>\n"
        + "\n".join(toc_links)
        + "\n    </ol>\n  </nav>",
    )

    toc_ncx = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">\n'
        "  <head>\n"
        f'    <meta name="dtb:uid" content="{book_id}"/>\n'
        '    <meta name="dtb:depth" content="1"/>\n'
        '    <meta name="dtb:totalPageCount" content="0"/>\n'
        '    <meta name="dtb:maxPageNumber" content="0"/>\n'
        "  </head>\n"
        f"  <docTitle><text>{html.escape(title)}</text></docTitle>\n"
        "  <navMap>\n"
        + "\n".join(ncx_points)
        + "\n  </navMap>\n</ncx>\n"
    )

    cover_meta = '\n    <meta name="cover" content="cover-image"/>' if cover_path and cover_path.exists() else ""
    now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    content_opf = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="BookId">\n'
        '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        f'    <dc:identifier id="BookId">{book_id}</dc:identifier>\n'
        f"    <dc:title>{html.escape(title)}</dc:title>\n"
        f"    <dc:creator>{html.escape(author)}</dc:creator>\n"
        "    <dc:language>en</dc:language>\n"
        f'    <meta property="dcterms:modified">{now_iso}</meta>{cover_meta}\n'
        "  </metadata>\n"
        "  <manifest>\n    "
        + "\n    ".join(manifest_items)
        + "\n  </manifest>\n"
        '  <spine toc="ncx">\n    '
        + "\n    ".join(spine_items)
        + "\n  </spine>\n"
        "</package>\n"
    )

    container_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
        "  <rootfiles>\n"
        '    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>\n'
        "  </rootfiles>\n"
        "</container>\n"
    )

    out_epub.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_epub, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container_xml, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/content.opf", content_opf, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/toc.ncx", toc_ncx, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/style.css", CSS, compress_type=zipfile.ZIP_DEFLATED)
        if cover_path and cover_path.exists():
            zf.write(cover_path, "OEBPS/cover.jpg", compress_type=zipfile.ZIP_DEFLATED)
        for href, disk_p in extra_images:
            zf.write(disk_p, f"OEBPS/{href}", compress_type=zipfile.ZIP_DEFLATED)
        for name, content in xhtml_files.items():
            zf.writestr(f"OEBPS/{name}", content, compress_type=zipfile.ZIP_DEFLATED)

    with zipfile.ZipFile(out_epub, "r") as zf:
        infos = zf.infolist()
        assert infos[0].filename == "mimetype" and infos[0].compress_type == zipfile.ZIP_STORED
        for info in infos:
            if info.filename.endswith((".xml", ".xhtml", ".opf", ".ncx")):
                ET.fromstring(zf.read(info.filename))


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="ebookwright.py",
        description="Convert photos of book pages into a formatted EPUB using local Ollama vision models.",
    )
    p.add_argument("input_dir", type=Path, help="Directory containing photographed book pages (sorted by filename).")
    p.add_argument(
        "--ocr-model",
        choices=["glm-ocr", "qwen3-vl:8b"],
        default="glm-ocr",
        help="Local Ollama vision model for OCR (default: glm-ocr).",
    )
    p.add_argument(
        "--cleanup",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run a post-OCR cleanup pass with llama3.1 (default: --cleanup). Use --no-cleanup to skip.",
    )
    p.add_argument(
        "--profile",
        choices=["auto", "gpu", "cpu"],
        default="auto",
        help=(
            "Hardware compute profile (default: auto). 'gpu' uses llama3.1 + qwen3-vl:8b + Q8_0 FLUX.2; "
            "'cpu' uses lighter 16 GB RAM CPU-safe defaults (llama3.2 + heuristic cover detection + Q4_0 FLUX.2)."
        ),
    )
    p.add_argument(
        "--cleanup-model",
        default=None,
        help="Ollama text model for cleanup and metadata inference (default: llama3.1 on gpu, llama3.2 on cpu).",
    )
    p.add_argument(
        "--split-spreads",
        choices=["auto", "always", "never"],
        default="auto",
        help="Split two-page spreads along the book spine (default: auto).",
    )
    p.add_argument(
        "--rotate",
        choices=["auto", "0", "90", "180", "270"],
        default="auto",
        help="Rotate pages counter-clockwise before OCR/splitting (default: auto).",
    )
    p.add_argument("--title", default="", help="Book title (auto-detected from front matter if omitted).")
    p.add_argument("--author", default="", help="Author name (auto-detected from front matter if omitted).")
    p.add_argument("--cover", type=Path, default=None, help="Explicit cover image file path.")
    p.add_argument("--no-cover", action="store_true", help="Do not embed a cover image.")
    p.add_argument(
        "--cover-detector",
        default=None,
        help="Cover/back-cover classifier: 'qwen3-vl:8b' (default on gpu, auto-fallback) or 'heuristic' (default on cpu).",
    )
    p.add_argument(
        "--merge-covers",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Align & fuse multiple front-cover photos via OpenCV+NumPy to reduce glare/noise (default: --merge-covers).",
    )
    p.add_argument(
        "--enhance-cover",
        choices=["none", "restore", "ai", "ai+restore"],
        default="none",
        help=(
            "Optional post-processing to revive faded paperback covers (default: none). "
            "'restore' runs fast deterministic OpenCV color/contrast/sharpness restoration "
            "(zero hallucinations); 'ai' runs local FLUX.2-Klein-4B via stable-diffusion.cpp "
            "(Vulkan/ROCm/CUDA/Metal) or Ollama MLX (falls back to 'restore' if unavailable); "
            "'ai+restore' runs the conservative AI pass, then layers OpenCV sharpness/contrast on top."
        ),
    )
    p.add_argument(
        "--sd-cli",
        type=Path,
        default=None,
        help="Path to stable-diffusion.cpp `sd-cli` binary for --enhance-cover ai (auto-detected if omitted).",
    )
    p.add_argument(
        "--sd-models-dir",
        type=Path,
        default=None,
        help="Directory with FLUX.2-Klein-4B GGUF/VAE/Qwen3-4B weights (default: ~/.local/share/ebookwright/models).",
    )
    p.add_argument(
        "--cover-ai-model",
        default="x/flux2-klein:4b",
        help="Fallback Ollama image-editing model if sd-cli is not installed (default: x/flux2-klein:4b).",
    )
    p.add_argument("-o", "--output", type=Path, default=None, help="Output .epub path.")
    p.add_argument("--work-dir", type=Path, default=None, help="Cache directory for prepared images & OCR JSON.")
    p.add_argument(
        "--max-image-size",
        type=int,
        default=1800,
        help="Max image dimension in pixels before OCR (default: 1800; try 2400 for tiny print or diacritics).",
    )
    p.add_argument(
        "--diacritics",
        action="store_true",
        help="Reinforce strict preservation of accented/special characters (e.g. Tolkien Elvish, Old English).",
    )
    p.add_argument("--max-pages", type=int, default=None, help="Limit processing to the first N source images.")
    p.add_argument("--ollama-url", default="http://localhost:11434", help="Ollama server URL.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    if not input_dir.is_dir():
        sys.exit(f"Error: {input_dir} is not a directory.")

    active_profile, profile_reason, resolved_cleanup, resolved_cover = resolve_profile_defaults(
        requested_profile=args.profile,
        cleanup_model=args.cleanup_model,
        cover_detector=args.cover_detector,
        ollama_url=args.ollama_url,
    )
    args.cleanup_model = resolved_cleanup
    args.cover_detector = resolved_cover
    print(
        f"Hardware profile: {active_profile.upper()} ({profile_reason}) -> "
        f"ocr={args.ocr_model}, cleanup={args.cleanup_model}, cover_detector={args.cover_detector}",
        flush=True,
    )

    work_dir = (args.work_dir or (input_dir / ".ebookwright_cache")).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_file = work_dir / f"ocr_cache_{args.ocr_model.replace(':', '_')}.json"
    cache: Dict[str, Dict] = json.loads(cache_file.read_text()) if cache_file.exists() else {}

    print(f"=== Step 1/5: Preparing images from {input_dir} ===", flush=True)
    front_cover_paths, prepared, class_cache = prepare_images(
        input_dir=input_dir,
        work_dir=work_dir,
        rotate_mode=args.rotate,
        split_mode=args.split_spreads,
        max_image_size=args.max_image_size,
        explicit_cover=args.cover,
        no_cover=args.no_cover,
        max_pages=args.max_pages,
        ollama_url=args.ollama_url,
        cover_detector=args.cover_detector,
    )

    print(f"\n=== Step 2/5: Running local OCR ({args.ocr_model}) on {len(prepared)} pages ===", flush=True)
    records: List[Dict] = []
    ocr_done_cover = False
    for idx, page in enumerate(prepared, 1):
        rec = asdict(page)
        if page.side in ("illustration", "back_cover"):
            rec["raw_text"] = ""
            records.append(rec)
            continue
        # Only need OCR on the first front cover photo (for title/author metadata hints)
        if page.side == "cover" and ocr_done_cover:
            rec["raw_text"] = ""
            records.append(rec)
            continue

        cached = cache.get(page.page_id)
        if (
            cached
            and cached.get("source_file") == page.source_file
            and cached.get("sliver_trimmed") == page.sliver_trimmed
            and cached.get("raw_text")
        ):
            rec["raw_text"] = cached["raw_text"]
            print(f"  [{idx}/{len(prepared)}] {page.page_id} ({page.source_file}) -> cached", flush=True)
        else:
            t0 = time.time()
            raw_text = ocr_page(args.ollama_url, args.ocr_model, page.image_path, args.diacritics)
            dt = time.time() - t0
            rec["raw_text"] = raw_text
            cache[page.page_id] = {
                "source_file": page.source_file,
                "sliver_trimmed": page.sliver_trimmed,
                "raw_text": raw_text,
            }
            cache_file.write_text(json.dumps(cache, indent=2))
            print(
                f"  [{idx}/{len(prepared)}] {page.page_id} ({page.source_file}) -> {len(raw_text)} chars in {dt:.1f}s",
                flush=True,
            )
        if page.side == "cover":
            ocr_done_cover = True
        records.append(rec)

    print("\n=== Step 3/5: Screening mid-sequence covers, deduplicating & inferring metadata ===", flush=True)
    records, front_cover_paths = screen_low_text_for_covers(
        records=records,
        front_cover_paths=front_cover_paths,
        class_cache=class_cache,
        work_dir=work_dir,
        ollama_url=args.ollama_url,
        cover_detector=args.cover_detector,
        no_cover=args.no_cover,
    )

    cover_path: Optional[Path] = None
    if not args.no_cover and front_cover_paths:
        cover_path, cinfo = build_best_cover(
            front_cover_paths,
            work_dir / "cover.jpg",
            merge_covers=args.merge_covers,
            enhance_cover=args.enhance_cover,
            ollama_url=args.ollama_url,
            cover_ai_model=args.cover_ai_model,
            sd_cli=args.sd_cli,
            sd_models_dir=args.sd_models_dir,
            prefer_q4=(active_profile == "cpu"),
        )
        enh_note = f", enhance={cinfo['enhanced']}" if cinfo.get("enhanced", "none") != "none" else ""
        if cinfo.get("enhanced") == "restore_fallback":
            print(
                "  Note: Local AI cover model (stable-diffusion.cpp FLUX.2-Klein-4B / Ollama) "
                "unavailable; used deterministic OpenCV 'restore' fallback.",
                flush=True,
            )
        print(
            f"  Cover built via {cinfo['method']}: merged {cinfo['merged']}/{cinfo['count']} photo(s) "
            f"(ref={cinfo['ref']}, size={cinfo.get('size')}{enh_note})",
            flush=True,
        )

    deduped = deduplicate_pages(records)
    print(f"  Kept {len(deduped)} of {len(records)} pages after deduplication.", flush=True)

    title, author = args.title.strip(), args.author.strip()
    if not title or not author:
        front_samples = [r["raw_text"] for r in deduped[:10] if r.get("raw_text")]
        det_title, det_author = infer_metadata(
            args.ollama_url,
            args.cleanup_model,
            front_samples,
            fallback_title=input_dir.name.replace("_", " ").title(),
        )
        title = title or det_title
        author = author or det_author
    print(f"  Title:  {title}\n  Author: {author}", flush=True)

    print(
        f"\n=== Step 4/5: Deterministic TOC-aware cleanup, sliver filtering & "
        f"{'surgical ' + args.cleanup_model + ' hyphen cleanup' if args.cleanup else 'corpus hyphen cleanup'} ===",
        flush=True,
    )
    toc_map = parse_printed_toc(deduped)
    known_chapter_titles = {t for t, _ in toc_map.values() if t}
    # Also gather chapter subtitles directly from OCR'd CHAPTER headings
    for rec in deduped:
        if rec["side"] in ("cover", "back_cover", "illustration"):
            continue
        rblks = [b.strip() for b in re.split(r"\n\s*\n", rec.get("raw_text", "").strip()) if b.strip()]
        for bi, blk in enumerate(rblks):
            mc = CHAPTER_HEAD_RE.match(blk)
            if mc and len(blk) < 90:
                sub = mc.group(2).strip()
                if not sub and bi + 1 < len(rblks) and len(rblks[bi + 1]) < 80 and not rblks[bi + 1].endswith("."):
                    sub = rblks[bi + 1].strip()
                if sub:
                    known_chapter_titles.add(sub)

    for rec in deduped:
        if rec["side"] in ("cover", "back_cover", "illustration"):
            rec["clean_text"] = rec.get("raw_text", "")
            continue
        rec["clean_text"] = preserve_chapter_subtitles(
            rec.get("raw_text", ""),
            heuristic_cleanup(rec.get("raw_text", ""), title, chapter_titles=known_chapter_titles),
        )

    deduped = strip_cross_page_slivers(deduped)
    deduped, hy_stats = surgical_hyphen_cleanup(
        pages=deduped,
        ollama_url=args.ollama_url,
        cleanup_model=args.cleanup_model,
        work_dir=work_dir,
        diacritics=args.diacritics,
        use_llm=args.cleanup,
    )
    print(
        f"  Hyphen cleanup: corpus_joined={hy_stats['corpus_joined']}, corpus_kept={hy_stats['corpus_kept']}, "
        f"llm_joined={hy_stats['llm_joined']}, llm_kept={hy_stats['llm_kept']}",
        flush=True,
    )

    print("\n=== Step 5/5: Recovering any missed chapter headers, building & validating EPUB ===", flush=True)
    deduped = strip_trailing_publisher_ads(deduped)
    deduped = recover_missing_chapters(
        pages=deduped,
        toc_map=toc_map,
        work_dir=work_dir,
        ollama_url=args.ollama_url,
        ocr_model=args.ocr_model,
        diacritics=args.diacritics,
    )
    _, chapters = split_into_chapters(deduped, toc_map=toc_map)
    out_epub = args.output or (Path.cwd() / format_epub_filename(title, author))
    build_epub(out_epub, title, author, cover_path, chapters)
    print(
        f"\nDone! Wrote {out_epub} ({out_epub.stat().st_size:,} bytes, {len(chapters)} chapter(s)).",
        flush=True,
    )


if __name__ == "__main__":
    main()
