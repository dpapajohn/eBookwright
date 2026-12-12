#!/usr/bin/env python3
"""
Unit and integration tests for ebookwright.py based on real edge cases observed
in photographed book pages (stored in ./test_data/ with timestamp prefixes
preserved so filename sorting matches real camera output).

Run unit + integration tests:
    python3 -m unittest -v test_ebookwright.py

Run only fast unit tests (skip live Ollama integration test):
    EBOOKWRIGHT_SKIP_OLLAMA=1 python3 -m unittest -v test_ebookwright.py
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("ebookwright_mod", SCRIPT_DIR / "ebookwright.py")
ebookwright = importlib.util.module_from_spec(_spec)
sys.modules["ebookwright_mod"] = ebookwright
_spec.loader.exec_module(ebookwright)

TEST_DATA_DIR = SCRIPT_DIR / "test_data"

# Descriptive fixture names keeping original YYYYMMDD_HHMMSSmmm timestamp prefixes
# so chronological sorting behaves identically to real camera batches.
COVER_LANDSCAPE = "20261206_233754250_cover_landscape_desk.jpg"
COVER_PORTRAIT = "20261206_233812943_cover_portrait_best.jpg"
INSIDE_BLURB = "20261206_233818161_frontmatter_inside_blurb.jpg"
TITLE_PAGE = "20261206_233827219_frontmatter_title_page_sparse.jpg"
COPYRIGHT_PAGE = "20261206_233835300_frontmatter_copyright_warm_paper.jpg"
CH01_P01 = "20261206_233847856_ch01_p01_sideways_single.jpg"
CH01_P02 = "20261206_233853573_ch01_p02_sideways_margin_sliver.jpg"
CH02_P15 = "20261206_234134816_ch02_p15_upright_single.jpg"
CH02_P16_17 = "20261206_234145456_ch02_p16_17_spread_offcenter_spine.jpg"
CH02_P22_23_CUTOFF = "20261206_234207987_ch02_p22_23_spread_cutoff_dup.jpg"
CH02_P22_23_RETAKE = "20261206_234210283_ch02_p22_23_spread_clean_retake.jpg"
CH16_SPREAD = "20261207_002238545_ch16_p216_spread_missed_heading.jpg"
BACK_COVER = "20261207_003426112_back_cover_sideways.jpg"
COVER_END = "20261207_003439189_cover_end_sideways_countertop.jpg"

NINE_PHOTO_SLICE = [
    COVER_PORTRAIT,
    TITLE_PAGE,
    COPYRIGHT_PAGE,
    CH01_P01,
    CH01_P02,
    CH02_P15,
    CH02_P16_17,
    CH02_P22_23_CUTOFF,
    CH02_P22_23_RETAKE,
]

THREE_COVERS = [COVER_LANDSCAPE, COVER_PORTRAIT, COVER_END]


def pics_available() -> bool:
    needed = set(NINE_PHOTO_SLICE) | set(THREE_COVERS) | {INSIDE_BLURB, BACK_COVER, CH16_SPREAD}
    return TEST_DATA_DIR.is_dir() and all((TEST_DATA_DIR / f).is_file() for f in needed)


def ollama_available(url: str = "http://localhost:11434") -> bool:
    if os.environ.get("EBOOKWRIGHT_SKIP_OLLAMA"):
        return False
    try:
        with urllib.request.urlopen(url + "/api/tags", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


class TestTextAndFormattingEdgeCases(unittest.TestCase):
    """Unit tests for real formatting, stitching, deduplication, and chapter-splitting bugs."""

    def test_smart_quotes_do_not_emit_html_quot_entity(self):
        # Regression test: html.escape() previously escaped " to &quot; before curly-quote conversion.
        raw = 'Someone called, "Hi! He\'s back!" "Didn\'t *any* of you go home?"'
        out = ebookwright.smart_format_inline(raw)
        self.assertNotIn("&quot;", out)
        self.assertIn("“Hi! He’s back!”", out)
        self.assertIn("“Didn’t <em>any</em> of you go home?”", out)

    def test_smart_format_still_escapes_xml_special_chars(self):
        out = ebookwright.smart_format_inline("A & B < C > D -- \"test\"")
        self.assertIn("A &amp; B &lt; C &gt; D — “test”", out)

    def test_heuristic_cleanup_strips_running_headers_and_page_nums(self):
        raw = (
            "16 RINGWORLD\n"
            "were neither Caucasian nor Mongoloid.\n\n"
            "AND HIS MOTLEY CREW 17\n"
            "My office is absolutely bug-\nproof.\n"
            "17"
        )
        cleaned = ebookwright.heuristic_cleanup(raw, book_title="Ringworld")
        self.assertNotIn("16 RINGWORLD", cleaned)
        self.assertNotIn("17\n", cleaned)
        self.assertNotIn("bug-\nproof", cleaned)
        self.assertIn("bugproof.", cleaned)

    def test_stitch_paragraphs_across_page_break(self):
        # Real page 1 -> page 2 break in Ringworld
        p1 = ["But Louis Wu had gone alone, jumping ahead of the"]
        p2 = ["midnight line, hotly pursued by the new day.", "They could get along without him."]
        stitched = ebookwright.stitch_paragraphs(p1, p2)
        self.assertEqual(len(stitched), 2)
        self.assertEqual(
            stitched[0],
            "But Louis Wu had gone alone, jumping ahead of the midnight line, hotly pursued by the new day.",
        )

    def test_stitch_paragraphs_preserves_scene_breaks_and_complete_sentences(self):
        p1 = ["He emerged in a sunlit room."]
        p2 = ["* * *", '"What the tanj?" he wondered.']
        stitched = ebookwright.stitch_paragraphs(p1, p2)
        self.assertEqual(len(stitched), 3)
        self.assertEqual(stitched[1], "* * *")

    def test_deduplicate_replaces_cutoff_retake_with_fuller_page(self):
        # Real cut-off right page 23 (234207987) vs full retake (234210283)
        p22_a = (
            "22 RINGWORLD\n"
            "over a mile in diameter. Furthermore, it could not slow down without dropping back into normal space.\n"
            '"We do not need it," said Nessus.'
        )
        p23_cutoff = (
            "AND HIS MOTLEY CREW 23\n"
            "The lawn was one of those tended according to the ancient British formula: seed and roll for five hundred years.\n"
            '"Exercise is wonderful," said Louis.'
        )
        p23_full = (
            p23_cutoff
            + '\n"You look like a girl I knew once," he said. "Ever hear of a Paula Cherenkov?"\n'
            "Teela's lap was a comfortable resting"
        )

        items = [
            {"page_id": "0008_L", "source_file": "234207987.jpg", "side": "left", "raw_text": p22_a},
            {"page_id": "0008_R", "source_file": "234207987.jpg", "side": "right", "raw_text": p23_cutoff},
            {"page_id": "0009_L", "source_file": "234210283.jpg", "side": "left", "raw_text": p22_a},
            {"page_id": "0009_R", "source_file": "234210283.jpg", "side": "right", "raw_text": p23_full},
        ]
        deduped = ebookwright.deduplicate_pages(items)
        self.assertEqual(len(deduped), 2)
        self.assertEqual(deduped[0]["page_id"], "0008_L")
        self.assertEqual(deduped[1]["page_id"], "0009_R")
        self.assertIn("Paula Cherenkov", deduped[1]["raw_text"])

    def test_split_into_chapters_skips_printed_toc_and_splits_ch1_ch2(self):
        long_blurb = (
            "FOUR TRAVELERS COME TO THE RINGWORLD...\n\n"
            + ("Louis Wu—human and old, bored with having lived too fully. " * 20)
        )
        pages = [
            {"side": "cover", "clean_text": "LARRY NIVEN RINGWORLD"},
            {"side": "single", "clean_text": long_blurb},
            {"side": "single", "clean_text": "TABLE OF CONTENTS\n\nCHAPTER\n1. LOUIS WU ... 1\n2. AND HIS MOTLEY CREW ... 15"},
            {"side": "single", "clean_text": "CHAPTER 1\n\nLouis Wu\n\nIn the nighttime heart of Beirut."},
            {
                "side": "single",
                "clean_text": (
                    "End of chapter one prose.\n\n"
                    "CHAPTER 2\n\nAnd His Motley Crew\n\nLouis Wu knew people who closed their eyes."
                ),
            },
        ]
        front, chapters = ebookwright.split_into_chapters(pages)
        # Long blurb before Chapter 1 must stay front matter (no bogus extra Chapter 1)
        self.assertGreaterEqual(len(front), 2)
        self.assertEqual(len(chapters), 2)
        self.assertEqual(chapters[0]["heading"], "Chapter 1")
        self.assertEqual(chapters[0]["subtitle"], "Louis Wu")
        self.assertEqual(chapters[1]["heading"], "Chapter 2")
        self.assertEqual(chapters[1]["subtitle"], "And His Motley Crew")

    def test_preserve_chapter_subtitles_restores_subtitle_matching_book_title(self):
        # Regression: Chapter 8's subtitle is "Ringworld" (same as book title), which llama3.1 stripped
        raw = (
            "they would land on the Ringworld.\n\n"
            "CHAPTER 8\n\n"
            "Ringworld\n\n"
            "The puppeteer worlds had been moving at nearly light-speed along galactic north."
        )
        cleaned_dropped = (
            "they would land on the Ringworld.\n\n"
            "CHAPTER 8\n\n"
            "The puppeteer worlds had been moving at nearly light-speed along galactic north."
        )
        restored = ebookwright.preserve_chapter_subtitles(raw, cleaned_dropped)
        self.assertIn("CHAPTER 8\n\nRingworld\n\nThe puppeteer worlds", restored)

    def test_parse_printed_toc_handles_wrapped_titles(self):
        toc_rec = {
            "raw_text": (
                "TABLE OF CONTENTS\n\nCHAPTER\n"
                "8. RINGWORLD 99\n"
                "16. THE MAP ROOM 216\n"
                "21. THE GIRL FROM BEYOND\n   THE EDGE 284\n"
                "24. FIST-OF-GOD 330\n"
            )
        }
        toc = ebookwright.parse_printed_toc([toc_rec])
        self.assertEqual(toc[8], ("Ringworld", 99))
        self.assertEqual(toc[16], ("The Map Room", 216))
        self.assertEqual(toc[21], ("The Girl From Beyond The Edge", 284))
        self.assertEqual(toc[24], ("Fist-Of-God", 330))

    def test_strip_trailing_publisher_ads_excludes_coupon_keeps_story(self):
        story_page = {
            "page_id": "0191_S",
            "source_file": "003356222.jpg",
            "side": "single",
            "raw_text": '"We never saw the rim wall. They will. I wonder what else we missed?"',
        }
        ad_page = {
            "page_id": "0192_S",
            "source_file": "003403251.jpg",
            "side": "single",
            "raw_text": (
                "DEL REY BOOKS\nAvailable at your bookstore or use this coupon.\n"
                "BALLANTINE MAIL SALES Dept. AL\n"
                "Send check or money order—no cash or C.O.D.'s please.\n"
                "Allow at least 4 weeks for delivery."
            ),
        }
        trailing_back = {"page_id": "0193_back", "source_file": "003426112.jpg", "side": "back_cover", "raw_text": ""}
        trailing_cov = {"page_id": "0194_cover", "source_file": "003439189.jpg", "side": "cover", "raw_text": ""}
        kept = ebookwright.strip_trailing_publisher_ads([story_page, ad_page, trailing_back, trailing_cov])
        self.assertEqual([p["page_id"] for p in kept], ["0191_S", "0193_back", "0194_cover"])

    def test_illustration_filename_tag_regex(self):
        self.assertTrue(bool(ebookwright.ILLUS_RE.search("045_middle_earth_map")))
        self.assertTrue(bool(ebookwright.ILLUS_RE.search("PXL_20261206_fig")))
        self.assertTrue(bool(ebookwright.ILLUS_RE.search("012_runes_illus")))
        self.assertFalse(bool(ebookwright.ILLUS_RE.search("PXL_20261206_233847856")))

    def test_strip_ungrounded_llm_chatter_removes_ch1_ch2_leaks(self):
        # Exact Chapter 1 (0014_S) preamble + postscript chatter observed from llama3.1
        raw = (
            '"It\'s been a long time since college. You had a commercial empire once, didn\'t you?"\n\n'
            '"Yes, we dealt with the Trinocs. Largely through robots, as I recall."'
        )
        leaky = (
            "Here is the cleaned page text:\n\n"
            + raw
            + "\n\nNote: I corrected some minor errors in word rejoining and punctuation to maintain the original text's integrity."
        )
        scrubbed = ebookwright.strip_ungrounded_llm_chatter(raw, leaky, book_title="Ringworld")
        self.assertNotIn("Here is the cleaned page text", scrubbed)
        self.assertNotIn("Note: I corrected", scrubbed)
        self.assertIn("commercial empire once", scrubbed)
        self.assertIn("Largely through robots", scrubbed)

    def test_validate_cleaned_page_rejects_collapsed_dialogue_paragraphs(self):
        # Regression on Chapter 2 page 20 (0026_L) where llama3.1 flattened 6 dialogue paragraphs into 1
        raw = (
            '"It became apparent to us that the kzinti were evolving at a furious rate."\n\n'
            '"Evolving?"\n\n'
            "Nessus snarled a word in the Hero's Tongue. Louis jumped.\n\n"
            '"Yes," said Speaker-To-Animals, "I thought that was what you said."\n\n'
            '"Evolution depends on the survival of the fittest."\n\n'
            '"But there would be no point! We could not win a war!"'
        )
        collapsed = "Here is the cleaned page text:\n\n" + " ".join(p.strip() for p in raw.split("\n\n"))
        validated = ebookwright.validate_cleaned_page(raw, collapsed, book_title="Ringworld")
        self.assertNotIn("Here is the cleaned page text", validated)
        # Should fall back to heuristic_cleanup preserving all 6 paragraphs
        self.assertEqual(len([p for p in validated.split("\n\n") if p.strip()]), 6)

    def test_cleanup_with_llama_uses_structured_json_and_discards_notes(self):
        raw = (
            "Safely in his office, Louis barred the door and turned on the bug-\nproof set.\n\n"
            '"Okay. Who needs refreshment?"'
        )
        fake_resp = json.dumps(
            {
                "notes": "Here is the cleaned page text: I rejoined bug-proof to bugproof.",
                "cleaned_text": (
                    "Safely in his office, Louis barred the door and turned on the bugproof set.\n\n"
                    '"Okay. Who needs refreshment?"'
                ),
            }
        )
        with mock.patch.object(ebookwright, "ollama_chat", return_value=fake_resp) as m_chat:
            cleaned = ebookwright.cleanup_with_llama("http://localhost:11434", "llama3.1", raw, "Ringworld", False)
            self.assertEqual(m_chat.call_args.kwargs.get("response_format"), ebookwright.CLEANUP_JSON_SCHEMA)
            self.assertIn("system_prompt", m_chat.call_args.kwargs)
        self.assertNotIn("Here is the cleaned page text", cleaned)
        self.assertIn("bugproof set.", cleaned)

    def test_format_epub_filename(self):
        self.assertEqual(ebookwright.format_epub_filename("RINGWORLD", "Larry Niven"), "Ringworld-Niven,Larry.epub")
        self.assertEqual(ebookwright.format_epub_filename("The Hobbit", "J. R. R. Tolkien"), "The_Hobbit-Tolkien,J.R.R.epub")
        self.assertEqual(ebookwright.format_epub_filename("Republic", "Plato"), "Republic-Plato.epub")
        self.assertEqual(ebookwright.format_epub_filename("Notes", "Unknown Author"), "Notes-Unknown.epub")

    def test_validate_cleaned_page_rejects_dropped_periods_and_quotes(self):
        # Exact Ch 1 Page 3 (0011_S) regression where llama3.1 stripped 26 of 29 periods
        raw = (
            "time and custom, blending into one big rationality of City, worldwide, like a dull gray paste. "
            "Did anyone today speak Deutsche, English, Français, Espanol? Everyone spoke Interworld. "
            "Style in body paints changed all at once, all over the world, in one monstrous surge. "
            "He emerged in a sunlit room. The transfer booth must have blown its zap. "
            "In Sevilla there should have been no sunlight. Louis Wu turned to dial again, then turned back and stared."
        )
        no_periods = raw.replace(".", "")
        validated = ebookwright.validate_cleaned_page(raw, no_periods, book_title="Ringworld")
        self.assertGreaterEqual(validated.count("."), 6)

    def test_heuristic_cleanup_strips_unnumbered_toc_chapter_headers(self):
        raw = (
            "AND HIS MOTLEY CREW\n\n"
            '"For us there has been much profitable cooperation with men."\n\n'
            "CHAPTER 2\n\n"
            "And His Motley Crew\n\n"
            "Louis Wu knew people."
        )
        cleaned = ebookwright.heuristic_cleanup(raw, book_title="Ringworld", chapter_titles={"And His Motley Crew"})
        self.assertNotIn("AND HIS MOTLEY CREW", cleaned)
        # Real chapter subtitle directly under CHAPTER 2 must be preserved
        self.assertIn("CHAPTER 2\n\nAnd His Motley Crew", cleaned)

    def test_strip_cross_page_slivers_removes_neighbor_fragments(self):
        pages = [
            {
                "page_id": "0010_S",
                "side": "single",
                "clean_text": (
                    "But the blending of the cities was real. Louis had watched it happen.\n\n"
                    "But it found a tr and dialed He eme\n\n"
                    "Facing thing neith legs, and it two flat he most of its soft; hooves for Louis gu"
                ),
            },
            {
                "page_id": "0011_S",
                "side": "single",
                "clean_text": (
                    "Louis Wu found a transfer booth, inserted his credit card in the slot and dialed for Sevilla. "
                    "He emerged in a sunlit room. Facing him from the middle of the room was something neither human "
                    "nor humanoid. It stood on three legs, and it regarded Louis Wu from two flat heads. Over most "
                    "of its startling frame, the skin was white and glove-soft; small, clawed hooves formed a triangle. "
                    "Louis guessed that the thing was an alien animal."
                ),
            },
        ]
        cleaned = ebookwright.strip_cross_page_slivers(pages)
        self.assertIn("blending of the cities was real", cleaned[0]["clean_text"])
        self.assertNotIn("Facing thing neith", cleaned[0]["clean_text"])
        self.assertNotIn("found a tr and dialed", cleaned[0]["clean_text"])

    def test_surgical_hyphen_cleanup_corpus_and_conservative_llm(self):
        with tempfile.TemporaryDirectory() as tmp:
            pages = [
                {
                    "page_id": "001",
                    "side": "single",
                    "clean_text": (
                        "His office is bug-proof. Later he turned on the bugproof set again. "
                        "Twenty-four hours passed. Another twenty-four hours went by. "
                        "He was cold-blooded and stammered Ye-es softly. "
                        "A Gum-midgy orchid-thing chattered angrily."
                    ),
                }
            ]
            fake_llm = json.dumps(
                {
                    "decisions": [
                        {"token": "Gum-midgy", "action": "join"},
                        {"token": "orchid-thing", "action": "keep"},
                    ]
                }
            )
            with mock.patch.object(ebookwright, "ollama_chat", return_value=fake_llm) as m_chat:
                out_pages, stats = ebookwright.surgical_hyphen_cleanup(
                    pages=pages,
                    ollama_url="http://localhost:11434",
                    cleanup_model="llama3.1",
                    work_dir=Path(tmp),
                    diacritics=False,
                    use_llm=True,
                )
                # Corpus/compound rules handled bug-proof, twenty-four, cold-blooded, Ye-es
                # Only Gum-midgy and orchid-thing should have been queried to llama3.1
                prompt_sent = m_chat.call_args.kwargs["prompt"]
                self.assertNotIn('token="bug-proof"', prompt_sent)
                self.assertNotIn('token="twenty-four"', prompt_sent)
                self.assertNotIn('token="Twenty-four"', prompt_sent)
                self.assertNotIn('token="cold-blooded"', prompt_sent)
                self.assertNotIn('token="Ye-es"', prompt_sent)
                self.assertIn('token="Gum-midgy"', prompt_sent)
                self.assertIn('token="orchid-thing"', prompt_sent)

            txt = out_pages[0]["clean_text"]
            self.assertIn("is bugproof.", txt)          # corpus auto-join
            self.assertIn("twenty-four hours", txt)     # corpus auto-keep
            self.assertIn("cold-blooded", txt)          # deterministic compound auto-keep
            self.assertIn("Ye-es", txt)                 # deterministic stutter auto-keep
            self.assertIn("Gummidgy", txt)              # LLM join
            self.assertIn("orchid-thing", txt)          # LLM conservative keep
            self.assertEqual(stats["corpus_joined"], 1)
            self.assertEqual(stats["llm_joined"], 1)
            self.assertEqual(stats["llm_kept"], 1)

    def test_split_into_chapters_preserves_single_newline_dialogue(self):
        pages = [
            {
                "side": "single",
                "clean_text": (
                    "CHAPTER 2\n\nAnd His Motley Crew\n\n"
                    "“It became apparent to us that the kzinti were evolving at a furious rate.”\n"
                    "“Evolving?”\n"
                    "Nessus snarled a word in the Hero’s Tongue. Louis jumped.\n"
                    "“Yes,” said Speaker-To-Animals, “I thought that was what you said.”"
                ),
            }
        ]
        _, chapters = ebookwright.split_into_chapters(pages)
        self.assertEqual(len(chapters), 1)
        self.assertGreaterEqual(len(chapters[0]["blocks"]), 4)


@unittest.skipUnless(pics_available(), f"Test fixture photos not found in {TEST_DATA_DIR}")
class TestRealFixtureImagePreprocessing(unittest.TestCase):
    """Unit tests against the fixture photographs in test_data/."""

    def _open(self, filename: str) -> Image.Image:
        with Image.open(TEST_DATA_DIR / filename) as raw:
            return ImageOps.exif_transpose(raw).copy()

    def test_cover_detection_heuristic_fallback(self):
        # Offline fallback heuristic distinguishes dark/colored cover from warm-lit cream pages
        is_cov, method = ebookwright.is_likely_cover(
            self._open(COVER_PORTRAIT), cover_detector="heuristic"
        )
        self.assertTrue(is_cov)
        self.assertEqual(method, "heuristic")
        for page_img in [TITLE_PAGE, COPYRIGHT_PAGE, CH01_P01, CH02_P15]:
            with self.subTest(image=page_img):
                is_cov, _ = ebookwright.is_likely_cover(self._open(page_img), cover_detector="heuristic")
                self.assertFalse(is_cov)

    def test_sideways_orientation_detection_on_single_pages_and_spreads(self):
        # Sideways single pages & sideways spreads -> True
        for sideways_img in [CH01_P01, CH01_P02, CH02_P16_17, CH02_P22_23_CUTOFF, CH02_P22_23_RETAKE]:
            with self.subTest(image=sideways_img):
                self.assertTrue(ebookwright.detect_sideways(self._open(sideways_img)))

        # Upright single page (Ch 2 p15) -> False
        self.assertFalse(ebookwright.detect_sideways(self._open(CH02_P15)))

    def test_trim_adjacent_page_sliver_crops_peeking_pages_keeps_clean_pages(self):
        # CH01_P02 (rotated upright) has a right sliver of Page 3 -> should trim right side
        p2_im = self._open(CH01_P02).rotate(90, expand=True)
        trimmed_p2, note_p2 = ebookwright.trim_adjacent_page_sliver(p2_im)
        self.assertIsNotNone(note_p2)
        self.assertIn("R@", note_p2)
        self.assertLess(trimmed_p2.width, p2_im.width * 0.92)

        # CH02_P15 (upright) has a left sliver of Page 14 -> should trim left side
        p15_im = self._open(CH02_P15)
        trimmed_p15, note_p15 = ebookwright.trim_adjacent_page_sliver(p15_im)
        self.assertIsNotNone(note_p15)
        self.assertIn("L@", note_p15)
        self.assertLess(trimmed_p15.width, p15_im.width * 0.90)

        # Clean single pages (CH01_P01 rotated upright, Title Page) -> untouched
        p1_im = self._open(CH01_P01).rotate(90, expand=True)
        trimmed_p1, note_p1 = ebookwright.trim_adjacent_page_sliver(p1_im)
        self.assertIsNone(note_p1)
        self.assertEqual(trimmed_p1.width, p1_im.width)

    def test_prepare_images_on_nine_photo_slice(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "in"
            work_dir = tmp_path / "work"
            in_dir.mkdir()
            for fname in NINE_PHOTO_SLICE:
                os.symlink(TEST_DATA_DIR / fname, in_dir / fname)

            front_covers, prepared, _ = ebookwright.prepare_images(
                input_dir=in_dir,
                work_dir=work_dir,
                rotate_mode="auto",
                split_mode="auto",
                max_image_size=1800,
                explicit_cover=None,
                no_cover=False,
                max_pages=None,
                ollama_url=None,
                cover_detector="heuristic",
                bookend_check=1,
            )

            self.assertEqual(len(front_covers), 1)
            self.assertEqual(front_covers[0].name, COVER_PORTRAIT)
            # 1 cover + 5 single pages (title, copyright, p1, p2, p15) + 3 spreads * 2 = 12 prepared pages
            self.assertEqual(len(prepared), 12)
            sides = [p.side for p in prepared]
            self.assertEqual(
                sides,
                ["cover", "single", "single", "single", "single", "single", "left", "right", "left", "right", "left", "right"],
            )

            # Verify off-center spine split on p16-17 did not clip Page 16 at naive 50%
            with Image.open(prepared[6].image_path) as p16_left, Image.open(prepared[7].image_path) as p17_right:
                self.assertGreater(p16_left.width, p17_right.width)

            # Verify p22-23 retake spine is near ~57% (not ~62% which clips Page 23's left margin)
            with Image.open(TEST_DATA_DIR / CH02_P22_23_RETAKE) as raw_retake:
                p22_retake = ImageOps.exif_transpose(raw_retake).rotate(90, expand=True)
            spine_x = ebookwright.find_spine_x(p22_retake, require_valley=True)
            self.assertIsNotNone(spine_x)
            spine_pct = spine_x / p22_retake.width
            self.assertGreater(spine_pct, 0.52)
            self.assertLess(spine_pct, 0.60)

    @unittest.skipUnless(ebookwright.HAS_CV2, "Requires OpenCV + NumPy")
    def test_opencv_multi_cover_fusion_on_three_covers(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_cover = Path(tmp) / "merged_cover.jpg"
            cover_paths = [TEST_DATA_DIR / f for f in THREE_COVERS]
            res_path, info = ebookwright.build_best_cover(cover_paths, out_cover, merge_covers=True)
            self.assertIsNotNone(res_path)
            self.assertTrue(res_path.exists())
            self.assertEqual(info["method"], "opencv_sift_fusion")
            self.assertEqual(info["count"], 3)
            self.assertEqual(info["merged"], 3)
            # Portrait full-frame cover should win as sharpest/largest reference
            self.assertEqual(info["ref"], COVER_PORTRAIT)
            with Image.open(res_path) as merged:
                w, h = merged.size
                self.assertGreater(h, w)
                self.assertAlmostEqual(w / h, 0.62, delta=0.10)
                # Top-left corner must be dark charcoal cover border, NOT warm brown desk wedge
                import numpy as np
                tl_arr = np.asarray(merged.crop((0, 0, 35, 35)).convert("RGB"), dtype=np.float32)
                self.assertLess(float(tl_arr[:, :, 0].mean() - tl_arr[:, :, 2].mean()), 25.0)

    @unittest.skipUnless(ebookwright.HAS_CV2, "Requires OpenCV + NumPy")
    def test_fit_quad_from_contour_recovers_tilted_trapezoid_corners(self):
        import numpy as np
        import cv2

        # Synthetic perspective-tilted paperback cover (narrower top than bottom)
        true_quad = np.array([[130, 40], [370, 46], [405, 455], [95, 448]], dtype=np.int32)
        mask = np.zeros((500, 500), dtype=np.uint8)
        cv2.fillConvexPoly(mask, true_quad, 255)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fitted = ebookwright._fit_quad_from_contour_cv(cnts[0])
        err = np.linalg.norm(fitted - true_quad.astype(np.float32), axis=1)
        # All 4 trapezoid corners recovered within 2 px (minAreaRect would be off by >20 px!)
        self.assertLess(float(err.max()), 2.0)

    @unittest.skipUnless(ebookwright.HAS_CV2, "Requires OpenCV + NumPy")
    def test_enhance_cover_restore_and_ai_fallback(self):
        import base64
        import cv2
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            cover_paths = [TEST_DATA_DIR / COVER_PORTRAIT]
            raw_out = Path(tmp) / "raw.jpg"
            restored_out = Path(tmp) / "restored.jpg"
            ai_out = Path(tmp) / "ai.jpg"
            ai_fb_out = Path(tmp) / "ai_fb.jpg"

            # 1) Default must be OFF (enhance_cover="none")
            _, info_raw = ebookwright.build_best_cover(cover_paths, raw_out, merge_covers=False)
            self.assertEqual(info_raw["enhanced"], "none")

            # 2) Deterministic OpenCV 'restore' preserves dimensions & boosts contrast/vibrancy
            _, info_res = ebookwright.build_best_cover(
                cover_paths, restored_out, merge_covers=False, enhance_cover="restore"
            )
            self.assertEqual(info_res["enhanced"], "restore")
            raw_bgr = cv2.imread(str(raw_out))
            res_bgr = cv2.imread(str(restored_out))
            self.assertEqual(raw_bgr.shape, res_bgr.shape)
            raw_l = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
            res_l = cv2.cvtColor(res_bgr, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
            self.assertGreater(float(res_l.std()), float(raw_l.std()))

            # 3) 'ai' mode Priority 1: local stable-diffusion.cpp (sd-cli) FLUX.2-Klein-4B
            fake_sd_dir = Path(tmp) / "sd_bin"
            fake_mdir = Path(tmp) / "sd_models"
            fake_sd_dir.mkdir()
            fake_mdir.mkdir()
            fake_cli = fake_sd_dir / "sd-cli"
            fake_cli.write_text("#!/bin/sh\n")
            (fake_mdir / "flux-2-klein-4b-Q8_0.gguf").write_bytes(b"stub")
            (fake_mdir / "flux2-vae.safetensors").write_bytes(b"stub")
            (fake_mdir / "Qwen3-4B-Q4_K_M.gguf").write_bytes(b"stub")

            def _fake_sd_run(cmd, **kwargs):
                out_idx = cmd.index("-o") + 1
                cv2.imwrite(cmd[out_idx], res_bgr)
                return mock.Mock(returncode=0, stdout="", stderr="")

            sd_ai_out = Path(tmp) / "ai_sdcpp.jpg"
            with mock.patch("subprocess.run", side_effect=_fake_sd_run) as m_run:
                _, info_sd = ebookwright.build_best_cover(
                    cover_paths,
                    sd_ai_out,
                    merge_covers=False,
                    enhance_cover="ai",
                    sd_cli=fake_cli,
                    sd_models_dir=fake_mdir,
                )
            self.assertEqual(info_sd["enhanced"], "ai_sdcpp")
            self.assertTrue(sd_ai_out.exists())
            cmd_used = m_run.call_args.args[0]
            self.assertIn("--diffusion-model", cmd_used)
            self.assertIn("-r", cmd_used)

            # 3b) 'ai+restore' layers OpenCV restore on top of the conservative AI pass
            combo_out = Path(tmp) / "ai_combo.jpg"
            with mock.patch("subprocess.run", side_effect=_fake_sd_run), \
                 mock.patch.object(ebookwright, "enhance_cover_cv", wraps=ebookwright.enhance_cover_cv) as m_cv:
                _, info_combo = ebookwright.build_best_cover(
                    cover_paths,
                    combo_out,
                    merge_covers=False,
                    enhance_cover="ai+restore",
                    sd_cli=fake_cli,
                    sd_models_dir=fake_mdir,
                )
            self.assertEqual(info_combo["enhanced"], "ai_sdcpp+restore")
            self.assertEqual(m_cv.call_count, 1)
            self.assertTrue(combo_out.exists())

            # 4) 'ai' mode Priority 2: Ollama fallback when sd-cli is absent
            ok_enc, buf = cv2.imencode(".jpg", res_bgr)
            self.assertTrue(ok_enc)
            fake_resp_bytes = json.dumps({"image": base64.b64encode(buf.tobytes()).decode("utf-8")}).encode("utf-8")

            class _FakeResp:
                def __enter__(self_inner):
                    return self_inner
                def __exit__(self_inner, *a):
                    return False
                def read(self_inner):
                    return fake_resp_bytes

            with mock.patch.object(ebookwright, "_find_sdcpp_setup", return_value=None), \
                 mock.patch("urllib.request.urlopen", return_value=_FakeResp()):
                _, info_ai = ebookwright.build_best_cover(
                    cover_paths,
                    ai_out,
                    merge_covers=False,
                    enhance_cover="ai",
                    ollama_url="http://localhost:11434",
                )
            self.assertEqual(info_ai["enhanced"], "ai_ollama")
            self.assertTrue(ai_out.exists())

            # 5) 'ai' mode Priority 3: falls back safely to OpenCV 'restore' if both fail
            with mock.patch.object(ebookwright, "_find_sdcpp_setup", return_value=None), \
                 mock.patch("urllib.request.urlopen", side_effect=OSError("model not pulled")):
                _, info_fb = ebookwright.build_best_cover(
                    cover_paths,
                    ai_fb_out,
                    merge_covers=False,
                    enhance_cover="ai",
                    ollama_url="http://localhost:11434",
                )
            self.assertEqual(info_fb["enhanced"], "restore_fallback")
            self.assertTrue(ai_fb_out.exists())

    def test_resolve_profile_defaults_cpu_gpu_and_fallbacks(self):
        # 1) CPU profile selects lightweight 16 GB RAM defaults (llama3.2 + heuristic)
        prof, _, clean_m, cov_m = ebookwright.resolve_profile_defaults(
            requested_profile="cpu", cleanup_model=None, cover_detector=None, ollama_url=None
        )
        self.assertEqual(prof, "cpu")
        self.assertEqual(clean_m, "llama3.2")
        self.assertEqual(cov_m, "heuristic")

        # 2) GPU profile with all models present selects llama3.1 + qwen3-vl:8b
        with mock.patch.object(ebookwright, "_list_ollama_models", return_value={"glm-ocr", "llama3.1", "qwen3-vl:8b"}):
            prof, _, clean_m, cov_m = ebookwright.resolve_profile_defaults(
                requested_profile="gpu", cleanup_model=None, cover_detector=None, ollama_url="http://localhost:11434"
            )
        self.assertEqual(prof, "gpu")
        self.assertEqual(clean_m, "llama3.1")
        self.assertEqual(cov_m, "qwen3-vl:8b")

        # 3) GPU profile gracefully falls back to llama3.2 + heuristic if heavier models aren't pulled
        with mock.patch.object(ebookwright, "_list_ollama_models", return_value={"glm-ocr", "llama3.2"}):
            _, _, clean_m, cov_m = ebookwright.resolve_profile_defaults(
                requested_profile="gpu", cleanup_model=None, cover_detector=None, ollama_url="http://localhost:11434"
            )
        self.assertEqual(clean_m, "llama3.2")
        self.assertEqual(cov_m, "heuristic")

        # 4) Explicit user overrides always win
        _, _, clean_m, cov_m = ebookwright.resolve_profile_defaults(
            requested_profile="cpu", cleanup_model="llama3.1", cover_detector="qwen3-vl:8b", ollama_url=None
        )
        self.assertEqual(clean_m, "llama3.1")
        self.assertEqual(cov_m, "qwen3-vl:8b")

        # 5) _find_sdcpp_setup prefers Q4_0 on CPU profile and Q8_0 on GPU profile
        with tempfile.TemporaryDirectory() as tmp:
            sd_dir = Path(tmp) / "sd"
            m_dir = Path(tmp) / "m"
            sd_dir.mkdir()
            m_dir.mkdir()
            cli = sd_dir / "sd-cli"
            cli.write_text("#!/bin/sh\n")
            (m_dir / "flux-2-klein-4b-Q8_0.gguf").write_bytes(b"q8")
            (m_dir / "flux-2-klein-4b-Q4_0.gguf").write_bytes(b"q4")
            (m_dir / "flux2-vae.safetensors").write_bytes(b"vae")
            (m_dir / "Qwen3-4B-Q4_K_M.gguf").write_bytes(b"llm")

            res_gpu = ebookwright._find_sdcpp_setup(sd_cli=cli, sd_models_dir=m_dir, prefer_q4=False)
            res_cpu = ebookwright._find_sdcpp_setup(sd_cli=cli, sd_models_dir=m_dir, prefer_q4=True)
            self.assertEqual(res_gpu[1].name, "flux-2-klein-4b-Q8_0.gguf")
            self.assertEqual(res_cpu[1].name, "flux-2-klein-4b-Q4_0.gguf")


@unittest.skipUnless(pics_available() and ollama_available(), "Requires test_data photos and live Ollama server")
class TestQwenCoverDetection(unittest.TestCase):
    """Verify qwen3-vl:8b distinguishes front covers, back covers, and interior title/text pages."""

    def _open(self, filename: str) -> Image.Image:
        with Image.open(TEST_DATA_DIR / filename) as raw:
            return ImageOps.exif_transpose(raw).copy()

    def test_qwen_four_class_cover_and_back_cover_detection(self):
        for cov in THREE_COVERS:
            with self.subTest(front_cover=cov):
                kind, method = ebookwright.classify_page_kind(
                    self._open(cov),
                    ollama_url="http://localhost:11434",
                    cover_detector="qwen3-vl:8b",
                )
                self.assertEqual(kind, "front_cover")
                self.assertEqual(method, "qwen3-vl:8b")

        kind, method = ebookwright.classify_page_kind(
            self._open(BACK_COVER),
            ollama_url="http://localhost:11434",
            cover_detector="qwen3-vl:8b",
        )
        self.assertEqual(kind, "back_cover")
        self.assertEqual(method, "qwen3-vl:8b")

        # Interior title page, inside blurb, copyright, and Chapter 1 must NOT be classified as covers
        for page_img in [INSIDE_BLURB, TITLE_PAGE, COPYRIGHT_PAGE, CH01_P01]:
            with self.subTest(interior_page=page_img):
                kind, method = ebookwright.classify_page_kind(
                    self._open(page_img),
                    ollama_url="http://localhost:11434",
                    cover_detector="qwen3-vl:8b",
                )
                self.assertIn(kind, ("title_page", "text_page"))
                self.assertEqual(method, "qwen3-vl:8b")

    def test_recover_missing_chapter_16_via_top_crop(self):
        # Regression on real photo where full-page glm-ocr skipped CHAPTER 16 / The Map Room
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "in"
            work_dir = tmp_path / "work"
            in_dir.mkdir()
            os.symlink(TEST_DATA_DIR / CH16_SPREAD, in_dir / CH16_SPREAD)

            _, prepared, _ = ebookwright.prepare_images(
                input_dir=in_dir,
                work_dir=work_dir,
                rotate_mode="auto",
                split_mode="auto",
                max_image_size=1800,
                explicit_cover=None,
                no_cover=True,
                max_pages=None,
                ollama_url=None,
                cover_detector="heuristic",
                bookend_check=0,
            )
            ch16_left = prepared[0]
            self.assertEqual(ch16_left.side, "left")

            # Simulate the exact gap observed: Ch 15 -> Ch 16 page (header missed by full-page OCR) -> Ch 17
            ch16_body = (
                "The map room was at the very top of the castle, as befitted its importance. "
                "Louis was blowing hard from the climb."
            )
            pages = [
                {
                    "page_id": "0119_R",
                    "source_file": "ch15.jpg",
                    "side": "right",
                    "image_path": "",
                    "raw_text": "CHAPTER 15\n\nDream-Castle\n\nOpening of chapter 15.",
                    "clean_text": "CHAPTER 15\n\nDream-Castle\n\nOpening of chapter 15.",
                },
                {
                    "page_id": ch16_left.page_id,
                    "source_file": ch16_left.source_file,
                    "side": "left",
                    "image_path": ch16_left.image_path,
                    "raw_text": ch16_body,
                    "clean_text": ch16_body,
                },
                {
                    "page_id": "0134_L",
                    "source_file": "ch17.jpg",
                    "side": "left",
                    "image_path": "",
                    "raw_text": "CHAPTER 17\n\nThe Eye of the Storm\n\nOpening of chapter 17.",
                    "clean_text": "CHAPTER 17\n\nThe Eye of the Storm\n\nOpening of chapter 17.",
                },
            ]
            toc_map = {15: ("Dream-Castle", 204), 16: ("The Map Room", 216), 17: ("The Eye of the Storm", 232)}
            recovered = ebookwright.recover_missing_chapters(
                pages=pages,
                toc_map=toc_map,
                work_dir=work_dir,
                ollama_url="http://localhost:11434",
                ocr_model="glm-ocr",
                diacritics=False,
            )
            _, chapters = ebookwright.split_into_chapters(recovered, toc_map=toc_map)
            self.assertEqual(len(chapters), 3)
            self.assertEqual(chapters[1]["heading"], "Chapter 16")
            self.assertEqual(chapters[1]["subtitle"], "The Map Room")


@unittest.skipUnless(pics_available() and ollama_available(), "Requires test_data photos and live Ollama server")
class TestEndToEndFixtureIntegration(unittest.TestCase):
    """Full end-to-end integration test running ebookwright.py on the fixture photo slice."""

    def test_full_pipeline_and_cache_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "pics_slice"
            work_dir = tmp_path / "cache"
            out_epub = tmp_path / "out.epub"
            in_dir.mkdir()
            # Stage the 9-photo slice PLUS the extra front covers, back cover, and a _map illustration
            slice_with_covers = [
                COVER_LANDSCAPE,
                *NINE_PHOTO_SLICE,
                BACK_COVER,
                COVER_END,
            ]
            for fname in slice_with_covers:
                os.symlink(TEST_DATA_DIR / fname, in_dir / fname)
            os.symlink(TEST_DATA_DIR / COVER_PORTRAIT, in_dir / "20261206_234299999_sample_map.jpg")

            cmd = [
                sys.executable,
                str(SCRIPT_DIR / "ebookwright.py"),
                str(in_dir),
                "--ocr-model",
                "glm-ocr",
                "--cleanup",
                "--merge-covers",
                "--split-spreads",
                "auto",
                "--work-dir",
                str(work_dir),
                "-o",
                str(out_epub),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=420)
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertIn("front_cover via qwen3-vl:8b", proc.stdout)
            self.assertIn("back_cover via qwen3-vl:8b", proc.stdout)
            if ebookwright.HAS_CV2:
                self.assertIn("merged 3/3 photo(s)", proc.stdout)
            self.assertTrue(out_epub.exists())

            # Validate EPUB ZIP & XML structure
            with zipfile.ZipFile(out_epub, "r") as zf:
                infos = zf.infolist()
                self.assertEqual(infos[0].filename, "mimetype")
                self.assertEqual(infos[0].compress_type, zipfile.ZIP_STORED)
                names = set(zf.namelist())
                self.assertIn("OEBPS/cover.jpg", names)
                self.assertIn("OEBPS/cover.xhtml", names)
                self.assertIn("OEBPS/ch001.xhtml", names)
                self.assertIn("OEBPS/ch002.xhtml", names)
                self.assertIn("OEBPS/images/illus_001.jpg", names)

                for info in infos:
                    if info.filename.endswith((".xml", ".xhtml", ".opf", ".ncx")):
                        ET.fromstring(zf.read(info.filename))

                # Auto-inferred Title & Author metadata
                opf = zf.read("OEBPS/content.opf").decode("utf-8")
                self.assertIn("ringworld", opf.lower())
                self.assertIn("larry niven", opf.lower())

                # Chapter content, curly quotes, deduplication, and illustration tag
                ch1 = zf.read("OEBPS/ch001.xhtml").decode("utf-8")
                ch2 = zf.read("OEBPS/ch002.xhtml").decode("utf-8")
                self.assertIn("Louis Wu", ch1)
                self.assertIn("Beirut", ch1)
                self.assertIn("And His Motley Crew", ch2)
                self.assertIn("“", ch2)
                self.assertNotIn("&quot;", ch2)
                self.assertIn('images/illus_001.jpg', ch2)
                # Back cover marketing blurb must NOT leak into Chapter 2 prose
                self.assertNotIn("THE DIMENSIONS OF RINGWORLD", ch2.upper())
                # Deduplication: Paula Cherenkov from fuller retake appears once, not twice
                self.assertEqual(ch2.count("Paula Cherenkov"), 1)

            # Second run with same --work-dir should reuse OCR + cleanup cache and finish fast
            proc2 = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            self.assertEqual(proc2.returncode, 0, msg=proc2.stderr)
            self.assertIn("-> cached", proc2.stdout)


if __name__ == "__main__":
    unittest.main()
