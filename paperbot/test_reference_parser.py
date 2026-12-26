"""Invented citations, independent of local PDFs and delivery artifacts."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from .adapters import deepseek_author as author
    from . import test_real_references as real
else:
    from adapters import deepseek_author as author
    import test_real_references as real


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def entries(*pages):
    return author._reference_section({}, pages)["body"][1:]


def fixture(name):
    return json.loads((FIXTURES / f"synthetic_refs_{name}.json").read_text(encoding="utf-8"))["page_texts"]


class ReferenceParserTests(unittest.TestCase):
    def test_numeric_fixture_keeps_earlier_entries(self):
        pages = fixture("numeric")
        self.assertEqual(1, author._reference_start(pages))
        result = entries(*pages)
        self.assertEqual(3, len(result))
        self.assertIn("paper- moon clock. Imaginary Almanac, 2002 pp. 4–9.", result[0])
        self.assertIn("第4页）[3]", result[2])
        for noise in ("0.04", "References", "moon crew", "biographies"):
            self.assertNotIn(noise, " ".join(result))

    def test_alphanumeric_fixture(self):
        result = entries(*fixture("alpha"))
        self.assertEqual(2, len(result))
        self.assertIn("[AB06]", result[0])
        self.assertIn("sky- lanterns", result[0])
        self.assertIn("[XY+21]", result[1])
        self.assertNotIn("Funding", result[1])

    def test_author_year_fixture(self):
        result = entries(*fixture("named"))
        self.assertEqual(2, len(result))
        self.assertIn("[Maple, 2010]", result[0])
        self.assertTrue(result[1].endswith("Lantern Press, 2020."))

    def test_page_end_years_and_footers(self):
        for year in (1800, 2002, 2100):
            with self.subTest(year=year):
                result = entries(f"References\n[1] Paper moon\n{year}\n", "pp. 15–20.\n2")
                self.assertTrue(result[0].endswith(f"moon {year} pp. 15–20."))
        for number in (1, 77, 1799, 2101):
            self.assertTrue(entries(f"References\n[1] Paper moon.\n{number}")[0].endswith("moon."))
        self.assertTrue(entries(*([""] * 1799), "References\n[1] Paper moon.\n1800")[0].endswith("moon."))

    def test_repeated_headings_same_page_and_empty_trailer(self):
        pages = ["References\nContents only", "References\n[1] Amber.\nReferences\n[2] Blue.",
                 "References\n3"]
        self.assertEqual(1, author._reference_start(pages))
        self.assertEqual(["（原文第2页）[1] Amber.", "（原文第2页）[2] Blue."], entries(*pages))
        self.assertIsNone(author._reference_start(["Contents\nReferences\nIndex", "Chapter One"]))

    def test_contents_year_does_not_hide_a_real_bibliography(self):
        pages = ["Contents\nReferences\n1. Introduction", "We collected observations in 2020.",
                 "7. Works Cited\n[1] Ash. A sun dial. 2021."]
        self.assertEqual(2, author._reference_start(pages))
        self.assertEqual(["（原文第3页）[1] Ash. A sun dial. 2021."], entries(*pages))

    def test_unlabelled_cjk_citation(self):
        self.assertEqual(["（原文第1页）云纸，折叠星图。"], entries("参考文献\n云纸，折叠星图。"))

    def test_heading_shaped_title_with_citation_continuation(self):
        pages = ["References\n[1] Maple. A folded map:\nAppendix A\nInk Review, 2004.\n[2] Ash. Paper."]
        result = entries(*pages)
        self.assertEqual(2, len(result))
        self.assertIn("Appendix A Ink Review, 2004.", result[0])

    def test_heading_variants(self):
        for heading in ("REFERENCES AND NOTES", "7 References and Notes", "Bibliography",
                        "VII. Works Cited", "参考文献", "7. REFERENCES"):
            with self.subTest(heading=heading):
                self.assertEqual(1, len(entries(f"{heading}\n[1] Moon map.")))

    def test_cjk_first_reference(self):
        self.assertEqual(["（原文第1页）[1] 星纸，月影时钟。"],
                         entries("参考文献\n[1] 星纸，月影时钟。"))

    def test_wrapped_titles_are_not_section_headings(self):
        for title in ("Appendix on paper moons", "Acknowledgement of orbital error",
                      "Appendix", "Acknowledgement"):
            with self.subTest(title=title):
                result = entries(f"References\n[1] Amber. Folded maps:\n{title}\n[2] Blue. Atlas.")
                self.assertEqual(2, len(result))
                self.assertTrue(result[0].endswith(title))

    def test_post_reference_headings(self):
        for heading in ("Funding", "Declarations", "Declaration of competing interest",
                        "Supplementary material", "Biography", "Biographies", "Author biographies",
                        "About the authors", "Data availability", "Conflict of interest",
                        "Author contributions", "Acknowledgments", "Appendix A"):
            with self.subTest(heading=heading):
                self.assertEqual(["（原文第1页）[1] Amber. Paper maps."],
                                 entries(f"References\n[1] Amber. Paper maps.\n{heading}\nWe made the maps."))

    def test_reference_count_limit(self):
        lines = [f"[{i}] Folded moon." for i in range(1, 303)]
        result = entries("References\n" + "\n".join(lines))
        self.assertEqual(301, len(result))
        self.assertIn("[300]", result[-2])
        self.assertEqual("（已截断：共302条，仅显示前300条）", result[-1])
        self.assertEqual(300, len(entries("References\n" + "\n".join(lines[:300]))))

    def test_reference_character_limit(self):
        result = entries("References\n[1] " + "Moon " * 400)
        self.assertEqual(1500, len(result[0]))
        self.assertEqual("（已截断：共1条，仅显示前1条）", result[-1])

    def test_missing_real_cache_skips_once_at_class_setup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "work").mkdir()
            request = {"candidates": [{"number": i, "verification": {"pdf_sha256": str(i)}}
                                      for i in (2, 3, 8)]}
            (root / "work/options-week3-A.v2.request.json").write_text(json.dumps(request), encoding="utf-8")

            class LocalCase(real.RealReferenceCacheTests):
                pass

            with patch.object(real, "ROOT", root), patch.object(real, "BASE", root / "paperbot"):
                with self.assertRaisesRegex(unittest.SkipTest, "fulltext"):
                    LocalCase.setUpClass()
