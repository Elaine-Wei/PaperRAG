"""Optional integration checks against local PDF extractions, never fixture slices."""

import json
from pathlib import Path
import re
import unittest

if __package__:
    from .adapters import deepseek_author as author
else:
    from adapters import deepseek_author as author


BASE = Path(__file__).resolve().parent
ROOT = BASE.parent


class RealReferenceCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        request_path = ROOT / "work" / "options-week3-A.v2.request.json"
        if not request_path.is_file():
            raise unittest.SkipTest("real references require work/options-week3-A.v2.request.json")
        request = json.loads(request_path.read_text(encoding="utf-8"))
        cls.papers = {}
        for number in (2, 3, 8):
            candidate = next(c for c in request["candidates"] if c["number"] == number)
            digest = candidate["verification"]["pdf_sha256"]
            path = BASE / ".cache" / "fulltext" / f"{digest}.json"
            if not path.is_file():
                raise unittest.SkipTest(f"real references require fulltext cache for paper #{number}")
            pages = json.loads(path.read_text(encoding="utf-8"))["page_texts"]
            cls.papers[number] = (candidate, pages)

    def section_for(self, number):
        candidate, pages = self.papers[number]
        return author._reference_section({"candidate": candidate}, pages)

    def test_real_svi_and_sanos_reference_counts(self):
        for number, expected in ((2, 27), (3, 31)):
            with self.subTest(number=number):
                body = self.section_for(number)["body"]
                self.assertEqual(expected, len(body) - 1)
                self.assertIn(self.papers[number][0]["title"], body[0])

    def test_real_weighted_mc_splits_and_stops_before_biographies(self):
        entries = self.section_for(8)["body"][1:]
        self.assertEqual(11, len(entries))
        self.assertIn("Avellaneda et al", entries[0])
        self.assertIn("Merton, 1976", entries[-1])
        self.assertNotIn("The authors want to thank", " ".join(entries))
        self.assertNotIn("earned a PhD", " ".join(entries))

    def test_real_kept_lines_are_lossless(self):
        prefix = re.compile(r"^（原文第\d+页）")
        for number, (_, pages) in self.papers.items():
            with self.subTest(number=number):
                kept, _, _ = author._reference_source_lines(pages)
                entries = self.section_for(number)["body"][1:]
                self.assertEqual(" ".join(line for _, line in kept),
                                 " ".join(prefix.sub("", entry) for entry in entries))


if __name__ == "__main__":
    unittest.main()
