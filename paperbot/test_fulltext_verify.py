import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


BASE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("paperbot_fulltext_runner", BASE / "paperbot.py")
paperbot = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = paperbot
SPEC.loader.exec_module(paperbot)

VERIFY_SPEC = importlib.util.spec_from_file_location("paperbot_fulltext_verify", BASE / "fulltext_verify.py")
verify = importlib.util.module_from_spec(VERIFY_SPEC)
sys.modules[VERIFY_SPEC.name] = verify
VERIFY_SPEC.loader.exec_module(verify)
REAL_EXTRACT = verify.extract_pdf_text

ADAPTER_SPEC = importlib.util.spec_from_file_location(
    "paperbot_deepseek_evidence", BASE / "adapters" / "deepseek_evidence.py")
adapter = importlib.util.module_from_spec(ADAPTER_SPEC)
sys.modules[ADAPTER_SPEC.name] = adapter
ADAPTER_SPEC.loader.exec_module(adapter)

try:
    import fitz  # noqa: F401
    FITZ_AVAILABLE = True
except ImportError:
    FITZ_AVAILABLE = False


class FakeResponse:
    def __init__(self, content):
        self.content = content
        self.headers = {"Content-Length": str(len(content))}

    def raise_for_status(self):
        return None


class FakeRequests:
    def __init__(self, content):
        self.content = content
        self.calls = []

    def get(self, url, headers, timeout):
        self.calls.append((url, headers, timeout))
        return FakeResponse(self.content)


class FakeChatResponse:
    def __init__(self, content, finish_reason=None):
        self.content = content
        self.finish_reason = finish_reason

    def raise_for_status(self):
        return None

    def json(self):
        return {"choices": [{"message": {"content": self.content},
                               "finish_reason": self.finish_reason}]}


class FakeChatHTTP:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return FakeChatResponse(self.responses.pop(0))


def make_pdf():
    # Tiny deterministic PDF-shaped fixture.  Extraction is injected below so
    # the tests remain runnable when optional PyMuPDF is absent.
    return b"%PDF-1.4\n% paperbot generated fixture\n%%EOF\n"


PAGE_TEXTS = [
    "A Test Paper on Options\nAlice Smith\nAbstract\nThis is only the abstract summary.",
    "This is a sufficiently long verified evidence sentence about the method and its evaluation.\n"
    "The second verified evidence sentence describes the data split and the reported comparison clearly.",
    "The third verified evidence sentence explains the implementation details and the limitations of the experiment.",
    "References\nThis is a sufficiently long fabricated reference-list evidence sentence that must be rejected.",
]


class FullTextVerificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="paperbot-fulltext-")))
        self.cache = self.tmp / "cache"
        self.pdf = make_pdf()
        self.client = FakeRequests(self.pdf)
        self.extract_patch = patch.object(verify, "extract_pdf_text", return_value=(PAGE_TEXTS, 4))
        self.extract_patch.start()
        self.addCleanup(self.extract_patch.stop)
        self.verify_patch = patch.object(paperbot, "verify_candidate", verify.verify_candidate)
        self.verify_patch.start()
        self.addCleanup(self.verify_patch.stop)
        verify._LAST_DOWNLOAD_AT = None

    def evidence(self, request):
        return {"evidence": [
            {"claim": "method", "quoted_span": "This is a sufficiently long verified evidence sentence about the method and its evaluation."},
            {"claim": "split", "quoted_span": "The second verified evidence sentence describes the data split and the reported comparison clearly."},
            {"claim": "limits", "quoted_span": "The third verified evidence sentence explains the implementation details and the limitations of the experiment."},
            {"claim": "fabricated", "quoted_span": "This fabricated sentence does not occur anywhere in the extracted paper text and must be dropped."},
            {"claim": "short", "quoted_span": "too short"},
            {"claim": "references", "quoted_span": "This is a sufficiently long fabricated reference-list evidence sentence that must be rejected."},
        ]}

    def candidate(self):
        return {"number": 7, "paper_id": "arxiv:2401.00001", "arxiv_id": "2401.00001",
                "title": "A Test Paper on Options", "authors": ["Alice Smith"],
                "source_url": "https://arxiv.org/abs/2401.00001",
                "pdf_url": "https://arxiv.org/pdf/2401.00001",
                "verification_status": "screened_unverified"}

    def test_pdf_fixture_evidence_rules_and_computed_pages(self):
        row = verify.verify_candidate(self.candidate(), evidence_runner=self.evidence,
                                      requests_module=self.client, sleep_fn=lambda _: None,
                                      clock=lambda: 0, cache_dir=self.cache)
        self.assertEqual("fulltext_verified", row["verification_status"])
        evidence = row["verification"]["source_evidence"]
        self.assertEqual(3, len(evidence))
        self.assertEqual([2, 2, 3], [entry["page"] for entry in evidence])
        self.assertNotIn("fabricated", json.dumps(evidence, ensure_ascii=False))
        self.assertNotIn("short", json.dumps(evidence, ensure_ascii=False))
        self.assertNotIn("references", json.dumps(evidence, ensure_ascii=False))
        self.assertTrue(row["verification"]["title_match"]["matched"])
        self.assertTrue(row["verification"]["author_match"]["matched"])
        self.assertTrue(row["verification"].get("verified_at"))
        self.assertTrue(all(entry["url"] == self.candidate()["source_url"] for entry in evidence))

    def test_backfill_verification_is_idempotent_and_preserves_revision(self):
        import datetime as dt
        import time
        digest = "a" * 64
        candidate = self.candidate()
        candidate["verification_status"] = "fulltext_verified"
        candidate["verification"] = {"pdf_sha256": digest,
                                      "source_evidence": [{"claim": "x", "quoted_span": "a"}]}
        source = self.tmp / "candidates.json"
        output = self.tmp / "backfilled.json"
        source.write_text(json.dumps({"fulltext_verified": [candidate],
                                      "screened_unverified": []}, ensure_ascii=False), encoding="utf-8")
        cache_dir = self.tmp / "fulltext"
        cache_dir.mkdir()
        cache = cache_dir / f"{digest}.json"
        cache.write_text("{}", encoding="utf-8")
        stamp = 1700000000
        os.utime(cache, (stamp, stamp))
        result = paperbot.backfill_verification_file(source, output, cache_dir)
        saved = json.loads(output.read_text(encoding="utf-8"))["fulltext_verified"][0]
        self.assertEqual(dt.datetime.fromtimestamp(stamp, dt.timezone.utc).isoformat(),
                         saved["verification"]["verified_at"])
        self.assertEqual("cache_mtime", saved["verification"]["verified_at_source"])
        self.assertEqual(candidate["source_url"], saved["verification"]["source_evidence"][0]["url"])
        self.assertTrue(result["selection_recreate_required"])
        self.assertTrue(Path(result["previous_revision"]).exists())
        second = paperbot.backfill_verification_file(output, output, cache_dir)
        self.assertFalse(second["changed"])
        self.assertIsNone(second["previous_revision"])

    def test_promotion_failure_reason_reports_title_mismatch(self):
        candidate = dict(self.candidate(), title="A Completely Different Paper")
        row = verify.verify_candidate(candidate, evidence_runner=self.evidence,
                                      requests_module=self.client, sleep_fn=lambda _: None,
                                      clock=lambda: 0, cache_dir=self.cache)
        reason = row["verification"]["failure_reason"]
        self.assertRegex(reason, r"title_match=0\.\d+ \(<0\.90\)")
        self.assertNotIn("PDF/title-author/evidence promotion rule", reason)

    def test_promotion_failure_reason_reports_author_mismatch(self):
        candidate = dict(self.candidate(), authors=["Bob Jones"])
        row = verify.verify_candidate(candidate, evidence_runner=self.evidence,
                                      requests_module=self.client, sleep_fn=lambda _: None,
                                      clock=lambda: 0, cache_dir=self.cache)
        reason = row["verification"]["failure_reason"]
        self.assertIn("author_match=false", reason)

    def test_promotion_failure_reason_reports_evidence_shortfall(self):
        def only_two_evidence(_request):
            return {"evidence": self.evidence(_request)["evidence"][:2]}

        row = verify.verify_candidate(self.candidate(), evidence_runner=only_two_evidence,
                                      requests_module=self.client, sleep_fn=lambda _: None,
                                      clock=lambda: 0, cache_dir=self.cache)
        reason = row["verification"]["failure_reason"]
        self.assertIn("accepted_evidence=2 (<3)", reason)

    def test_hyphenation_and_whitespace_normalization(self):
        pages = ["Abstract", "A long method de-\nscription with enough words and whitespace to prove matching works."]
        accepted, rejected, _ = verify._find_verified_evidence([
            {"claim": "normalized", "quoted_span": "A long method description with enough words and whitespace to prove matching works."}
        ], pages)
        self.assertEqual(1, len(accepted))
        self.assertEqual(2, accepted[0]["page"])
        self.assertFalse(rejected)

    def test_title_matching_tolerates_one_word_but_rejects_unrelated(self):
        self.assertGreaterEqual(
            verify._title_similarity("A Test Paper on Futures", PAGE_TEXTS), 0.90)
        self.assertEqual(0.0, verify._title_similarity("Completely Unrelated Topic", PAGE_TEXTS))
        self.assertEqual(1.0, verify._title_similarity("Test Paper", PAGE_TEXTS))
        self.assertGreaterEqual(
            verify._title_similarity(
                "Deep Learning Volatility: a deep neural network perspective",
                ["Deep Learning Volatility: a deep neural network method"],
            ), 0.90)

    def test_recheck_title_ignores_case_punctuation_and_whitespace(self):
        digest, _ = verify.cache_extracted_text(
            b"title-normalization-pdf",
            ["Abstract", "This is a sufficiently long evidence span that is present in the cached text."],
            self.cache,
            arxiv_id="2401.00002",
            title="Deep Learning Volatility",
        )
        evidence = [{
            "claim": "method",
            "quoted_span": "This is a sufficiently long evidence span that is present in the cached text.",
            "locator": "p.2",
            "url": "https://example.org",
        }]
        verification = {"pdf_sha256": digest, "source_evidence": evidence}
        self.assertEqual(1, len(verify.recheck_evidence_entries(
            verification, "arxiv:2401.00002", "Deep Learning Volatility.", self.cache)))
        self.assertEqual(1, len(verify.recheck_evidence_entries(
            verification, "arxiv:2401.00002", "deep learning volatility", self.cache)))
        self.assertEqual([], verify.recheck_evidence_entries(
            verification, "arxiv:2401.00002", "Unrelated Paper", self.cache))

    def test_support_flags_keep_claim_only_numbers_and_acronyms(self):
        self.assertEqual(
            ["EBAMM", "4.1"],
            verify.compute_support_flags(
                "EBAMM improves the result in Example 4.1", "The result improves in the example."))

    def test_reference_heading_variants(self):
        for heading in ("7 References", "7. References", "VII. REFERENCES", "References [1]"):
            with self.subTest(heading=heading):
                self.assertEqual(1, verify._reference_page(["Body", heading, "entry"]))

    def test_reference_page_ignores_toc_and_uses_last_heading(self):
        pages = ["Contents\nReferences", "Body"] + ["Body"] * 9 + ["References\nReference entry"]
        self.assertEqual(11, verify._reference_page(pages))

        toc_only = ["Contents\nReferences"] + ["Body"] * 10
        self.assertIsNone(verify._reference_page(toc_only))

    def test_reference_page_single_late_heading_is_unchanged(self):
        pages = ["Body"] * 17 + ["References", "Reference entry"]
        self.assertEqual(17, verify._reference_page(pages))

    def test_abstract_page_only_searches_first_two_pages(self):
        self.assertEqual(1, verify._abstract_page(["Title", "摘要", "Abstract later"]))
        self.assertEqual(0, verify._abstract_page(["Title", "Body", "Abstract later"]))

    def test_rejected_evidence_has_specific_reason_snippet_and_page(self):
        pages = ["Title\nAbstract", "Body evidence that is long enough to be accepted as a real span.",
                 "References\nA reference entry with enough text to match a proposed quote."]
        accepted, rejected, _ = verify._find_verified_evidence([
            {"claim": "missing", "quoted_span": "This proposed evidence is not present anywhere in the paper text."},
            {"claim": "abstract", "quoted_span": "Title Abstract"},
            {"claim": "reference", "quoted_span": "A reference entry with enough text to match a proposed quote."},
        ], pages)
        self.assertFalse(accepted)
        self.assertEqual(["span_not_found", "quoted_span_too_short", "on_or_after_reference_page"],
                         [entry["reason"] for entry in rejected])
        self.assertEqual(3, rejected[2]["page"])
        self.assertLessEqual(len(rejected[0]["quoted_span"]), 120)

    def test_support_flags_ignore_chinese_date_units_but_keep_acronyms(self):
        self.assertEqual([], verify.compute_support_flags(
            "研究发表于2024年5月1日第2号", "The study was published on 2024-05-01."))
        self.assertEqual(["SPX"], verify.compute_support_flags(
            "SPX rose", "The index rose."))

    def test_strict_build_recheck_requires_digest_and_quoted_span(self):
        verification = {"status": "fulltext_verified", "source_evidence": [
            {"claim": "x", "locator": "p.2", "url": "https://example.org"}
        ]}
        self.assertEqual([], verify.recheck_evidence_entries(
            verification, "arxiv:2401.00001", "A Test Paper", self.cache))

        digest, _ = verify.cache_extracted_text(
            self.pdf, PAGE_TEXTS, self.cache, arxiv_id="9999.00001", title="A Test Paper")
        verification = {"pdf_sha256": digest, "source_evidence": [
            {"claim": "method", "quoted_span": PAGE_TEXTS[1].split("\n")[0],
             "locator": "p.2", "url": "https://example.org"}
        ] * 3}
        self.assertEqual([], verify.recheck_evidence_entries(
            verification, "arxiv:2401.00001", "A Test Paper", self.cache))

    def test_adapter_json_retry_response_format_and_prompt_limits(self):
        fake = FakeChatHTTP(["not json", "```json\n{\"evidence\": []}\n```"])
        request = {"candidate": {"title": "Demo"}, "page_texts": [
            "Title page",
            "Methods with enough content to be included before the references heading.",
            "7 References\nReference entry should not be sent.",
            "More reference content should also be skipped.",
        ]}
        with patch.dict(os.environ, {"DS_MODEL": "fake-model", "DS_BASE_URL": "https://fake.test/v1"}, clear=False):
            result = adapter.call_api(request, http_client=fake, api_key="test-key")
        self.assertEqual({"evidence": []}, result)
        self.assertEqual(2, len(fake.calls))
        url, kwargs = fake.calls[0]
        self.assertEqual("https://fake.test/v1/chat/completions", url)
        self.assertEqual("fake-model", kwargs["json"]["model"])
        self.assertEqual(8000, kwargs["json"]["max_tokens"])
        self.assertEqual({"type": "json_object"}, kwargs["json"]["response_format"])
        prompt = adapter.build_prompt(request, max_chars=500)
        self.assertLessEqual(len(prompt), 500)
        self.assertIn("[PAGE 1]", prompt)
        self.assertIn("[PAGE 2]", prompt)
        self.assertNotIn("[PAGE 3]", prompt)

    def test_adapter_prompt_requests_chinese_claims_method_and_results(self):
        prompt = adapter.build_prompt({"candidate": {"title": "Demo"},
                                       "page_texts": ["Method and reported results"]})
        self.assertIn("claim必须用中文", prompt)
        self.assertIn("数字、符号和技术术语原样", prompt)
        self.assertIn("关于研究方法", prompt)
        self.assertIn("关于报告结果", prompt)

    def test_adapter_prompt_caps_final_plain_text_without_json_expansion(self):
        huge = ('line with "quotes" and newline content\n' * 4000)
        request = {"candidate": {"title": "Long paper", "authors": ["Author"]},
                   "page_texts": [huge, "7 References\n" + huge, "After references"]}
        prompt = adapter.build_prompt(request)
        self.assertLessEqual(len(prompt), adapter.MAX_REQUEST_CHARS)
        self.assertIn("[PAGE 1]", prompt)
        self.assertNotIn("[PAGE 2]", prompt)
        self.assertNotIn("After references", prompt)

    def test_adapter_prompt_keeps_short_pages_whole_in_order(self):
        request = {"candidate": {"title": "Short", "authors": ["A"]},
                   "page_texts": ["first page line one\nfirst page line two",
                                  "second page line", "References\nignored"]}
        prompt = adapter.build_prompt(request, max_chars=1000)
        self.assertIn("first page line one\nfirst page line two", prompt)
        self.assertIn("[PAGE 1]", prompt)
        self.assertIn("[PAGE 2]", prompt)
        self.assertNotIn("ignored", prompt)
        self.assertLess(prompt.index("[PAGE 1]"), prompt.index("[PAGE 2]"))

    def test_adapter_reports_truncated_response(self):
        class TruncatedHTTP:
            def post(self, url, **kwargs):
                return FakeChatResponse('{"evidence":', finish_reason="length")

        with self.assertRaisesRegex(RuntimeError, "response truncated"):
            adapter.call_api({"page_texts": []}, http_client=TruncatedHTTP(), api_key="test-key")

    def test_evidence_command_failure_includes_redacted_stderr(self):
        fake_key = "fake-ds-key-123"
        code = (
            "import sys; "
            "sys.stderr.write('screening failed: Bearer fake-ds-key-123; retry exhausted\\n'); "
            "raise SystemExit(1)"
        )
        with patch.dict(os.environ, {"DS_API_KEY": fake_key}, clear=False):
            with self.assertRaisesRegex(RuntimeError, "screening failed") as caught:
                verify.request_evidence(
                    {"page_texts": []},
                    command=[sys.executable, "-c", code],
                )
        message = str(caught.exception)
        self.assertNotIn(fake_key, message)
        self.assertNotIn("Bearer fake-ds-key-123", message)
        self.assertIn("Bearer [REDACTED]", message)

    def test_verify_cli_accepts_html_output_path(self):
        with patch.object(paperbot, "verify_candidate_file", return_value={
                "status": "verification_complete"}) as verify_file, \
             patch("builtins.print"):
            status = paperbot.main([
                "verify", "--candidate-file", "candidates.json", "--numbers", "2",
                "--output", "verified.json", "--html", "verified.html",
            ])
        self.assertEqual(0, status)
        self.assertEqual("verified.html", str(verify_file.call_args.kwargs["html_path"]))

    @unittest.skipUnless(FITZ_AVAILABLE, "PyMuPDF (fitz) is not installed")
    def test_real_pdf_extraction_and_evidence_check(self):
        document = fitz.open()
        page = document.new_page()
        page.insert_text((72, 72), "A Test Paper on Options\nAlice Smith\nAbstract")
        page = document.new_page()
        page.insert_text((72, 72), "This is a sufficiently long verified evidence sentence about the method and its evaluation.")
        pdf_bytes = document.tobytes()
        document.close()
        pages, count = REAL_EXTRACT(pdf_bytes)
        self.assertEqual(2, count)
        accepted, rejected, _ = verify._find_verified_evidence([
            {"claim": "method", "quoted_span": "This is a sufficiently long verified evidence sentence about the method and its evaluation."}
        ], pages)
        self.assertEqual(1, len(accepted))
        self.assertEqual(2, accepted[0]["page"])
        self.assertFalse(rejected)

    def test_verify_file_preserves_numbering_and_keeps_revision(self):
        document = paperbot.build_candidate_document({"candidates": [
            {"paper_id": "arxiv:2401.00000", "title": "Other", "authors": ["Other"], "verification_status": "screened_unverified"},
            self.candidate(),
            {"paper_id": "arxiv:2401.00002", "title": "Third", "authors": ["Third"], "verification_status": "screened_unverified"},
        ]}, "options-week1-A")
        path = self.tmp / "candidates.json"
        path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
        html_path = self.tmp / "verified-candidates.html"
        result = paperbot.verify_candidate_file(path, [2], path, evidence_runner=self.evidence,
                                                requests_module=self.client, sleep_fn=lambda _: None,
                                                clock=lambda: 0, cache_dir=self.cache, html_path=html_path)
        updated = paperbot.read_json(path)
        all_rows = updated["fulltext_verified"] + updated["screened_unverified"]
        self.assertEqual({1, 2, 3}, {row["number"] for row in all_rows})
        self.assertEqual("fulltext_verified", next(row for row in all_rows if row["number"] == 2)["verification_status"])
        self.assertTrue(Path(result["previous_revision"]).is_file())
        self.assertEqual(str(html_path), result["candidate_html"])
        html = html_path.read_text(encoding="utf-8")
        self.assertIn("全文证据", html)
        self.assertIn("This is a sufficiently long verified evidence sentence about the method and its evaluation.", html)
        self.assertIn("p.2", html)
        self.assertIn("#1", html)
        self.assertIn("#2", html)
        self.assertIn("#3", html)

    def test_build_recheck_rejects_invented_evidence(self):
        digest, _ = verify.cache_extracted_text(
            self.pdf,
            ["Abstract", "Real evidence text on page two."],
            self.cache,
            arxiv_id="2401.00001",
            title="Sample")
        sections = []
        for sid in paperbot.SECTION_IDS:
            section = {"id": sid, "title": sid, "body": ["test"]}
            if sid == "quiz":
                section["questions"] = [{"question": str(i), "answer": "ok"} for i in range(6)]
            sections.append(section)
        scores = {"relevance": 30, "pedagogy": 25, "method_evidence": 20,
                  "readability_transparency": 15, "complementarity": 10}
        item = {"paper_id": "arxiv:2401.00001", "role": "core", "material_type": "paper",
                "title": "Sample", "authors": ["Author"], "first_publication_date": "2024-01-01",
                "source_url": "https://arxiv.org/abs/2401.00001", "verification": {
                    "status": "fulltext_verified", "verified_at": "2026-01-01T00:00:00Z",
                    "pdf_sha256": digest,
                    "source_evidence": [{"claim": "invented", "quoted_span": "This invented evidence is not in the cached PDF text at all.",
                                          "page": 2, "locator": "p.2", "url": "https://arxiv.org/abs/2401.00001"}]},
                "score": scores, "total_score": 100,
                "score_evidence": {key: "test" for key in scores}, "hard_gate_failures": [],
                "revisit": False, "revisit_reason": "",
                "lesson": {"objectives": ["test"], "glossary": [{"en": "x", "zh": "x", "explanation": "x"}], "sections": sections}}
        publication = {"schema_version": "1.0", "group_id": "agent", "week": 1, "batch": "A",
                       "release_id": "recheck", "theme": "test", "items": [item, dict(item, paper_id="doi:10.1000/test", role="supplement")]}
        config, groups = paperbot.load_config()
        with patch.object(paperbot, "BASE", self.tmp):
            result = paperbot.validate_publication(publication, config, groups)
        self.assertEqual("invalid", result["status"])
        self.assertTrue(any("quoted_span matches" in issue["message"] for issue in result["issues"]))

    def test_verified_candidate_html_shows_evidence_for_spot_check(self):
        import importlib.util
        render_spec = importlib.util.spec_from_file_location("paperbot_fulltext_render", BASE / "render.py")
        render = importlib.util.module_from_spec(render_spec)
        render_spec.loader.exec_module(render)
        document = {"session_key": "options-week1-A", "fulltext_verified": [{
            "number": 3, "title": "Verified", "authors": ["Alice"], "year": 2024,
            "source_url": "https://arxiv.org/abs/2401.00001", "verification_status": "fulltext_verified",
            "verification": {"source_evidence": [{"claim": "method", "quoted_span": "A verified source span.", "page": 2}]}
        }], "screened_unverified": []}
        output = self.tmp / "verified.html"
        render.render_candidates(document, output)
        html = output.read_text(encoding="utf-8")
        self.assertIn("全文证据", html)
        self.assertIn("A verified source span.", html)
        self.assertIn("p.2", html)


if __name__ == "__main__":
    unittest.main()
