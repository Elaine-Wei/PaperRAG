import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from unittest.mock import patch


BASE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("paperbot_discovery_runner", BASE / "paperbot.py")
paperbot = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = paperbot
SPEC.loader.exec_module(paperbot)

RENDER_SPEC = importlib.util.spec_from_file_location("paperbot_discovery_render", BASE / "render.py")
render = importlib.util.module_from_spec(RENDER_SPEC)
sys.modules[RENDER_SPEC.name] = render
RENDER_SPEC.loader.exec_module(render)


ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001v2</id>
    <title>  DEMO Options Paper  </title>
    <summary>Demo abstract.</summary>
    <published>2024-01-01T00:00:00Z</published>
    <updated>2024-01-03T00:00:00Z</updated>
    <author><name>Demo Author</name></author>
    <link title="pdf" href="https://arxiv.org/pdf/2401.00001v2" />
    <arxiv:doi>10.48550/arXiv.2401.00001</arxiv:doi>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2401.00002</id>
    <title>Second Demo Paper</title>
    <summary>Second abstract.</summary>
    <published>2024-01-02T00:00:00Z</published>
    <updated>2024-01-02T00:00:00Z</updated>
    <author><name>Second Author</name></author>
  </entry>
</feed>""".encode()


def atom_for_ids(ids):
    entries = []
    for index, paper_id in enumerate(ids, 1):
        entries.append(
            f"<entry><id>http://arxiv.org/abs/{paper_id}</id>"
            f"<title>Demo Paper {paper_id}</title><summary>Demo abstract.</summary>"
            f"<published>2024-01-{index:02d}T00:00:00Z</published>"
            f"<updated>2024-01-{index:02d}T00:00:00Z</updated>"
            f"<author><name>Demo Author</name></author></entry>"
        )
    return ("<?xml version=\"1.0\" encoding=\"UTF-8\"?>"
            "<feed xmlns=\"http://www.w3.org/2005/Atom\" "
            "xmlns:arxiv=\"http://arxiv.org/schemas/atom\">" + "".join(entries) + "</feed>").encode()


class FakeResponse:
    def __init__(self, content=ATOM, error=None, status_code=200, headers=None):
        self.content = content
        self.error = error
        self.status_code = status_code
        self.headers = headers or {}

    def raise_for_status(self):
        if self.error:
            raise self.error


class FakeRequests:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, headers, timeout):
        self.calls.append((url, headers, timeout))
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class FakeUrlopenResponse:
    def __init__(self, content):
        self.content = content

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, _limit):
        return self.content


class DiscoveryTests(unittest.TestCase):
    def test_requests_parse_and_headers(self):
        client = FakeRequests([FakeResponse()])
        with patch.object(paperbot, "requests", client):
            result = paperbot.discover_arxiv('cat:q-fin.PM', 10)
        self.assertEqual("metadata_only", result["status"])
        self.assertEqual(["arxiv:2401.00001", "arxiv:2401.00002"],
                         [item["paper_id"] for item in result["items"]])
        self.assertEqual("application/atom+xml", client.calls[0][1]["Accept"])
        self.assertIn("PaperBotTraining", client.calls[0][1]["User-Agent"])
        self.assertEqual(60, client.calls[0][2])

    def test_discover_timeout_then_success_retries(self):
        client = FakeRequests([TimeoutError("timed out"), FakeResponse()])
        waits = []
        paperbot._LAST_ARXIV_REQUEST_AT = None
        with patch.object(paperbot, "requests", client):
            result = paperbot.discover_arxiv("all:test", 10, sleep_fn=waits.append)
        self.assertEqual("metadata_only", result["status"])
        self.assertEqual(2, len(client.calls))
        self.assertIn(10.0, waits)

    def test_discover_429_honors_retry_after(self):
        response = FakeResponse(error=RuntimeError("429"), status_code=429,
                                headers={"Retry-After": "7"})
        client = FakeRequests([response, FakeResponse()])
        waits = []
        paperbot._LAST_ARXIV_REQUEST_AT = None
        with patch.object(paperbot, "requests", client):
            result = paperbot.discover_arxiv("all:test", 10, sleep_fn=waits.append)
        self.assertEqual("metadata_only", result["status"])
        self.assertIn(7.0, waits)

    def test_gather_deduplicates_and_writes_unscored_candidates(self):
        client = FakeRequests([FakeResponse(), FakeResponse(), FakeResponse()])
        with tempfile.TemporaryDirectory() as directory, patch.object(paperbot, "requests", client):
            output = Path(directory) / "options-week1-A.candidates.json"
            result = paperbot.gather_arxiv_candidates(
                paperbot.load_config()[1], "options", 1, "A", output,
                max_results=10, min_per_query=2, sleep_fn=lambda seconds: None)
            self.assertTrue(output.is_file())
            document = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual("candidate_input_written", result["status"])
        self.assertEqual(2, result["candidate_count"])
        self.assertTrue(all(row["verification_status"] == "screened_unverified"
                             for row in document["candidates"]))
        self.assertTrue(all("scores" not in row and "score" not in row
                            for row in document["candidates"]))
        self.assertEqual(3, len(client.calls))

    def test_gather_uses_arxiv_syntax_categories_and_records_exact_queries(self):
        client = FakeRequests([FakeResponse(), FakeResponse(), FakeResponse()])
        with tempfile.TemporaryDirectory() as directory, patch.object(paperbot, "requests", client):
            output = Path(directory) / "options-week3-A.input.json"
            result = paperbot.gather_arxiv_candidates(
                paperbot.load_config()[1], "options", 3, "A", output,
                max_results=10, min_per_query=2, sleep_fn=lambda seconds: None)
            document = json.loads(output.read_text(encoding="utf-8"))
        queries = [parse_qs(urlparse(call[0]).query)["search_query"][0] for call in client.calls]
        expected_suffix = " AND (cat:q-fin.PR OR cat:q-fin.CP OR cat:q-fin.MF OR cat:q-fin.TR OR cat:q-fin.RM)"
        self.assertEqual([
            'all:"implied volatility surface" AND all:"arbitrage free" AND all:calibration' + expected_suffix,
            'all:"option calibration" AND all:"bid ask" AND all:weighted AND all:objective' + expected_suffix,
            'all:"volatility surface" AND all:"out of sample" AND all:calibration AND all:stability' + expected_suffix,
        ], queries)
        self.assertEqual(queries, [entry["arxiv_query"] for entry in document["queries"]])
        self.assertEqual(queries, [entry["arxiv_query"] for entry in result["queries"]])
        self.assertEqual([
            '"implied volatility surface" "arbitrage free" calibration',
            '"option calibration" "bid ask" weighted objective',
            '"volatility surface" out of sample calibration stability',
        ], [entry["query"] for entry in document["queries"]])

    def test_arxiv_query_stopwords_and_explicit_override(self):
        self.assertEqual(
            'all:"weighted objective" AND all:calibration',
            paperbot._arxiv_query_terms('"weighted objective" of in on for to the a an and with out calibration'))
        self.assertEqual(
            'all:"out of sample" AND all:"in sample" AND all:calibration',
            paperbot._arxiv_query_terms("out of sample in sample calibration"))
        self.assertEqual(
            'all:"factor investing" AND all:stock',
            paperbot._arxiv_query_terms('all:"factor investing" AND all:stock'))
        groups = paperbot.load_config()[1]
        self.assertEqual(
            ["cat:cs.AI AND (ti:agent OR abs:agentic)"],
            paperbot.arxiv_queries_for_week(
                {"arxiv_query": "cat:cs.AI AND (ti:agent OR abs:agentic)",
                 "search_queries": ["this must be ignored"]}, groups["options"]))
        self.assertEqual(
            ["cat:cs.AI", "cat:q-fin.TR"],
            paperbot.arxiv_queries_for_week(
                {"arxiv_query": ["cat:cs.AI", "cat:q-fin.TR"],
                 "search_queries": ["this must be ignored"]}, groups["options"]))

    def test_gather_tier_escalation_exact_queries_and_deduplication(self):
        client = FakeRequests([
            FakeResponse(atom_for_ids([])),
            FakeResponse(atom_for_ids(["2401.00001"])),
            FakeResponse(atom_for_ids(["2401.00001", "2401.00002"])),
        ])
        groups = {"demo": {"id": "demo", "weekly_plan": [{
            "week": 1, "search_queries": ['"volatility surface" calibration']
        }]}}
        with tempfile.TemporaryDirectory() as directory, patch.object(paperbot, "requests", client):
            output = Path(directory) / "tiered.json"
            result = paperbot.gather_arxiv_candidates(
                groups, "demo", 1, "A", output, max_results=10, min_per_query=2,
                sleep_fn=lambda seconds: None)
            document = json.loads(output.read_text(encoding="utf-8"))
        queries = [parse_qs(urlparse(call[0]).query)["search_query"][0] for call in client.calls]
        self.assertEqual([
            'all:"volatility surface" AND all:calibration',
            'all:"volatility surface" AND (all:calibration)',
            'all:"volatility surface"',
        ], queries)
        self.assertEqual(3, len(document["queries"]))
        self.assertEqual(["strict", "relaxed", "core"], [q["tier"] for q in document["queries"]])
        self.assertEqual(2, result["candidate_count"])
        tiers = {row["paper_id"]: row["discovery_tier"] for row in document["candidates"]}
        self.assertEqual({"arxiv:2401.00001": "relaxed", "arxiv:2401.00002": "core"}, tiers)

    def test_gather_does_not_escalate_when_strict_reaches_minimum(self):
        client = FakeRequests([FakeResponse(ATOM)])
        groups = {"demo": {"id": "demo", "weekly_plan": [{
            "week": 1, "search_queries": ['"volatility surface" calibration']
        }]}}
        with tempfile.TemporaryDirectory() as directory, patch.object(paperbot, "requests", client):
            paperbot.gather_arxiv_candidates(
                groups, "demo", 1, "A", Path(directory) / "strict.json",
                max_results=10, min_per_query=2, sleep_fn=lambda seconds: None)
        self.assertEqual(1, len(client.calls))

    def test_failed_tier_is_not_treated_as_zero_and_gather_is_incomplete(self):
        client = FakeRequests([TimeoutError("timed out")] * 3)
        groups = {"demo": {"id": "demo", "weekly_plan": [{
            "week": 1, "search_queries": ['"volatility surface" calibration']
        }]}}
        with tempfile.TemporaryDirectory() as directory, patch.object(paperbot, "requests", client):
            output = Path(directory) / "failed.json"
            result = paperbot.gather_arxiv_candidates(
                groups, "demo", 1, "A", output, max_results=10, min_per_query=2,
                sleep_fn=lambda seconds: None)
            document = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual("retrieval_incomplete", result["status"])
        self.assertEqual("retrieval_incomplete", document["status"])
        self.assertEqual(1, len(document["queries"]))
        self.assertEqual("retrieval_failed", document["queries"][0]["status"])
        self.assertEqual(3, len(client.calls))

    def test_gather_incomplete_status_returns_nonzero_cli_exit(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(paperbot, "gather_arxiv_candidates", return_value={
                 "status": "retrieval_incomplete", "candidate_count": 0}), \
             patch("builtins.print"):
            status = paperbot.main([
                "gather", "--group", "options", "--week", "3", "--batch", "A",
                "--output", str(Path(directory) / "out.json"),
            ])
        self.assertEqual(2, status)

    def test_unquoted_agent_query_has_exact_three_tiers(self):
        self.assertEqual([
            ("strict", "all:agent AND all:architecture AND all:planning AND all:tool AND all:use AND all:benchmark"),
            ("relaxed", "all:agent AND all:architecture AND (all:planning OR all:tool OR all:use OR all:benchmark)"),
            ("core", "all:agent AND all:architecture"),
        ], paperbot.arxiv_query_tiers("agent architecture planning tool use benchmark"))

    def test_unquoted_query_escalates_after_empty_strict_result(self):
        client = FakeRequests([
            FakeResponse(atom_for_ids([])),
            FakeResponse(atom_for_ids(["2401.00003", "2401.00004"])),
        ])
        groups = {"demo": {"id": "demo", "weekly_plan": [{
            "week": 1, "search_queries": ["agent architecture planning tool use benchmark"]
        }]}}
        with tempfile.TemporaryDirectory() as directory, patch.object(paperbot, "requests", client):
            paperbot.gather_arxiv_candidates(
                groups, "demo", 1, "A", Path(directory) / "agent.json",
                max_results=10, min_per_query=2, sleep_fn=lambda seconds: None)
        queries = [parse_qs(urlparse(call[0]).query)["search_query"][0] for call in client.calls]
        self.assertEqual([
            "all:agent AND all:architecture AND all:planning AND all:tool AND all:use AND all:benchmark",
            "all:agent AND all:architecture AND (all:planning OR all:tool OR all:use OR all:benchmark)",
        ], queries)

    def test_two_word_query_has_no_empty_or_group(self):
        tiers = paperbot.arxiv_query_tiers("agent architecture")
        self.assertEqual([("strict", "all:agent AND all:architecture")], tiers)
        self.assertNotIn("OR )", tiers[0][1])

    def test_406_is_reported_as_retrieval_failure(self):
        error = RuntimeError("HTTP 406 Not Acceptable")
        with patch.object(paperbot, "requests", FakeRequests([FakeResponse(error=error)])):
            result = paperbot.discover_arxiv('cat:q-fin.PM', 10)
        self.assertEqual("retrieval_failed", result["status"])
        self.assertIn("406", result["error"])

    def test_urllib_fallback_when_requests_is_unavailable(self):
        fake_urlopen = lambda request, timeout: FakeUrlopenResponse(ATOM)
        with patch.object(paperbot, "requests", None), patch.object(paperbot.urllib.request, "urlopen", fake_urlopen):
            result = paperbot.discover_arxiv('cat:q-fin.PM', 10)
        self.assertEqual("metadata_only", result["status"])
        self.assertEqual(2, result["count"])

    def test_unscored_candidate_rendering_is_mobile_friendly(self):
        document = {
            "session_key": "options-week1-A",
            "fulltext_verified": [],
            "screened_unverified": [{
                "number": 1, "title": "Unscored demo", "authors": ["Author"],
                "year": 2024, "source_url": "https://example.org/demo",
                "verification_status": "screened_unverified", "discovery_tier": "strict"
            }]
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "candidates.html"
            render.render_candidates(document, output)
            html = output.read_text(encoding="utf-8")
        for label in ("相关度", "教学价值", "方法与证据", "可读与透明", "互补"):
            self.assertIn(label, html)
        self.assertIn("未评分", html)
        self.assertIn(">原文<", html)
        self.assertIn("<details", html)
        self.assertIn("candidate-score-grid", html)
        self.assertIn("检索层级：严格", html)
        self.assertIn(".table-wrap table{min-width:560px}", render.CSS)
        self.assertIn("overflow-wrap:normal", render.CSS)

    def test_candidates_refuse_empty_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            existing_input = root / "existing-input.json"
            existing_input.write_text(json.dumps({"candidates": [{"paper_id": "arxiv:1", "title": "Keep"}]}), encoding="utf-8")
            output = root / "candidates.json"
            paperbot.generate_candidates(existing_input, output, "demo")
            empty_input = root / "empty-input.json"
            empty_input.write_text(json.dumps({"status": "retrieval_incomplete", "candidates": []}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "retrieval_incomplete"):
                paperbot.generate_candidates(empty_input, output, "demo", force=True)
            with self.assertRaisesRegex(ValueError, "空候选集"):
                paperbot.generate_candidates(empty_input, output, "demo", force=True, allow_incomplete=True)

    def test_every_group_week_has_search_queries(self):
        _, groups = paperbot.load_config()
        for group_id, group in groups.items():
            self.assertEqual(8, len(group["weekly_plan"]), group_id)
            for week in group["weekly_plan"]:
                self.assertTrue(week.get("search_queries"), f"{group_id} week {week['week']}")

    def test_gather_to_candidates_to_html_with_mocked_http(self):
        client = FakeRequests([FakeResponse(), FakeResponse(), FakeResponse(), FakeResponse()])
        with tempfile.TemporaryDirectory() as directory, patch.object(paperbot, "requests", client):
            root = Path(directory)
            gathered = root / "agent-week1-A.input.json"
            candidate_file = root / "agent-week1-A.candidates.json"
            html_file = root / "agent-week1-A.html"
            result = paperbot.gather_arxiv_candidates(
                paperbot.load_config()[1], "agent", 1, "A", gathered,
                max_results=10, min_per_query=2, sleep_fn=lambda seconds: None)
            paperbot.generate_candidates(gathered, candidate_file, "agent-week1-A", html_path=html_file)
            html = html_file.read_text(encoding="utf-8")
            document = json.loads(candidate_file.read_text(encoding="utf-8"))
            self.assertTrue(gathered.is_file())
            self.assertTrue(candidate_file.is_file())
        self.assertEqual("candidate_input_written", result["status"])
        self.assertEqual(2, len(document["screened_unverified"]))
        self.assertIn("Demo abstract.", html)
        self.assertIn("all:LLM AND all:agents AND all:survey AND all:architecture AND all:tool AND all:use", html)
        self.assertEqual(2, html.count("不可选择：screened/unverified"))
        self.assertEqual(4, len(client.calls))

    def test_batch_index_shows_presenter_or_fallback(self):
        publication = {
            "group_id": "options", "week": 1, "batch": "A", "theme": "DEMO批次",
            "release_id": "demo-index",
            "items": [{
                "paper_id": "demo:1", "role": "core", "material_type": "paper",
                "title": "DEMO材料", "authors": [], "presenter": "DEMO讲师",
                "lesson": {"objectives": [], "sections": [{"id": "orientation", "title": "导言"}]}
            }]
        }
        with tempfile.TemporaryDirectory() as directory:
            render.render_release(publication, Path(directory), demo=True)
            html = (Path(directory) / "index.html").read_text(encoding="utf-8")
        self.assertIn("主讲人：DEMO讲师", html)

    def test_presenter_and_svg_are_rendered(self):
        publication = {"group_id": "options", "week": 1, "batch": "A"}
        item = {
            "role": "core", "material_type": "paper", "title": "DEMO title",
            "authors": ["DEMO author"], "presenter": "DEMO presenter",
            "source_url": "https://example.org/demo",
            "lesson": {
                "objectives": ["DEMO objective"],
                "glossary": [{"en": "demo", "zh": "演示", "explanation": "DEMO"}],
                "sections": [{"id": "orientation", "title": "中文标题", "body": ["DEMO"]}],
            },
        }
        item["lesson"]["sections"][0]["svg"] = '<svg viewBox="0 0 10 10"><rect x="1" y="1" width="8" height="8" /></svg>'
        html = render.paper_html(publication, item, demo=True)
        self.assertIn("主讲人：DEMO presenter", html)
        self.assertIn("<h2>中文标题</h2>", html)
        self.assertIn("<svg viewBox=", html)
        item.pop("presenter")
        self.assertIn("主讲人：待确定", render.paper_html(publication, item, demo=True))


if __name__ == "__main__":
    unittest.main()
