import copy
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("paperbot_runner", Path(__file__).resolve().parent / "paperbot.py")
paperbot = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = paperbot
SPEC.loader.exec_module(paperbot)


class SelectionGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="paperbot-test-")))
        self.input_path = self.tmp / "input.json"
        self.candidate_path = self.tmp / "session.json"
        self.selection_path = self.tmp / "selection.json"
        self.html_path = self.tmp / "session.html"
        self.input_path.write_text(json.dumps({
            "candidates": [
                {"title": "Verified one", "authors": ["A"], "year": 2024,
                 "source_url": "https://example.org/1", "verification_status": "fulltext_verified",
                 "scores": {"relevance": 20}, "role_suggestion": "core"},
                {"title": "Screened only", "authors": ["B"], "year": 2023,
                 "source_url": "https://example.org/2", "verification_status": "screened"},
                {"title": "Verified two", "authors": ["C"], "year": 2022,
                 "source_url": "https://example.org/3", "verification_status": "fulltext_verified",
                 "scores": {"relevance": 25}, "role_suggestion": "supplement"}
            ]
        }, ensure_ascii=False), encoding="utf-8")
        paperbot.generate_candidates(self.input_path, self.candidate_path, "demo-week1-A", html_path=self.html_path)
        self.document = paperbot.read_json(self.candidate_path)

    def valid_selection(self):
        return {"schema_version": "1.0", "session_key": "demo-week1-A",
                "candidate_file_sha256": paperbot.file_hash(self.candidate_path),
                "selected": [{"number": 1, "role": "core", "presenter": "A"},
                             {"number": 3, "role": "supplement", "presenter": "B"}]}

    def test_candidate_idempotence_and_force_revision(self):
        before = self.candidate_path.read_bytes()
        first = paperbot.generate_candidates(self.input_path, self.candidate_path, "demo-week1-A")
        self.assertTrue(first["idempotent"])
        self.assertEqual(before, self.candidate_path.read_bytes())
        forced = paperbot.generate_candidates(self.input_path, self.candidate_path, "demo-week1-A", force=True)
        self.assertFalse(forced["idempotent"])
        self.assertTrue(Path(forced["previous_revision"]).is_file())
        numbers = {x["title"]: x["number"] for x in self.document["fulltext_verified"] + self.document["screened_unverified"]}
        self.assertEqual({"Verified one": 1, "Screened only": 2, "Verified two": 3}, numbers)

    def test_selection_errors(self):
        cases = [
            ("unknown", [{"number": 99, "role": "core", "presenter": "A"}], "候选编号不存在"),
            ("duplicate", [{"number": 1, "role": "core", "presenter": "A"}, {"number": 1, "role": "supplement", "presenter": "B"}], "候选编号重复"),
            ("wrong quota", [{"number": 1, "role": "core", "presenter": "A"}], "本周配额错误"),
            ("unverified", [{"number": 1, "role": "core", "presenter": "A"}, {"number": 2, "role": "supplement", "presenter": "B"}], "候选未通过fulltext_verified"),
            ("bad role", [{"number": 1, "role": "other", "presenter": "A"}, {"number": 3, "role": "supplement", "presenter": "B"}], "角色必须是core或supplement"),
            ("empty presenter", [{"number": 1, "role": "core", "presenter": ""}, {"number": 3, "role": "supplement", "presenter": "B"}], "主讲人不能为空"),
        ]
        for name, selected, expected in cases:
            with self.subTest(name=name):
                selection = {"session_key": "demo-week1-A", "candidate_file_sha256": paperbot.file_hash(self.candidate_path), "selected": selected}
                with self.assertRaisesRegex(ValueError, expected):
                    paperbot.validate_selection(self.document, selection, 1, "A", paperbot.file_hash(self.candidate_path))
        bad_hash = self.valid_selection()
        bad_hash["candidate_file_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "candidate文件hash不匹配"):
            paperbot.validate_selection(self.document, bad_hash, 1, "A", paperbot.file_hash(self.candidate_path))

    def test_authoring_idempotence_and_revision(self):
        selection = self.valid_selection()
        self.selection_path.write_text(json.dumps(selection, ensure_ascii=False), encoding="utf-8")
        first = paperbot.author_selection(self.candidate_path, self.selection_path, self.tmp / "authoring", 1, "A")
        second = paperbot.author_selection(self.candidate_path, self.selection_path, self.tmp / "authoring", 1, "A")
        self.assertFalse(first["idempotent"])
        self.assertTrue(second["idempotent"])
        old_html = Path(first["output_dir"]) / "selected.html"
        self.assertTrue(old_html.is_file())
        selection["selected"] = [{"number": 3, "role": "core", "presenter": "C"},
                                  {"number": 1, "role": "supplement", "presenter": "A"}]
        self.selection_path.write_text(json.dumps(selection, ensure_ascii=False), encoding="utf-8")
        revised = paperbot.author_selection(self.candidate_path, self.selection_path, self.tmp / "authoring", 1, "A")
        self.assertFalse(revised["idempotent"])
        self.assertNotEqual(first["output_dir"], revised["output_dir"])
        self.assertTrue(old_html.is_file())


class ValidatorNegativeTests(unittest.TestCase):
    def setUp(self):
        self.config, self.groups = paperbot.load_config()
        self.cache_root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="paperbot-cache-")))
        cache_extracted_text = paperbot.recheck_evidence_entries.__globals__["cache_extracted_text"]
        self.cache_digest, _ = cache_extracted_text(
            b"validator-pdf",
            [
                "Sample\nAuthor\nAbstract\nShort abstract.",
                "This is a sufficiently long verified evidence sentence about the method and its evaluation.",
                "This is a second sufficiently long verified evidence sentence about data and comparisons.",
                "This is a third sufficiently long verified evidence sentence about limitations and implementation.",
            ],
            self.cache_root / ".cache" / "fulltext",
            arxiv_id="2401.00001",
            title="Sample",
        )

    def publication(self):
        sections = []
        for sid in paperbot.SECTION_IDS:
            section = {"id": sid, "title": sid, "body": ["local test"]}
            if sid == "mathematics":
                section["formula"] = {"expression": "x = 1", "symbols": ["x"],
                                       "interpretation": "变量", "mathml": "<math><mi>x</mi></math>",
                                       "formula_status": "needs_review"}
            elif sid == "reproduction":
                section["code"] = {"source": "run_baseline()", "explanations": ["【教学示意】输入"],
                                    "execution_status": "not_run"}
            elif sid == "experiment":
                section["table"] = {"headers": ["指标", "结果"], "rows": [["score", "原文"]]}
            if sid == "quiz":
                section["questions"] = [{"question": str(i), "answer": "ok"} for i in range(6)]
            sections.append(section)
        def item(pid, role="core"):
            scores = {"relevance": 30, "pedagogy": 25, "method_evidence": 20,
                      "readability_transparency": 15, "complementarity": 10}
            return {"paper_id": pid, "role": role, "material_type": "paper", "title": "Sample",
                    "authors": ["Author"], "first_publication_date": "2024-01-01",
                    "source_url": "https://example.org/paper", "verification": {
                        "status": "fulltext_verified", "verified_at": "2026-01-01T00:00:00Z",
                        "pdf_sha256": self.cache_digest,
                        "source_evidence": [
                            {"locator": "p.2", "claim": "method", "url": "https://example.org/source",
                             "quoted_span": "This is a sufficiently long verified evidence sentence about the method and its evaluation."},
                            {"locator": "p.3", "claim": "data", "url": "https://example.org/source",
                             "quoted_span": "This is a second sufficiently long verified evidence sentence about data and comparisons."},
                            {"locator": "p.4", "claim": "limits", "url": "https://example.org/source",
                             "quoted_span": "This is a third sufficiently long verified evidence sentence about limitations and implementation."},
                        ]},
                    "score": scores, "total_score": 100, "score_evidence": {k: "sample" for k in scores},
                    "hard_gate_failures": [], "revisit": False, "revisit_reason": "",
                    "lesson": {"objectives": ["test"], "glossary": [{"en": "x", "zh": "x", "explanation": "x"}], "sections": sections}}
        return {"schema_version": "1.0", "group_id": "agent", "week": 1, "batch": "A",
                    "release_id": "negative-test", "theme": "test", "items": [item("arxiv:2401.00001", "core"), item("doi:10.1000/x", "supplement")]}

    def assert_invalid(self, mutate, message):
        publication = self.publication()
        mutate(publication)
        with patch.object(paperbot, "BASE", self.cache_root):
            result = paperbot.validate_publication(publication, self.config, self.groups)
        self.assertEqual("invalid", result["status"], message)
        self.assertTrue(any(message in issue["message"] or message in issue["path"] for issue in result["issues"]))

    def test_hard_failures(self):
        self.assert_invalid(lambda p: p["items"][0]["verification"].update(status="screened"), "fulltext_verified")
        self.assert_invalid(lambda p: p["items"][0].update(paper_id="not-a-source-id"), "verifiable source identifier")
        self.assert_invalid(lambda p: p["items"][0]["score"].update(relevance=31), "between 0 and 30")
        self.assert_invalid(lambda p: p["items"][0]["score"].update(pedagogy=-1), "between 0 and 25")
        self.assert_invalid(lambda p: p["items"][0].update(total_score=99), "total_score must equal")
        self.assert_invalid(lambda p: p.update(items=p["items"][:1]), "missing 1 supplement")

    def test_core_evidence_requires_digest_and_quoted_spans(self):
        self.assert_invalid(
            lambda p: p["items"][0]["verification"].pop("pdf_sha256"),
            "pdf_sha256")
        self.assert_invalid(
            lambda p: p["items"][0]["verification"]["source_evidence"][0].pop("quoted_span"),
            "quoted_span matches")

    def test_warning_only(self):
        p = self.publication()
        p["items"][0]["score"] = {"relevance": 20, "pedagogy": 20, "method_evidence": 15, "readability_transparency": 10, "complementarity": 10}
        p["items"][0]["total_score"] = 75
        p["items"][1]["score"] = {"relevance": 18, "pedagogy": 18, "method_evidence": 14, "readability_transparency": 10, "complementarity": 8}
        p["items"][1]["total_score"] = 68
        with patch.object(paperbot, "BASE", self.cache_root):
            result = paperbot.validate_publication(p, self.config, self.groups)
        self.assertEqual("valid", result["status"])
        self.assertEqual(2, len(result["warnings"]))

    def test_weights_sum_hard_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            runtime = json.loads((paperbot.BASE / "config/runtime.json").read_text(encoding="utf-8"))
            runtime["scoring"]["weights"]["relevance"] = 29
            (path / "runtime.json").write_text(json.dumps(runtime), encoding="utf-8")
            (path / "groups.json").write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sum to 100"):
                paperbot.load_config(path)


class PresenterMergeTests(unittest.TestCase):
    def test_presenters_match_by_paper_id_not_position(self):
        request = {
            "group_id": "agent", "week": 1, "batch": "A",
            "output_schema": {},
            "selection_gate": {"selected_numbers": [2, 7]},
            "candidates": [
                {"paper_id": "arxiv:7", "presenter": "Presenter Seven"},
                {"paper_id": "arxiv:2", "presenter": "Presenter Two"},
            ],
        }
        publication = {
            "group_id": "agent", "week": 1, "batch": "A",
            "items": [
                {"paper_id": "arxiv:2", "title": "Two"},
                {"paper_id": "arxiv:7", "title": "Seven"},
                {"paper_id": "arxiv:99", "title": "Unmatched"},
            ],
        }
        completed = type("Completed", (), {
            "returncode": 0,
            "stdout": json.dumps(publication),
            "stderr": "",
        })()
        config, groups = paperbot.load_config()
        with patch.dict("os.environ", {"PAPERBOT_AGENT_COMMAND": "[\"fake-agent\"]"}), \
             patch.object(paperbot.subprocess, "run", return_value=completed), \
             patch.object(paperbot, "build_publication", side_effect=lambda value, *args, **kwargs: value):
            result = paperbot.run_agent(request, config, groups, Path(self.enterContext(tempfile.TemporaryDirectory())))
        items = {item["paper_id"]: item for item in result["items"]}
        self.assertEqual("Presenter Two", items["arxiv:2"]["presenter"])
        self.assertEqual("Presenter Seven", items["arxiv:7"]["presenter"])
        self.assertNotIn("presenter", items["arxiv:99"])
        self.assertIn("未匹配主讲人：arxiv:99", result["warnings"])


class PromptQuotaConsistencyTests(unittest.TestCase):
    def test_prompt_material_counts_match_runtime_quota(self):
        config, groups = paperbot.load_config()
        self.assertEqual(paperbot.quota(1, "A"), {"core": 1, "supplement": 1})
        self.assertEqual(paperbot.quota(8, "A"), {"core": 2, "supplement": 1})
        forbidden = (
            "配1–2份辅助阅读", "1–2份辅助材料", "1–2项辅助材料",
            "1–2项辅助", "选1篇主论文", "1篇核心精读论文＋1–2份",
            "1篇核心论文＋1–2份",
        )
        for group_id, group in groups.items():
            texts = [group.get("prompt", ""), group.get("domain_prompt", "")]
            prompt_file = paperbot.BASE / config["prompt_files"][group_id]
            texts.append(prompt_file.read_text(encoding="utf-8"))
            for text in texts:
                for phrase in forbidden:
                    self.assertNotIn(phrase, text, f"{group_id}: stale quota phrase {phrase}")
                self.assertTrue("1项辅助材料" in text or "1份辅助材料" in text,
                                f"{group_id}: no fixed one-supplement wording")
                self.assertRegex(text, r"2篇(?:互补)?核心", f"{group_id}: no weeks 3-8 two-core wording")

        agent = groups["agent"]
        self.assertEqual(agent["prompt"], agent["domain_prompt"])
        prompt_file_text = (paperbot.BASE / config["prompt_files"]["agent"]).read_text(encoding="utf-8")
        # Terminal blank lines are serialization whitespace; the shared prompt body must match.
        self.assertEqual(agent["prompt"].rstrip("\n"), prompt_file_text.rstrip("\n"))

    def test_model_facing_prompts_use_the_five_dimension_rubric(self):
        config, groups = paperbot.load_config()
        for group_id, group in groups.items():
            prompt = paperbot.full_prompt(group, config)
            self.assertNotRegex(prompt, r"(?i)rigor\s+证据")
            self.assertNotRegex(prompt, r"(?i)reproducibility\s+复现")
            self.assertNotRegex(prompt, r"(?i)transfer\s+研发")


if __name__ == "__main__":
    unittest.main()
