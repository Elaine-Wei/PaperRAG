import copy
import contextlib
import io
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

BASE = Path(__file__).resolve().parent
PAPERBOT_SPEC = importlib.util.spec_from_file_location("paperbot_authoring_runner", BASE / "paperbot.py")
paperbot = importlib.util.module_from_spec(PAPERBOT_SPEC)
sys.modules[PAPERBOT_SPEC.name] = paperbot
PAPERBOT_SPEC.loader.exec_module(paperbot)

AUTHORING_SPEC = importlib.util.spec_from_file_location("paperbot_authoring", BASE / "authoring.py")
authoring = importlib.util.module_from_spec(AUTHORING_SPEC)
sys.modules[AUTHORING_SPEC.name] = authoring
AUTHORING_SPEC.loader.exec_module(authoring)


class AuthoringScaffoldTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="paperbot-authoring-")))
        self.cache = self.tmp / ".cache" / "fulltext"
        self.checkpoints = self.tmp / ".cache" / "authoring"
        self.pages = [
            "A Test Paper on Options\nAlice Smith\nAbstract\nShort abstract.",
            "This is a sufficiently long verified evidence sentence about the method and its evaluation.",
            "This is a second sufficiently long verified evidence sentence about data and comparisons.",
            "This is a third sufficiently long verified evidence sentence about limitations and implementation.",
        ]
        cache_extracted_text = authoring.load_cached_text.__globals__["cache_extracted_text"]
        self.digest, _ = cache_extracted_text(
            b"authoring-pdf", self.pages, self.cache, arxiv_id="2401.00001", title="A Test Paper on Options")
        self.candidate = {
            "number": 1, "paper_id": "arxiv:2401.00001", "role": "core",
            "material_type": "paper", "title": "A Test Paper on Options",
            "authors": ["Alice Smith"], "first_publication_date": "2024-01-01",
            "source_url": "https://arxiv.org/abs/2401.00001", "presenter": "Presenter",
            "verification": {
                "status": "fulltext_verified", "verified_at": "2026-01-01T00:00:00Z",
                "pdf_sha256": self.digest,
                "source_evidence": [
                    {"claim": "method", "quoted_span": self.pages[1], "page": 2,
                     "locator": "p.2", "url": "https://arxiv.org/abs/2401.00001"},
                    {"claim": "data", "quoted_span": self.pages[2], "page": 3,
                     "locator": "p.3", "url": "https://arxiv.org/abs/2401.00001"},
                    {"claim": "limits", "quoted_span": self.pages[3], "page": 4,
                     "locator": "p.4", "url": "https://arxiv.org/abs/2401.00001"},
                ],
            },
        }
        self.request = {
            "schema_version": "1.0", "group_id": "agent", "week": 1, "batch": "A",
            "system_prompt": "test", "plan": {"theme": "options"},
            "required_sections": list(authoring.SECTION_IDS),
            "scoring": {"weights": authoring.WEIGHTS},
            "selection_gate": {"candidate_file_sha256": "c" * 64, "selection_file_sha256": "s" * 64},
            "candidates": [copy.deepcopy(self.candidate)],
        }

    def model_output(self, number_text=""):
        sections = []
        for sid in authoring.SECTION_IDS:
            section = {"id": sid, "title": sid, "body": ["教学说明" + number_text]}
            if sid == "mathematics":
                section["formula"] = {"expression": "x = 1", "symbols": ["x"],
                                       "interpretation": "变量", "mathml": "<math><mi>x</mi><mo>=</mo><mn>1</mn></math>"}
            elif sid == "reproduction":
                section["code"] = {"source": "run_baseline()", "explanations": ["【教学示意】输入：示例"],
                                    "execution_status": "not_run"}
            elif sid == "experiment":
                section["table"] = {"headers": ["指标", "结果"], "rows": [["score", "原文"]]}
            if sid == "quiz":
                section["questions"] = [{"question": str(i), "answer": "回答"} for i in range(6)]
            sections.append(section)
        return {
            "paper_id": "invented:wrong", "title": "模型错误标题", "verification": {"bad": True},
            "lesson": {"objectives": ["理解方法"],
                       "glossary": [{"en": "option", "zh": "期权", "explanation": "测试"}],
                       "sections": sections},
            "score": {"relevance": 20, "pedagogy": 20, "method_evidence": 15,
                      "readability_transparency": 10, "complementarity": 8},
            "score_evidence": {key: "基于正文证据的测试依据" for key in authoring.WEIGHTS},
            "total_score": 999, "revisit": False, "revisit_reason": "",
        }

    def run_authoring(self, model):
        return authoring.author_session(self.request, model, cache_dir=self.cache,
                                        checkpoint_dir=self.checkpoints)

    def test_outer_version(self):
        self.assertEqual("stage3a-v3", authoring.PROMPT_VERSION)

    def _check_context_invalidation(self, field, replacement):
        seen = []
        def model(request):
            seen.append(request)
            return self.model_output()
        self.run_authoring(model)
        self.request[field] = replacement
        self.run_authoring(model)
        self.run_authoring(model)
        self.assertEqual(2, len(seen))

    def test_checkpoint_changes_with_system_prompt(self):
        self._check_context_invalidation("system_prompt", "revised")

    def test_checkpoint_changes_with_plan(self):
        self._check_context_invalidation("plan", {"curriculum": {"topic": "comets"}})

    def test_checkpoint_changes_with_schema(self):
        self._check_context_invalidation("output_schema", {"description": "new schema"})

    def test_truncated_item_checkpoint_regenerates(self):
        self.run_authoring(lambda _: self.model_output())
        path, = self.checkpoints.glob("*.json")
        path.write_text('{"key":', encoding="utf-8")
        with contextlib.redirect_stderr(io.StringIO()) as log:
            self.run_authoring(lambda _: self.model_output())
        self.assertIn(path.name, log.getvalue())
        self.assertIn("model_output", json.loads(path.read_text(encoding="utf-8")))

    def test_session_forwards_context_and_schema_to_prompts(self):
        if __package__:
            from .adapters import deepseek_author as adapter
        else:
            from adapters import deepseek_author as adapter
        path = BASE / "fixtures" / "synthetic_request.json"
        prepared = json.loads(path.read_text(encoding="utf-8"))
        for field in ("plan", "week", "batch", "group_id", "output_schema"):
            self.request[field] = prepared[field]
        seen = []
        self.run_authoring(lambda m: seen.append(m) or self.model_output())
        request, = seen
        for field in ("week", "batch", "group_id", "output_schema"):
            with self.subTest(field=field):
                self.assertEqual(prepared[field], request.get(field))
        outline = adapter.deterministic_page_plan(request)
        prompt = adapter.build_batch_prompt(request, outline, ["problem"], request["page_texts"])
        for kind in ("formula", "table", "code"):
            self.assertIn("paper-moon-" + kind, prompt)
        integration = adapter.build_integration_prompt(request, outline, [])
        self.assertIn("第4周；批次B；本周主题：纸月亮的影长校准", integration)

    def test_model_cannot_replace_copied_fields_and_total_is_recomputed(self):
        publication, expected = self.run_authoring(lambda _: self.model_output())
        item = publication["items"][0]
        self.assertEqual("arxiv:2401.00001", item["paper_id"])
        self.assertEqual("A Test Paper on Options", item["title"])
        self.assertEqual(self.digest, item["verification"]["pdf_sha256"])
        self.assertEqual(73, item["total_score"])
        self.assertEqual(self.candidate["verification"], expected[item["paper_id"]])

    def test_invented_number_fails_core_but_teaching_example_is_exempt(self):
        publication, expected = self.run_authoring(lambda _: self.model_output(" 999"))
        config, groups = paperbot.load_config()
        with patch.object(paperbot, "BASE", self.tmp):
            result = paperbot.validate_publication(publication, config, groups,
                                                   expected_verifications=expected)
        self.assertEqual("invalid", result["status"])
        self.assertTrue(any("numbers absent" in x["message"] for x in result["issues"]))

        self.checkpoints = self.tmp / ".cache" / "authoring-example"
        def teaching_model(_):
            output = self.model_output()
            output["lesson"]["teaching_examples"] = [{"label": "教学示意", "text": "999", "is_paper_result": False}]
            return output
        publication, expected = self.run_authoring(teaching_model)
        with patch.object(paperbot, "BASE", self.tmp):
            result = paperbot.validate_publication(publication, config, groups,
                                                   expected_verifications=expected)
        self.assertFalse(any("numbers absent" in x["message"] for x in result["issues"]))

    def test_mismatching_verification_is_rejected(self):
        publication, expected = self.run_authoring(lambda _: self.model_output())
        publication["items"][0]["verification"]["source_evidence"][0]["claim"] = "changed"
        config, groups = paperbot.load_config()
        with patch.object(paperbot, "BASE", self.tmp):
            result = paperbot.validate_publication(publication, config, groups,
                                                   expected_verifications=expected)
        self.assertEqual("invalid", result["status"])
        self.assertTrue(any("verification must exactly match" in x["message"] for x in result["issues"]))

    def test_checkpoint_resume_does_not_call_model_again(self):
        self.run_authoring(lambda _: self.model_output())
        def fail_model(_):
            raise AssertionError("model should not be called when checkpoint exists")
        publication, _ = self.run_authoring(fail_model)
        self.assertEqual("A Test Paper on Options", publication["items"][0]["title"])

    def test_model_request_includes_verified_source_evidence(self):
        seen = []
        def recording_model(model_request):
            seen.append(model_request)
            return self.model_output()
        self.run_authoring(recording_model)
        verification = seen[0]["candidate"]["verification"]
        self.assertEqual(self.candidate["verification"]["source_evidence"],
                         verification["source_evidence"])

    def test_publication_drops_absolute_cache_and_rejected_paths(self):
        self.candidate["verification"]["cache_path"] = "/Users/private/paperbot/.cache/fulltext/x.json"
        self.candidate["verification"]["rejected_evidence"] = [{"quoted_span": "x"}]
        publication, _ = self.run_authoring(lambda _: self.model_output())
        verification = publication["items"][0]["verification"]
        self.assertNotIn("cache_path", verification)
        self.assertNotIn("rejected_evidence", verification)
        self.assertNotIn("/Users/private", json.dumps(publication, ensure_ascii=False))

    def test_quiz_requires_six_entries(self):
        def short_quiz(_):
            output = self.model_output()
            output["lesson"]["sections"][-2]["questions"] = [{"question": "q", "answer": "a"}] * 5
            return output
        publication, expected = self.run_authoring(short_quiz)
        config, groups = paperbot.load_config()
        with patch.object(paperbot, "BASE", self.tmp):
            result = paperbot.validate_publication(publication, config, groups,
                                                   expected_verifications=expected)
        self.assertEqual("invalid", result["status"])
        self.assertTrue(any("at least 6" in x["message"] for x in result["issues"]))

    def test_number_audit_dates_percentages_and_invented_number(self):
        lesson = {"objectives": ["训练集为2009年1月1日至2018年6月27日"],
                  "glossary": [], "sections": []}
        self.assertEqual([], authoring.audit_numbers(
            lesson, ["from January 1, 2009 to June 27, 2018"])["unmatched"])
        self.assertEqual([], authoring.audit_numbers(
            {"objectives": ["训练集为2009-01-01至2018-06-27"], "glossary": [], "sections": []},
            ["from January 1, 2009 to June 27, 2018"])["unmatched"])
        self.assertEqual([], authoring.audit_numbers(
            {"objectives": ["覆盖率为95%"], "glossary": [], "sections": []},
            ["coverage is 95 %"])["unmatched"])
        self.assertEqual([], authoring.audit_numbers(
            {"objectives": ["覆盖率为95%"], "glossary": [], "sections": []},
            ["coverage is 0.95"])["unmatched"])
        self.assertIn("3777", authoring.audit_numbers(
            {"objectives": ["损失为3,777"], "glossary": [], "sections": []},
            ["the loss is 12"])["unmatched"])

    def test_number_audit_preserves_dash_newline_tokens_and_skips_references(self):
        paper = ["References\n327–\n343"]
        lesson = {"sections": [
            {"id": "references", "title": "参考文献", "body": ["[1] 6(2):327–343"]},
            {"id": "method", "title": "方法", "body": ["结果 327 343 3,777"]},
        ]}
        audit = authoring.audit_numbers(lesson, paper)
        self.assertIn("3777", audit["unmatched"])
        self.assertNotIn("327", audit["unmatched"])
        self.assertNotIn("343", audit["unmatched"])

    @staticmethod
    def _mathml_lesson(mathml):
        return {"sections": [{"id": "mathematics", "title": "数学基础", "body": ["说明"],
                              "formula": {"expression": "x", "symbols": ["x：变量"],
                                          "interpretation": "含义", "mathml": mathml}}]}

    def test_number_audit_ignores_mathml_namespace(self):
        lesson = self._mathml_lesson('<math xmlns="http://www.w3.org/1998/Math/MathML"><mi>x</mi></math>')
        audit = authoring.audit_numbers(lesson, ["paper without that year"])
        self.assertEqual([], audit["unmatched"])
        self.assertNotIn("1998", audit["checked"])

    def test_number_audit_checks_mathml_text_content(self):
        lesson = self._mathml_lesson('<math xmlns="http://www.w3.org/1998/Math/MathML"><mn>1998</mn></math>')
        self.assertEqual(["1998"], authoring.audit_numbers(lesson, ["paper without that year"])["unmatched"])

    def test_number_audit_mathml_text_content_matching_paper_passes(self):
        lesson = self._mathml_lesson('<math xmlns="http://www.w3.org/1998/Math/MathML"><mn>1997</mn></math>')
        audit = authoring.audit_numbers(lesson, ["the dataset starts in 1997"])
        self.assertEqual([], audit["unmatched"])
        self.assertEqual(["1997"], audit["checked"])

    def test_number_audit_ignores_mathml_attribute_values(self):
        lesson = self._mathml_lesson('<math xmlns="http://www.w3.org/1998/Math/MathML" '
                                     'display="block" data-n="4321"><mi>x</mi></math>')
        audit = authoring.audit_numbers(lesson, ["paper text"])
        self.assertEqual([], audit["unmatched"])
        self.assertNotIn("1998", audit["checked"])
        self.assertNotIn("4321", audit["checked"])

    def test_number_audit_body_numbers_outside_mathml_unchanged(self):
        lesson = {"sections": [{"id": "method", "title": "方法", "body": ["样本始于1998年的数据"]}]}
        self.assertEqual(["1998"], authoring.audit_numbers(lesson, ["paper text"])["unmatched"])
        lesson = {"sections": [{"id": "method", "title": "方法",
                                "body": ['<math xmlns="http://www.w3.org/1998/Math/MathML"></math>']}]}
        self.assertEqual(["1998"], authoring.audit_numbers(lesson, ["paper text"])["unmatched"])

    def test_number_audit_malformed_mathml_falls_back_to_text(self):
        for mathml in ('<math><mn>1998</mn', '<math><mn>&#49;&#57;&#57;&#56;</mn'):
            with self.subTest(mathml=mathml):
                lesson = self._mathml_lesson(mathml)
                self.assertEqual(["1998"], authoring.audit_numbers(lesson, ["paper text"])["unmatched"])
        lesson = self._mathml_lesson('<math xmlns="http://www.w3.org/1998')
        self.assertEqual([], authoring.audit_numbers(lesson, ["paper text"])["unmatched"])

    def test_number_audit_regenerated_release_items_pass(self):
        root = BASE.parent
        publication_path = root / "work/release-regen/options-week3-A/publication.json"
        request_path = root / "work/options-week3-A.v2.request.json"
        cache_dir = BASE / ".cache" / "fulltext"
        if not publication_path.is_file() or not request_path.is_file() or not cache_dir.is_dir():
            self.skipTest("local regenerated release or fulltext cache missing: "
                          "work/release-regen/options-week3-A/publication.json")
        publication = json.loads(publication_path.read_text(encoding="utf-8"))
        request = json.loads(request_path.read_text(encoding="utf-8"))
        candidates = {c["paper_id"]: c for c in request["candidates"]}
        self.assertEqual(3, len(publication["items"]))
        for index, item in enumerate(publication["items"]):
            with self.subTest(item=index, paper_id=item["paper_id"]):
                candidate = candidates[item["paper_id"]]
                sha = candidate["verification"]["pdf_sha256"]
                if not (cache_dir / f"{sha}.json").is_file():
                    self.skipTest(f"fulltext cache missing for {item['paper_id']}")
                pages = authoring._cache_pages(candidate, cache_dir)
                audit = authoring.audit_numbers(item["lesson"], pages,
                                                candidate=candidate, request=request)
                self.assertEqual([], audit["unmatched"])
                self.assertEqual("pass", audit["status"])

    @staticmethod
    def _publication_block(expression="x = 1", after=None, status="needs_review"):
        block = {"expression": expression, "symbols": ["x：变量"], "interpretation": "变量",
                 "mathml": "<math><mi>x</mi><mo>=</mo><mn>1</mn></math>", "formula_status": status}
        if after is not None:
            block["after_paragraph"] = after
        return block

    def _formula_issues(self, mutate):
        publication, expected = self.run_authoring(lambda _: self.model_output())
        sections = publication["items"][0]["lesson"]["sections"]
        mathematics = next(s for s in sections if s["id"] == "mathematics")
        mutate(mathematics)
        config, groups = paperbot.load_config()
        with patch.object(paperbot, "BASE", self.tmp):
            result = paperbot.validate_publication(publication, config, groups,
                                                   expected_verifications=expected)
        return [(x["path"].split("sections[4]")[-1], x["kind"]) for x in result["issues"]
                if "sections[4]" in x["path"] and "formula" in x["path"]]

    def test_publication_validator_checks_formulas_blocks(self):
        def valid(section):
            section["body"] = ["段一", "段二"]
            section["formulas"] = [self._publication_block(after=0), self._publication_block(after=1),
                                   self._publication_block()]
        self.assertEqual([], self._formula_issues(valid))
        self.assertEqual([], self._formula_issues(lambda s: None))  # old single formula unchanged
        cases = {
            "empty": ([], [(".formulas", "invalid")]),
            "five": ([self._publication_block()] * 5, [(".formulas", "invalid")]),
            "string-anchor": ([self._publication_block(after="0")], [(".formulas[0].after_paragraph", "invalid")]),
            "bool-anchor": ([self._publication_block(after=False)], [(".formulas[0].after_paragraph", "invalid")]),
            "out-of-range": ([self._publication_block(after=1)], [(".formulas[0].after_paragraph", "invalid")]),
            "missing-mathml": ([{k: v for k, v in self._publication_block().items() if k != "mathml"}],
                               [(".formulas[0].mathml", "invalid")]),
            "missing-interpretation": ([{k: v for k, v in self._publication_block().items() if k != "interpretation"}],
                                       [(".formulas[0]", "invalid")]),
            "bad-status": ([self._publication_block(status="model_says_ok")],
                           [(".formulas[0].formula_status", "invalid")]),
        }
        for label, (formulas, expected) in cases.items():
            with self.subTest(case=label):
                def mutate(section, formulas=formulas):
                    section["body"] = ["段一"]
                    section["formulas"] = formulas
                self.assertEqual(expected, self._formula_issues(mutate))

    def test_publication_mathematics_accepts_formulas_instead_of_formula(self):
        def only_formulas(section):
            section.pop("formula")
            section["formulas"] = [self._publication_block(after=0)]
        self.assertEqual([], self._formula_issues(only_formulas))
        def neither(section):
            section.pop("formula")
        self.assertEqual([(".formula", "invalid")], self._formula_issues(neither))
        def empty_formulas(section):
            section.pop("formula")
            section["formulas"] = []
        self.assertEqual([(".formulas", "invalid"), (".formula", "invalid")], self._formula_issues(empty_formulas))

    def test_audit_formulas_marks_every_block_and_numbers_are_audited(self):
        lesson = {"sections": [{"id": "mathematics", "body": ["说明"],
                                "formula": {"expression": "k = 1", "symbols": ["k"], "interpretation": "值"},
                                "formulas": [
                                    {"expression": "k = 1", "symbols": ["k"], "interpretation": "值",
                                     "mathml": "<math><mi>k</mi></math>", "after_paragraph": 0},
                                    {"expression": "q = 7777", "symbols": ["q"], "interpretation": "值",
                                     "mathml": "<math><mi>q</mi></math>"}]}]}
        authoring.audit_formulas(lesson, ["k = 1 holds"])
        section = lesson["sections"][0]
        self.assertEqual("verified_from_text", section["formula"]["formula_status"])
        self.assertEqual(["verified_from_text", "needs_review"],
                         [b["formula_status"] for b in section["formulas"]])
        invented = {"sections": [{"id": "method", "body": ["说明"], "formulas": [
            {"expression": "k", "symbols": ["k"], "interpretation": "值",
             "mathml": '<math xmlns="http://www.w3.org/1998/Math/MathML"><mn>7777</mn></math>'}]}]}
        audit = authoring.audit_numbers(invented, ["paper text"])
        self.assertEqual(["7777"], audit["unmatched"])
        in_expression = {"sections": [{"id": "method", "body": ["说明"], "formulas": [
            {"expression": "q = 4444", "symbols": ["q"], "interpretation": "值",
             "mathml": '<math xmlns="http://www.w3.org/1998/Math/MathML"><mi>q</mi></math>'}]}]}
        self.assertEqual(["4444"], authoring.audit_numbers(in_expression, ["paper text"])["unmatched"])

    def test_outer_checkpoint_key_changes_with_prompt_version(self):
        current = authoring.checkpoint_key(self.request, self.candidate)
        self.assertEqual(current, authoring.checkpoint_key(self.request, self.candidate,
                                                           authoring.PROMPT_VERSION))
        self.assertNotEqual(current, authoring.checkpoint_key(self.request, self.candidate, "stage3a-v2"))

    def test_formula_symbol_descriptions_use_tokens_and_sixty_percent_rule(self):
        formula = {"expression": "k + sigma = 1", "symbols": [
            "k：对数行权价，无量纲", "sigma: 波动率", "missing：未出现"],
            "interpretation": "test"}
        self.assertTrue(authoring._formula_verified(
            formula, ["k sigma = 1 and the formula is shown here"]))
        formula["symbols"] = ["k：对数行权价", "missing：未出现"]
        self.assertFalse(authoring._formula_verified(formula, ["k = 1"]))

    def test_assemble_theme_uses_nested_curriculum_topic(self):
        request = copy.deepcopy(self.request)
        request["plan"] = {"group_name": "期权研究组", "curriculum": {"topic": "隐含波动率曲面"}}
        publication, _ = authoring.author_session(
            request, lambda _: self.model_output(), cache_dir=self.cache,
            checkpoint_dir=self.tmp / ".cache" / "nested-theme")
        self.assertEqual("隐含波动率曲面", publication["theme"])

    def test_number_audit_signed_small_metadata_and_exemptions(self):
        self.assertEqual([], authoring.audit_numbers(
            {"objectives": ["方向变化 +1，损失 −8，偏差 -11"], "sections": []},
            ["方向变化 1，损失 8，偏差 11"])["unmatched"])
        candidate = {"paper_id": "arxiv:1204.0646", "title": "Study 2024",
                     "first_publication_date": "2024-01-01",
                     "source_url": "https://arxiv.org/abs/1204.0646"}
        request = {"plan": {"theme": "60/75/90 minutes"},
                   "system_prompt": "每场会议预算 60 分钟"}
        self.assertEqual([], authoring.audit_numbers(
            {"objectives": ["论文 2024，会议安排 60/75/90"], "sections": []},
            ["No such numbers"], candidate=candidate, request=request)["unmatched"])
        lesson = {"objectives": ["【教学示意】计算覆盖率 3,777"], "sections": [],
                  "teaching_examples": [{"label": "教学示意", "text": "示例 3,777",
                                         "is_paper_result": False}]}
        self.assertEqual([], authoring.audit_numbers(lesson, ["paper text"])["unmatched"])
        self.assertIn("3777", authoring.audit_numbers(
            {"objectives": ["计算覆盖率 3,777"], "sections": []}, ["paper text"])["unmatched"])
        code_only = {"sections": [{"id": "method", "code": {
            "source": "for i in range(3777):", "execution_status": "not_run"}}]}
        self.assertEqual([], authoring.audit_numbers(code_only, ["paper text"])["unmatched"])

        labelled_code = {"sections": [{"id": "method", "code": {
            "source": "run(0.5555)",
            "explanations": ["【教学示意】参数 0.04，结果 0.0777", "说明 0.5555"],
            "execution_status": "not_run"}}]}
        audit = authoring.audit_numbers(labelled_code, ["paper text"])
        self.assertIn("0.5555", audit["unmatched"])
        self.assertNotIn("0.04", audit["unmatched"])
        self.assertNotIn("0.0777", audit["unmatched"])

    def test_author_adapter_forwards_all_stderr_and_keeps_tail(self):
        code = "import sys; [print('stderr-line-%d' % i, file=sys.stderr, flush=True) for i in range(50)]; raise SystemExit(1)"
        captured = io.StringIO()
        with contextlib.redirect_stderr(captured):
            with self.assertRaises(RuntimeError) as error:
                paperbot.invoke_author_model([sys.executable, "-c", code], {}, cwd=BASE)
        output = captured.getvalue()
        self.assertTrue(all(f"stderr-line-{i}" in output for i in range(50)))
        self.assertIn("stderr-line-49", str(error.exception))

    def test_author_adapter_returns_stdout_json(self):
        code = "import sys; print('{\\\"ok\\\": true}')"
        result = paperbot.invoke_author_model([sys.executable, "-c", code], {}, cwd=BASE)
        self.assertEqual({"ok": True}, result)


if __name__ == "__main__":
    unittest.main()
