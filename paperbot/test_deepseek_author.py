import importlib.util
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

BASE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "paperbot_deepseek_author", BASE / "adapters" / "deepseek_author.py")
author = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = author
SPEC.loader.exec_module(author)


class FakeResponse:
    def __init__(self, content, finish_reason=None, usage=None, reasoning_content=""):
        self._content = content
        self._finish_reason = finish_reason
        self._usage = usage or {}
        self._reasoning_content = reasoning_content

    def raise_for_status(self):
        return None

    def json(self):
        return {"choices": [{"message": {"content": self._content,
                                           "reasoning_content": self._reasoning_content},
                              "finish_reason": self._finish_reason}],
                "usage": self._usage}


class FakeHTTP:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, json.loads(json.dumps(kwargs))))
        if not self.responses:
            raise AssertionError("unexpected HTTP call")
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class HTTPFailure(RuntimeError):
    def __init__(self, status, retry_after=None, text=""):
        super().__init__(f"HTTP {status}")
        self.response = type("Response", (), {
            "status_code": status,
            "headers": {"Retry-After": str(retry_after)} if retry_after is not None else {},
            "text": text,
        })()


def batch_response(section_ids):
    rows = []
    for sid in section_ids:
        row = {"id": sid, "title": sid, "body": ["正文解释"]}
        if sid == "mathematics":
            row["formula"] = {"expression": "x = 1", "symbols": ["x：变量"],
                               "interpretation": "变量取值", "mathml": "<math><mi>x</mi><mo>=</mo><mn>1</mn></math>"}
        elif sid == "reproduction":
            row["code"] = {"source": "run_baseline()", "explanations": ["【教学示意】输入：示例数据"],
                            "execution_status": "not_run"}
        elif sid == "experiment":
            row["table"] = {"headers": ["指标", "结果"], "rows": [["score", "原文结果"]]}
        rows.append(row)
    return {"sections": rows, "teaching_examples": []}


def integration_response():
    questions = ([{"question": f"概念{i}", "answer": "回答", "type": "concept"} for i in range(3)]
                 + [{"question": f"推理{i}", "answer": "回答", "type": "reasoning"} for i in range(2)]
                 + [{"question": "实践", "answer": "回答", "type": "practice"}])
    return {"lesson": {"objectives": ["目标"], "prerequisites": ["先修"],
                        "glossary": [{"en": "method", "zh": "方法", "explanation": "论文方法"},
                                     {"en": "evidence", "zh": "证据", "explanation": "原文依据"},
                                     {"en": "quiz", "zh": "测验", "explanation": "理解检查"}],
                        "quiz": {"questions": questions}},
            "score": {"relevance": 1, "pedagogy": 1, "method_evidence": 1,
                      "readability_transparency": 1, "complementarity": 1},
            "score_evidence": {"relevance": "依据", "pedagogy": "依据",
                               "method_evidence": "依据", "readability_transparency": "依据",
                               "complementarity": "依据"},
            "revisit": False, "revisit_reason": ""}


class DeepSeekAuthorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="paperbot-author-adapter-")))
        self.enterContext(patch.object(author, "BASE", self.tmp))
        self.request = {
            "candidate": {"paper_id": "arxiv:2401.00001", "title": "Demo", "authors": ["A"],
                          "role": "core"},
            "page_texts": [
                "Demo\nA\nAbstract", "Method heading\nmethod text", "Results heading\nresults text",
                "Discussion", "Application", "Limitations", "References\n[1] F. Kite. Paper Orbits, 2002.", "ignored",
            ],
            "system_prompt": "group prompt", "week": 1, "batch": "A",
            "plan": {"theme": "test", "learning_goals": ["Practice"]},
            "required_sections": list(author.SECTION_IDS),
            "scoring": {"weights": {"relevance": 30, "pedagogy": 25,
                                       "method_evidence": 20,
                                       "readability_transparency": 15,
                                       "complementarity": 10}},
        }

    def responses(self):
        return [
            *[FakeResponse(author.json.dumps(batch_response(list(batch)), ensure_ascii=False))
              for batch in author.SECTION_BATCHES],
            FakeResponse(author.json.dumps(integration_response(), ensure_ascii=False)),
        ]

    def test_prompt_version(self):
        self.assertEqual("stage3b-v12", author.PROMPT_VERSION)

    def _prompts(self, request):
        outline = author.deterministic_page_plan(request)
        return (author.build_batch_prompt(request, outline, ["problem"], request.get("page_texts", [])),
                author.build_integration_prompt(request, outline, []))

    def _assert_curriculum(self, request):
        curriculum = request["plan"]["curriculum"]
        goals = json.dumps(curriculum["learning_goals"], ensure_ascii=False)
        for prompt in self._prompts(request):
            self.assertIn(f"本周主题：{curriculum['topic']}；learning_goals：{goals}", prompt)
            self.assertIn(f"第{request['week']}周；批次{request['batch']}", prompt)

    def test_synthetic_curriculum_overrides_flat_fields(self):
        path = BASE / "fixtures" / "synthetic_request.json"
        request = json.loads(path.read_text(encoding="utf-8"))
        request["plan"].update(theme="obsolete", learning_goals=["obsolete"])
        self._assert_curriculum(request)

    def test_local_prepared_request_context(self):
        path = BASE.parent / "work/options-week3-A.v2.request.json"
        if not path.is_file():
            self.skipTest("local prepared request missing: work/options-week3-A.v2.request.json")
        request = json.loads(path.read_text(encoding="utf-8"))
        candidates = request.pop("candidates")
        self.assertTrue(candidates)
        for candidate in candidates:
            with self.subTest(paper_id=candidate["paper_id"]):
                self.assertIn(candidate["role"], ("core", "supplement"))
                self._assert_curriculum(dict(request, candidate=candidate))

    def test_plan_week_batch_and_legacy_singular_goal(self):
        request = dict(self.request, plan={"week": 6, "batch": "B", "topic": "comets",
                                           "learning_goal": "map tails"})
        request.pop("week", None)
        request.pop("batch", None)
        for prompt in self._prompts(request):
            self.assertIn('第6周；批次B；本周主题：comets；learning_goals：["map tails"]', prompt)

    def test_incomplete_context_is_rejected_by_both_builders(self):
        for field in ("topic", "learning_goals", "week", "batch"):
            plan = {"topic": "comets", "learning_goals": ["map tails"], "week": 6, "batch": "B"}
            del plan[field]
            request = dict(self.request, plan=plan)
            request.pop("week", None)
            request.pop("batch", None)
            outline = author.deterministic_page_plan(request)
            for build, args in ((author.build_batch_prompt, (["problem"], request["page_texts"])),
                                (author.build_integration_prompt, ([],))):
                with self.subTest(field=field, builder=build.__name__):
                    with self.assertRaisesRegex(ValueError, field):
                        build(request, outline, *args)

    def _cached_batch(self, http):
        return author._batch_call(self.request, author.deterministic_page_plan(self.request),
                                  ["orientation", "problem"], self.request["page_texts"], http,
                                  "fake", "test", "https://example.invalid", self.tmp, "audit")

    def _cache_file(self, suffix=""):
        return author._cache_path(self.tmp, self.request, "audit" + suffix, "test")

    def _check_cache_miss(self, contents):
        path = self._cache_file()
        path.write_bytes(contents)
        expected = batch_response(["orientation", "problem"])
        http = FakeHTTP([FakeResponse(json.dumps(expected))])
        with patch("sys.stderr", new_callable=io.StringIO) as log:
            self.assertEqual(expected, self._cached_batch(http))
        self.assertEqual(1, len(http.calls))
        self.assertEqual(expected, author._read_cache(path))
        warnings = [line for line in log.getvalue().splitlines() if "WARNING" in line]
        self.assertEqual(1, len(warnings))
        self.assertIn(path.name, warnings[0])
        self.assertNotIn(str(path.parent), warnings[0])
        self.assertNotIn("private", warnings[0])

    def test_empty_cache(self):
        self._check_cache_miss(b"")

    def test_truncated_cache(self):
        self._check_cache_miss(b'{"response":"private')

    def test_invalid_utf8_cache(self):
        self._check_cache_miss(b"\xff")

    def test_wrong_shape_cache(self):
        self._check_cache_miss(b'{"response":{"private":[]}}')

    def test_corrupt_child_recovers_once_and_replays_parent(self):
        child = self._cache_file(".section-orientation")
        child.write_text("{", encoding="utf-8")
        author._write_cache(self._cache_file(".section-problem"), batch_response(["problem"]),
                            "audit.section-problem")
        http = FakeHTTP([FakeResponse("{}"), FakeResponse("{}"),
                         FakeResponse(json.dumps(batch_response(["orientation"])))])
        with patch("sys.stderr", new_callable=io.StringIO) as log:
            result = self._cached_batch(http)
        self.assertEqual(1, log.getvalue().count(child.name))
        self.assertEqual(3, len(http.calls))
        self.assertEqual(batch_response(["orientation"]), author._read_cache(child))
        self.assertEqual(result, author._read_cache(self._cache_file()))
        self.assertEqual(result, self._cached_batch(FakeHTTP([])))

    def test_failed_recovery_keeps_only_valid_child(self):
        self._cache_file(".section-orientation").write_text("{", encoding="utf-8")
        http = FakeHTTP([FakeResponse("{}"), FakeResponse("{}"),
                         FakeResponse(json.dumps(batch_response(["orientation"]))),
                         FakeResponse("{}"), FakeResponse("{}")])
        with self.assertRaisesRegex(ValueError, "section=problem"):
            self._cached_batch(http)
        self.assertFalse(self._cache_file().exists())
        self.assertTrue(self._cache_file(".section-orientation").is_file())
        self.assertFalse(self._cache_file(".section-problem").exists())

    def test_interrupted_replace_preserves_valid_cache(self):
        path = self._cache_file()
        original = batch_response(["orientation"])
        author._write_cache(path, original, "audit")
        before = set(self.tmp.iterdir())

        def crash(source, target):
            self.assertEqual(path.parent, Path(source).parent)
            self.assertEqual(path, Path(target))
            self.assertEqual(batch_response(["problem"]), author._read_cache(Path(source)))
            raise OSError("interrupted")

        with patch.object(author.os, "fsync", wraps=author.os.fsync) as sync, \
             patch.object(author.os, "replace", side_effect=crash):
            with self.assertRaisesRegex(OSError, "interrupted"):
                author._write_cache(path, batch_response(["problem"]), "audit")
            sync.assert_called_once()
        self.assertEqual(original, author._read_cache(path))
        self.assertEqual(before, set(self.tmp.iterdir()))

    def test_failure_output_uses_test_directory(self):
        self.assertEqual(self.tmp, author.BASE)
        path = author._save_failed_response("test", "bad", "invalid")
        self.assertTrue(path.is_relative_to(self.tmp))

    def test_call_sequence_and_page_windows(self):
        http = FakeHTTP(self.responses())
        with patch.dict("os.environ", {"DS_API_KEY": "fake-key"}, clear=False):
            result = author.author(self.request, http_client=http, cache_dir=self.tmp)
        self.assertEqual("目标", result["lesson"]["objectives"][0])
        self.assertEqual(4, len(http.calls))
        for _, kwargs in http.calls:
            self.assertLessEqual(len(kwargs["json"]["messages"][1]["content"]), author.MAX_BATCH_PROMPT_CHARS)
            self.assertEqual(180, kwargs["timeout"])
            self.assertEqual({"type": "json_object"}, kwargs["json"]["response_format"])
            self.assertEqual(8000, kwargs["json"]["max_tokens"])
        batch_prompts = [call[1]["json"]["messages"][1]["content"] for call in http.calls[:3]]
        self.assertTrue(all("[PAGE 7]" not in prompt for prompt in batch_prompts))
        self.assertTrue(any("[PAGE 2]" in prompt for prompt in batch_prompts))
        final_sections = result["lesson"]["sections"]
        self.assertEqual(list(author.SECTION_IDS), [section["id"] for section in final_sections])
        self.assertEqual("正文解释", final_sections[0]["body"][0])
        self.assertEqual("概念0", final_sections[10]["questions"][0]["question"])
        self.assertNotIn("正文解释", " ".join(final_sections[11]["body"]))

    def test_prompt_contains_role_context_and_budget(self):
        request = dict(self.request)
        request["candidate"] = dict(request["candidate"], role="supplement")
        request["group_id"] = "options"
        request["week"] = 3
        request["batch"] = "A"
        request["plan"] = {"group_name": "期权研究组", "theme": "隐含波动率",
                            "learning_goals": ["理解波动率曲面"]}
        prompt = author.build_batch_prompt(request, author.deterministic_page_plan(request),
                                           ["problem"], request["page_texts"])
        self.assertIn("辅助阅读", prompt)
        self.assertIn("第3周", prompt)
        self.assertIn("隐含波动率", prompt)
        self.assertIn("1500-3000", prompt)
        self.assertIn("绝不能把supplement称为核心论文", prompt)

        request["candidate"]["role"] = "core"
        core_prompt = author.build_batch_prompt(request, author.deterministic_page_plan(request),
                                                ["problem"], request["page_texts"])
        self.assertIn("核心精读", core_prompt)
        self.assertIn("3000-6000", core_prompt)
        self.assertIn("每节约300-600字", core_prompt)
        self.assertIn("每个section建议6段以内", core_prompt)

    def test_supplement_over_budget_prints_warning(self):
        result = {"lesson": {"sections": [
            {"id": sid, "body": ["中" * 400]} for sid in author.MODEL_SECTION_IDS]}}
        request = {"candidate": {"role": "supplement"}}
        with patch("sys.stderr", new_callable=__import__("io").StringIO) as err:
            author._report_section_lengths(result, request)
        self.assertIn("exceeds role_max=3000", err.getvalue())

    def test_required_blocks_have_specific_errors(self):
        response = batch_response(["mathematics"])
        response["sections"][0].pop("formula")
        response["sections"][0]["body"] = ["数学解释"]
        with self.assertRaisesRegex(ValueError, "mathematics.*formula"):
            author._validate_batch(response, ["mathematics"])
        response = batch_response(["reproduction"])
        response["sections"][0]["body"] = ["run_baseline()"]
        with self.assertRaisesRegex(ValueError, "代码不得粘贴"):
            author._validate_batch(response, ["reproduction"])

    def test_reference_lines_merge_into_entries(self):
        request = {"candidate": {"title": "Paper", "authors": ["A"],
                                  "source_url": "https://example.org"}}
        pages = ["正文", "References\n[1] Alice (2020). A long title\ncontinued title\n"
                        "[2] Bob (2021). Second title\ncontinued second"]
        section = author._reference_section(request, pages)
        self.assertEqual(3, len(section["body"]))
        self.assertIn("continued title", section["body"][1])
        self.assertIn("continued second", section["body"][2])

    def test_reference_author_comma_formats_split_entries(self):
        request = {"candidate": {"title": "Paper", "authors": ["A"],
                                  "source_url": "https://example.org"}}
        pages = ["References\n[1] First author. First title.\ncontinued first line.\n"
                 "Surname (2020). Second title.\n"
                 "Black, F. and Scholes, M. (1973). The pricing of options.\n"
                 "Gatheral, J., 2006. The volatility surface."]
        section = author._reference_section(request, pages)
        self.assertGreaterEqual(len(section["body"]), 4)
        self.assertTrue(any("Surname (2020)" in entry for entry in section["body"]))
        self.assertTrue(any("Black, F." in entry for entry in section["body"]))
        self.assertTrue(any("Gatheral, J." in entry for entry in section["body"]))

    def test_reference_heading_filters_prefix_and_merges_across_pages(self):
        request = {"candidate": {"title": "Paper", "authors": [], "source_url": "https://example.org"}}
        pages = [
            "1 2 3 4 5\nE=mc^2\nReferences\n"
            "[Kel72] Kelly, B. (1972). First entry.\n"
            "Merton, R.C., “Option pricing when underlying stock returns are discontinuous”, Journal of Financial Economics 3, pp. 125-144, 1976.",
            "continued across the page.\n[BS73] Black, F. and Scholes, M. (1973). Second entry.",
        ]
        section = author._reference_section(request, pages)
        entries = section["body"][1:]
        self.assertEqual(3, len(entries))
        self.assertTrue(all(entry.startswith("（原文第") for entry in entries))
        self.assertIn("continued across the page", entries[1])
        self.assertNotIn("E=mc", " ".join(entries))

    def test_thinking_payload_and_ds_max_tokens(self):
        http = FakeHTTP([FakeResponse('{"ok": true}')])
        with patch.dict("os.environ", {"DS_API_KEY": "fake-key", "DS_MAX_TOKENS": "1234"}, clear=False):
            author.call_json("prompt", http_client=http)
        payload = http.calls[0][1]["json"]
        self.assertEqual({"type": "disabled"}, payload["thinking"])
        self.assertEqual(1234, payload["max_tokens"])
        http = FakeHTTP([FakeResponse('{"ok": true}')])
        with patch.dict("os.environ", {"DS_API_KEY": "fake-key", "DS_THINKING": "enabled"}, clear=False):
            author.call_json("prompt", http_client=http)
        self.assertNotIn("thinking", http.calls[0][1]["json"])

    def test_thinking_400_retries_without_field(self):
        http = FakeHTTP([HTTPFailure(400, text="unsupported thinking parameter"),
                         FakeResponse('{"ok": true}')])
        with patch.dict("os.environ", {"DS_API_KEY": "fake-key"}, clear=False):
            author.call_json("prompt", http_client=http)
        self.assertIn("thinking", http.calls[0][1]["json"])
        self.assertNotIn("thinking", http.calls[1][1]["json"])

    def test_reasoning_usage_and_warning_are_reported_once(self):
        author._THINKING_WARNING_EMITTED = False
        response = FakeResponse('{"ok": true}', usage={
            "completion_tokens_details": {"reasoning_tokens": 77}},
            reasoning_content="hidden reasoning")
        http = FakeHTTP([response])
        with patch("sys.stderr") as stderr, patch.dict("os.environ", {"DS_API_KEY": "fake-key"}, clear=False):
            author._call_with_retry("prompt", http, "key", "model", "https://example.test/v1")
        text = "".join(call.args[0] for call in stderr.write.call_args_list)
        self.assertIn("reasoning_tokens=77", text)
        self.assertIn("thinking appears to be ON", text)

    def test_truncation_splits_the_batch(self):
        first_batch = list(author.SECTION_BATCHES[0])
        responses = [
                     FakeResponse("", finish_reason="length"),
                     FakeResponse(author.json.dumps(batch_response(first_batch[:2]))),
                     FakeResponse(author.json.dumps(batch_response(first_batch[2:])))]
        responses.extend(FakeResponse(author.json.dumps(batch_response(list(batch))))
                       for batch in author.SECTION_BATCHES[1:])
        responses.append(FakeResponse(author.json.dumps(integration_response())))
        http = FakeHTTP(responses)
        with patch.dict("os.environ", {"DS_API_KEY": "fake-key"}, clear=False):
            author.author(self.request, http_client=http, cache_dir=self.tmp)
        self.assertEqual(6, len(http.calls))

    def test_json_parse_failure_retries_once(self):
        responses = [FakeResponse("not-json"),
                     FakeResponse(author.json.dumps(batch_response(list(author.SECTION_BATCHES[0]))))]
        responses.extend(FakeResponse(author.json.dumps(batch_response(list(batch))))
                       for batch in author.SECTION_BATCHES[1:])
        responses.append(FakeResponse(author.json.dumps(integration_response())))
        http = FakeHTTP(responses)
        with patch.dict("os.environ", {"DS_API_KEY": "fake-key"}, clear=False):
            author.author(self.request, http_client=http, cache_dir=self.tmp)
        self.assertEqual(5, len(http.calls))

    def test_batch_cache_resumes_without_http_calls(self):
        first = FakeHTTP(self.responses())
        with patch.dict("os.environ", {"DS_API_KEY": "fake-key"}, clear=False):
            author.author(self.request, http_client=first, cache_dir=self.tmp)
        second = FakeHTTP([])
        with patch.dict("os.environ", {"DS_API_KEY": "fake-key"}, clear=False):
            result = author.author(self.request, http_client=second, cache_dir=self.tmp)
        self.assertEqual([], second.calls)
        self.assertEqual("目标", result["lesson"]["objectives"][0])

    def test_integration_digest_is_compact_for_large_sections(self):
        batches = [{"sections": [{"id": sid, "title": sid, "body": ["x" * 20_000]} for sid in group]}
                   for group in (author.SECTION_IDS[:3], author.SECTION_IDS[3:6],
                                 author.SECTION_IDS[6:9], author.SECTION_IDS[9:12])]
        prompt = author.build_integration_prompt(self.request, author.deterministic_page_plan(self.request), batches)
        self.assertLessEqual(len(prompt), author.MAX_INTEGRATION_PROMPT_CHARS)
        self.assertIn("x" * 300, prompt)

    def test_page_plan_is_deterministic_and_makes_no_outline_call(self):
        http = FakeHTTP(self.responses())
        with patch.dict("os.environ", {"DS_API_KEY": "fake-key"}, clear=False):
            author.author(self.request, http_client=http, cache_dir=self.tmp)
        self.assertEqual(4, len(http.calls))

    def test_cache_key_changes_with_prompt_version(self):
        first = author._cache_path(self.tmp, self.request, 0, "model", "v1")
        second = author._cache_path(self.tmp, self.request, 0, "model", "v2")
        self.assertNotEqual(first, second)

    def test_truncated_integration_retries_compact_prompt(self):
        responses = self.responses()[:-1] + [FakeResponse("", finish_reason="length"),
                                              FakeResponse(author.json.dumps(integration_response()))]
        http = FakeHTTP(responses)
        with patch.dict("os.environ", {"DS_API_KEY": "fake-key"}, clear=False):
            result = author.author(self.request, http_client=http, cache_dir=self.tmp)
        self.assertEqual("目标", result["lesson"]["objectives"][0])
        self.assertEqual(5, len(http.calls))

    def test_output_missing_twelve_sections_fails(self):
        bad_batch = {"sections": [{"id": "orientation", "title": "x", "body": ["x"]}]}
        responses = [FakeResponse(author.json.dumps(bad_batch)), FakeResponse(author.json.dumps(bad_batch))]
        http = FakeHTTP(responses)
        with patch.dict("os.environ", {"DS_API_KEY": "fake-key"}, clear=False):
            with self.assertRaises(ValueError):
                author.author(self.request, http_client=http, cache_dir=self.tmp)

    def test_integration_prompt_contains_exact_scoring_contract(self):
        prompt = author.build_integration_prompt(self.request,
                                                 author.deterministic_page_plan(self.request), [])
        for key, maximum in author.SCORING_MAXIMA.items():
            self.assertIn(key, prompt)
            self.assertIn(str(maximum), prompt)
            self.assertIn(author.SCORING_DEFINITIONS[key], prompt)
        self.assertIn(author.INTEGRATION_SHAPE_EXAMPLE, prompt)
        self.assertIn("这五个顶层key全部必需", prompt)

    def test_integration_rejects_unknown_or_out_of_range_scores_and_empty_glossary(self):
        bad = integration_response()
        bad["score"]["unknown"] = 1
        with self.assertRaises(ValueError):
            author._validate_integration(bad, self.request)
        bad = integration_response()
        bad["score"]["relevance"] = 31
        with self.assertRaises(ValueError):
            author._validate_integration(bad, self.request)
        bad = integration_response()
        bad["lesson"]["glossary"] = []
        with self.assertRaises(ValueError):
            author._validate_integration(bad, self.request)

    def test_optional_formula_table_code_shapes_are_checked(self):
        for key, value in {
            "formula": {"expression": "x=1", "symbols": ["x"], "interpretation": "值",
                        "mathml": "<math><mi>x</mi></math>"},
            "table": {"headers": ["a"], "rows": [["b"]]},
            "code": {"source": "print(1)", "explanations": ["说明"], "execution_status": "not_run"},
        }.items():
            response = batch_response(author.SECTION_IDS[:3])
            response["sections"][0][key] = value
            self.assertEqual(response, author._validate_batch(response, author.SECTION_IDS[:3]))
        malformed = batch_response(author.SECTION_IDS[:3])
        malformed["sections"][0]["formula"] = {"expression": "x", "symbols": [1], "interpretation": "坏"}
        with self.assertRaises(ValueError):
            author._validate_batch(malformed, author.SECTION_IDS[:3])

    def test_batch_aliases_and_specific_shape_error(self):
        requested = list(author.SECTION_BATCHES[0])
        response = {"sections": [
            {"section": sid, "paragraphs": ["段落"], "extra": True}
            for sid in requested]}
        normal = author._validate_batch(response, requested)
        self.assertEqual(requested, [row["id"] for row in normal["sections"]])
        self.assertEqual("研究问题", normal["sections"][2]["title"])
        bad = {"sections": [{"section": "wrong", "content": "x", "unexpected": 1}]}
        with self.assertRaisesRegex(ValueError, "expected=.*orientation.*received=.*wrong.*first_item_keys"):
            author._validate_batch(bad, requested)

    def test_unrequested_sections_are_dropped_when_requested_sections_exist(self):
        response = batch_response(["mathematics", "reproduction", "experiment"])
        normal = author._normalise_batch(response, ["mathematics"])
        self.assertEqual(["mathematics"], [row["id"] for row in normal["sections"]])
        validated = author._validate_batch(response, ["mathematics"])
        self.assertEqual(["mathematics"], [row["id"] for row in validated["sections"]])

    def test_reference_alphanumeric_labels_keep_all_complete_entries(self):
        request = {"candidate": {"title": "Paper", "authors": [], "source_url": "https://example.org"}}
        lines = []
        for index in range(1, 18):
            lines.extend([f"[Kel{index:02d}] Author. Entry {index}.", "wrapped continuation."])
        section = author._reference_section(request, ["References\n" + "\n".join(lines)])
        entries = section["body"][1:]
        self.assertEqual(17, len(entries))
        self.assertIn("wrapped continuation", entries[14])
        self.assertIn("Entry 16", " ".join(entries))

    def test_batch_falls_back_to_one_call_per_section_and_caches_successes(self):
        requested = list(author.SECTION_BATCHES[0][:2])
        bad = {"sections": [{"section": "wrong", "body": ["x"]}]}
        good = [FakeResponse(author.json.dumps(batch_response([sid]))) for sid in requested]
        http = FakeHTTP([FakeResponse(author.json.dumps(bad)),
                         FakeResponse(author.json.dumps(bad)), *good])
        with patch.dict("os.environ", {"DS_API_KEY": "fake-key"}, clear=False):
            result = author._batch_call(self.request, author.deterministic_page_plan(self.request),
                                        requested, self.request["page_texts"], http, "key", "model",
                                        "https://example.test/v1", self.tmp, "fallback")
        self.assertEqual(requested, [row["id"] for row in result["sections"]])
        self.assertEqual(4, len(http.calls))
        self.assertTrue(list(self.tmp.glob("*.json")))
        parent = author._cache_path(self.tmp, self.request, "fallback", "model")
        self.assertTrue(parent.is_file())
        second = FakeHTTP([])
        resumed = author._batch_call(self.request, author.deterministic_page_plan(self.request),
                                     requested, self.request["page_texts"], second, "key", "model",
                                     "https://example.test/v1", self.tmp, "fallback")
        self.assertEqual([], second.calls)
        self.assertEqual(requested, [row["id"] for row in resumed["sections"]])

    def test_batch_prompt_contains_exact_shape_example(self):
        prompt = author.build_batch_prompt(self.request,
                                           author.deterministic_page_plan(self.request),
                                           list(author.SECTION_BATCHES[0]), self.request["page_texts"])
        self.assertIn(author._batch_shape_example(author.SECTION_BATCHES[0]), prompt)
        self.assertIn("建议6段以内", prompt)

    def test_batch_teaching_examples_are_merged_into_final_lesson(self):
        batches = [batch_response(author.SECTION_IDS[i:i + 3]) for i in range(0, 12, 3)]
        batches[0]["teaching_examples"] = [{"label": "教学示意", "text": "batch example", "is_paper_result": False}]
        result = author._assemble_sections(batches, self.request, self.request["page_texts"],
                                           integration_response())
        self.assertEqual("batch example", result["lesson"]["teaching_examples"][0]["text"])

    def test_deterministic_plan_uses_late_experiment_theorem_and_evidence_pages(self):
        pages = ["正文普通内容"] * 27
        pages[0] = "1 Introduction\nbackground"
        pages[9] = "2 Method\nmethod algorithm calibration"
        pages[13] = "定理 1\nTheorem establishes the equation and proof. 证明与公式如下。"
        pages[20] = "3 Numerical example"
        pages[21] = "数值 实验 数据 结果 numerical results dataset experiment"
        pages[22] = "reported results and empirical comparison"
        pages[23] = "backtest results and data"
        pages[24] = "4 Conclusion\nlimitations and future work"
        request = dict(self.request)
        request["page_texts"] = pages
        request["candidate"] = dict(self.request["candidate"], verification={
            "source_evidence": [{"claim": "theorem equation", "page": 14},
                                 {"claim": "numerical results", "page": 23}]})
        plan = author.deterministic_page_plan(request)
        self.assertIn(23, plan["experiment"]["pages"])
        self.assertIn(14, plan["mathematics"]["pages"])
        self.assertIn(23, plan["experiment"]["pages"])
        self.assertTrue(any(14 in row["pages"] for row in plan.values()))
        self.assertTrue(any(23 in row["pages"] for row in plan.values()))
        for batch in author.SECTION_BATCHES:
            prompt = author.build_batch_prompt(request, plan, list(batch), pages)
            self.assertLessEqual(len(prompt), author.MAX_BATCH_PROMPT_CHARS)

    def test_question_parser_accepts_fullwidth_colon_and_next_line(self):
        request = dict(self.request, system_prompt=(
            "1. orientation 学习定位：\n说明本组、第几周、学习目标。\n"
            "2. prerequisites 先修知识：\n列出必须掌握的概念。"))
        question = author._question_from_system_prompt(request, "orientation")
        self.assertIn("说明本组", question)
        self.assertNotIn("列出必须", question)
        self.assertEqual(author.SECTION_QUESTIONS["method"],
                         author._question_from_system_prompt({}, "method"))

    def test_http_429_retries_then_succeeds(self):
        http = FakeHTTP([HTTPFailure(429), FakeResponse('{"ok": true}')])
        with patch.object(author.time, "sleep") as sleep:
            result = author._call_with_retry("prompt", http, "key", "model",
                                             "https://example.test/v1", stage="retry")
        self.assertEqual({"ok": True}, result)
        sleep.assert_called_once_with(10)
        self.assertEqual(2, len(http.calls))

    def test_http_402_fails_without_retry(self):
        http = FakeHTTP([HTTPFailure(402)])
        with patch.object(author.time, "sleep") as sleep:
            with self.assertRaisesRegex(HTTPFailure, "HTTP 402"):
                author._call_with_retry("prompt", http, "key", "model",
                                        "https://example.test/v1", stage="auth")
        sleep.assert_not_called()
        self.assertEqual(1, len(http.calls))

    def test_page_budget_keeps_evidence_pages_and_reports_drops(self):
        pages = [f"page {index} " + ("ordinary text " * 900) for index in range(1, 13)]
        request = dict(self.request, page_texts=pages, candidate=dict(
            self.request["candidate"], verification={
                "source_evidence": [{"page": 3, "claim": "证据"},
                                     {"page": 10, "claim": "证据"}]}))
        plan = {sid: {"pages": list(range(1, 13)), "question": "问题"}
                for sid in author.MODEL_SECTION_IDS}
        with patch("sys.stderr") as stderr:
            prompt = author.build_batch_prompt(request, plan,
                                               list(author.SECTION_BATCHES[0]), pages)
        self.assertLessEqual(len(prompt), author.MAX_BATCH_PROMPT_CHARS)
        self.assertIn("[PAGE 3]", prompt)
        self.assertIn("[PAGE 10]", prompt)
        self.assertIn("dropped pages", "".join(call.args[0] for call in stderr.write.call_args_list))

    def test_whole_paper_mode_is_ascending_and_contains_anchors(self):
        pages = [f"page {index}\nordinary content" for index in range(1, 28)]
        request = dict(self.request, page_texts=pages, candidate=dict(
            self.request["candidate"], verification={
                "source_evidence": [{"page": 5, "claim": "结果",
                                     "quoted_span": "verified English fragment", "locator": "p.5"}]}))
        plan = author.deterministic_page_plan(request)
        with patch("sys.stderr") as stderr:
            prompt = author.build_batch_prompt(request, plan, list(author.SECTION_BATCHES[0]), pages,
                                               stage="whole-test")
        positions = [prompt.index(f"[PAGE {page}]") for page in range(1, 28)]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("已核验原文片段：p.5: verified English fragment", prompt)
        self.assertIn("mode=whole-paper", "".join(
            call.args[0] for call in stderr.write.call_args_list))

    def test_fallback_keeps_evidence_and_heading_ranges(self):
        pages = ["ordinary content " * 900 for _ in range(27)]
        pages[0] = "1 Introduction\n" + pages[0]
        pages[9] = "2 Method\n" + pages[9]
        pages[13] = "3 Theorem\n定理 证明 公式\n" + pages[13]
        pages[20] = "4 Numerical example\n数值 实验 结果\n" + pages[20]
        pages[21] = "numerical results\n" + pages[21]
        pages[22] = "reported empirical results\n" + pages[22]
        request = dict(self.request, page_texts=pages, candidate=dict(
            self.request["candidate"], verification={
                "source_evidence": [{"page": 14, "claim": "定理",
                                     "quoted_span": "theorem anchor", "locator": "p.14"},
                                    {"page": 23, "claim": "结果",
                                     "quoted_span": "results anchor", "locator": "p.23"}]}))
        plan = author.deterministic_page_plan(request)
        prompt = author.build_batch_prompt(request, plan, list(author.SECTION_BATCHES[2]), pages,
                                           stage="fallback-test")
        self.assertLessEqual(len(prompt), author.MAX_BATCH_PROMPT_CHARS)
        self.assertIn("[PAGE 14]", prompt)
        self.assertIn("[PAGE 23]", prompt)
        labels = [int(value) for value in re.findall(r"\[PAGE (\d+)\]", prompt)]
        self.assertEqual(labels, sorted(labels))

    def test_plain_string_body_is_normalised_and_empty_body_names_section(self):
        response = batch_response(list(author.SECTION_BATCHES[0]))
        response["sections"][0]["body"] = "  one paragraph  "
        normal = author._validate_batch(response, list(author.SECTION_BATCHES[0]))
        self.assertEqual(["one paragraph"], normal["sections"][0]["body"])
        response["sections"][0]["body"] = [" ", ""]
        with self.assertRaisesRegex(ValueError, "section=orientation field=body"):
            author._validate_batch(response, list(author.SECTION_BATCHES[0]))

    def test_long_body_is_merged_into_eighth_paragraph_without_loss(self):
        requested = ["problem"]
        paragraphs = [f"paragraph-{index}" for index in range(1, 14)]
        response = {"sections": [{"id": "problem", "body": paragraphs}]}
        normal = author._validate_batch(response, requested)
        body = normal["sections"][0]["body"]
        self.assertEqual(8, len(body))
        self.assertEqual(paragraphs[:7], body[:7])
        self.assertEqual("\n\n".join(paragraphs[7:]), body[7])
        self.assertEqual("".join(paragraphs), "".join(body).replace("\n", "").replace(" ", ""))

    def test_six_paragraph_body_is_unchanged(self):
        paragraphs = [f"paragraph-{index}" for index in range(1, 7)]
        response = {"sections": [{"id": "problem", "body": paragraphs}]}
        normal = author._validate_batch(response, ["problem"])
        self.assertEqual(paragraphs, normal["sections"][0]["body"])

    def test_invalid_ds_max_tokens_is_configuration_error_without_retry(self):
        http = FakeHTTP([FakeResponse('{"ok": true}')])
        with patch.dict("os.environ", {"DS_API_KEY": "fake-key", "DS_MAX_TOKENS": "not-an-int"}, clear=False):
            with self.assertRaises(author.ConfigurationError) as raised:
                author._call_with_retry("prompt", http, "key", "model",
                                        "https://example.test/v1", stage="config")
        self.assertIn("DS_MAX_TOKENS must be an integer", str(raised.exception))
        self.assertEqual([], http.calls)

    def test_validation_retry_prompt_contains_error_and_previous_output(self):
        bad = batch_response(list(author.SECTION_BATCHES[0]))
        bad["sections"][0]["body"] = []
        good = batch_response(list(author.SECTION_BATCHES[0]))
        http = FakeHTTP([FakeResponse(author.json.dumps(bad)),
                         FakeResponse(author.json.dumps(good))])
        with patch.dict("os.environ", {"DS_API_KEY": "fake-key"}, clear=False):
            author._batch_call(self.request, author.deterministic_page_plan(self.request),
                               list(author.SECTION_BATCHES[0]), self.request["page_texts"],
                               http, "fake-key", "model", "https://example.test/v1",
                               self.tmp, "retry")
        retry_prompt = http.calls[1][1]["json"]["messages"][1]["content"]
        self.assertIn("failed validation", retry_prompt)
        self.assertIn("\"sections\"", retry_prompt)

    def test_batch_and_single_examples_satisfy_required_blocks(self):
        groups = [
            list(author.SECTION_BATCHES[1]),
            ["mathematics"],
            ["reproduction"],
            ["experiment"],
        ]
        for requested in groups:
            with self.subTest(requested=requested):
                example = author._batch_shape_example(requested)
                response = json.loads(example)
                author._validate_batch(response, requested)
                rows = {s["id"]: s for s in response["sections"]}
                self.assertEqual(list(rows), requested)
                if "mathematics" in rows:
                    self.assertEqual(2, len(rows["mathematics"]["formulas"]))
                if "reproduction" in rows:
                    code = rows["reproduction"]["code"]
                    self.assertIsInstance(code, dict)
                    self.assertEqual(code["execution_status"], "not_run")
                prompt = author.build_batch_prompt(
                    self.request,
                    author.deterministic_page_plan(self.request),
                    requested,
                    self.request["page_texts"],
                )
                self.assertIn(example, prompt)

    def test_shape_example_places_each_block_only_on_its_section(self):
        response = json.loads(author._batch_shape_example(["method", "mathematics", "reproduction"]))
        rows = {row["id"]: row for row in response["sections"]}
        self.assertEqual(["method", "mathematics", "reproduction"], list(rows))
        self.assertEqual(["method", "mathematics"], [sid for sid, row in rows.items() if "formulas" in row])
        self.assertFalse(any("formula" in row for row in rows.values()))
        self.assertEqual(["reproduction"], [sid for sid, row in rows.items() if "code" in row])
        self.assertFalse(any("table" in row for row in rows.values()))
        experiment = json.loads(author._batch_shape_example(["experiment"]))["sections"][0]
        self.assertIn("headers", experiment["table"])
        self.assertIn("rows", experiment["table"])
        author._validate_batch({"sections": [experiment], "teaching_examples": []}, ["experiment"])

    def _schema_requests(self):
        """(label, request) pairs covering the built-in and prepared schema branches."""
        requests = [("builtin-fallback", self.request)]
        synthetic = json.loads((BASE / "fixtures" / "synthetic_request.json").read_text(encoding="utf-8"))
        requests.append(("synthetic-schema", dict(self.request, output_schema=synthetic["output_schema"])))
        prepared = BASE.parent / "work/options-week3-A.v2.request.json"
        schema = (json.loads(prepared.read_text(encoding="utf-8"))["output_schema"]
                  if prepared.is_file() else None)
        # None marks a missing local request; the caller skips only that subtest.
        requests.append(("prepared-publication-schema",
                         dict(self.request, output_schema=schema) if schema else None))
        return requests

    def _corrective_tail(self, requested, bad_section, request):
        bad = {"sections": [bad_section], "teaching_examples": []}
        http = FakeHTTP([FakeResponse(author.json.dumps(bad, ensure_ascii=False)),
                         FakeResponse(author.json.dumps(batch_response(requested), ensure_ascii=False))])
        with patch.dict("os.environ", {"DS_API_KEY": "fake-key"}, clear=False), patch("sys.stderr"):
            result = author._batch_call(request, author.deterministic_page_plan(request), requested,
                                        request["page_texts"], http, "fake-key", "model",
                                        "https://example.test/v1", self.tmp / "cache",
                                        "retry-" + requested[0])
        self.assertEqual(2, len(http.calls))
        self.assertEqual(requested, [row["id"] for row in result["sections"]])
        retry_prompt = http.calls[1][1]["json"]["messages"][1]["content"]
        self.assertIn("failed validation", retry_prompt)
        marker = "\n必须遵守此形状示例（仅示范结构，不照抄内容）："
        self.assertIn(marker, retry_prompt)
        return retry_prompt, retry_prompt.rsplit(marker, 1)[1]

    def test_reproduction_retry_gets_nested_code_example(self):
        for label, request in self._schema_requests():
            with self.subTest(schema=label):
                if request is None:
                    self.skipTest("local prepared request missing: work/options-week3-A.v2.request.json")
                bad = {"id": "reproduction", "title": "复现路径", "body": ["只有正文"]}
                with self.assertRaisesRegex(ValueError, "section=reproduction field=code"):
                    author._validate_batch({"sections": [bad]}, ["reproduction"])
                retry_prompt, tail = self._corrective_tail(["reproduction"], bad, request)
                self.assertNotIn("problem", tail)
                self.assertNotIn('"id": "problem"', retry_prompt)
                example = json.loads(tail)
                self.assertEqual(["reproduction"], [row.get("id") for row in example["sections"]])
                section = example["sections"][0]
                self.assertIn("code", section)
                for key in ("source", "explanations", "execution_status"):
                    self.assertIn(key, section["code"])
                self.assertEqual("not_run", section["code"]["execution_status"])
                author._validate_batch(example, ["reproduction"])

    def test_mathematics_retry_gets_nested_formula_example(self):
        for label, request in self._schema_requests():
            with self.subTest(schema=label):
                if request is None:
                    self.skipTest("local prepared request missing: work/options-week3-A.v2.request.json")
                bad = {"id": "mathematics", "title": "数学基础", "body": ["只有正文"]}
                with self.assertRaisesRegex(ValueError, "section=mathematics field=formula"):
                    author._validate_batch({"sections": [bad]}, ["mathematics"])
                retry_prompt, tail = self._corrective_tail(["mathematics"], bad, request)
                self.assertNotIn("problem", tail)
                self.assertNotIn('"id": "problem"', retry_prompt)
                example = json.loads(tail)
                self.assertEqual(["mathematics"], [row.get("id") for row in example["sections"]])
                section = example["sections"][0]
                self.assertEqual(2, len(section["formulas"]))
                for block in section["formulas"]:
                    for key in ("expression", "symbols", "interpretation", "mathml", "after_paragraph"):
                        self.assertIn(key, block)
                author._validate_batch(example, ["mathematics"])

    def test_integration_retry_gets_integration_example(self):
        bad = integration_response()
        del bad["score"]
        http = FakeHTTP([FakeResponse(author.json.dumps(bad, ensure_ascii=False)),
                         FakeResponse(author.json.dumps(integration_response(), ensure_ascii=False))])
        with patch.dict("os.environ", {"DS_API_KEY": "fake-key"}, clear=False), patch("sys.stderr"):
            author._call_with_retry("integration prompt", http, "fake-key", "model",
                                    "https://example.test/v1",
                                    validator=lambda value: author._validate_integration(value, self.request),
                                    stage="integration", section_ids=author.MODEL_SECTION_IDS)
        self.assertEqual(2, len(http.calls))
        retry_prompt = http.calls[1][1]["json"]["messages"][1]["content"]
        self.assertIn("failed validation", retry_prompt)
        tail = retry_prompt.rsplit("\n必须遵守此形状示例（仅示范结构，不照抄内容）：", 1)[1]
        self.assertEqual(author.INTEGRATION_SHAPE_EXAMPLE, tail)
        self.assertNotIn('"sections"', tail)

    @staticmethod
    def _formula_block(expression="x_t", after=None):
        block = {"expression": expression, "symbols": ["x_t：变量"], "interpretation": "含义",
                 "mathml": "<math><msub><mi>x</mi><mi>t</mi></msub></math>"}
        if after is not None:
            block["after_paragraph"] = after
        return block

    def _formulas_section(self, sid="method", formulas=None, body=None):
        return {"id": sid, "title": author.SECTION_TITLES[sid], "body": body or ["段一", "段二", "段三"],
                "formulas": formulas}

    def test_formulas_blocks_are_validated_like_formula(self):
        valid = self._formulas_section(formulas=[self._formula_block(after=0), self._formula_block(after=2),
                                                 self._formula_block()])
        author._validate_batch({"sections": [valid]}, ["method"])
        bad_cases = {
            "empty": [],
            "five": [self._formula_block() for _ in range(5)],
            "not-a-list": self._formula_block(),
            "string-anchor": [self._formula_block(after="1")],
            "bool-anchor": [self._formula_block(after=True)],
            "negative-anchor": [self._formula_block(after=-1)],
            "out-of-range-anchor": [self._formula_block(after=3)],
            "missing-mathml": [{k: v for k, v in self._formula_block().items() if k != "mathml"}],
            "missing-interpretation": [{k: v for k, v in self._formula_block().items() if k != "interpretation"}],
            "model-formula-status": [dict(self._formula_block(), formula_status="verified_from_text")],
            "non-string-symbol": [dict(self._formula_block(), symbols=[1])],
        }
        for label, formulas in bad_cases.items():
            with self.subTest(case=label):
                with self.assertRaisesRegex(ValueError, "formulas"):
                    author._validate_batch({"sections": [self._formulas_section(formulas=formulas)]}, ["method"])
        anchored_single = {"id": "method", "title": "研究方法", "body": ["段一"],
                           "formula": self._formula_block(after=1)}
        with self.assertRaisesRegex(ValueError, "formula.after_paragraph"):
            author._validate_batch({"sections": [anchored_single]}, ["method"])

    def test_mathematics_accepts_formulas_or_not_applicable_only(self):
        only_formulas = self._formulas_section("mathematics", formulas=[self._formula_block(after=0)])
        author._validate_batch({"sections": [only_formulas]}, ["mathematics"])
        not_applicable = {"id": "mathematics", "title": "数学基础", "body": ["本项不适用：论文没有公式。"]}
        author._validate_batch({"sections": [not_applicable]}, ["mathematics"])
        neither = {"id": "mathematics", "title": "数学基础", "body": ["只有正文"]}
        with self.assertRaisesRegex(ValueError, "section=mathematics field=formula"):
            author._validate_batch({"sections": [neither]}, ["mathematics"])
        with self.assertRaisesRegex(ValueError, "formulas"):
            author._validate_batch({"sections": [self._formulas_section("mathematics", formulas=[])]},
                                   ["mathematics"])
        with self.assertRaisesRegex(ValueError, "section=mathematics field=formula"):
            author._validate_required_section_blocks(self._formulas_section("mathematics", formulas=[]))

    def test_batch_prompt_teaches_formulas_rules_and_strips_status(self):
        requested = list(author.SECTION_BATCHES[1])
        for label, request in self._schema_requests():
            with self.subTest(schema=label):
                if request is None:
                    self.skipTest("local prepared request missing: work/options-week3-A.v2.request.json")
                schema = (((request.get("output_schema") or {}).get("$defs") or {}).get("section") or {})
                self.assertNotIn("formulas", schema.get("properties") or {})
                prompt = author.build_batch_prompt(request, author.deterministic_page_plan(request),
                                                   requested, request["page_texts"])
                for phrase in ('"formulas"', '"after_paragraph"', '"maxItems": 4',
                               "数字与术语逐字保持；公式放入formulas块",
                               "公式只能写在公式块中", "不得以压平文本写进body段落", "式(n)",
                               "每个body段落约150字以内，且最多引用一个公式",
                               "逐个符号的解释写进该公式块的symbols",
                               "用after_paragraph（从0开始的body段落下标）", "每节最多4个公式块",
                               "method和mathematics的关键公式必须使用公式块",
                               "只有页面文字中出现的公式才可写入公式块",
                               "θ_t，不写θt", "仅示范结构，不照抄内容"):
                    self.assertIn(phrase, prompt)
                self.assertNotIn("论文中的每个数字、符号和技术术语必须逐字保持", prompt)
                self.assertNotIn('"formula_status"', prompt)
                example = author._batch_shape_example(requested)
                self.assertIn(example, prompt)
                rows = {row["id"]: row for row in json.loads(example)["sections"]}
                self.assertEqual([0, 1], [b["after_paragraph"] for b in rows["mathematics"]["formulas"]])
        for ids in [*author.SECTION_BATCHES, *[[sid] for sid in author.MODEL_SECTION_IDS]]:
            with self.subTest(example=ids):
                author._validate_batch(json.loads(author._batch_shape_example(list(ids))), list(ids))

    def test_retry_prompt_label_carries_no_copy_caveat(self):
        bad = {"sections": [{"id": "mathematics", "title": "数学基础", "body": ["只有正文"]}]}
        good = json.loads(author._batch_shape_example(["mathematics"]))
        http = FakeHTTP([FakeResponse(json.dumps(bad, ensure_ascii=False)),
                         FakeResponse(json.dumps(good, ensure_ascii=False))])
        with patch.dict("os.environ", {"DS_API_KEY": "fake-key"}, clear=False), patch("sys.stderr"):
            author._call_with_retry("prompt", http, "fake-key", "model", "https://example.test/v1",
                                    validator=lambda value: author._validate_batch(value, ["mathematics"]),
                                    stage="batch-1", section_ids=["mathematics"])
        retry_prompt = http.calls[1][1]["json"]["messages"][1]["content"]
        self.assertIn("\n必须遵守此形状示例（仅示范结构，不照抄内容）：" + author._batch_shape_example(["mathematics"]),
                      retry_prompt)

    def _marker_batch(self, paragraph, sid="method"):
        response = batch_response([sid])
        response["sections"][0]["body"] = ["原文说明。", paragraph]
        return response

    def test_teaching_marker_must_start_its_paragraph(self):
        mid = self._marker_batch("论文定义了交叉量。【教学示意】若差值为 0.002，则结果为 0.002。")
        with self.assertRaises(ValueError) as raised:
            author._validate_batch(mid, ["method"])
        self.assertEqual("section=method field=body[1]：【教学示意】只能作为独立示意段落的开头；若只是说明标注规则，请删除这句话，正文不要出现【教学示意】字样", str(raised.exception))
        meta = self._marker_batch("原文公式与教学补充推导分开标注；凡原文未给出的形式化，均以【教学示意】开头。")
        meta["sections"][0]["body"].reverse()
        with self.assertRaises(ValueError) as raised:
            author._validate_batch(meta, ["method"])
        self.assertEqual("section=method field=body[0]：【教学示意】只能作为独立示意段落的开头；若只是说明标注规则，请删除这句话，正文不要出现【教学示意】字样", str(raised.exception))
        author._validate_batch(self._marker_batch("  【教学示意】若差值为 0.002，则结果为 0.002。"), ["method"])
        author._validate_batch(self._marker_batch("论文定义了交叉量，没有示意数字。"), ["method"])

    def test_section_level_teaching_examples_dropped_lesson_level_kept(self):
        example = {"label": "教学示意", "text": "示例", "is_paper_result": False}
        hidden = {"label": "教学示意", "text": "SECTION-ONLY-EXAMPLE", "is_paper_result": False}
        response = batch_response(["method"])
        response["sections"][0]["teaching_examples"] = [hidden]
        with patch("sys.stderr") as stderr:
            normal = author._validate_batch(response, ["method"])
        self.assertNotIn("teaching_examples", normal["sections"][0])
        self.assertEqual([], normal["teaching_examples"])
        self.assertNotIn("SECTION-ONLY-EXAMPLE", json.dumps(normal, ensure_ascii=False))
        self.assertIn("[author] dropped section-level teaching_examples id=method",
                      "".join(c.args[0] for c in stderr.write.call_args_list))
        self.assertIn("teaching_examples", response["sections"][0])  # caller's object untouched
        # Chosen behaviour: the validator alone still rejects un-normalised input.
        with self.assertRaisesRegex(ValueError, "section=method field=teaching_examples"):
            author._validate_required_section_blocks(response["sections"][0])
        batch_level = batch_response(["method"])
        batch_level["teaching_examples"] = [example]
        author._validate_batch(batch_level, ["method"])
        integration = integration_response()
        integration["lesson"]["teaching_examples"] = [example]
        author._validate_integration(integration, self.request)
        final = author._assemble_sections([batch_response(list(b)) for b in author.SECTION_BATCHES],
                                          self.request, self.request["page_texts"], integration)
        self.assertEqual([example], author._validate_final(final)["lesson"]["teaching_examples"])

    def test_batch_prompt_states_marker_and_section_field_rules(self):
        prompt = author.build_batch_prompt(self.request, author.deterministic_page_plan(self.request),
                                           list(author.SECTION_BATCHES[1]), self.request["page_texts"])
        self.assertIn("单独成段，且必须位于段首", prompt)
        self.assertIn("section对象内不得包含teaching_examples字段", prompt)
        self.assertIn("正文不要提及或解释【教学示意】标记本身；只有真正的教学示意段落才以它开头。", prompt)

    def test_marker_error_reaches_corrective_retry(self):
        bad = self._marker_batch("论文定义了交叉量。【教学示意】若差值为 0.002。")
        http = FakeHTTP([FakeResponse(json.dumps(bad, ensure_ascii=False)),
                         FakeResponse(json.dumps(batch_response(["method"]), ensure_ascii=False))])
        with patch.dict("os.environ", {"DS_API_KEY": "fake-key"}, clear=False), patch("sys.stderr"):
            author._batch_call(self.request, author.deterministic_page_plan(self.request), ["method"],
                               self.request["page_texts"], http, "fake-key", "model",
                               "https://example.test/v1", self.tmp / "cache", "marker-retry")
        self.assertEqual(2, len(http.calls))
        retry_prompt = http.calls[1][1]["json"]["messages"][1]["content"]
        self.assertIn("section=method field=body[1]：【教学示意】只能作为独立示意段落的开头；若只是说明标注规则，请删除这句话，正文不要出现【教学示意】字样", retry_prompt)

    def test_section_level_teaching_examples_pass_in_one_call(self):
        requested = list(author.SECTION_BATCHES[1])
        first = batch_response(requested)
        for row in first["sections"]:
            row["teaching_examples"] = [{"label": "教学示意", "text": "节内示例", "is_paper_result": False}]
        http = FakeHTTP([FakeResponse(json.dumps(first, ensure_ascii=False))])
        cache_dir = self.tmp / "cache"
        with patch.dict("os.environ", {"DS_API_KEY": "fake-key"}, clear=False), patch("sys.stderr"):
            result = author._batch_call(self.request, author.deterministic_page_plan(self.request), requested,
                                        self.request["page_texts"], http, "fake-key", "model",
                                        "https://example.test/v1", cache_dir, "one-call")
        self.assertEqual(1, len(http.calls))
        self.assertEqual(requested, [row["id"] for row in result["sections"]])
        self.assertFalse(any("teaching_examples" in row for row in result["sections"]))
        cached = json.loads(author._cache_path(cache_dir, self.request, "one-call", "model").read_text(encoding="utf-8"))
        self.assertFalse(any("teaching_examples" in row for row in cached["response"]["sections"]))

    def test_cached_batch_with_mid_paragraph_marker_is_reauthored(self):
        cache_dir = self.tmp / "cache"
        requested = ["method"]
        path = author._cache_path(cache_dir, self.request, "cached-marker", "model")
        stale = self._marker_batch("论文定义了交叉量。【教学示意】若差值为 0.002。")
        author._write_cache(path, stale, "cached-marker")
        fresh = batch_response(requested)
        fresh["sections"][0]["body"] = ["原文说明。", "【教学示意】若差值为 0.002。"]
        http = FakeHTTP([FakeResponse(json.dumps(fresh, ensure_ascii=False))])
        with patch.dict("os.environ", {"DS_API_KEY": "fake-key"}, clear=False), patch("sys.stderr") as stderr:
            result = author._batch_call(self.request, author.deterministic_page_plan(self.request), requested,
                                        self.request["page_texts"], http, "fake-key", "model",
                                        "https://example.test/v1", cache_dir, "cached-marker")
        self.assertEqual(1, len(http.calls))
        self.assertEqual(fresh["sections"][0]["body"], result["sections"][0]["body"])
        self.assertIn("invalid cache", "".join(c.args[0] for c in stderr.write.call_args_list))
        rewritten = json.loads(path.read_text(encoding="utf-8"))["response"]
        self.assertEqual(fresh["sections"][0]["body"], rewritten["sections"][0]["body"])
        second = FakeHTTP([])
        author._batch_call(self.request, author.deterministic_page_plan(self.request), requested,
                           self.request["page_texts"], second, "fake-key", "model",
                           "https://example.test/v1", cache_dir, "cached-marker")
        self.assertEqual([], second.calls)

    def test_json_parse_error_reports_position_context_and_saves_it(self):
        http = FakeHTTP([FakeResponse('{"broken":}'), FakeResponse('{"broken":}')])
        with patch.object(author, "BASE", self.tmp), patch("sys.stderr") as stderr:
            with self.assertRaises(ValueError):
                author._call_with_retry("prompt", http, "key", "model",
                                        "https://example.test/v1", stage="parse-pos")
        output = "".join(call.args[0] for call in stderr.write.call_args_list)
        self.assertIn("position=10", output)
        self.assertIn("context=", output)
        saved = list((self.tmp / ".cache" / "authoring_failed").glob("*.json"))
        self.assertTrue(saved)
        saved_text = saved[-1].read_text(encoding="utf-8")
        self.assertIn("position=10", saved_text)
        self.assertIn("context=", saved_text)

    def test_failed_raw_response_is_saved(self):
        bad = batch_response(list(author.SECTION_BATCHES[0]))
        bad["sections"][0]["body"] = []
        http = FakeHTTP([FakeResponse(author.json.dumps(bad)),
                         FakeResponse(author.json.dumps(bad))])
        with patch.object(author, "BASE", self.tmp), patch.dict("os.environ", {"DS_API_KEY": "fake-key"}, clear=False):
            with self.assertRaises(ValueError):
                author._batch_call(self.request, author.deterministic_page_plan(self.request),
                                   list(author.SECTION_BATCHES[0]), self.request["page_texts"],
                                   http, "fake-key", "model", "https://example.test/v1",
                                   self.tmp / "cache", "failed")
        saved = list((self.tmp / ".cache" / "authoring_failed").glob("*.json"))
        self.assertTrue(saved)
        saved_text = saved[-1].read_text(encoding="utf-8")
        self.assertIn("raw_response", saved_text)
        self.assertIn("orientation", saved_text)


if __name__ == "__main__":
    unittest.main()
