#!/usr/bin/env python3
"""DeepSeek authoring adapter for PaperBot Stage 3b.

stdin/stdout are one JSON object each.  This module is deliberately
independent from daily_bot; it only uses the request contract supplied by
paperbot.authoring and the DeepSeek-compatible HTTP API.
"""
from __future__ import annotations

import hashlib
import json
import os
import datetime as dt
from pathlib import Path
import re
import sys
import time

import requests

if __package__:
    from .cache_io import read_record, write_record
elif __name__ == "__main__":  # Invoked by paperbot.py as a standalone script.
    from cache_io import read_record, write_record
else:  # Loaded by file location in tests.
    try:
        from adapters.cache_io import read_record, write_record
    except ModuleNotFoundError:
        from paperbot.adapters.cache_io import read_record, write_record


BASE = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "deepseek-v4-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
MAX_BATCH_PROMPT_CHARS = 90_000
MAX_INTEGRATION_PROMPT_CHARS = 30_000
MAX_PAGE_CHARS = 12_000
# Bump whenever the deterministic page plan or any prompt changes; the batch
# cache key does not include the plan algorithm itself.
PROMPT_VERSION = "stage3b-v12"
SECTION_IDS = (
    "orientation", "prerequisites", "problem", "method", "mathematics",
    "experiment", "limitations", "reproduction", "application", "discussion",
    "quiz", "references",
)
MODEL_SECTION_IDS = SECTION_IDS[:-2]
SECTION_BATCHES = (
    ("orientation", "prerequisites", "problem", "discussion"),
    ("method", "mathematics", "reproduction"),
    ("experiment", "limitations", "application"),
)
SECTION_KEYWORDS = {
    "orientation": ("abstract", "introduction", "motivation", "overview"),
    "prerequisites": ("background", "definition", "preliminar", "related work"),
    "problem": ("problem", "objective", "task", "setting", "question"),
    "method": ("method", "algorithm", "calibration", "construction", "model", "方法", "算法", "校准"),
    "mathematics": ("theorem", "lemma", "proposition", "definition", "equation", "proof", "定理", "引理", "命题", "证明", "公式"),
    "experiment": ("numerical", "empirical", "data", "result", "dataset", "backtest", "experiment", "数值", "实验", "数据", "结果"),
    "limitations": ("limitation", "conclusion", "future", "assumption", "however", "caveat", "局限", "假设", "结论"),
    "reproduction": ("implementation", "parameter", "code", "algorithm", "experiment", "data"),
    "application": ("application", "practical", "case study", "deployment", "portfolio", "应用"),
    "discussion": ("discussion", "result", "implication", "comparison", "conclusion"),
}
SECTION_QUESTIONS = {
    "orientation": "本材料解决什么问题，适合本周哪个学习目标？",
    "prerequisites": "读懂本文必须先掌握哪些概念和术语？",
    "problem": "研究对象、输入、目标、约束和评价问题分别是什么？",
    "method": "方法如何从输入到输出，关键步骤和假设是什么？",
    "mathematics": "哪些定理、定义、方程或证明支撑核心方法？",
    "experiment": "数据、切分、基准、指标和结果分别说明了什么？",
    "limitations": "哪些假设、边界和失败情形限制了结论？",
    "reproduction": "怎样用可获得的材料复现一个最小基准或检查？",
    "application": "方法如何映射到实际研究任务，哪些条件必须保持？",
    "discussion": "如何比较本文贡献、证据强度、替代解释和后续问题？",
}
SECTION_TITLES = {
    "orientation": "学习定位", "prerequisites": "先修知识", "problem": "研究问题",
    "method": "研究方法", "mathematics": "数学基础", "experiment": "实验与结果",
    "limitations": "局限与边界", "reproduction": "复现路径", "application": "应用映射",
    "discussion": "讨论", "quiz": "练习与测验", "references": "参考文献",
}


def _batch_shape_example(section_ids):
    """Shape example for exactly the requested sections, with required blocks nested."""
    rows = []
    for sid in section_ids:
        row = {"id": sid, "title": SECTION_TITLES[sid], "body": ["正文说明"]}
        if sid == "mathematics":
            row["body"] = ["引出式(1)的说明", "引出式(2)的说明"]
            row["formulas"] = [
                {"expression": "x_t", "symbols": ["x_t：变量"], "interpretation": "式(1)含义",
                 "mathml": "<math><msub><mi>x</mi><mi>t</mi></msub></math>", "after_paragraph": 0},
                {"expression": "y_t", "symbols": ["y_t：变量"], "interpretation": "式(2)含义",
                 "mathml": "<math><msub><mi>y</mi><mi>t</mi></msub></math>", "after_paragraph": 1},
            ]
        elif sid == "method":
            row["body"] = ["引出式(1)的说明"]
            row["formulas"] = [
                {"expression": "z_t", "symbols": ["z_t：变量"], "interpretation": "式(1)含义",
                 "mathml": "<math><msub><mi>z</mi><mi>t</mi></msub></math>", "after_paragraph": 0},
            ]
        elif sid == "reproduction":
            row["code"] = {"source": "run_baseline()", "explanations": ["说明调用步骤"],
                           "execution_status": "not_run"}
        elif sid == "experiment":
            row["table"] = {"headers": ["指标"], "rows": [["原文指标"]]}
        rows.append(row)
    return json.dumps({"sections": rows, "teaching_examples": []}, ensure_ascii=False)


INTEGRATION_SHAPE_EXAMPLE = (
    '{"lesson":{"objectives":[],"prerequisites":[],"glossary":[],"quiz":{}},'
    '"score":{"relevance":0,"pedagogy":0,"method_evidence":0,'
    '"readability_transparency":0,"complementarity":0},'
    '"score_evidence":{"relevance":"依据","pedagogy":"依据",'
    '"method_evidence":"依据","readability_transparency":"依据",'
    '"complementarity":"依据"},"revisit":false,"revisit_reason":""}'
)


def _question_from_system_prompt(request, sid):
    """Extract the local section description; never ask a model to invent it."""
    prompt = str(request.get("system_prompt", "") or "")
    match = re.search(rf"(?ims)^\s*\d+\.\s*{re.escape(sid)}\b[^\n]*?(?:[:：]\s*|\n\s*)(.+?)(?=^\s*\d+\.\s*\w+\b|\Z)",
                      prompt)
    if match:
        description = re.sub(r"\s+", " ", match.group(1)).strip()
        if description:
            return "根据组Prompt，本节必须回答：" + description[:500]
    return SECTION_QUESTIONS[sid]
SCORING_MAXIMA = {"relevance": 30, "pedagogy": 25, "method_evidence": 20,
                  "readability_transparency": 15, "complementarity": 10}
SCORING_DEFINITIONS = {
    "relevance": "方向相关性：是否直接服务本周研究主题和工单。",
    "pedagogy": "教学价值：是否适合当前基础并能用清晰例子讲解。",
    "method_evidence": "方法与证据：方法、假设、对照和关键结论是否有依据。",
    "readability_transparency": "可读与透明：公式、数据、步骤和评价口径是否可定位。",
    "complementarity": "互补性：是否补足本批其他材料而不是重复。",
}


class ResponseTruncated(RuntimeError):
    """The model stopped because max_tokens was reached."""


class ConfigurationError(ValueError):
    """Adapter configuration is invalid and must not be retried as JSON."""


_LAST_CALL_META = {}
_THINKING_WARNING_EMITTED = False


def strip_code_fences(content):
    text = str(content or "").strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text,
                         flags=re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else text


def parse_json_response(content):
    return json.loads(strip_code_fences(content))


def _json_hash(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


_REFERENCE_HEADING = re.compile(
    r"\s*(?:(?:\d+|[IVXLCDM]+)\.?\s*)?"
    r"(?:references(?:\s+and\s+notes)?|bibliography|works\s+cited|参考文献)"
    r"(?:\s*\[\d+\])?\s*:?\s*", re.IGNORECASE)
_REFERENCE_LABEL = re.compile(
    r"^(?:\[\d+\]|\d+\.\s+|\[[A-Za-z][^\]]{1,60}\d{4}[a-z]?\]|"
    r"\[[A-Za-z][A-Za-z0-9+&-]{1,14}\])")
_SURNAME_YEAR = re.compile(r"^[A-Z][A-Za-z'`-]+(?:\s+et al\.)?\s*\(\d{4}[a-z]?\)")
_COMMA_AUTHOR = re.compile(r"^[A-Z][A-Za-z'`-]+,\s*[A-Z](?:\.|\s)")
_CJK_AUTHOR = re.compile(r"^[\u3400-\u9fff]{1,12}[，、。,.]")
_YEAR = re.compile(r"\b\d{4}[a-z]?\b")
_POST_REFERENCES = re.compile(
    r"(?:(?:\d+|[IVXLCDM]+)\.?\s+)?"
    r"(?:acknowledg(?:e)?ments?|appendi(?:x|ces)(?:\s+[a-z0-9])?|"
    r"funding(?: information| statement)?|declarations?|declaration of(?: [\w -]+)?|"
    r"supplementary(?: materials?| information| data)?|(?:author )?biograph(?:y|ies)|"
    r"about the authors|data availability(?: statement)?|conflicts? of interest|"
    r"author contributions|the authors? want to thank\b.*)[:.]?", re.IGNORECASE)
MAX_REFERENCE_ENTRIES = 300
MAX_REFERENCE_CHARS = 1500


def _reference_heading(line):
    return bool(_REFERENCE_HEADING.fullmatch(str(line or "")))


def _citation_start(line, following=""):
    return bool(_REFERENCE_LABEL.match(line) or _SURNAME_YEAR.match(line) or _CJK_AUTHOR.match(line)
                or (_COMMA_AUTHOR.match(line) and (_YEAR.search(line) or _YEAR.search(following))))


def _citation_text(line):
    """Include journal/year continuations when checking the text near a heading."""
    return bool(_citation_start(line) or _COMMA_AUTHOR.match(line)
                or (_YEAR.search(line) and re.search(r"[,，(（]", line)))


def _reference_location(page_texts):
    """Find the first heading with citation evidence before the next heading.

    A contents page can name the bibliography. Conversely, a running header
    can repeat its title on every page of the actual list.
    """
    pending = None
    for page, text in enumerate(page_texts):
        contents = False
        for pos, raw in enumerate(str(text or "").splitlines()):
            line = raw.strip()
            if line.casefold() in ("contents", "table of contents", "目录"):
                contents = True
                pending = None
            if _reference_heading(line):
                pending = None if contents else (page, pos)
            elif pending is not None and line:
                if _citation_text(line):
                    return pending
                # Ignore page numbers and figure ticks, but do not search
                # arbitrary running prose for a later year or inline citation.
                if any(ch.isalpha() for ch in line):
                    pending = None
    return None


def _reference_start(page_texts):
    location = _reference_location(page_texts)
    return location[0] if location is not None else None


def _reference_source_lines(page_texts):
    """Return uncapped (kept lines, discarded lines, post-bibliography marker)."""
    location = _reference_location(page_texts)
    if location is None:
        return [], [], None
    start, heading = location
    lines = []
    for index in range(start, len(page_texts)):
        raw = str(page_texts[index] or "").splitlines()
        if index == start:
            raw = raw[heading + 1:]
        lines.extend((index + 1, line.strip()) for line in raw if line.strip())

    kept = []
    dropped = []
    for pos, (page, line) in enumerate(lines):
        next_page, following = lines[pos + 1] if pos + 1 < len(lines) else (None, "")
        if _reference_heading(line):
            dropped.append((page, line, "heading"))
            continue
        if next_page != page and re.fullmatch(r"\d{1,4}", line):
            number = int(line)
            if number == page or not 1800 <= number <= 2100:
                dropped.append((page, line, "page furniture"))
                continue
        if (len(line) <= 96 and _POST_REFERENCES.fullmatch(line)
                and not _citation_text(following)):
            dropped.append((page, line, "post-reference boundary"))
            return kept, dropped, (page, line)
        if not kept and not _REFERENCE_LABEL.match(line):
            compact = "".join(line.split())
            if sum(ch.isalpha() for ch in compact) / len(compact) < 0.3:
                dropped.append((page, line, "pre-entry figure/formula noise"))
                continue
        kept.append((page, line))
    return kept, dropped, None


def _usable_pages(page_texts):
    ref = _reference_start(page_texts)
    return list(range(len(page_texts) if ref is None else ref))


def _clip(text, limit):
    text = str(text or "")
    if len(text) <= limit:
        return text
    cut = text[:limit]
    boundary = max(cut.rfind("\n\n"), cut.rfind("\n"), cut.rfind("。"))
    return cut[:boundary if boundary > limit // 2 else limit]


def _evidence_pages(request):
    return {entry.get("page") for entry in _evidence_entries(request)
            if isinstance(entry, dict) and isinstance(entry.get("page"), int)}


def _page_block(page_texts, page_numbers, limit=MAX_BATCH_PROMPT_CHARS,
                evidence_pages=(), section_ids=(), clip_pages=True,
                return_dropped=False, prioritize=True, report_dropped=True):
    """Pack whole page chunks by priority, reporting pages that do not fit."""
    chunks = []
    accepted = {}
    used = 0
    unique = sorted({int(page) for page in page_numbers
                     if isinstance(page, int) and 1 <= page <= len(page_texts)})
    if prioritize:
        ranked = sorted(unique, key=lambda page: (
            0 if page in set(evidence_pages) else 1,
            -sum(_page_keyword_score(page_texts[page - 1], SECTION_KEYWORDS[sid])
                 for sid in section_ids), page))
    else:
        ranked = unique
    dropped = []
    for page_number in ranked:
        index = int(page_number) - 1
        label = f"[PAGE {page_number}]\n"
        body = _clip(page_texts[index], MAX_PAGE_CHARS) if clip_pages else str(page_texts[index] or "")
        if not body:
            continue
        chunk = label + body
        needed = len(chunk) + (1 if chunks else 0)
        if used + needed <= limit:
            chunks.append(page_number)
            accepted[page_number] = chunk
            used += needed
        else:
            dropped.append(page_number)
    if dropped and report_dropped:
        print(f"[author] dropped pages from batch prompt: {dropped}", file=sys.stderr, flush=True)
    result = "\n".join(accepted[page] for page in sorted(accepted))
    return (result, dropped) if return_dropped else result


def _extract_headings(page_texts):
    headings = []
    named = re.compile(r"^(abstract|introduction|background|related work|method(?:ology)?|"
                       r"experiment(?:s)?|results?|discussion|conclusions?|limitations?|"
                       r"references|bibliography|appendix(?:es)?)\s*:?\s*$", re.I)
    numbered = re.compile(r"^(?:\d+(?:\.\d+)*[.)]?|[IVXLCDM]+[.)])\s+\S+")
    for index in _usable_pages(page_texts):
        for raw in str(page_texts[index] or "").splitlines():
            line = raw.strip()
            if not line or len(line) > 120:
                continue
            if numbered.match(line) or named.match(line):
                headings.append({"page": index + 1, "title": line})
    return headings


def _heading_ranges(page_texts):
    usable = [n + 1 for n in _usable_pages(page_texts)]
    if not usable:
        return []
    headings = _extract_headings(page_texts)
    ranges = []
    for index, heading in enumerate(headings):
        start = heading["page"]
        end = headings[index + 1]["page"] - 1 if index + 1 < len(headings) else usable[-1]
        if start <= end:
            ranges.append({"start": start, "end": end, "title": heading["title"]})
    return ranges


def _page_keyword_score(text, keywords):
    text = str(text or "")
    lower = text.lower()
    distinctive = {"theorem", "lemma", "proposition", "proof", "numerical",
                   "empirical", "backtest", "limitation"}
    score = 0
    for keyword in keywords:
        weight = 3 if keyword.lower() in distinctive else 1
        if re.search(r"[\u4e00-\u9fff]", keyword):
            score += text.count(keyword) * weight
        else:
            score += len(re.findall(rf"(?<![A-Za-z0-9]){re.escape(keyword.lower())}(?![A-Za-z0-9])",
                                    lower)) * weight
    return score


def _evidence_entries(request):
    return ((request.get("candidate") or {}).get("verification") or {}).get("source_evidence", []) or []


def deterministic_page_plan(request):
    """Plan page windows without asking a model to inspect only the first pages."""
    pages = request.get("page_texts", [])
    usable = [n + 1 for n in _usable_pages(pages)]
    ranges = _heading_ranges(pages)
    plan = {}
    for sid_index, sid in enumerate(MODEL_SECTION_IDS):
        keywords = SECTION_KEYWORDS[sid]
        if ranges:
            range_scores = []
            for row in ranges:
                score = sum(_page_keyword_score(pages[p - 1], keywords)
                            for p in range(row["start"], row["end"] + 1))
                score += _page_keyword_score(row["title"], keywords) * 2
                range_scores.append((score, row))
            chosen_range = max(range_scores, key=lambda item: item[0])[1] if range_scores else None
            pool = ([p for p in usable if chosen_range and chosen_range["start"] <= p <= chosen_range["end"]]
                    if chosen_range else [])
            if not pool:
                pool = usable
            # In fallback mode retain the complete heading range, not a few
            # individually high-scoring pages.  build_batch_prompt decides
            # whether this fallback is needed after accounting for its preamble.
            selected = pool
        else:
            # With no headings there is no safe semantic range; keep a
            # deterministic proportional window for the size-limited fallback.
            start = int(len(usable) * sid_index / len(MODEL_SECTION_IDS))
            end = max(start + 2, int(len(usable) * (sid_index + 1) / len(MODEL_SECTION_IDS)))
            selected = usable[start:min(end, len(usable))] or usable
        plan[sid] = {"pages": sorted(selected or usable[:2]),
                     "question": _question_from_system_prompt(request, sid)}

    # Evidence pages are authoritative. Match the page's own text, not the
    # usually short/Chinese claim, then add the page and its successor to the
    # two strongest matching sections.
    for entry in _evidence_entries(request):
        page = entry.get("page") if isinstance(entry, dict) else None
        if not isinstance(page, int) or not 1 <= page <= len(pages):
            continue
        ranked = sorted(
            ((_page_keyword_score(pages[page - 1], SECTION_KEYWORDS[sid]), sid)
             for sid in MODEL_SECTION_IDS),
            key=lambda item: (-item[0], item[1]))
        matching = [sid for score, sid in ranked if score > 0][:2] or ["method"]
        for sid in matching or ["method"]:
            plan[sid]["pages"] = sorted(set(plan[sid]["pages"] + [page, page + 1]))
    return plan


def _outline_map(outline, required):
    """Compatibility wrapper for the deterministic plan shape."""
    if not isinstance(outline, dict):
        raise ValueError("page plan必须是对象")
    missing = [sid for sid in required if sid not in outline]
    if missing:
        raise ValueError("page plan缺少section：" + ",".join(missing))
    return outline


def _validate_teaching_examples(examples):
    if examples is None:
        return []
    if not isinstance(examples, list):
        raise ValueError("teaching_examples必须是数组")
    for example in examples:
        if (not isinstance(example, dict) or example.get("label") != "教学示意"
                or not isinstance(example.get("text"), str) or not example["text"].strip()
                or example.get("is_paper_result") is not False):
            raise ValueError("teaching_examples必须使用教学示意结构")
    return examples


MAX_FORMULA_BLOCKS = 4


def _validate_formula_block(formula, label, body_len):
    """One model-facing formula block; formulas[i] uses exactly the formula rules."""
    if not isinstance(formula, dict) or "formula_status" in formula:
        raise ValueError(f"{label}不得返回formula_status，且必须是对象")
    if not isinstance(formula.get("expression"), str) or not formula["expression"].strip():
        raise ValueError(f"{label}.expression不能为空")
    symbols = formula.get("symbols")
    if not isinstance(symbols, list) or not all(isinstance(x, str) and x.strip() for x in symbols):
        raise ValueError(f"{label}.symbols必须是字符串数组")
    if not isinstance(formula.get("interpretation"), str) or not formula["interpretation"].strip():
        raise ValueError(f"{label}.interpretation不能为空")
    if not isinstance(formula.get("mathml"), str) or not formula["mathml"].strip():
        raise ValueError(f"{label}.mathml必须是非空字符串")
    if "after_paragraph" in formula:
        anchor = formula["after_paragraph"]
        if isinstance(anchor, bool) or not isinstance(anchor, int) or not 0 <= anchor < body_len:
            raise ValueError(f"{label}.after_paragraph必须是0至{body_len - 1}之间的整数（body段落下标）")


def _validate_optional_blocks(section):
    """Validate the model-facing optional section blocks before caching."""
    if not isinstance(section, dict):
        raise ValueError("section必须是对象")
    body = section.get("body")
    body_len = len(body) if isinstance(body, list) else 0
    formula = section.get("formula")
    if formula is not None:
        _validate_formula_block(formula, "formula", body_len)
    formulas = section.get("formulas")
    if formulas is not None:
        if not isinstance(formulas, list) or not 1 <= len(formulas) <= MAX_FORMULA_BLOCKS:
            raise ValueError(f"formulas必须是1至{MAX_FORMULA_BLOCKS}个公式块的数组")
        for index, block in enumerate(formulas):
            _validate_formula_block(block, f"formulas[{index}]", body_len)
    table = section.get("table")
    if table is not None:
        if not isinstance(table, dict):
            raise ValueError("table必须是对象")
        headers, rows = table.get("headers"), table.get("rows")
        if (not isinstance(headers, list) or not headers or
                not all(isinstance(x, str) and x.strip() for x in headers)):
            raise ValueError("table.headers必须是非空字符串数组")
        if not isinstance(rows, list) or not all(
                isinstance(row, list) and len(row) == len(headers) and
                all(isinstance(cell, str) for cell in row) for row in rows):
            raise ValueError("table.rows必须与headers等长")
    code = section.get("code")
    if code is not None:
        if not isinstance(code, dict):
            raise ValueError("code必须是对象")
        if not isinstance(code.get("source"), str) or not code["source"].strip():
            raise ValueError("code.source不能为空")
        if (not isinstance(code.get("explanations"), list) or
                not all(isinstance(x, str) and x.strip() for x in code["explanations"])):
            raise ValueError("code.explanations必须是字符串数组")
        if code.get("execution_status") not in ("verified", "not_run"):
            raise ValueError("code.execution_status必须为verified或not_run")


TEACHING_MARKER = "【教学示意】"


def _validate_required_section_blocks(section):
    sid = section.get("id")
    body = section.get("body") or []
    # The number audit exempts only paragraphs that START with the marker, so a
    # mid-paragraph illustration would be audited as paper text (and is unclear
    # to readers); section-level teaching_examples are never rendered.
    for index, paragraph in enumerate(body):
        text = str(paragraph)
        if TEACHING_MARKER in text and not text.lstrip().startswith(TEACHING_MARKER):
            raise ValueError(f"section={sid} field=body[{index}]：{TEACHING_MARKER}只能作为独立示意段落的开头；"
                             f"若只是说明标注规则，请删除这句话，正文不要出现{TEACHING_MARKER}字样")
    if "teaching_examples" in section:
        raise ValueError(f"section={sid} field=teaching_examples：教学示例请写成以{TEACHING_MARKER}开头的独立段落，"
                         "不要使用teaching_examples字段")
    if sid == "mathematics" and section.get("formula") is None and not section.get("formulas"):
        if not body or not str(body[0]).lstrip().startswith("本项不适用："):
            raise ValueError("section=mathematics field=formula：必须提供formula或非空formulas公式块，或首段以本项不适用：开头说明无公式")
    elif sid == "reproduction":
        code = section.get("code")
        if not isinstance(code, dict):
            raise ValueError("section=reproduction field=code：必须恰好提供一个code块")
        if code.get("execution_status") != "not_run":
            raise ValueError("section=reproduction field=code.execution_status：必须为not_run")
        source = str(code.get("source", ""))
        if source and any(source in paragraph for paragraph in body):
            raise ValueError("section=reproduction field=body：代码不得粘贴进正文段落")
    elif sid == "experiment" and section.get("table") is None:
        if not body or not str(body[0]).lstrip().startswith("本项不适用："):
            raise ValueError("section=experiment field=table：论文报告实验数据时必须提供headers/rows表格块；无实验须首段说明本项不适用：")


def _normalise_batch(response, requested):
    if not isinstance(response, dict) or not isinstance(response.get("sections"), list):
        return response
    response = dict(response)
    rows = []
    for row in response["sections"]:
        if isinstance(row, dict):
            row = dict(row)
            if not row.get("id"):
                for alias in ("section", "section_id", "name"):
                    if row.get(alias):
                        row["id"] = row[alias]
                        break
            if not row.get("title") and row.get("id") in SECTION_TITLES:
                row["title"] = SECTION_TITLES[row["id"]]
            body = row.get("body")
            if body is None:
                for alias in ("paragraphs", "content", "text"):
                    if alias in row:
                        body = row[alias]
                        break
            if isinstance(body, str):
                body = [body]
            if isinstance(body, list):
                paragraphs = [text.strip() for text in body
                              if isinstance(text, str) and text.strip()]
                if len(paragraphs) > 8:
                    paragraphs = paragraphs[:7] + ["\n\n".join(paragraphs[7:])]
                row["body"] = paragraphs
            if "teaching_examples" in row:
                # Section-level examples are never rendered; drop them rather
                # than fail the batch.  Batch/lesson-level examples are kept.
                row.pop("teaching_examples")
                print(f"[author] dropped section-level teaching_examples id={row.get('id')}",
                      file=sys.stderr, flush=True)
        rows.append(row)
    requested = list(requested)
    ids = [row.get("id") for row in rows if isinstance(row, dict)]
    extras = sorted({sid for sid in ids if sid not in requested})
    if extras and all(sid in ids for sid in requested):
        print(f"[author] dropped unrequested sections: {extras}", file=sys.stderr, flush=True)
        by_id = {row.get("id"): row for row in rows if isinstance(row, dict)}
        rows = [by_id[sid] for sid in requested]
    response["sections"] = rows
    return response


def _validate_batch(response, requested):
    response = _normalise_batch(response, requested)
    if not isinstance(response, dict) or not isinstance(response.get("sections"), list):
        raise ValueError("batch必须包含sections数组")
    rows = response["sections"]
    ids = [row.get("id") for row in rows if isinstance(row, dict)]
    if ids != list(requested) or len(rows) != len(requested):
        keys = sorted(rows[0].keys()) if rows and isinstance(rows[0], dict) else []
        raise ValueError(f"section ids不匹配：expected={list(requested)} received={ids}; "
                         f"first_item_keys={keys}")
    for row in rows:
        sid = row.get("id") if isinstance(row, dict) else "?"
        if not isinstance(row.get("body"), list) or not row["body"] or not all(
                isinstance(text, str) and text.strip() for text in row["body"]):
            keys = sorted(row.keys()) if isinstance(row, dict) else []
            raise ValueError(f"section={sid} field=body：必须是非空字符串数组；"
                             f"expected_ids={list(requested)} received_ids={ids}; "
                             f"first_item_keys={keys}")
        _validate_optional_blocks(row)
        _validate_required_section_blocks(row)
    _validate_teaching_examples(response.get("teaching_examples"))
    return response


def _lesson_context(request):
    """Use the prepared curriculum first, retaining older flat request formats."""
    plan = request.get("plan") or {}
    curriculum = plan.get("curriculum") or {}
    topic = curriculum.get("topic") or plan.get("theme") or plan.get("topic")
    goals = (curriculum.get("learning_goals") or plan.get("learning_goals")
             or plan.get("learning_goal"))
    if isinstance(goals, str):
        goals = [goals]
    week = request.get("week") or plan.get("week")
    batch = request.get("batch") or plan.get("batch")

    def valid_text(value):
        return isinstance(value, str) and value.strip().lower() not in ("", "unknown")

    if not valid_text(topic):
        raise ValueError("missing or invalid plan.curriculum.topic")
    if not isinstance(goals, list) or not goals or not all(map(valid_text, goals)):
        raise ValueError("missing or invalid plan.curriculum.learning_goals")
    if not str(week).isdigit() or int(week) < 1:
        raise ValueError("missing or invalid week")
    if not valid_text(batch):
        raise ValueError("missing or invalid batch")
    group = (plan.get("group_name") or request.get("group_name")
             or request.get("group_id") or plan.get("group_id") or "未指定")
    return (f"研究组：{group}；第{week}周；批次{batch}；"
            f"本周主题：{topic}；learning_goals：{json.dumps(goals, ensure_ascii=False)}")


def _candidate_role(candidate):
    """Require an explicit role for both authoring prompts.

    >>> paper = {"paper_id": "arxiv:2401.00001"}
    >>> _candidate_role(paper)
    Traceback (most recent call last):
        ...
    ValueError: missing candidate.role (paper_id=arxiv:2401.00001)
    >>> _candidate_role(dict(paper, role="core"))
    'core'
    """
    role = candidate.get("role")
    if not isinstance(role, str) or not role.strip():
        raise ValueError(f"missing candidate.role (paper_id={candidate.get('paper_id') or '<missing>'})")
    return role


def build_batch_prompt(request, plan, section_ids, page_texts, stage="batch"):
    by_id = _outline_map(plan, MODEL_SECTION_IDS)
    page_numbers = []
    questions = []
    for sid in section_ids:
        row = by_id[sid]
        pages = row.get("pages", [])
        if not isinstance(pages, list):
            raise ValueError(f"outline页码格式错误：{sid}")
        page_numbers.extend(p for p in pages if isinstance(p, int))
        questions.append(f"{sid}: {row.get('question', '')}")
    usable = set(n + 1 for n in _usable_pages(page_texts))
    page_numbers = sorted({n for n in page_numbers if n in usable})
    section_text = "\n".join(questions)
    schema = ((request.get("output_schema") or {}).get("$defs") or {}).get("section") or {}
    properties = schema.get("properties") or {}
    shapes = {key: properties.get(key, {}) for key in ("formula", "table", "code")}
    if not all(shapes.values()):
        shapes = {
            "formula": {"required": ["expression", "symbols", "interpretation", "mathml"],
                        "properties": {"expression": "string", "symbols": ["string"],
                                       "interpretation": "string", "mathml": "string"}},
            "table": {"required": ["headers", "rows"], "properties":
                      {"headers": ["string"], "rows": [["string"]]}},
            "code": {"required": ["source", "explanations", "execution_status"],
                     "properties": {"source": "string", "explanations": ["string"],
                                    "execution_status": ["verified", "not_run"]}},
        }
    else:
        shapes = json.loads(json.dumps(shapes, ensure_ascii=False))
        formula_schema = shapes["formula"]
        formula_schema["required"] = [x for x in formula_schema.get("required", [])
                                       if x != "formula_status"]
        formula_schema.get("properties", {}).pop("formula_status", None)
        formula_schema.setdefault("properties", {}).setdefault(
            "symbols", {"type": "array", "items": {"type": "string"}})
    # formulas is derived from the (stripped) formula shape so a request
    # prepared before formulas existed still teaches the field.
    block_shape = json.loads(json.dumps(shapes["formula"], ensure_ascii=False))
    block_shape.setdefault("properties", {})["after_paragraph"] = {
        "type": "integer", "minimum": 0, "description": "可选；body段落下标，须小于body长度"}
    shapes = {"formula": shapes["formula"],
              "formulas": {"type": "array", "minItems": 1, "maxItems": MAX_FORMULA_BLOCKS,
                           "items": block_shape},
              "table": shapes["table"], "code": shapes["code"]}
    schema_text = json.dumps(shapes, ensure_ascii=False, sort_keys=True)
    anchors = []
    for entry in _evidence_entries(request):
        if isinstance(entry, dict) and entry.get("page") and entry.get("quoted_span"):
            anchors.append(f"已核验原文片段：p.{entry['page']}: {entry['quoted_span']}")
    anchor_text = ("\n已核验证据锚点（这些片段已经过代码核验）：\n" +
                   "\n".join(anchors) + "\n") if anchors else ""
    candidate = request.get("candidate") or {}
    role = _candidate_role(candidate)
    role_label = "核心精读" if role == "core" else "辅助阅读" if role == "supplement" else role
    role_budget = "3000-6000" if role == "core" else "1500-3000" if role == "supplement" else "按角色配置"
    section_budget = "300-600" if role == "core" else "120-300" if role == "supplement" else "按角色配置"
    preamble = (
        "你是PaperBot教学作者。只为指定的section返回JSON，不要返回source_evidence、论文标题、作者或URL。"
        f"材料角色：{role_label}（{role}）；{_lesson_context(request)}。"
        f"十个正文section的中文字符目标：{role_budget}；每节约{section_budget}字；每个section建议6段以内；"
        "绝不能把supplement称为核心论文。"
        "正文必须用中文；数字与术语逐字保持；公式放入formulas块。"
        "非论文数字或例子只能放入teaching_examples，且必须是"
        '{"label":"教学示意","text":"...","is_paper_result":false}。'
        "不要发明公式；只有页面文字中出现的公式才可写入公式块（expression、symbols和简单MathML）。"
        "块与body同级，按下文分节要求填写（symbols是非空字符串数组，不能返回formula_status；"
        "reproduction的code.execution_status只能为not_run）：" + schema_text + "。"
        "数学节必须有formulas（或单个formula；每块含expression、symbols字符串数组、interpretation、mathml），若论文无公式则首段以本项不适用：开头并说明原因；"
        "公式只能写在公式块中（formulas，数学节也可用formula），不得以压平文本写进body段落；正文用式(n)引用（n为本节公式块的顺序编号），并用文字解释；"
        "每个body段落约150字以内，且最多引用一个公式；"
        "逐个符号的解释写进该公式块的symbols，不要在body段落中重复；"
        "用after_paragraph（从0开始的body段落下标）把每个公式块放在引出它的段落之后；每节最多4个公式块；"
        "method和mathematics的关键公式必须使用公式块，其他节仅当否则需要在正文写公式时才使用；"
        "expression用LaTeX书写并保留正确下标（θ_t，不写θt），mathml须与expression一致；"
        "reproduction节必须恰好有一个code（source、explanations字符串数组、execution_status=not_run），不得把代码粘贴进正文；"
        "experiment节在论文报告数据或结果时必须有table（headers、rows），总结数据、指标和结果。"
        "body必须是非空字符串段落数组；不要写quiz或references，二者由代码生成。"
        "所有论文事实必须来自下列页面；已核验证据锚点可作为可靠定位，但仍要结合页面上下文。"
        "模型计算或自行编造的任何数字、 worked example、示例参数、中间值和quiz计算，"
        "只能放在以【教学示意】开头的段落（单独成段，且必须位于段首）或顶层teaching_examples中；未标注数字必须来自论文页面并保持原文形式。"
        "section对象内不得包含teaching_examples字段。"
        "正文不要提及或解释【教学示意】标记本身；只有真正的教学示意段落才以它开头。"
        "每个section必须严格使用key为id（值只能是本批请求的section id），不能写section；"
        "body必须是段落字符串数组，每个section建议6段以内。仅示范结构，不照抄内容：" + _batch_shape_example(section_ids) + "。"
        "输出格式：{\"sections\":[...],\"teaching_examples\":[]}。\n"
        "本批section及问题：\n" + section_text + "\n"
        + anchor_text + "只读页面：\n"
    )
    page_budget = max(0, MAX_BATCH_PROMPT_CHARS - len(preamble))
    usable_pages = [n + 1 for n in _usable_pages(page_texts)]
    whole_text, whole_dropped = _page_block(
        page_texts, usable_pages, page_budget, clip_pages=False,
        return_dropped=True, prioritize=False, report_dropped=False)
    if not whole_dropped:
        mode = "whole-paper"
        selected_pages = usable_pages
        page_text = whole_text
    else:
        mode = "fallback"
        selected_pages = sorted({page for page in page_numbers if page in set(usable_pages)} |
                                {page for page in _evidence_pages(request) if page in set(usable_pages)})
        page_text, dropped = _page_block(
            page_texts, selected_pages, page_budget,
            evidence_pages=_evidence_pages(request), section_ids=section_ids,
            return_dropped=True, prioritize=True)
        if dropped:
            print(f"[author] dropped pages from fallback prompt: {dropped}",
                  file=sys.stderr, flush=True)
    prompt = preamble + page_text
    print(f"[author] batch stage={stage} mode={mode} pages={selected_pages} "
          f"prompt_chars={len(prompt)}", file=sys.stderr, flush=True)
    return prompt


def _scoring_config(request):
    weights = ((request.get("scoring") or {}).get("weights") or {})
    if set(weights) != set(SCORING_MAXIMA):
        raise ValueError("scoring.weights必须恰好包含五个指定维度")
    if any(isinstance(weights[key], bool) or not isinstance(weights[key], (int, float)) or
           weights[key] != SCORING_MAXIMA[key] for key in SCORING_MAXIMA):
        raise ValueError("scoring.weights必须为30/25/20/15/10")
    return weights


def build_integration_prompt(request, outline, batches):
    weights = _scoring_config(request)
    required = MODEL_SECTION_IDS
    digest_rows = []
    for batch in batches:
        for section in batch.get("sections", []) if isinstance(batch, dict) else []:
            body = section.get("body", []) if isinstance(section, dict) else []
            digest_rows.append({"id": section.get("id"), "title": section.get("title", ""),
                                "body": " ".join(str(x) for x in body)[:300]})
    batch_text = json.dumps(digest_rows, ensure_ascii=False)
    plan_text = json.dumps(request.get("plan", {}), ensure_ascii=False)
    candidate = request.get("candidate") or {}
    role = _candidate_role(candidate)
    role_label = "核心精读" if role == "core" else "辅助阅读" if role == "supplement" else role
    prompt_context = (
        f"材料角色：{role_label}（{role}）；{_lesson_context(request)}；"
        f"十个正文section的中文字符目标：{'3000-6000' if role == 'core' else '1500-3000' if role == 'supplement' else '按角色配置'}；"
        "绝不能把supplement称为核心论文。\n"
        "研究组prompt摘要：\n" + _clip(request.get("system_prompt", ""), 2_500) +
        "\n本周计划：\n" + _clip(plan_text, 2_500) + "\n"
    )
    prompt = (
        "你是PaperBot整合作者。只返回JSON，字段必须为lesson、score、score_evidence、revisit、revisit_reason。"
        "这五个顶层key全部必需，不能省略；score和score_evidence必须各包含五个指定维度，"
        "revisit必须是boolean。准确的顶层JSON形状示例：" + INTEGRATION_SHAPE_EXAMPLE + "。"
        "不要返回source_evidence、标题、作者、paper_id或URL；这些字段由代码复制。"
        "用中文生成非空objectives、prerequisites、至少3项双语glossary（每项必须有en、zh、explanation）和quiz；"
        "不要生成sections，十个正文sections由三个批次按顺序组装；quiz和references由代码生成。"
        "quiz至少6题：每题带type，至少3题type=concept、2题type=reasoning、1题type=practice。"
        "保持论文数字、符号和技术术语原样；非论文数字或例子只能使用教学示意结构。"
        "模型计算或自行编造的worked example、示例参数、中间值和quiz计算，必须放在以【教学示意】开头的段落或teaching_examples中；"
        "未标注数字必须来自论文页面并保持原文形式。"
        "五个评分维度必须都有具体中文证据字符串。\n"
        "评分weights及定义如下（分数必须在对应范围内，证据必须是具体中文句子）：\n" +
        json.dumps({key: {"maximum": weights[key], "definition": SCORING_DEFINITIONS[key]}
                    for key in SCORING_MAXIMA}, ensure_ascii=False) + "\n"
        + prompt_context +
        "required sections：" + ",".join(required) + "\n"
        "前序section摘要（每个section仅含id、标题和前300字符）：\n" + batch_text
    )
    if len(prompt) > MAX_INTEGRATION_PROMPT_CHARS:
        raise ValueError("integration digest exceeds its character cap")
    return prompt


def _error_text(exc):
    parts = [str(exc)]
    response = getattr(exc, "response", None)
    if response is not None:
        parts.extend([str(getattr(response, "text", "") or "")])
        try:
            parts.append(json.dumps(response.json(), ensure_ascii=False))
        except Exception:
            pass
    return " ".join(part for part in parts if part)


def call_json(prompt, http_client=requests, api_key=None, model=None,
              base_url=None, max_tokens=None):
    key = api_key if api_key is not None else os.environ.get("DS_API_KEY")
    if not key:
        raise RuntimeError("DS_API_KEY is missing")
    model = model or os.environ.get("DS_MODEL", DEFAULT_MODEL)
    base_url = (base_url or os.environ.get("DS_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
    try:
        max_tokens = int(os.environ.get("DS_MAX_TOKENS", "8000"))
    except ValueError as exc:
        raise ConfigurationError("DS_MAX_TOKENS must be an integer") from exc
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Return JSON only. Follow the requested schema exactly."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    thinking_enabled = os.environ.get("DS_THINKING", "disabled").lower() == "enabled"
    if not thinking_enabled:
        payload["thinking"] = {"type": "disabled"}
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    try:
        response = http_client.post(base_url + "/chat/completions",
                                    headers=headers, json=payload, timeout=180)
        response.raise_for_status()
    except Exception as exc:
        if (not thinking_enabled and _http_status(exc) == 400 and
                "thinking" in _error_text(exc).lower()):
            print("[author] warning: API rejected thinking field; retrying without it",
                  file=sys.stderr, flush=True)
            payload.pop("thinking", None)
            response = http_client.post(base_url + "/chat/completions",
                                        headers=headers, json=payload, timeout=180)
            response.raise_for_status()
        else:
            raise
    payload_response = response.json()
    choice = payload_response["choices"][0]
    global _LAST_CALL_META
    _LAST_CALL_META = {
        "usage": payload_response.get("usage") or {},
        "raw": choice.get("message", {}).get("content", ""),
        "finish_reason": choice.get("finish_reason"),
        "reasoning_content": choice.get("message", {}).get("reasoning_content", ""),
    }
    global _THINKING_WARNING_EMITTED
    reasoning_content = _LAST_CALL_META["reasoning_content"]
    if reasoning_content and not _THINKING_WARNING_EMITTED:
        print("[author] warning: thinking appears to be ON "
              f"(reasoning_content present), length={len(reasoning_content)}",
              file=sys.stderr, flush=True)
        _THINKING_WARNING_EMITTED = True
    if choice.get("finish_reason") == "length":
        raise ResponseTruncated("DeepSeek author response truncated: finish_reason=length")
    return parse_json_response(choice["message"]["content"])


def _save_failed_response(stage, raw, error):
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    safe_stage = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(stage))
    path = BASE / ".cache" / "authoring_failed" / f"{stamp}_{safe_stage}.json"
    write_record(path, {"stage": stage, "error": error, "raw_response": raw})
    return path


def _json_error_detail(exc):
    position = getattr(exc, "pos", None)
    document = getattr(exc, "doc", "") or ""
    if position is None:
        return str(exc)
    start = max(0, position - 40)
    end = min(len(document), position + 41)
    context = document[start:end].replace("\n", "\\n")
    return f"{exc}; position={position}; context={context!r}"


def _http_status(exc):
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None) or getattr(exc, "status_code", None)


def _retry_after(exc):
    headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
    value = headers.get("Retry-After")
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _is_timeout(exc):
    timeout_types = tuple(x for x in (getattr(requests, "Timeout", None),
                                      TimeoutError) if isinstance(x, type))
    return isinstance(exc, timeout_types) or exc.__class__.__name__ in {
        "ReadTimeout", "ConnectTimeout", "Timeout"}


def _call_with_retry(prompt, http_client, api_key, model, base_url, validator=None,
                     stage="model", section_ids=()):
    last = None
    current_prompt = prompt
    for attempt in range(2):
        transient_attempt = 0
        while True:
            started = time.monotonic()
            print(f"[author] start stage={stage} attempt={attempt + 1} "
                  f"retry={transient_attempt} chars={len(current_prompt)}",
                  file=sys.stderr, flush=True)
            try:
                response = call_json(current_prompt, http_client, api_key, model, base_url)
                meta = dict(_LAST_CALL_META)
                usage = meta.get("usage") or {}
                details = usage.get("completion_tokens_details") or {}
                print(f"[author] done stage={stage} elapsed={time.monotonic() - started:.2f}s "
                      f"prompt_tokens={usage.get('prompt_tokens', '?')} completion_tokens={usage.get('completion_tokens', '?')} "
                      f"reasoning_tokens={details.get('reasoning_tokens', '?')}",
                      file=sys.stderr, flush=True)
                break
            except ResponseTruncated:
                usage = (_LAST_CALL_META or {}).get("usage") or {}
                details = usage.get("completion_tokens_details") or {}
                print(f"[author] done stage={stage} elapsed={time.monotonic() - started:.2f}s "
                      f"prompt_tokens={usage.get('prompt_tokens', '?')} completion_tokens={usage.get('completion_tokens', '?')} "
                      f"reasoning_tokens={details.get('reasoning_tokens', '?')} status=truncated",
                      file=sys.stderr, flush=True)
                raise
            except ConfigurationError as exc:
                print(f"[author] done stage={stage} status=configuration_error error={exc}",
                      file=sys.stderr, flush=True)
                raise
            except json.JSONDecodeError as exc:
                raw = (_LAST_CALL_META or {}).get("raw", "")
                reason = f"JSON parse error: {_json_error_detail(exc)}"
                print(f"[author] {stage} section={','.join(section_ids) or '-'} field=json "
                      f"{reason} raw={str(raw)[:600]}", file=sys.stderr, flush=True)
                _save_failed_response(stage, raw, reason)
                last = reason
                break
            except (TypeError, ValueError) as exc:
                raw = (_LAST_CALL_META or {}).get("raw", "")
                reason = f"JSON parse error: {exc}"
                print(f"[author] {stage} section={','.join(section_ids) or '-'} field=json "
                      f"{reason} raw={str(raw)[:600]}", file=sys.stderr, flush=True)
                _save_failed_response(stage, raw, reason)
                last = reason
                break
            except Exception as exc:
                status = _http_status(exc)
                transient = _is_timeout(exc) or status == 429 or (status is not None and status >= 500)
                if transient and transient_attempt < 3:
                    wait = _retry_after(exc)
                    if wait is None:
                        wait = (10, 30, 60)[transient_attempt]
                    print(f"[author] retry stage={stage} attempt={attempt + 1} "
                          f"after={wait:g}s status={status or 'timeout'}", file=sys.stderr, flush=True)
                    time.sleep(wait)
                    transient_attempt += 1
                    continue
                print(f"[author] done stage={stage} elapsed={time.monotonic() - started:.2f}s "
                      f"status=error error={exc}", file=sys.stderr, flush=True)
                raise
        if last is None:
            try:
                return validator(response) if validator else response
            except ValueError as exc:
                reason = f"failed validation: {exc}"
                raw = (_LAST_CALL_META or {}).get("raw", response)
                print(f"[author] {stage} section={','.join(section_ids) or '-'} field={exc} "
                      f"raw={str(raw)[:600]}", file=sys.stderr, flush=True)
                _save_failed_response(stage, raw, reason)
                last = reason
        if attempt == 0:
            example = (INTEGRATION_SHAPE_EXAMPLE if stage.startswith("integration")
                       else _batch_shape_example(section_ids))
            current_prompt = (prompt + "\n\n上一轮输出未通过校验。请只修正以下问题并重新返回完整JSON：\n" +
                              str(last) + "\n上一轮无效输出（最多2000字符）：\n" +
                              str((_LAST_CALL_META or {}).get("raw", ""))[:2000] +
                              "\n必须遵守此形状示例（仅示范结构，不照抄内容）：" + example)
            last = None
    raise ValueError(f"DeepSeek author {last}")


def _cache_path(cache_dir, request, batch_index, model, prompt_version=PROMPT_VERSION):
    key = _json_hash({"request": request, "batch_index": batch_index,
                      "model": model, "prompt_version": prompt_version})
    return Path(cache_dir) / f"{key}.json"


def _read_cache(path, validate=None):
    def decode(record):
        response = record["response"]
        if not isinstance(response, dict):
            raise ValueError("expected response object")
        if record.get("batch_index") != "integration" and not isinstance(response.get("sections"), list):
            raise ValueError("expected sections")
        return validate(response) if validate else response

    return read_record(path, decode)


def _write_cache(path, response, batch_index):
    write_record(path, {"batch_index": batch_index, "response": response})


def _batch_call(request, outline, section_ids, page_texts, http_client, api_key,
                model, base_url, cache_dir, batch_index, prompt_version=PROMPT_VERSION):
    path = _cache_path(cache_dir, request, batch_index, model, prompt_version)
    cached = _read_cache(path, lambda value: _validate_batch(value, section_ids))
    if cached is not None:
        return cached

    # Read each child once, even when the first child is missing or corrupt.
    singles = {}
    for sid in section_ids:
        index = f"{batch_index}.section-{sid}"
        child = _cache_path(cache_dir, request, index, model, prompt_version)
        single = _read_cache(child, lambda value, wanted=sid: _validate_batch(value, [wanted]))
        if single is not None:
            singles[sid] = single

    def merge_singles():
        return {"sections": [section for sid in section_ids for section in singles[sid]["sections"]],
                "teaching_examples": [example for sid in section_ids
                                      for example in (singles[sid].get("teaching_examples") or [])]}

    if len(singles) == len(section_ids):
        response = merge_singles()
        _write_cache(path, response, batch_index)
        return response

    prompt = build_batch_prompt(request, outline, section_ids, page_texts,
                                stage=f"batch-{batch_index}")
    try:
        response = _call_with_retry(prompt, http_client, api_key, model, base_url,
                                    validator=lambda value: _validate_batch(value, section_ids),
                                    stage=f"batch-{batch_index}", section_ids=section_ids)
    except ResponseTruncated:
        if len(section_ids) <= 1:
            raise
        middle = len(section_ids) // 2
        left = _batch_call(request, outline, section_ids[:middle], page_texts,
                           http_client, api_key, model, base_url, cache_dir,
                           f"{batch_index}.a", prompt_version)
        right = _batch_call(request, outline, section_ids[middle:], page_texts,
                            http_client, api_key, model, base_url, cache_dir,
                           f"{batch_index}.b", prompt_version)
        response = {"sections": (left.get("sections", []) if isinstance(left, dict) else []) +
                    (right.get("sections", []) if isinstance(right, dict) else []),
                    "teaching_examples": (left.get("teaching_examples", []) if isinstance(left, dict) else []) +
                    (right.get("teaching_examples", []) if isinstance(right, dict) else [])}
    except ValueError as batch_error:
        # A malformed whole-batch response should not lose valid sections.
        # Retry each requested section independently and cache each success.
        for sid in section_ids:
            if sid in singles:
                continue
            single_index = f"{batch_index}.section-{sid}"
            single_path = _cache_path(cache_dir, request, single_index, model, prompt_version)
            single_prompt = build_batch_prompt(request, outline, [sid], page_texts, stage=single_index)
            try:
                single = _call_with_retry(
                    single_prompt, http_client, api_key, model, base_url,
                    validator=lambda value, wanted=[sid]: _validate_batch(value, wanted),
                    stage=single_index, section_ids=[sid])
            except Exception as section_error:
                raise ValueError(
                    f"batch={batch_index}整批失败后，section={sid}单独重试失败：{section_error}; "
                    f"整批错误：{batch_error}") from section_error
            _write_cache(single_path, single, single_index)
            singles[sid] = single
        response = merge_singles()
    _write_cache(path, response, batch_index)
    return response


def _normalise_final(result):
    if not isinstance(result, dict):
        raise ValueError("integration response must be an object")
    required = ("lesson", "score", "score_evidence", "revisit", "revisit_reason")
    missing = [key for key in required if key not in result]
    if missing:
        raise ValueError("integration response missing: " + ",".join(missing))
    return {key: result[key] for key in required}


def _validate_integration(result, request=None):
    result = _normalise_final(result)
    lesson = result.get("lesson")
    if not isinstance(lesson, dict):
        raise ValueError("integration的lesson必须是对象")
    _validate_quiz_questions(_quiz_questions(lesson))
    if not isinstance(lesson.get("objectives"), list) or not lesson["objectives"] or not all(
            isinstance(x, str) and x.strip() for x in lesson["objectives"]):
        raise ValueError("integration的objectives不能为空")
    glossary = lesson.get("glossary")
    if (not isinstance(glossary, list) or len(glossary) < 3 or not all(
            isinstance(x, dict) and all(isinstance(x.get(k), str) and x[k].strip()
                                         for k in ("en", "zh", "explanation"))
            for x in glossary)):
        raise ValueError("integration的glossary至少需要3项en/zh/explanation")
    maxima = SCORING_MAXIMA
    weights = _scoring_config(request) if request is not None else maxima
    score = result.get("score")
    evidence = result.get("score_evidence")
    if not isinstance(score, dict) or set(score) != set(weights):
        raise ValueError("integration评分必须恰好包含五个维度")
    if not isinstance(evidence, dict):
        raise ValueError("integration缺少score_evidence")
    for key, maximum in maxima.items():
        if isinstance(score[key], bool) or not isinstance(score[key], (int, float)) or not 0 <= score[key] <= maximum:
            raise ValueError(f"integration评分超出范围：{key}")
        if (not isinstance(evidence.get(key), str) or not evidence[key].strip()
                or not re.search(r"[\u4e00-\u9fff]", evidence[key])):
            raise ValueError(f"integration缺少评分依据：{key}")
    return result


def _quiz_questions(lesson):
    quiz = lesson.get("quiz") if isinstance(lesson, dict) else None
    if isinstance(quiz, dict):
        return quiz.get("questions")
    if isinstance(quiz, list):
        return quiz
    if isinstance(lesson, dict) and "quiz_questions" in lesson:
        return lesson["quiz_questions"]
    if isinstance(lesson, dict) and isinstance(lesson.get("sections"), list):
        for section in lesson["sections"]:
            if isinstance(section, dict) and section.get("id") == "quiz":
                return section.get("questions")
    return None


def _validate_quiz_questions(questions):
    if not isinstance(questions, list) or len(questions) < 6:
        raise ValueError("quiz至少需要6道题")
    counts = {"concept": 0, "reasoning": 0, "practice": 0}
    for question in questions:
        if (not isinstance(question, dict) or not isinstance(question.get("question"), str)
                or not isinstance(question.get("answer"), str)
                or question.get("type") not in counts):
            raise ValueError("quiz题目必须包含question、answer和合法type")
        counts[question["type"]] += 1
    if counts["concept"] < 3 or counts["reasoning"] < 2 or counts["practice"] < 1:
        raise ValueError("quiz类型配额不足：至少3道concept、2道reasoning、1道practice")
    return questions


def _validate_final(result):
    result = _normalise_final(result)
    lesson = result.get("lesson")
    if not isinstance(lesson, dict) or not isinstance(lesson.get("sections"), list):
        raise ValueError("最终lesson必须包含12个sections")
    sections = lesson["sections"]
    if [section.get("id") for section in sections] != list(SECTION_IDS):
        raise ValueError("最终lesson.sections必须按规定顺序包含12个section")
    score = result.get("score")
    evidence = result.get("score_evidence")
    if not isinstance(score, dict) or set(score) != set({
            "relevance", "pedagogy", "method_evidence", "readability_transparency", "complementarity"}):
        raise ValueError("最终评分必须恰好包含五个评分维度")
    if not isinstance(evidence, dict):
        raise ValueError("最终评分必须包含score_evidence")
    maxima = {"relevance": 30, "pedagogy": 25, "method_evidence": 20,
              "readability_transparency": 15, "complementarity": 10}
    for key, maximum in maxima.items():
        value = score[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= maximum:
            raise ValueError(f"最终评分超出范围：{key}")
        if (not isinstance(evidence.get(key), str) or not evidence[key].strip()
                or not re.search(r"[\u4e00-\u9fff]", evidence[key])):
            raise ValueError(f"最终评分缺少依据：{key}")
    _validate_quiz_questions(_quiz_questions(lesson))
    if not isinstance(lesson.get("objectives"), list) or not lesson["objectives"]:
        raise ValueError("最终objectives不能为空")
    glossary = lesson.get("glossary")
    if not isinstance(glossary, list) or len(glossary) < 3 or not all(
            isinstance(x, dict) and all(isinstance(x.get(k), str) and x[k].strip()
                                         for k in ("en", "zh", "explanation")) for x in glossary):
        raise ValueError("最终glossary至少需要3项en/zh/explanation")
    _validate_teaching_examples(lesson.get("teaching_examples"))
    return result


def _reference_section(request, page_texts):
    candidate = request.get("candidate", {}) or {}
    title = candidate.get("title", "")
    authors = ", ".join(candidate.get("authors", []) or [])
    date = candidate.get("first_publication_date", "")
    source = candidate.get("source_url", "")
    own = "；".join(part for part in (title, authors, date, source) if part)
    body = [own or "已选论文"]
    lines, _dropped, _stop_marker = _reference_source_lines(page_texts)
    entries = []
    for pos, (page, line) in enumerate(lines):
        following = lines[pos + 1][1] if pos + 1 < len(lines) else ""
        if (not entries or _REFERENCE_LABEL.match(line)
                or (entries[-1].endswith((".", "。")) and _citation_start(line, following))):
            entries.append(f"（原文第{page}页）{line}")
        else:
            entries[-1] += " " + line

    # Limit only the published bibliography. Keep the source lines lossless
    # and exclude the selected paper's own metadata from the entry count.
    shown = entries[:MAX_REFERENCE_ENTRIES]
    body.extend(entry[:MAX_REFERENCE_CHARS] for entry in shown)
    if len(shown) < len(entries) or any(len(entry) > MAX_REFERENCE_CHARS for entry in shown):
        body.append(f"（已截断：共{len(entries)}条，仅显示前{len(shown)}条）")
    return {"id": "references", "title": "参考文献", "body": body}


def _report_section_lengths(result, request):
    role = (request.get("candidate") or {}).get("role")
    maximum = 6000 if role == "core" else 3000 if role == "supplement" else None
    sections = (result.get("lesson") or {}).get("sections", [])
    counts = {}
    for section in sections:
        if section.get("id") in MODEL_SECTION_IDS:
            count = len(re.findall(r"[\u4e00-\u9fff]", "".join(section.get("body", []))))
            counts[section.get("id")] = count
            print(f"[author] section_chars id={section.get('id')} count={count}", file=sys.stderr, flush=True)
    if maximum is not None:
        total = sum(counts.values())
        if total > maximum:
            print(f"[author] WARNING total_section_chars={total} exceeds role_max={maximum}",
                  file=sys.stderr, flush=True)


def _assemble_sections(batches, request, page_texts, integration):
    by_id = {}
    examples = []
    for batch in batches:
        for section in batch["sections"]:
            by_id[section["id"]] = section
        examples.extend(_validate_teaching_examples(batch.get("teaching_examples")))
    lesson_meta = integration["lesson"]
    examples.extend(_validate_teaching_examples(lesson_meta.get("teaching_examples")))
    questions = _quiz_questions(lesson_meta)
    sections = []
    for sid in SECTION_IDS:
        if sid == "quiz":
            sections.append({"id": "quiz", "title": "练习与测验", "body": ["请完成以下概念、推理与实践题。"],
                             "questions": questions})
        elif sid == "references":
            sections.append(_reference_section(request, page_texts))
        else:
            sections.append(by_id[sid])
    lesson = dict(lesson_meta)
    lesson.pop("sections", None)
    lesson.pop("quiz", None)
    lesson.pop("quiz_questions", None)
    lesson.pop("teaching_examples", None)
    lesson["teaching_examples"] = examples
    lesson["sections"] = sections
    result = dict(integration)
    result["lesson"] = lesson
    return result


def author(request, http_client=requests, api_key=None, model=None, base_url=None,
           cache_dir=None):
    if not isinstance(request, dict) or not isinstance(request.get("page_texts"), list):
        raise ValueError("author request must contain page_texts")
    required = request.get("required_sections", SECTION_IDS)
    if list(required) != list(SECTION_IDS):
        raise ValueError("required_sections must contain the 12 PaperBot sections")
    cache_dir = Path(cache_dir or BASE / ".cache" / "authoring_batches")
    model = model or os.environ.get("DS_MODEL", DEFAULT_MODEL)
    base_url = base_url or os.environ.get("DS_BASE_URL", DEFAULT_BASE_URL)
    plan = deterministic_page_plan(request)
    _outline_map(plan, MODEL_SECTION_IDS)
    batches = []
    for index, sections in enumerate(SECTION_BATCHES):
        batches.append(_batch_call(request, plan, list(sections), request["page_texts"],
                                   http_client, api_key, model, base_url,
                                   cache_dir, index, PROMPT_VERSION))
    integration_path = _cache_path(cache_dir, request, "integration", model)
    integration = _read_cache(integration_path, lambda value: _validate_integration(value, request))
    if integration is None:
        integration_prompt = build_integration_prompt(request, plan, batches)
        try:
            integration = _call_with_retry(integration_prompt, http_client, api_key, model, base_url,
                                           validator=lambda value: _validate_integration(value, request),
                                           stage="integration", section_ids=MODEL_SECTION_IDS)
        except ResponseTruncated:
            compact = integration_prompt + "\n请进一步压缩文字，只保留所需JSON字段和最短中文内容。"
            integration = _call_with_retry(compact, http_client, api_key, model, base_url,
                                           validator=lambda value: _validate_integration(value, request),
                                           stage="integration-compact", section_ids=MODEL_SECTION_IDS)
        _write_cache(integration_path, integration, "integration")
    final = _assemble_sections(batches, request, request["page_texts"], integration)
    final = _validate_final(final)
    _report_section_lengths(final, request)
    return final


def main():
    request = json.load(sys.stdin)
    result = author(request)
    json.dump(result, sys.stdout, ensure_ascii=False)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[deepseek-author] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
