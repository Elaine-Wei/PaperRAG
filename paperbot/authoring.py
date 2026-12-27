"""Deterministic Stage 3a authoring scaffolding.

The model is deliberately a narrow dependency: it may return lesson content,
five scores with rationales, and revisit metadata.  Source identity and
verification are copied from the already verified candidate record.
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import html
from html.parser import HTMLParser
import json
import re
from pathlib import Path

try:
    from adapters.cache_io import read_record, write_record
    from fulltext_verify import load_cached_text, normalize_text
except ImportError:  # imported as the paperbot package in tests
    from paperbot.adapters.cache_io import read_record, write_record
    from paperbot.fulltext_verify import load_cached_text, normalize_text


BASE = Path(__file__).resolve().parent
WEIGHTS = {"relevance": 30, "pedagogy": 25, "method_evidence": 20,
           "readability_transparency": 15, "complementarity": 10}
SECTION_IDS = (
    "orientation", "prerequisites", "problem", "method", "mathematics",
    "experiment", "limitations", "reproduction", "application", "discussion",
    "quiz", "references",
)
# Part of every outer checkpoint key.  Bump it whenever the author adapter's
# prompt or output contract changes, or old checkpoints are reused silently.
PROMPT_VERSION = "stage3a-v3"


def _verification_for_publication(value):
    """Return candidate verification fields safe to embed in publication JSON."""
    result = copy.deepcopy(value or {})
    result.pop("cache_path", None)
    result.pop("rejected_evidence", None)
    return result


def _verification_for_match(value):
    result = _verification_for_publication(value)
    result.pop("number_audit", None)
    return result


def _json_hash(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def checkpoint_key(request, candidate, prompt_version=PROMPT_VERSION, model="injected"):
    verification = candidate.get("verification") or {}
    material = {
        "candidate_file_hash": (request.get("selection_gate") or {}).get("candidate_file_sha256"),
        "selection_hash": (request.get("selection_gate") or {}).get("selection_file_sha256"),
        "pdf_sha256": verification.get("pdf_sha256"),
        "context_hash": _json_hash({field: request.get(field) for field in
                                    ("system_prompt", "plan", "output_schema")}),
        "group": request.get("group_id"), "week": request.get("week"),
        "batch": request.get("batch"), "prompt_version": prompt_version,
        "model": model, "schema_version": request.get("schema_version", "1.0"),
        "paper_id": candidate.get("paper_id"),
    }
    return _json_hash(material)


def _cache_pages(candidate, cache_dir):
    verification = candidate.get("verification") or {}
    digest = verification.get("pdf_sha256")
    if not digest:
        raise ValueError(f"缺少pdf_sha256：{candidate.get('paper_id', '')}")
    cached = load_cached_text(digest, cache_dir)
    if not cached:
        raise ValueError(f"找不到提取文本缓存：{digest}")
    paper_id = str(candidate.get("paper_id", "")).removeprefix("arxiv:")
    if cached.get("arxiv_id") and cached.get("arxiv_id") != paper_id:
        raise ValueError(f"缓存论文身份不匹配：{candidate.get('paper_id', '')}")
    if not isinstance(cached.get("page_texts"), list):
        raise ValueError("缓存缺少page_texts")
    return cached["page_texts"]


def _selected_role(request, candidate):
    gate = request.get("selection_gate") or {}
    selected = gate.get("selected") or []
    number = candidate.get("number")
    for row in selected:
        if row.get("number") == number or row.get("paper_id") == candidate.get("paper_id"):
            return row.get("role")
    return candidate.get("role") or candidate.get("role_suggestion")


def _selected_presenter(request, candidate):
    if candidate.get("presenter"):
        return candidate["presenter"]
    gate = request.get("selection_gate") or {}
    presenters = gate.get("presenters") or {}
    return presenters.get(str(candidate.get("number")), "")


def _model_fields(model_output):
    if not isinstance(model_output, dict):
        raise ValueError("authoring model must return a JSON object")
    allowed = {"lesson", "score", "score_evidence", "revisit", "revisit_reason"}
    return {key: copy.deepcopy(model_output[key]) for key in allowed if key in model_output}


def _validate_model_scores(fields):
    scores = fields.get("score")
    evidence = fields.get("score_evidence")
    if not isinstance(scores, dict):
        raise ValueError("模型必须返回score对象")
    unknown = sorted(set(scores) - set(WEIGHTS))
    if unknown:
        raise ValueError("未知评分维度：" + ",".join(unknown))
    if set(scores) != set(WEIGHTS):
        raise ValueError("五个评分维度必须全部返回")
    if not isinstance(evidence, dict):
        raise ValueError("模型必须返回score_evidence对象")
    for key in WEIGHTS:
        value = scores[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0 or value > WEIGHTS[key]:
            raise ValueError(f"评分超出范围：{key}")
        if not isinstance(evidence.get(key), str) or not evidence[key].strip():
            raise ValueError(f"缺少评分依据：{key}")
    return scores, evidence


_DATE = re.compile(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})$|^(\d{4})年(\d{1,2})月(\d{1,2})日$")
_NUMBER = re.compile(
    r"(?<![A-Za-z0-9])(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{4}年\d{1,2}月\d{1,2}日|"
    r"[-−+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?\s*%?)(?![A-Za-z0-9])"
)


def _number_token(value):
    token = str(value).replace(",", "").replace("−", "-").replace("–", "-").replace(" ", "").strip()
    return token[1:] if token.startswith(("+", "-")) else token


def _is_ignored_small_integer(token):
    if any(mark in token for mark in (".", "%", "e", "E", "/", "年", "月", "日")):
        return False
    try:
        return int(token) <= 20
    except ValueError:
        return False


def _number_tokens(text):
    tokens = []
    for match in _NUMBER.finditer(str(text or "")):
        token = _number_token(match.group(0))
        date = _DATE.match(token)
        if date:
            groups = date.groups()
            tokens.extend([_number_token(part) for part in groups if part is not None])
        else:
            tokens.append(token)
    return tokens


def _paper_number_tokens(text):
    # Keep both the normal PDF normalisation and a whitespace-only form.  The
    # latter preserves a page-break dash, so 327–\n343 still contributes 327
    # and 343 rather than only a concatenated token.
    current = set(_number_tokens(normalize_text(text)))
    whitespace_only = re.sub(r"\s+", " ", str(text or ""))
    return current | set(_number_tokens(whitespace_only))


def _number_is_present(token, paper_tokens):
    if token in paper_tokens:
        return True
    if not token.endswith("%"):
        return False
    base = token[:-1]
    if base in paper_tokens or base + "%" in paper_tokens:
        return True
    try:
        from decimal import Decimal
        decimal_form = format(Decimal(base) / Decimal(100), "f").rstrip("0").rstrip(".")
    except Exception:
        return False
    return decimal_form in paper_tokens


# MathML is markup: tag names, attribute values and the namespace URL
# (xmlns="http://www.w3.org/1998/Math/MathML", which the renderer adds anyway)
# are not teaching text and must not be audited as numbers.  Only the text
# content of the elements (<mn>, <mi>, <mtext>, bare text nodes) is returned,
# so a number the model writes inside the formula is still checked.
_MATHML_TAG = re.compile(r"<[^>]*>")
_MATHML_OPEN_TAG = re.compile(r"<[^>]*$")
_MATHML_LEAKED_TAG = re.compile(r"<[A-Za-z/!?]")


class _MathMLText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def _mathml_text(value):
    """Return only the element text of a MathML string, never tags or attributes."""
    text = str(value or "")
    if "<" not in text:
        return text
    try:
        parser = _MathMLText()
        parser.feed(text)
        parser.close()
        parts = parser.parts
    except Exception:
        parts = None
    # HTMLParser may hand back an unterminated tag as data; markup must never
    # leak into the audited text, so fall back to stripping every tag.  A
    # decoded &lt; operator alone is text, not a leaked tag.
    if parts is None or any(_MATHML_LEAKED_TAG.search(part) for part in parts):
        stripped = _MATHML_OPEN_TAG.sub(" ", _MATHML_TAG.sub(" ", text))
        parts = [html.unescape(stripped)]
    # Separate adjacent elements so <mn>19</mn><mn>98</mn> is not read as 1998.
    return " ".join(part.strip() for part in parts if part.strip())


def _lesson_text_without_teaching_examples(value, key=None):
    if isinstance(value, dict):
        if value.get("id") == "references":
            return []
        is_example = value.get("label") == "教学示意"
        if is_example:
            return []
        result = []
        for key, child in value.items():
            if key not in ("teaching_examples",):
                if key == "source" and isinstance(value, dict) and "execution_status" in value:
                    continue
                result.extend(_lesson_text_without_teaching_examples(child, key=key))
        return result
    if isinstance(value, list):
        result = []
        for child in value:
            result.extend(_lesson_text_without_teaching_examples(child, key=key))
        return result
    if isinstance(value, str) and value.lstrip().startswith("【教学示意】"):
        return []
    if key == "mathml" and isinstance(value, str):
        return [_mathml_text(value)]
    if key in ("question", "answer") and isinstance(value, str):
        if value.lstrip().startswith("【教学示意】"):
            return []
    return [value] if isinstance(value, str) else []


def audit_numbers(lesson, page_texts, candidate=None, request=None):
    teaching_text = "\n".join(_lesson_text_without_teaching_examples(lesson))
    raw_paper_text = "\n".join(page_texts)
    paper_text = normalize_text(raw_paper_text)
    paper_tokens = _paper_number_tokens(raw_paper_text)
    allowed_tokens = set()
    metadata_sources = (
        candidate or {},
        {"plan": (request or {}).get("plan", {}),
         "system_prompt": (request or {}).get("system_prompt", "")},
    )
    for source in metadata_sources:
        metadata_text = json.dumps(source, ensure_ascii=False, sort_keys=True)
        allowed_tokens.update(_number_tokens(metadata_text))
    checked, unmatched, ignored = [], [], []
    for token in _number_tokens(teaching_text):
        if _is_ignored_small_integer(token):
            ignored.append(token)
            continue
        checked.append(token)
        if token not in allowed_tokens and not _number_is_present(token, paper_tokens):
            unmatched.append(token)
    return {"checked": checked, "unmatched": unmatched, "ignored_small_integers": ignored,
            "status": "pass" if not unmatched else "mismatch"}


def _formula_verified(formula, page_texts):
    paper_text = normalize_text("\n".join(page_texts)).casefold()
    expression = str(formula.get("expression", ""))
    digits = [_number_token(x) for x in _NUMBER.findall(expression)]
    symbols = []
    for symbol in formula.get("symbols", []):
        if isinstance(symbol, dict):
            symbol = symbol.get("symbol", "")
        if isinstance(symbol, str) and symbol.strip():
            token = re.split(r"[:：]", symbol, maxsplit=1)[0]
            token = re.sub(r"[\\_{}^\s]", "", token).casefold()
            if token:
                symbols.append(token)
    found_symbols = sum(token in paper_text for token in symbols)
    symbol_ok = not symbols or found_symbols / len(symbols) >= 0.60
    return symbol_ok and all(token.casefold() in paper_text for token in digits)


def audit_formulas(lesson, page_texts):
    # This is intentionally a weak lexical check, not proof that the formula
    # was extracted or transcribed mathematically correctly.
    for section in lesson.get("sections", []) if isinstance(lesson, dict) else []:
        if not isinstance(section, dict):
            continue
        blocks = [section.get("formula")]
        if isinstance(section.get("formulas"), list):
            blocks.extend(section["formulas"])
        for formula in blocks:
            if not isinstance(formula, dict):
                continue
            formula["formula_status"] = "verified_from_text" if _formula_verified(formula, page_texts) else "needs_review"


def _copy_candidate_fields(candidate, request, fields, page_texts):
    role = _selected_role(request, candidate)
    if role not in ("core", "supplement"):
        raise ValueError(f"候选缺少有效角色：{candidate.get('paper_id', '')}")
    verification = _verification_for_publication(candidate.get("verification"))
    audit = audit_numbers(fields.get("lesson") or {}, page_texts,
                          candidate=candidate, request=request)
    verification["number_audit"] = audit
    lesson = copy.deepcopy(fields.get("lesson"))
    if not isinstance(lesson, dict):
        raise ValueError("模型必须返回lesson对象")
    audit_formulas(lesson, page_texts)
    scores, score_evidence = _validate_model_scores(fields)
    return {
        "paper_id": candidate.get("paper_id"),
        "role": role,
        "material_type": candidate.get("material_type", "paper"),
        "title": candidate.get("title"),
        "authors": copy.deepcopy(candidate.get("authors", [])),
        "first_publication_date": candidate.get("first_publication_date", candidate.get("year")),
        "revision_date": copy.deepcopy(candidate.get("revision_date")),
        "source_url": candidate.get("source_url"),
        "verification": verification,
        "presenter": _selected_presenter(request, candidate),
        "score": scores,
        "total_score": sum(scores.values()),
        "score_evidence": score_evidence,
        "hard_gate_failures": [],
        "revisit": fields.get("revisit", False),
        "revisit_reason": fields.get("revisit_reason", ""),
        "lesson": lesson,
    }


def assemble_from_checkpoints(request, checkpoint, cache_dir=None, expected_verifications=True):
    cache_dir = Path(cache_dir or BASE / ".cache" / "fulltext")
    items = []
    expected = {}
    for candidate in request.get("candidates", []):
        paper_id = candidate.get("paper_id")
        record = checkpoint.get("items", {}).get(paper_id)
        if not record:
            raise ValueError(f"checkpoint缺少候选：{paper_id}")
        pages = _cache_pages(candidate, cache_dir)
        item = _copy_candidate_fields(candidate, request, record, pages)
        items.append(item)
        expected[paper_id] = _verification_for_match(candidate.get("verification"))
    publication = {
        "schema_version": "1.0", "group_id": request.get("group_id"),
        "week": request.get("week"), "batch": request.get("batch"),
        "release_id": f"{request.get('group_id')}-week{request.get('week')}-{request.get('batch')}",
        "theme": ((request.get("plan") or {}).get("curriculum") or {}).get("topic")
                  or (request.get("plan") or {}).get("group_name")
                  or request.get("group_id"),
        "items": items,
    }
    return publication, expected


def _validated_output(value):
    output = _model_fields(value)
    _validate_model_scores(output)
    if not isinstance(output.get("lesson"), dict):
        raise ValueError("模型未返回lesson")
    return output


def author_session(request, model, cache_dir=None, checkpoint_dir=None,
                   prompt_version=PROMPT_VERSION, model_name="injected"):
    cache_dir = Path(cache_dir or BASE / ".cache" / "fulltext")
    checkpoint_dir = Path(checkpoint_dir or BASE / ".cache" / "authoring")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {"version": prompt_version, "items": {}}
    for candidate in request.get("candidates", []):
        key = checkpoint_key(request, candidate, prompt_version, model_name)
        path = checkpoint_dir / f"{key}.json"
        cached = read_record(path, lambda record: _validated_output(record["model_output"]))
        if cached is not None:
            checkpoint["items"][candidate.get("paper_id")] = cached
            continue
        pages = _cache_pages(candidate, cache_dir)
        verified_evidence = [copy.deepcopy(entry) for entry in
                             ((candidate.get("verification") or {}).get("source_evidence") or [])]
        model_request = {
            "candidate": {k: copy.deepcopy(candidate.get(k)) for k in
                          ("paper_id", "title", "authors", "first_publication_date", "source_url", "role", "presenter")},
            "page_texts": pages,
            "system_prompt": request.get("system_prompt"),
            "plan": request.get("plan"),
            "group_id": request.get("group_id"),
            "week": request.get("week"),
            "batch": request.get("batch"),
            "output_schema": request.get("output_schema"),
            "required_sections": request.get("required_sections", list(SECTION_IDS)),
            "scoring": request.get("scoring"),
        }
        model_request["candidate"]["verification"] = {"source_evidence": verified_evidence}
        output = _validated_output(model(model_request))
        checkpoint["items"][candidate.get("paper_id")] = output
        write_record(path, {"key": key, "model_output": output})
    return assemble_from_checkpoints(request, checkpoint, cache_dir)
