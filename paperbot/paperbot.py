#!/usr/bin/env python3
"""PaperBot local training pipeline. No command sends a message or installs a timer.

Verification flags are evidence supplied by an upstream researcher/agent. This
runner checks structure, policy and artifacts; it does not independently prove
the contents of a paper or a model-generated explanation.
"""
from __future__ import annotations

import argparse
from collections import deque
import contextlib
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

try:
    import requests
except ImportError:  # pragma: no cover - exercised by the urllib fallback test
    requests = None

BASE = Path(__file__).resolve().parent
SECTION_IDS = (
    "orientation", "prerequisites", "problem", "method", "mathematics",
    "experiment", "limitations", "reproduction", "application", "discussion",
    "quiz", "references",
)
WEIGHTS = {"relevance": 30, "pedagogy": 25, "method_evidence": 20,
           "readability_transparency": 15, "complementarity": 10}
THRESHOLDS = {"core": 80, "supplement": 70}
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
VALID_TYPES = {"paper", "author_notes", "textbook_section", "internal_tutorial",
               "official_docs", "internal_spec"}
ARXIV_USER_AGENT = "PaperBotTraining/1.0 (metadata candidate collector; contact project owner)"
ARXIV_HEADERS = {
    "User-Agent": ARXIV_USER_AGENT,
    "Accept": "application/atom+xml",
}
ARXIV_DELAY_SECONDS = 3.0
ARXIV_RETRY_WAITS = (10.0, 30.0, 60.0)
_LAST_ARXIV_REQUEST_AT = None

try:
    from fulltext_verify import recheck_evidence_entries, verify_candidate
except ImportError:  # imported as the paperbot package in tests
    from paperbot.fulltext_verify import recheck_evidence_entries, verify_candidate


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=".json-", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def atomic_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=".text-", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(value)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def payload_hash(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def is_text(value):
    return isinstance(value, str) and bool(value.strip())


def is_list_of_text(value, nonempty=True):
    return isinstance(value, list) and (bool(value) or not nonempty) and all(is_text(x) for x in value)


def is_web_url(value, demo=False):
    if not is_text(value):
        return False
    parsed = urllib.parse.urlparse(value)
    if demo and parsed.scheme == "demo":
        return True
    return parsed.scheme in ("https", "http") and bool(parsed.netloc)


def is_verifiable_identifier(value):
    if not is_text(value):
        return False
    if value.startswith("arxiv:"):
        return bool(re.fullmatch(r"arxiv:(?:\d{4}\.\d{4,5}|[A-Za-z.-]+/\d{7})(?:v\d+)?", value))
    if value.startswith("doi:"):
        return bool(re.fullmatch(r"doi:10\.\d{4,9}/\S+", value))
    if value.startswith("url:"):
        return is_web_url(value[4:])
    return False


def verification_match_record(value):
    """Fields that are expected to match from candidate into publication."""
    result = dict(value or {})
    for key in ("cache_path", "rejected_evidence", "number_audit"):
        result.pop(key, None)
    return result


def load_config(config_dir=None):
    directory = Path(config_dir) if config_dir else BASE / "config"
    config = read_json(directory / "runtime.json")
    groups = read_json(directory / "groups.json")
    if not isinstance(config, dict) or not isinstance(groups, list):
        raise ValueError("runtime.json must be an object; groups.json must be an array")
    group_map = {}
    for group in groups:
        if not isinstance(group, dict) or not is_text(group.get("id")):
            raise ValueError("each group requires a nonempty id")
        if group["id"] in group_map:
            raise ValueError("duplicate group id in configuration")
        group_map[group["id"]] = group
    configured_weights = config.get("scoring", {}).get("weights", WEIGHTS)
    if configured_weights != WEIGHTS or sum(configured_weights.values()) != 100:
        raise ValueError("scoring weights must be relevance30/pedagogy25/method_evidence20/readability_transparency15/complementarity10 and sum to 100")
    return config, group_map


def get_thresholds(config):
    values = config.get("thresholds", config.get("scoring", {}).get("thresholds", THRESHOLDS))
    result = dict(THRESHOLDS)
    result.update(values)
    for key, value in result.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("invalid numeric scoring threshold")
    return result


def quota(week, batch="A"):
    if type(week) is not int or not 1 <= week <= 8:
        raise ValueError("week must be an integer from 1 to 8")
    if batch not in ("A", "B") or (week >= 3 and batch != "A"):
        raise ValueError("batch B is only available in weeks 1 and 2")
    return {"core": 1 if week <= 2 else 2, "supplement": 1}


def validate_publication(publication, config=None, groups=None, demo=False,
                         expected_verifications=None):
    config = config or {}
    thresholds = get_thresholds(config)
    issues = []

    def issue(path, message, kind="invalid"):
        issues.append({"path": path, "message": message, "kind": kind})

    if not isinstance(publication, dict):
        return {"status": "invalid", "issues": [{"path": "$", "message": "publication must be an object", "kind": "invalid"}]}
    if publication.get("schema_version") != "1.0":
        issue("schema_version", "expected 1.0")
    for key in ("group_id", "release_id", "theme"):
        if not is_text(publication.get(key)):
            issue(key, "nonempty text required")
    release_id = publication.get("release_id", "")
    if not isinstance(release_id, str) or not SAFE_ID.fullmatch(release_id) or ".." in release_id:
        issue("release_id", "use 1–80 safe letters, digits, dots, underscores or hyphens; no path traversal")
    group_id = publication.get("group_id", "")
    if not isinstance(group_id, str) or not SAFE_ID.fullmatch(group_id) or ".." in group_id:
        issue("group_id", "unsafe group identifier")
    if groups is not None and group_id not in groups:
        issue("group_id", "unknown configured group")
    expected = None
    try:
        expected = quota(publication.get("week"), publication.get("batch"))
    except ValueError as exc:
        issue("week/batch", str(exc))
    items = publication.get("items")
    if not isinstance(items, list):
        issue("items", "array required")
        items = []
    counts = {"core": 0, "supplement": 0}
    seen = set()
    for index, item in enumerate(items):
        prefix = f"items[{index}]"
        if not isinstance(item, dict):
            issue(prefix, "item must be an object")
            continue
        paper_id = item.get("paper_id")
        if not is_text(paper_id):
            issue(prefix + ".paper_id", "nonempty stable document identity required")
        elif paper_id in seen:
            issue(prefix + ".paper_id", "duplicate identity in one batch")
        else:
            seen.add(paper_id)
            if demo and not paper_id.startswith("demo:"):
                issue(prefix + ".paper_id", "demo material identities must use the demo: prefix")
            if not demo and paper_id.startswith("demo:"):
                issue(prefix + ".paper_id", "demo identities cannot enter real publication history")
            if not demo and not is_verifiable_identifier(paper_id):
                issue(prefix + ".paper_id", "verifiable source identifier required (arxiv:, doi: or url:; do not fabricate identifiers)")
        role = item.get("role")
        if role not in counts:
            issue(prefix + ".role", "expected core or supplement")
        else:
            counts[role] += 1
        material_type = item.get("material_type")
        if material_type not in VALID_TYPES:
            issue(prefix + ".material_type", "unsupported material type")
        if role == "core" and material_type != "paper" and not demo:
            issue(prefix + ".material_type", "core slots must contain papers")
        for key in ("title", "first_publication_date"):
            if not is_text(item.get(key)):
                issue(prefix + "." + key, "nonempty text required; do not invent unknown dates")
        if not is_list_of_text(item.get("authors")):
            issue(prefix + ".authors", "nonempty author/source-author array required")
        source_url = item.get("source_url")
        if (not demo and not is_web_url(source_url)) or (demo and source_url and not is_web_url(source_url, True)):
            issue(prefix + ".source_url", "real material requires a source http(s) URL; labelled demo material may leave this empty")
        if type(item.get("revisit")) is not bool:
            issue(prefix + ".revisit", "boolean required")
        if item.get("revisit") and not is_text(item.get("revisit_reason")):
            issue(prefix + ".revisit_reason", "a new learning or experimental purpose is required")
        if not isinstance(item.get("hard_gate_failures"), list):
            issue(prefix + ".hard_gate_failures", "explicit array required")
        elif item["hard_gate_failures"]:
            issue(prefix + ".hard_gate_failures", "hard rejection gate failed")
        verification = item.get("verification")
        if not isinstance(verification, dict):
            verification = {}
            issue(prefix + ".verification", "verification object required")
        required_status = "demo_only" if demo else "fulltext_verified"
        if verification.get("status") != required_status:
            issue(prefix + ".verification.status", f"expected {required_status}; demo and real material cannot mix")
        if not is_text(verification.get("verified_at")):
            issue(prefix + ".verification.verified_at", "verification timestamp required")
        evidence = verification.get("source_evidence")
        if not isinstance(evidence, list) or not evidence:
            issue(prefix + ".verification.source_evidence", "at least one located source claim required")
        else:
            for ei, entry in enumerate(evidence):
                ep = f"{prefix}.verification.source_evidence[{ei}]"
                if not isinstance(entry, dict):
                    issue(ep, "evidence object required")
                    continue
                if not is_text(entry.get("locator")) or not is_text(entry.get("claim")):
                    issue(ep, "source locator and claim required")
                evidence_url = entry.get("url")
                if (not demo and not is_web_url(evidence_url)) or (demo and evidence_url and not is_web_url(evidence_url, True)):
                    issue(ep + ".url", "source evidence URL required")
        if expected_verifications is not None and not demo and paper_id in expected_verifications:
            actual_source = verification_match_record(verification)
            expected_source = verification_match_record(expected_verifications[paper_id])
            if actual_source != expected_source:
                issue(prefix + ".verification", "verification must exactly match the selected candidate record")
        number_audit = verification.get("number_audit")
        if isinstance(number_audit, dict) and number_audit.get("unmatched"):
            message = "teaching text contains numbers absent from cached paper text: " + ", ".join(
                map(str, number_audit["unmatched"]))
            issue(prefix + ".verification.number_audit", message,
                  "invalid" if role == "core" else "warning")
        if not demo and role == "core" and isinstance(verification, dict):
            if not is_text(verification.get("pdf_sha256")):
                issue(prefix + ".verification.pdf_sha256",
                      "core item requires pdf_sha256 bound to the extracted-text cache")
            if not isinstance(evidence, list) or len(evidence) < 3:
                issue(prefix + ".verification.source_evidence",
                      "core item requires at least 3 quoted source evidence entries")
            passing = recheck_evidence_entries(
                verification, paper_id=paper_id, title=item.get("title"),
                cache_dir=BASE / ".cache" / "fulltext")
            if len(passing) < 3:
                issue(prefix + ".verification.source_evidence",
                      "core item requires at least 3 source evidence entries whose quoted_span matches the cached PDF and paper identity")
        scores = item.get("score")
        score_evidence = item.get("score_evidence")
        if not isinstance(scores, dict):
            scores = {}
        if not isinstance(score_evidence, dict):
            score_evidence = {}
        numeric_ok = True
        for dimension, maximum in WEIGHTS.items():
            number = scores.get(dimension)
            if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or not 0 <= number <= maximum:
                numeric_ok = False
                issue(prefix + ".score." + dimension, f"finite score between 0 and {maximum} required")
            if not is_text(score_evidence.get(dimension)):
                issue(prefix + ".score_evidence." + dimension, "source-based scoring rationale required")
        if numeric_ok:
            total = sum(scores[d] for d in WEIGHTS)
            declared_total = item.get("total_score")
            if (isinstance(declared_total, bool) or not isinstance(declared_total, (int, float))
                    or not math.isfinite(declared_total) or declared_total != total):
                issue(prefix + ".total_score", f"total_score must equal the dimension sum {total:g}")
            elif role in ("core", "supplement") and total < thresholds[role]:
                issue(prefix + ".score", f"参考建议：{role}总分 {total:g} 低于 {thresholds[role]:g}，但不阻断发布", "warning")
        lesson = item.get("lesson")
        if not isinstance(lesson, dict):
            lesson = {}
            issue(prefix + ".lesson", "lesson object required")
        if not is_list_of_text(lesson.get("objectives")):
            issue(prefix + ".lesson.objectives", "learning objectives required")
        glossary = lesson.get("glossary")
        if not isinstance(glossary, list) or not glossary:
            issue(prefix + ".lesson.glossary", "bilingual glossary required")
        else:
            for term in glossary:
                if not isinstance(term, dict) or not all(is_text(term.get(k)) for k in ("en", "zh", "explanation")):
                    issue(prefix + ".lesson.glossary", "each entry needs en, zh and explanation")
        sections = lesson.get("sections")
        if not isinstance(sections, list):
            sections = []
            issue(prefix + ".lesson.sections", "sections array required")
        section_ids = []
        for si, section in enumerate(sections):
            sp = f"{prefix}.lesson.sections[{si}]"
            if not isinstance(section, dict):
                issue(sp, "section object required")
                continue
            section_ids.append(section.get("id"))
            if not is_text(section.get("title")) or not is_list_of_text(section.get("body")):
                issue(sp, "section title and nonempty explanatory paragraphs required")
            table = section.get("table")
            if table is not None:
                if not isinstance(table, dict) or not is_list_of_text(table.get("headers")) or not isinstance(table.get("rows"), list):
                    issue(sp + ".table", "table requires headers and rows")
                elif any(not isinstance(row, list) or len(row) != len(table["headers"]) for row in table["rows"]):
                    issue(sp + ".table", "table rows must match header width")
            code = section.get("code")
            if code is not None:
                if not isinstance(code, dict) or not is_text(code.get("source")) or not is_list_of_text(code.get("explanations")):
                    issue(sp + ".code", "code requires source and Chinese explanatory paragraphs")
                elif code.get("execution_status") not in ("not_run", "verified"):
                    issue(sp + ".code.execution_status", "expected not_run or verified")
                elif code["execution_status"] == "verified" and not is_text(code.get("output")):
                    issue(sp + ".code.output", "verified example requires recorded output")
            formula = section.get("formula")
            formulas = section.get("formulas")
            body_len = len(section["body"]) if isinstance(section.get("body"), list) else 0
            formula_blocks = []
            if formula is not None:
                formula_blocks.append((sp + ".formula", formula))
            if formulas is not None:
                if not isinstance(formulas, list) or not 1 <= len(formulas) <= 4:
                    issue(sp + ".formulas", "formulas must be a list of 1 to 4 formula blocks")
                else:
                    formula_blocks.extend((f"{sp}.formulas[{fi}]", block) for fi, block in enumerate(formulas))
            for fp, block in formula_blocks:
                if not isinstance(block, dict) or not is_text(block.get("expression")) or not isinstance(block.get("symbols"), list) or not block.get("symbols") or not is_text(block.get("interpretation")):
                    issue(fp, "formula requires expression, symbols and interpretation")
                    continue
                if not is_text(block.get("mathml")):
                    issue(fp + ".mathml", "formula requires nonempty MathML for the same expression")
                elif block.get("formula_status") not in ("verified_from_text", "needs_review"):
                    issue(fp + ".formula_status", "formula_status must be verified_from_text or needs_review")
                if "after_paragraph" in block:
                    anchor = block["after_paragraph"]
                    if isinstance(anchor, bool) or not isinstance(anchor, int) or not 0 <= anchor < body_len:
                        issue(fp + ".after_paragraph", "after_paragraph must be an integer index of a body paragraph")
            if section.get("id") == "mathematics" and formula is None and not (isinstance(formulas, list) and formulas):
                body = section.get("body") or []
                if not body or not str(body[0]).lstrip().startswith("本项不适用："):
                    issue(sp + ".formula", "mathematics requires a formula block or a first paragraph beginning 本项不适用：")
            if section.get("id") == "reproduction":
                if not isinstance(code, dict):
                    issue(sp + ".code", "reproduction requires exactly one code block")
                else:
                    if code.get("execution_status") != "not_run":
                        issue(sp + ".code.execution_status", "reproduction code must use execution_status=not_run")
                    source = str(code.get("source", ""))
                    if source and any(source in paragraph for paragraph in (section.get("body") or [])):
                        issue(sp + ".body", "reproduction code must not be pasted into body paragraphs")
            if section.get("id") == "experiment" and table is None:
                body = section.get("body") or []
                if not body or not str(body[0]).lstrip().startswith("本项不适用："):
                    issue(sp + ".table", "experiment requires a data/metrics/results table when the paper reports results; otherwise explain 本项不适用：")
            questions = section.get("questions")
            if questions is not None and (not isinstance(questions, list) or any(not isinstance(q, dict) or not is_text(q.get("question")) or not is_text(q.get("answer")) for q in questions)):
                issue(sp + ".questions", "questions require question and answer text")
            if section.get("id") == "quiz" and (not isinstance(questions, list) or len(questions) < 6):
                issue(sp + ".questions", "quiz requires at least 6 question-and-answer entries; semantic coverage remains an upstream review task")
        examples = lesson.get("teaching_examples", [])
        if not isinstance(examples, list):
            issue(prefix + ".lesson.teaching_examples", "teaching_examples must be an array")
        else:
            for ei, example in enumerate(examples):
                ep = f"{prefix}.lesson.teaching_examples[{ei}]"
                if (not isinstance(example, dict) or example.get("label") != "教学示意"
                        or not is_text(example.get("text")) or example.get("is_paper_result") is not False):
                    issue(ep, "teaching example must have label=教学示意, text, and is_paper_result=false")
        if section_ids != list(SECTION_IDS):
            issue(prefix + ".lesson.sections", "the 12 required section IDs must appear once each in the prescribed order")
    if expected:
        for role, count in expected.items():
            if counts[role] < count:
                issue("items", f"missing {count - counts[role]} {role} slot(s); never fabricate replacements")
            elif counts[role] > count:
                issue("items", f"too many {role} items for this week/batch")
    warnings = [x for x in issues if x["kind"] == "warning"]
    if any(x["kind"] == "invalid" for x in issues):
        status = "invalid"
    elif any(x["kind"] not in ("warning",) for x in issues):
        status = "partial_draft"
    else:
        status = "valid_demo" if demo else "valid"
    return {"status": status, "demo": demo, "expected": expected, "actual": counts,
            "issues": issues, "warnings": warnings,
            "role_recommendations": {"core": thresholds["core"], "supplement": thresholds["supplement"]},
            "checks": "structural_and_policy_checks_only",
            "source_verification": "records_supplied_by_upstream_agent_not_independently_reperformed",
            "delivered": False}


def _candidate_rows(value):
    if isinstance(value, list):
        return value
    if not isinstance(value, dict):
        raise ValueError("候选输入必须是数组或对象")
    if isinstance(value.get("candidates"), list):
        return value["candidates"]
    rows = []
    for tier in ("fulltext_verified", "screened_unverified"):
        if value.get(tier) is not None:
            if not isinstance(value[tier], list):
                raise ValueError(f"候选层级不是数组：{tier}")
            rows.extend(value[tier])
    return rows


def normalize_candidates(value):
    rows = _candidate_rows(value)
    normalized = []
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"候选记录不是对象：第{index}条")
        item = dict(row)
        status = item.get("verification_status", item.get("verification", {}).get("status"))
        status = status or "screened_unverified"
        if status == "fulltext_verified":
            tier = "fulltext_verified"
        else:
            tier = "screened_unverified"
            status = "screened_unverified"
        item.pop("number", None)
        item["verification_status"] = status
        item["tier"] = tier
        normalized.append(item)
    return normalized


def build_candidate_document(input_value, session_key):
    rows = normalize_candidates(input_value)
    payload = {"session_key": session_key, "candidates": rows}
    input_digest = payload_hash(payload)
    fulltext = []
    unverified = []
    for number, item in enumerate(rows, 1):
        item = dict(item)
        item["number"] = number
        (fulltext if item["tier"] == "fulltext_verified" else unverified).append(item)
    return {"schema_version": "1.0", "session_key": session_key,
            "input_hash": input_digest, "generated_at": utc_now(),
            "fulltext_verified": fulltext,
            "screened_unverified": unverified}


def candidate_rows(document):
    if not isinstance(document, dict):
        raise ValueError("候选文件必须是对象")
    rows = list(document.get("fulltext_verified", [])) + list(document.get("screened_unverified", []))
    if not rows:
        raise ValueError("候选文件没有候选记录")
    return rows


def generate_candidates(input_path, output_path, session_key, force=False, html_path=None,
                        allow_empty=False, allow_incomplete=False):
    input_value = read_json(input_path)
    if isinstance(input_value, dict) and input_value.get("status") == "retrieval_incomplete" and not allow_incomplete:
        raise ValueError("输入候选文件状态为retrieval_incomplete；请使用--allow-incomplete后再处理")
    document = build_candidate_document(input_value, session_key)
    output_path = Path(output_path)
    if output_path.exists() and not force:
        existing = read_json(output_path)
        if existing.get("input_hash") == document["input_hash"] and existing.get("session_key") == session_key:
            result = {"status": "candidate_idempotent", "idempotent": True,
                      "candidate_file": str(output_path), "candidate_file_sha256": file_hash(output_path)}
            if html_path:
                renderer = get_render_module()
                renderer.render_candidates(existing, html_path)
                result["candidate_html"] = str(html_path)
            return result
        if not force:
            raise ValueError("候选输入已变化；请使用--force生成新版本")
    if output_path.exists() and force and not document["fulltext_verified"] and not document["screened_unverified"] and not allow_empty:
        existing = read_json(output_path)
        if _candidate_rows(existing):
            raise ValueError("拒绝用空候选集替换已有非空候选文件；请使用--allow-empty")
    revision = None
    if output_path.exists() and force:
        revision = 1
        while output_path.with_name(output_path.stem + f".rev{revision:03d}" + output_path.suffix).exists():
            revision += 1
        revision_path = output_path.with_name(output_path.stem + f".rev{revision:03d}" + output_path.suffix)
        shutil.copy2(output_path, revision_path)
    atomic_json(output_path, document)
    result = {"status": "candidate_generated", "idempotent": False,
              "candidate_file": str(output_path), "candidate_file_sha256": file_hash(output_path),
              "fulltext_verified_count": len(document["fulltext_verified"]),
              "screened_unverified_count": len(document["screened_unverified"])}
    if revision:
        result["previous_revision"] = str(revision_path)
    if html_path:
        renderer = get_render_module()
        renderer.render_candidates(document, html_path)
        result["candidate_html"] = str(html_path)
    return result


def verify_candidate_file(candidate_path, numbers, output_path, evidence_command=None,
                          evidence_runner=None, requests_module=None, sleep_fn=time.sleep,
                          clock=time.monotonic, cache_dir=None, html_path=None):
    """Promote only selected screened candidates while preserving their numbers."""
    candidate_path = Path(candidate_path)
    output_path = Path(output_path)
    document = read_json(candidate_path)
    rows = candidate_rows(document)
    requested = set(numbers)
    by_number = {row.get("number"): row for row in rows}
    missing = sorted(requested - set(by_number))
    if missing:
        raise ValueError("候选编号不存在：" + ",".join(map(str, missing)))
    for number in requested:
        if by_number[number].get("verification_status") == "fulltext_verified":
            raise ValueError(f"候选已经fulltext_verified，无需重复核验：{number}")

    updated = []
    results = []
    for row in rows:
        if row.get("number") in requested:
            checked = verify_candidate(
                row, evidence_command=evidence_command, evidence_runner=evidence_runner,
                requests_module=requests_module, sleep_fn=sleep_fn, clock=clock,
                cache_dir=cache_dir or (BASE / ".cache" / "fulltext"))
            row = checked
            summary = {"number": row.get("number"),
                       "status": row.get("verification_status"),
                       "failure_reason": row.get("verification", {}).get("failure_reason")}
            results.append(summary)
            print("[verify] number={number} status={status} failure_reason={failure_reason}".format(
                number=summary["number"], status=summary["status"],
                failure_reason=summary["failure_reason"] or "-"), file=sys.stderr)
        updated.append(row)

    result_document = dict(document)
    result_document["fulltext_verified"] = [row for row in updated
                                              if row.get("verification_status") == "fulltext_verified"]
    result_document["screened_unverified"] = [row for row in updated
                                                if row.get("verification_status") != "fulltext_verified"]
    # Preserve the pre-verification candidate file as a numbered revision even
    # when OUT is a new path; this makes the promotion auditable.
    snapshot = output_path if output_path.exists() else candidate_path
    if snapshot.exists():
        revision = 1
        while output_path.with_name(output_path.stem + f".rev{revision:03d}" + output_path.suffix).exists():
            revision += 1
        revision_path = output_path.with_name(output_path.stem + f".rev{revision:03d}" + output_path.suffix)
        shutil.copy2(snapshot, revision_path)
    else:
        revision_path = None
    atomic_json(output_path, result_document)
    result = {"status": "verification_complete", "candidate_file": str(output_path),
            "previous_revision": str(revision_path) if revision_path else None,
            "results": results,
            "fulltext_verified_count": len(result_document["fulltext_verified"]),
            "screened_unverified_count": len(result_document["screened_unverified"])}
    if html_path:
        renderer = get_render_module()
        renderer.render_candidates(result_document, html_path)
        result["candidate_html"] = str(html_path)
    return result


def backfill_verification_file(candidate_path, output_path, cache_dir=None):
    """Backfill schema-required verification fields from local extraction caches."""
    candidate_path = Path(candidate_path)
    output_path = Path(output_path)
    cache_dir = Path(cache_dir or BASE / ".cache" / "fulltext")
    document = read_json(candidate_path)
    updated_rows = []
    changed = False
    for row in candidate_rows(document):
        row = copy.deepcopy(row)
        if row.get("verification_status") == "fulltext_verified":
            verification = row.setdefault("verification", {})
            digest = verification.get("pdf_sha256")
            cache_path = cache_dir / f"{digest}.json" if digest else None
            if not verification.get("verified_at"):
                if not cache_path or not cache_path.is_file():
                    raise ValueError(f"找不到候选的提取文本缓存，无法回填verified_at：{row.get('paper_id', '')}")
                mtime = cache_path.stat().st_mtime
                verification["verified_at"] = dt.datetime.fromtimestamp(
                    mtime, dt.timezone.utc).isoformat()
                verification["verified_at_source"] = "cache_mtime"
                changed = True
            evidence = verification.get("source_evidence") or []
            for entry in evidence:
                if isinstance(entry, dict) and not entry.get("url"):
                    entry["url"] = row.get("source_url", "")
                    changed = True
        updated_rows.append(row)
    result_document = dict(document)
    result_document["fulltext_verified"] = [row for row in updated_rows
                                              if row.get("verification_status") == "fulltext_verified"]
    result_document["screened_unverified"] = [row for row in updated_rows
                                                if row.get("verification_status") != "fulltext_verified"]
    revision_path = None
    if output_path.exists() and changed:
        revision = 1
        while output_path.with_name(output_path.stem + f".rev{revision:03d}" + output_path.suffix).exists():
            revision += 1
        revision_path = output_path.with_name(output_path.stem + f".rev{revision:03d}" + output_path.suffix)
        shutil.copy2(output_path, revision_path)
    elif not output_path.exists() and changed and candidate_path.exists():
        revision_path = output_path.with_name(output_path.stem + ".rev001" + output_path.suffix)
        shutil.copy2(candidate_path, revision_path)
    atomic_json(output_path, result_document)
    digest = file_hash(output_path)
    selection_message = "selection must be recreated" if changed else "selection remains valid; no changes needed"
    print(f"[backfill-verification] sha256={digest}; {selection_message}", file=sys.stderr)
    return {"status": "verification_backfill_complete", "candidate_file": str(output_path),
            "candidate_file_sha256": digest, "changed": changed,
            "selection_recreate_required": changed,
            "previous_revision": str(revision_path) if revision_path else None}


def parse_number_list(value):
    if value is None or value == "":
        return []
    try:
        return [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError(f"候选编号格式错误：{value}") from exc


def parse_presenters(value):
    result = {}
    if value is None or value == "":
        return result
    for entry in value.split(","):
        if "=" not in entry:
            raise ValueError(f"主讲人格式错误：{entry}")
        number, presenter = entry.split("=", 1)
        try:
            number = int(number.strip())
        except ValueError as exc:
            raise ValueError(f"主讲人编号格式错误：{number}") from exc
        result[number] = presenter.strip()
    return result


def validate_selection(document, selection, week, batch, candidate_file_sha256=None):
    rows = candidate_rows(document)
    by_number = {row.get("number"): row for row in rows}
    if len(by_number) != len(rows):
        raise ValueError("候选文件存在重复编号")
    if selection.get("session_key") != document.get("session_key"):
        raise ValueError("selection的session_key与候选文件不一致")
    actual_hash = candidate_file_sha256
    declared_hash = selection.get("candidate_file_sha256")
    if actual_hash and declared_hash != actual_hash:
        raise ValueError("candidate文件hash不匹配，selection已失效")
    selected = selection.get("selected")
    if not isinstance(selected, list):
        raise ValueError("selection缺少selected数组")
    expected = quota(week, batch)
    counts = {"core": 0, "supplement": 0}
    seen = set()
    for item in selected:
        number = item.get("number") if isinstance(item, dict) else None
        if number in seen:
            raise ValueError(f"候选编号重复：{number}")
        seen.add(number)
        if number not in by_number:
            raise ValueError(f"候选编号不存在：{number}")
        role = item.get("role") if isinstance(item, dict) else None
        if role not in counts:
            raise ValueError(f"角色必须是core或supplement：{role}")
        counts[role] += 1
        row = by_number[number]
        if row.get("verification_status") != "fulltext_verified":
            raise ValueError(f"候选未通过fulltext_verified，不可选择：{number}")
        if not is_text(item.get("presenter")):
            raise ValueError(f"主讲人不能为空：{number}")
    if counts != expected:
        raise ValueError(f"本周配额错误：需要core={expected['core']}、supplement={expected['supplement']}，实际core={counts['core']}、supplement={counts['supplement']}")
    return {"status": "selection_valid", "counts": counts,
            "candidate_file_sha256": actual_hash,
            "selection_sha256": payload_hash(selection)}


def create_selection(candidate_path, week, batch, core, supplement, presenters, output_path):
    document = read_json(candidate_path)
    candidate_digest = file_hash(candidate_path)
    core_numbers = parse_number_list(core)
    supplement_numbers = parse_number_list(supplement)
    presenter_map = parse_presenters(presenters)
    selected = ([{"number": n, "role": "core", "presenter": presenter_map.get(n, "")} for n in core_numbers]
                + [{"number": n, "role": "supplement", "presenter": presenter_map.get(n, "")} for n in supplement_numbers])
    selection = {"schema_version": "1.0", "session_key": document.get("session_key"),
                 "candidate_file_sha256": candidate_digest, "selected": selected,
                 "selected_at": utc_now()}
    result = validate_selection(document, selection, week, batch, candidate_digest)
    atomic_json(output_path, selection)
    return {"status": "selection_created", "selection_file": str(output_path),
            "candidate_file_sha256": candidate_digest,
            "selection_sha256": file_hash(output_path), "counts": result["counts"]}


def author_selection(candidate_path, selection_path, output_dir, week, batch):
    document = read_json(candidate_path)
    selection = read_json(selection_path)
    validation = validate_selection(document, selection, week, batch, file_hash(candidate_path))
    root = Path(output_dir) / document["session_key"]
    candidate_digest = file_hash(candidate_path)
    selection_digest = file_hash(selection_path)
    release_key = hashlib.sha256((candidate_digest + selection_digest).encode()).hexdigest()[:16]
    existing = sorted(root.glob("rev*/authoring_manifest.json")) if root.exists() else []
    for manifest_path in existing:
        prior = read_json(manifest_path)
        if prior.get("release_key") == release_key:
            return {"status": "authoring_idempotent", "idempotent": True,
                    "output_dir": str(manifest_path.parent), "release_key": release_key}
    revision = len(existing) + 1
    revision_dir = root / f"rev{revision:03d}"
    revision_dir.mkdir(parents=True, exist_ok=False)
    selected_rows = {row["number"]: row for row in candidate_rows(document)}
    manifest = {"schema_version": "1.0", "status": "selected", "session_key": document["session_key"],
                "release_key": release_key, "candidate_file_sha256": candidate_digest,
                "selection_file_sha256": selection_digest, "selected": [
                    {**entry, "title": selected_rows[entry["number"]].get("title", ""),
                     "source_url": selected_rows[entry["number"]].get("source_url", "")}
                    for entry in selection["selected"]]}
    atomic_json(revision_dir / "authoring_manifest.json", manifest)
    renderer = get_render_module()
    renderer.render_selection_preview(document, selection, revision_dir / "selected.html")
    return {"status": "authoring_prepared", "idempotent": False,
            "output_dir": str(revision_dir), "release_key": release_key,
            "validation": validation}


@contextlib.contextmanager
def state_lock(state_dir):
    state_dir.mkdir(parents=True, exist_ok=True)
    lock_dir = state_dir / ".lock"
    try:
        lock_dir.mkdir()
    except FileExistsError as exc:
        raise ValueError(f"state is locked; another build may be running: {lock_dir}") from exc
    try:
        yield
    finally:
        lock_dir.rmdir()


def get_renderer():
    return get_render_module().render_release


def get_render_module():
    path = BASE / "render.py"
    if not path.is_file():
        raise ValueError("render.py is not present; cannot build HTML")
    spec = importlib.util.spec_from_file_location("paperbot_local_render", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_publication(publication, output_dir, config=None, groups=None, demo=False, renderer=None,
                      expected_verifications=None):
    validation = validate_publication(publication, config, groups, demo, expected_verifications)
    if validation["status"] not in ("valid", "valid_demo"):
        return validation
    root = Path(output_dir).resolve()
    if demo:
        root = root / "demo"
    root.mkdir(parents=True, exist_ok=True)
    state_dir = root / "state"
    group_id = publication["group_id"]
    release_id = publication["release_id"]
    digest = payload_hash(publication)
    state_path = state_dir / (group_id + ".json")
    final_dir = root / group_id / release_id
    with state_lock(state_dir):
        state = read_json(state_path) if state_path.exists() else {
            "schema_version": "1.0", "demo": demo, "releases": {}, "history": {},
            "path_base": "output_root",
            "ready_local_material_count": 0, "delivered_material_count": 0,
        }
        if state.get("demo") != demo:
            raise ValueError("demo/real state mismatch")
        previous = state["releases"].get(release_id)
        if previous:
            if previous["sha256"] != digest:
                raise ValueError("release_id already exists with different content; use a new versioned release_id")
            if not final_dir.is_dir():
                raise ValueError("state references missing local artifacts; investigate before retrying")
            return {"status": "ready_demo" if demo else "ready_local", "idempotent": True,
                    "output_dir": str(final_dir), "sha256": digest, "delivered": False,
                    "source_verification": validation["source_verification"]}
        if not demo:
            for item in publication["items"]:
                if item["paper_id"] in state["history"] and not item.get("revisit"):
                    raise ValueError("previously used document requires revisit=true and a new learning purpose: " + item["paper_id"])
        if final_dir.exists():
            raise ValueError("output directory already exists without a matching completed state; do not overwrite")
        final_dir.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=final_dir.parent))
        try:
            render = renderer or get_renderer()
            render_result = render(publication, staging, demo=demo)
            if not (staging / "index.html").is_file():
                raise ValueError("renderer did not produce index.html")
            if len(list(staging.rglob("*.html"))) < len(publication["items"]) + 1:
                raise ValueError("renderer must produce one lesson HTML per material plus the batch index")
            atomic_json(staging / "publication.json", publication)
            atomic_json(staging / "validation.json", validation)
            manifest = {"schema_version": "1.0", "group_id": group_id, "release_id": release_id,
                        "status": "ready_demo" if demo else "ready_local", "sha256": digest,
                        "created_at": utc_now(), "demo": demo, "material_count": len(publication["items"]),
                        "delivered": False, "remote_publication_attempted": False,
                        "source_verification": validation["source_verification"]}
            atomic_json(staging / "manifest.json", manifest)
            os.replace(staging, final_dir)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        state["path_base"] = "output_root"
        state["releases"][release_id] = {"sha256": digest, "path": final_dir.relative_to(root).as_posix(),
                                          "path_base": "output_root",
                                          "status": manifest["status"], "created_at": manifest["created_at"]}
        if not demo:
            state["ready_local_material_count"] += len(publication["items"])
            for item in publication["items"]:
                record = state["history"].setdefault(item["paper_id"], {"first_release": release_id, "releases": []})
                record["releases"].append(release_id)
        atomic_json(state_path, state)
    return {"status": manifest["status"], "idempotent": False, "output_dir": str(final_dir),
            "sha256": digest, "material_count": len(publication["items"]), "delivered": False,
            "source_verification": validation["source_verification"]}


def group_plan(groups, group_id, week, batch):
    expected = quota(week, batch)
    if group_id not in groups:
        raise ValueError("unknown group")
    group = groups[group_id]
    matches = [row for row in group.get("weekly_plan", []) if row.get("week") == week]
    if len(matches) != 1:
        raise ValueError("exactly one curriculum row is required for the requested week")
    week_plan = matches[0]
    slots = week_plan.get("core_slots", [])
    assigned_slots = slots if week >= 3 else slots[0:1] if batch == "A" else slots[1:2]
    return {"group_id": group_id, "group_name": group.get("name"), "week": week, "batch": batch,
            "quota": expected, "curriculum": week_plan, "batch_core_slots": assigned_slots,
            "batch_supplement_guidance": week_plan.get("supplement_slot"),
            "status": "planned", "timers_installed": False, "delivered": False}


ARXIV_QUERY_STOPWORDS = {"of", "in", "on", "for", "to", "the", "a", "an", "and", "with", "out"}
ARXIV_SYNTAX_RE = re.compile(r"(?:\b(?:all|ti|abs|cat|au):|[()]|\b(?:AND|OR|ANDNOT)\b)")
ARXIV_IMPLICIT_PHRASE_RE = re.compile(r'"[^"]+"|\bout\s+of\s+sample\b|\bin\s+sample\b', re.IGNORECASE)


def _configured_query_texts(curriculum):
    explicit = curriculum.get("arxiv_query")
    if explicit:
        return explicit if isinstance(explicit, list) else [explicit]
    configured = curriculum.get("search_queries", [])
    return [entry.get("query", entry.get("arxiv_query", "")) if isinstance(entry, dict) else entry
            for entry in configured]


def _has_arxiv_syntax(query):
    return bool(ARXIV_SYNTAX_RE.search(str(query or "")))


def _arxiv_query_terms(query):
    """Translate a human curriculum query into an arXiv all-fields query."""
    text = str(query or "").strip()
    if _has_arxiv_syntax(text):
        return text
    phrases = []
    spans = []
    for match in ARXIV_IMPLICIT_PHRASE_RE.finditer(text):
        phrase = match.group(0).strip('"')
        phrases.append(re.sub(r"\s+", " ", phrase).strip())
        spans.append(match.span())
    remainder = text
    for start, end in reversed(spans):
        remainder = remainder[:start] + " " + remainder[end:]
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9_./:+-]*|[\u4e00-\u9fff]+", remainder)
    terms = [f'all:"{phrase}"' for phrase in phrases if phrase]
    terms.extend(f"all:{word}" for word in words if word.casefold() not in ARXIV_QUERY_STOPWORDS)
    if not terms:
        raise ValueError(f"检索式没有可用词：{query}")
    return " AND ".join(terms)


def _arxiv_query_term_parts(query):
    text = str(query or "").strip()
    if _has_arxiv_syntax(text):
        return [], []
    phrases = []
    spans = []
    for match in ARXIV_IMPLICIT_PHRASE_RE.finditer(text):
        phrase = re.sub(r"\s+", " ", match.group(0).strip('"')).strip()
        if phrase:
            phrases.append(f'all:"{phrase}"')
            spans.append(match.span())
    remainder = text
    for start, end in reversed(spans):
        remainder = remainder[:start] + " " + remainder[end:]
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9_./:+-]*|[\u4e00-\u9fff]+", remainder)
    return phrases, [f"all:{word}" for word in words if word.casefold() not in ARXIV_QUERY_STOPWORDS]


def arxiv_query_tiers(query, categories=None):
    """Build strict, relaxed, and core arXiv query tiers."""
    text = str(query or "").strip()
    suffix = " AND (" + " OR ".join(f"cat:{category}" for category in (categories or [])) + ")" if categories else ""
    if _has_arxiv_syntax(text):
        return [("strict", text)]
    phrases, words = _arxiv_query_term_parts(text)
    terms = phrases + words
    if not terms:
        raise ValueError(f"检索式没有可用词：{query}")
    tiers = []

    def add_tier(name, value):
        if not tiers or tiers[-1][1] != value:
            tiers.append((name, value))

    add_tier("strict", " AND ".join(terms) + suffix)
    if phrases:
        core = phrases[0]
        remainder = phrases[1:] + words
    else:
        core_terms = words[:2]
        if len(core_terms) < 2:
            return tiers
        core = " AND ".join(core_terms)
        remainder = words[2:]
    if remainder:
        add_tier("relaxed", core + " AND (" + " OR ".join(remainder) + ")" + suffix)
    add_tier("core", core + suffix)
    return tiers


def arxiv_queries_for_week(curriculum, group):
    """Return exact arXiv queries, honoring explicit overrides and categories."""
    explicit = curriculum.get("arxiv_query")
    if explicit:
        return explicit if isinstance(explicit, list) else [explicit]
    configured = _configured_query_texts(curriculum)
    categories = group.get("arxiv_categories", []) or []
    queries = []
    for entry in configured:
        if isinstance(entry, dict) and entry.get("arxiv_query"):
            queries.append(entry["arxiv_query"])
            continue
        raw = entry.get("query", "") if isinstance(entry, dict) else entry
        queries.append(arxiv_query_tiers(raw, categories)[0][1])
    return queries


def full_prompt(group, config, base=BASE):
    # The checked-in prompt files are the canonical model-facing text.  The
    # legacy embedded copies in groups.json remain metadata for compatibility.
    candidate = config.get("prompt_files", {}).get(group["id"], f"prompts/{group['id']}.txt")
    path = Path(candidate)
    if not path.is_absolute():
        path = base / path
    if path.is_file():
        return path.read_text(encoding="utf-8")
    for key in ("full_prompt", "prompt"):
        if is_text(group.get(key)):
            return group[key]
    raise ValueError("complete group prompt is missing; domain_prompt alone is not a full workflow")


def prepare_request(groups, config, group_id, week, batch, candidates=None, selection_gate=None):
    plan = group_plan(groups, group_id, week, batch)
    schema_path = BASE / "schemas" / "publication.schema.json"
    output_schema = read_json(schema_path) if schema_path.is_file() else None
    if output_schema is not None and not isinstance(output_schema, dict):
        raise ValueError("publication.schema.json must contain a complete JSON Schema object")
    return {"schema_version": "1.0", "status": "awaiting_agent" if output_schema else "schema_required", "prepared_at": utc_now(),
            "group_id": group_id, "week": week, "batch": batch,
            "system_prompt": full_prompt(groups[group_id], config), "plan": plan,
            "output_schema": output_schema, "schema_file": str(schema_path),
            "missing": [] if output_schema else ["output_schema: include schemas/publication.schema.json before invoking an agent"],
            "candidates": candidates if candidates is not None else [],
            "selection_gate": selection_gate,
            "required_sections": list(SECTION_IDS), "scoring": {"weights": WEIGHTS, "thresholds": get_thresholds(config)},
            "agent_requirements": [
                "Perform actual source retrieval and full-text verification before assigning fulltext_verified.",
                "Produce publication.json schema 1.0 with source_evidence, score_evidence and 12 teaching sections.",
                "Metadata-only candidates cannot be promoted to fulltext_verified without opening and checking the source.",
                "Return valid JSON only on stdout; route diagnostic logging to stderr.",
                "If sources or quota cannot be satisfied, return partial items without fabrication; local validation blocks publication.",
            ], "delivered": False}


def generate_schedule(start_date, group_ids, timezone="Asia/Shanghai"):
    if not start_date:
        return {"status": "configuration_required", "missing": ["program_start_date"],
                "timers_installed": False, "delivered": False, "batches": []}
    start = dt.date.fromisoformat(start_date)
    if start.weekday() != 0:
        raise ValueError("program_start_date must be a Monday; explicitly choose the training start date")
    zone = ZoneInfo(timezone)
    entries = []
    for week in range(1, 9):
        offsets = [(1, "A"), (4, "B")] if week <= 2 else [(4, "A")]
        for offset, batch in offsets:
            day = start + dt.timedelta(days=(week - 1) * 7 + offset)
            moment = dt.datetime.combine(day, dt.time(18, 0), zone)
            entries.append({"week": week, "batch": batch, "release_at": moment.isoformat(),
                            "quota_per_group": quota(week, batch), "groups": list(group_ids)})
    return {"status": "schedule_proposed", "program_start_date": start.isoformat(), "timezone": timezone,
            "batches": entries, "materials_per_group": 26, "core_per_group": 16,
            "supplement_per_group": 10, "timers_installed": False, "delivered": False}


def _wait_for_arxiv_gap(sleep_fn=time.sleep):
    global _LAST_ARXIV_REQUEST_AT
    now = time.monotonic()
    if _LAST_ARXIV_REQUEST_AT is not None:
        remaining = ARXIV_DELAY_SECONDS - (now - _LAST_ARXIV_REQUEST_AT)
        if remaining > 0:
            sleep_fn(remaining)
    _LAST_ARXIV_REQUEST_AT = time.monotonic()


def _get_arxiv_xml(url, timeout=60):
    """Fetch one Atom response with requests when available.

    urllib is intentionally only a compatibility fallback for environments
    where requests cannot be imported; it is not used as a 406 retry path.
    """
    if requests is not None:
        response = requests.get(url, headers=ARXIV_HEADERS, timeout=timeout)
        try:
            response.raise_for_status()
        except Exception as exc:
            if getattr(exc, "response", None) is None:
                try:
                    exc.response = response
                except Exception:
                    pass
            raise
        return response.content
    request = urllib.request.Request(url, headers=ARXIV_HEADERS)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read(5_000_000)


def _arxiv_error_status(exc):
    response = getattr(exc, "response", None)
    return (getattr(response, "status_code", None) or getattr(exc, "status_code", None)
            or getattr(exc, "code", None))


def _arxiv_retry_after(exc):
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", {}) or {}
    value = headers.get("Retry-After") or headers.get("retry-after")
    try:
        return max(0.0, float(value)) if value is not None else None
    except (TypeError, ValueError):
        return None


def _arxiv_retryable(exc):
    status = _arxiv_error_status(exc)
    name = type(exc).__name__.casefold()
    message = str(exc).casefold()
    timeout = isinstance(exc, TimeoutError) or "timeout" in name or "timed out" in message
    return timeout or status == 429 or (isinstance(status, int) and 500 <= status <= 599)


def discover_arxiv(query, max_results=30, sleep_fn=time.sleep):
    if not is_text(query) or not 1 <= max_results <= 100:
        raise ValueError("query required; max-results must be 1–100")
    params = urllib.parse.urlencode({"search_query": query, "start": 0, "max_results": max_results,
                                    "sortBy": "relevance", "sortOrder": "descending"})
    url = "https://export.arxiv.org/api/query?" + params
    last_error = None
    for attempt, base_wait in enumerate(ARXIV_RETRY_WAITS):
        _wait_for_arxiv_gap(sleep_fn)
        try:
            raw = _get_arxiv_xml(url, timeout=60)
            last_error = None
            break
        except Exception as exc:
            last_error = exc
            if not _arxiv_retryable(exc) or attempt + 1 == len(ARXIV_RETRY_WAITS):
                break
            wait = _arxiv_retry_after(exc)
            sleep_fn(wait if wait is not None else base_wait)
            global _LAST_ARXIV_REQUEST_AT
            _LAST_ARXIV_REQUEST_AT = time.monotonic()
    if last_error is not None:
        return {"status": "retrieval_failed", "provider": "arxiv", "query": query,
                "error": str(last_error), "items": [], "fulltext_verified": False}
    try:
        root = ET.fromstring(raw)
    except Exception as exc:
        return {"status": "retrieval_failed", "provider": "arxiv", "query": query,
                "error": str(exc), "items": [], "fulltext_verified": False}
    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    items = []
    for entry in root.findall("atom:entry", ns):
        entry_url = entry.findtext("atom:id", "", ns)
        if "/abs/" not in entry_url:
            if "errors" in entry_url:
                return {"status": "retrieval_failed", "provider": "arxiv", "query": query,
                        "error": " ".join(entry.findtext("atom:summary", "arXiv query error", ns).split()),
                        "items": [], "fulltext_verified": False}
            continue
        arxiv_version_id = entry_url.split("/abs/", 1)[1]
        arxiv_id = re.sub(r"v\d+$", "", arxiv_version_id)
        links = {link.get("title", link.get("rel", "link")): link.get("href") for link in entry.findall("atom:link", ns)}
        items.append({"paper_id": "arxiv:" + arxiv_id, "arxiv_version_id": arxiv_version_id,
                      "title": " ".join(entry.findtext("atom:title", "", ns).split()),
                      "authors": [author.findtext("atom:name", "", ns) for author in entry.findall("atom:author", ns)],
                      "first_publication_date": entry.findtext("atom:published", "", ns),
                      "revision_date": entry.findtext("atom:updated", "", ns),
                      "source_url": entry_url, "pdf_url": links.get("pdf"),
                      "doi": entry.findtext("arxiv:doi", None, ns),
                      "abstract": " ".join(entry.findtext("atom:summary", "", ns).split()),
                      "verification_status": "metadata_only"})
    return {"status": "metadata_only", "provider": "arxiv", "query": query, "retrieved_at": utc_now(),
            "count": len(items), "items": items, "fulltext_verified": False,
            "usage_note": "One serial API request; keep at least 3 seconds between repeated calls. Metadata is not teaching material."}


def gather_arxiv_candidates(groups, group_id, week, batch, output_path,
                            max_results=30, min_per_query=6, sleep_fn=time.sleep):
    """Fetch a week's configured arXiv metadata queries into candidates input.

    This is deliberately metadata-only: every row remains screened_unverified,
    contains no scores, and must be full-text verified upstream before selection.
    """
    plan = group_plan(groups, group_id, week, batch)
    curriculum = plan.get("curriculum", {})
    original_queries = _configured_query_texts(curriculum)
    queries = arxiv_queries_for_week(curriculum, groups[group_id])
    if not queries or len(original_queries) != len(queries):
        raise ValueError("该周配置没有search_queries")
    if not isinstance(min_per_query, int) or min_per_query < 1:
        raise ValueError("min_per_query must be a positive integer")
    deduped = {}
    query_results = []
    retrieval_failed = False
    categories = groups[group_id].get("arxiv_categories", []) or []
    for original_query in original_queries:
        tiers = arxiv_query_tiers(original_query, categories)
        for tier_index, (tier_name, query) in enumerate(tiers):
            result = discover_arxiv(query, max_results, sleep_fn=sleep_fn)
            count = result.get("count", 0)
            query_results.append({"query": original_query, "arxiv_query": query, "tier": tier_name,
                                  "status": result.get("status"), "count": count,
                                  "error": result.get("error")})
            if result.get("status") != "metadata_only":
                retrieval_failed = True
                break
            for item in result.get("items", []):
                paper_id = item.get("paper_id")
                if not paper_id or paper_id in deduped:
                    continue
                row = dict(item)
                row["verification_status"] = "screened_unverified"
                row["discovery_tier"] = tier_name
                row.pop("scores", None)
                row.pop("score", None)
                row.pop("total_score", None)
                row.pop("score_evidence", None)
                row.pop("role_suggestion", None)
                row["discovery_query"] = query
                deduped[paper_id] = row
            if count >= min_per_query or tier_index + 1 >= len(tiers):
                break
    output_status = "candidate_input_written" if deduped and not retrieval_failed else "retrieval_incomplete"
    document = {
        "schema_version": "1.0",
        "input_kind": "arxiv_metadata_candidates",
        "status": output_status,
        "metadata_only": True,
        "group_id": group_id,
        "week": week,
        "batch": batch,
        "queries": query_results,
        "candidates": list(deduped.values()),
        "verification_note": "仅见 arXiv metadata；所有候选均为 screened_unverified，未评分。",
    }
    atomic_json(output_path, document)
    result = {"status": output_status, "output": str(output_path),
            "query_count": len(queries), "candidate_count": len(deduped),
            "metadata_only": True, "fulltext_verified_count": 0,
            "queries": query_results,
            "min_per_query": min_per_query}
    if output_status == "retrieval_incomplete":
        print(f"[gather] WARNING: arXiv retrieval incomplete; wrote {len(deduped)} candidates, not a successful gather.",
              file=sys.stderr)
    return result


def doctor(config_dir=None):
    directory = Path(config_dir) if config_dir else BASE / "config"
    checks = {"python_311_or_newer": sys.version_info >= (3, 11),
              "groups_config_exists": (directory / "groups.json").is_file(),
              "runtime_config_exists": (directory / "runtime.json").is_file(),
              "renderer_exists": (BASE / "render.py").is_file(),
              "agent_command_present": bool(os.environ.get("PAPERBOT_AGENT_COMMAND")),
              "builtin_search_scope": "arxiv_metadata_only",
              "remote_delivery_adapter": "not_implemented_in_local_runner",
              "timers_installed_by_this_runner": False}
    try:
        config, groups = load_config(directory)
        checks["configuration_valid"] = True
        checks["group_count"] = len(groups)
        checks["program_start_date_configured"] = bool(config.get("program_start_date"))
        checks["full_prompts_present"] = all(bool(full_prompt(g, config)) for g in groups.values())
    except (ValueError, OSError, KeyError, TypeError) as exc:
        checks["configuration_valid"] = False
        checks["configuration_error"] = str(exc)
    return {"status": "local_diagnostics", "checks": checks, "secrets_printed": False,
            "online_deployment_confirmed": False, "delivered": False}


def run_agent(request_data, config, groups, output_dir, timeout=300):
    if request_data.get("candidates") and not request_data.get("selection_gate"):
        raise ValueError("authoring前必须存在并验证selection文件；不能直接对未选择候选生成材料")
    command_text = os.environ.get("PAPERBOT_AGENT_COMMAND")
    if not command_text:
        return {"status": "awaiting_agent", "missing": ["PAPERBOT_AGENT_COMMAND"],
                "request_prepared": True, "html_generated": False, "delivered": False}
    if not isinstance(request_data.get("output_schema"), dict):
        raise ValueError("complete output_schema is required; use prepare with schemas/publication.schema.json present")
    try:
        command = json.loads(command_text)
    except json.JSONDecodeError as exc:
        raise ValueError("PAPERBOT_AGENT_COMMAND must be a JSON array of command arguments") from exc
    if not isinstance(command, list) or not command or not all(is_text(x) for x in command):
        raise ValueError("PAPERBOT_AGENT_COMMAND must be a nonempty JSON string array")
    try:
        completed = subprocess.run(command, input=json.dumps(request_data, ensure_ascii=False),
                                   text=True, capture_output=True, shell=False, cwd=BASE, timeout=timeout,
                                   check=False)
    except subprocess.TimeoutExpired:
        return {"status": "agent_failed", "reason": "timeout", "timeout_seconds": timeout,
                "command_arguments_omitted": True, "delivered": False}
    if completed.returncode:
        return {"status": "agent_failed", "returncode": completed.returncode,
                "stderr_omitted": True, "delivered": False}
    try:
        publication = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError("agent stdout must contain exactly one publication JSON object") from exc
    if not isinstance(publication, dict):
        raise ValueError("agent stdout must contain a publication JSON object, not an array or scalar")
    for key in ("group_id", "week", "batch"):
        if publication.get(key) != request_data.get(key):
            raise ValueError("agent returned a different " + key + " than requested")
    # The selection gate is authoritative for presenter assignment.  The
    # agent may omit the optional publication field, so merge it before build.
    by_paper = {item.get("paper_id"): item.get("presenter", "")
                for item in request_data.get("candidates", []) if item.get("paper_id")}
    presenter_warnings = []
    for item in publication.get("items", []):
        if not is_text(item.get("presenter")):
            presenter = by_paper.get(item.get("paper_id"), "")
            if presenter:
                item["presenter"] = presenter
            else:
                presenter_warnings.append(f"未匹配主讲人：{item.get('paper_id', '')}")
    expected_verifications = {item.get("paper_id"): verification_match_record(item.get("verification", {}))
                              for item in request_data.get("candidates", []) if item.get("paper_id")}
    result = build_publication(publication, output_dir, config, groups, demo=False,
                               expected_verifications=expected_verifications)
    if presenter_warnings:
        result["warnings"] = presenter_warnings
    return result


def author_items(request_path, output_path, config, groups, cache_dir=None,
                 checkpoint_dir=None, model_command=None):
    """Run the resumable, unbounded Stage 3a scaffold from a prepared request."""
    try:
        from authoring import author_session
    except ImportError:
        from paperbot.authoring import author_session
    command_text = model_command or os.environ.get("PAPERBOT_AUTHOR_MODEL_COMMAND")
    if not command_text:
        default_adapter = BASE / "adapters" / "deepseek_author.py"
        if not default_adapter.is_file():
            raise ValueError(f"未找到默认author adapter：{default_adapter}；请提供PAPERBOT_AUTHOR_MODEL_COMMAND或--model-command")
        command = [sys.executable, str(default_adapter)]
    else:
        command = None
    try:
        if command is None:
            command = json.loads(command_text) if isinstance(command_text, str) else command_text
    except json.JSONDecodeError as exc:
        raise ValueError("model-command必须是JSON字符串数组") from exc
    if not isinstance(command, list) or not command or not all(is_text(x) for x in command):
        raise ValueError("model-command必须是非空JSON字符串数组")

    def model(request):
        return invoke_author_model(command, request, cwd=BASE)

    request = read_json(request_path)
    publication, expected = author_session(request, model, cache_dir=cache_dir,
                                           checkpoint_dir=checkpoint_dir,
                                           model_name="command:" + command[0])
    validation = validate_publication(publication, config, groups,
                                      expected_verifications=expected)
    atomic_json(output_path, publication)
    return validation


def invoke_author_model(command, request, cwd=BASE):
    """Run an author adapter without communicate(), preserving live stderr."""
    def redact(text):
        value = str(text or "")
        api_key = os.environ.get("DS_API_KEY")
        if api_key:
            value = value.replace(api_key, "[REDACTED]")
        return re.sub(r"Bearer\s+\S+", "Bearer [REDACTED]", value, flags=re.IGNORECASE)

    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, cwd=cwd)
    stderr_tail = deque()
    tail_size = 0
    stdout_parts = []

    def write_stdin():
        try:
            process.stdin.write(json.dumps(request, ensure_ascii=False))
            process.stdin.close()
        except (BrokenPipeError, OSError):
            pass

    def read_stdout():
        stdout_parts.append(process.stdout.read())

    def forward_stderr():
        nonlocal tail_size
        for line in process.stderr:
            safe = redact(line)
            print(safe, end="", file=sys.stderr, flush=True)
            stderr_tail.append(safe)
            tail_size += len(safe)
            while tail_size > 500 and stderr_tail:
                removed = stderr_tail.popleft()
                tail_size -= len(removed)

    threads = [threading.Thread(target=write_stdin, daemon=True),
               threading.Thread(target=read_stdout, daemon=True),
               threading.Thread(target=forward_stderr, daemon=True)]
    for thread in threads:
        thread.start()
    process.wait()
    for thread in threads:
        thread.join()
    for stream in (process.stdin, process.stdout, process.stderr):
        try:
            stream.close()
        except (AttributeError, OSError):
            pass
    if process.returncode:
        detail = "".join(stderr_tail)[-500:]
        suffix = f"; stderr: {detail}" if detail else ""
        raise RuntimeError(f"author model failed: {process.returncode}{suffix}")
    try:
        return json.loads("".join(stdout_parts))
    except json.JSONDecodeError as exc:
        raise ValueError("author model stdout must be one JSON object") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, default=BASE / "config")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "prepare"):
        item = sub.add_parser(name)
        item.add_argument("--group", required=True)
        item.add_argument("--week", required=True, type=int)
        item.add_argument("--batch", choices=("A", "B"), default="A")
        item.add_argument("--output", type=Path)
        if name == "prepare":
            item.add_argument("--candidates", type=Path)
            item.add_argument("--selection-file", type=Path)
    for name in ("validate", "build"):
        item = sub.add_parser(name)
        item.add_argument("publication", type=Path)
        item.add_argument("--demo", action="store_true")
        if name == "build":
            item.add_argument("--output-dir", type=Path, default=BASE / "output")
    sub.add_parser("doctor")
    item = sub.add_parser("schedule")
    item.add_argument("--start-date")
    item.add_argument("--output", type=Path)
    item = sub.add_parser("discover")
    item.add_argument("--query", required=True)
    item.add_argument("--max-results", type=int, default=30)
    item.add_argument("--output", type=Path)
    item = sub.add_parser("gather")
    item.add_argument("--group", required=True)
    item.add_argument("--week", required=True, type=int)
    item.add_argument("--batch", choices=("A", "B"), required=True)
    item.add_argument("--max-results", type=int, default=30)
    item.add_argument("--min-per-query", type=int, default=6)
    item.add_argument("--output", required=True, type=Path)
    item = sub.add_parser("run-agent")
    item.add_argument("request", type=Path)
    item.add_argument("--output-dir", type=Path, default=BASE / "output")
    item.add_argument("--timeout", type=int, default=300)
    item = sub.add_parser("author-items")
    item.add_argument("request", type=Path)
    item.add_argument("--output", required=True, type=Path)
    item.add_argument("--cache-dir", type=Path)
    item.add_argument("--checkpoint-dir", type=Path)
    item.add_argument("--model-command", help="JSON数组；不提供时读取PAPERBOT_AUTHOR_MODEL_COMMAND")
    item = sub.add_parser("candidates")
    item.add_argument("--input", required=True, type=Path)
    item.add_argument("--session-key", required=True)
    item.add_argument("--output", required=True, type=Path)
    item.add_argument("--html", type=Path)
    item.add_argument("--force", action="store_true")
    item.add_argument("--allow-empty", action="store_true")
    item.add_argument("--allow-incomplete", action="store_true")
    item = sub.add_parser("verify")
    item.add_argument("--candidate-file", required=True, type=Path)
    item.add_argument("--numbers", required=True, help="逗号分隔的screened_unverified候选编号")
    item.add_argument("--output", required=True, type=Path)
    item.add_argument("--evidence-command", help="JSON数组；不提供时使用PAPERBOT_EVIDENCE_COMMAND或默认adapter")
    item.add_argument("--cache-dir", type=Path)
    item.add_argument("--html", type=Path)
    item = sub.add_parser("backfill-verification")
    item.add_argument("--candidate-file", required=True, type=Path)
    item.add_argument("--output", required=True, type=Path)
    item.add_argument("--cache-dir", type=Path)
    item = sub.add_parser("select")
    item.add_argument("--candidate-file", required=True, type=Path)
    item.add_argument("--week", required=True, type=int)
    item.add_argument("--batch", choices=("A", "B"), required=True)
    item.add_argument("--core", default="")
    item.add_argument("--supplement", default="")
    item.add_argument("--presenter", default="")
    item.add_argument("--output", required=True, type=Path)
    item = sub.add_parser("author")
    item.add_argument("--candidate-file", required=True, type=Path)
    item.add_argument("--selection-file", required=True, type=Path)
    item.add_argument("--week", required=True, type=int)
    item.add_argument("--batch", choices=("A", "B"), required=True)
    item.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            result = doctor(args.config_dir)
        elif args.command == "discover":
            result = discover_arxiv(args.query, args.max_results)
            if args.output:
                atomic_json(args.output, result)
        elif args.command == "candidates":
            result = generate_candidates(args.input, args.output, args.session_key, args.force, args.html,
                                         args.allow_empty, args.allow_incomplete)
        elif args.command == "verify":
            command = json.loads(args.evidence_command) if args.evidence_command else None
            result = verify_candidate_file(args.candidate_file, parse_number_list(args.numbers),
                                           args.output, evidence_command=command,
                                           cache_dir=args.cache_dir, html_path=args.html)
        elif args.command == "backfill-verification":
            result = backfill_verification_file(args.candidate_file, args.output, args.cache_dir)
        elif args.command == "select":
            result = create_selection(args.candidate_file, args.week, args.batch, args.core,
                                      args.supplement, args.presenter, args.output)
        elif args.command == "author":
            result = author_selection(args.candidate_file, args.selection_file, args.output_dir,
                                      args.week, args.batch)
        else:
            config, groups = load_config(args.config_dir)
            if args.command == "gather":
                result = gather_arxiv_candidates(groups, args.group, args.week, args.batch,
                                                 args.output, args.max_results, args.min_per_query)
            elif args.command == "plan":
                result = group_plan(groups, args.group, args.week, args.batch)
            elif args.command == "prepare":
                candidates = read_json(args.candidates) if args.candidates else []
                if args.selection_file:
                    if not args.candidates:
                        raise ValueError("使用selection时必须同时提供--candidates候选文件")
                    candidate_document = read_json(args.candidates)
                    selection = read_json(args.selection_file)
                    validate_selection(candidate_document, selection, args.week, args.batch,
                                       file_hash(args.candidates))
                    selected_by_number = {item["number"]: item for item in selection["selected"]}
                    chosen = set(selected_by_number)
                    candidates = []
                    for item in candidate_rows(candidate_document):
                        if item.get("number") in chosen:
                            candidate = dict(item)
                            candidate["role"] = selected_by_number[item["number"]]["role"]
                            candidate["presenter"] = selected_by_number[item["number"]].get("presenter", "")
                            candidates.append(candidate)
                    selection_gate = {"candidate_file_sha256": file_hash(args.candidates),
                                      "selection_file_sha256": file_hash(args.selection_file),
                                      "selected_numbers": sorted(chosen),
                                      "presenters": {str(number): entry.get("presenter", "")
                                                     for number, entry in selected_by_number.items()}}
                else:
                    selection_gate = None
                result = prepare_request(groups, config, args.group, args.week, args.batch, candidates, selection_gate)
            elif args.command == "validate":
                result = validate_publication(read_json(args.publication), config, groups, args.demo)
            elif args.command == "build":
                result = build_publication(read_json(args.publication), args.output_dir, config, groups, args.demo)
            elif args.command == "schedule":
                result = generate_schedule(args.start_date or config.get("program_start_date"), groups,
                                           config.get("timezone", "Asia/Shanghai"))
            elif args.command == "run-agent":
                result = run_agent(read_json(args.request), config, groups, args.output_dir, args.timeout)
            elif args.command == "author-items":
                result = author_items(args.request, args.output, config, groups,
                                      cache_dir=args.cache_dir,
                                      checkpoint_dir=args.checkpoint_dir,
                                      model_command=args.model_command)
            else:
                raise ValueError("unsupported command")
        destination = getattr(args, "output", None) if args.command in ("plan", "prepare", "schedule") else None
        if destination:
            atomic_json(destination, result)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 2 if result.get("status") in {"invalid", "partial_draft", "retrieval_failed", "retrieval_incomplete", "agent_failed", "configuration_required", "schema_required"} else 0
    except (ValueError, OSError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
        print(json.dumps({"status": "blocked", "error": str(exc), "delivered": False}, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
