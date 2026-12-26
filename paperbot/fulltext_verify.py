"""Offline-friendly full-text verification helpers for PaperBot.

The module has no daily_bot imports and keeps retrieval, PDF parsing, evidence
validation, and the external evidence-agent contract separate.
"""
from __future__ import annotations

import hashlib
import json
import os
import datetime as dt
from pathlib import Path
import re
import subprocess
import sys
import time
import unicodedata

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None


BASE = Path(__file__).resolve().parent
DEFAULT_CACHE_DIR = BASE / ".cache" / "fulltext"
DEFAULT_MAX_PDF_BYTES = 100 * 1024 * 1024
DOWNLOAD_GAP_SECONDS = 3.0
_LAST_DOWNLOAD_AT = None


def _wait_for_download_gap(clock=time.monotonic, sleep_fn=time.sleep):
    global _LAST_DOWNLOAD_AT
    now = clock()
    if _LAST_DOWNLOAD_AT is not None:
        remaining = DOWNLOAD_GAP_SECONDS - (now - _LAST_DOWNLOAD_AT)
        if remaining > 0:
            sleep_fn(remaining)
            now = clock()
    _LAST_DOWNLOAD_AT = now


def download_pdf(pdf_url, tries=4, requests_module=None, sleep_fn=time.sleep,
                 clock=time.monotonic, max_pdf_bytes=DEFAULT_MAX_PDF_BYTES):
    """Download one PDF with the daily bot's retry and completeness checks."""
    client = requests_module if requests_module is not None else requests
    if client is None:
        raise RuntimeError("requests is required for PDF verification")
    headers = {
        "User-Agent": "PaperBotTraining/1.0 (full-text verification; contact project owner)",
        "Accept": "application/pdf",
    }
    last = None
    for attempt in range(tries):
        try:
            _wait_for_download_gap(clock, sleep_fn)
            response = client.get(pdf_url, headers=headers, timeout=180)
            response.raise_for_status()
            content_length = response.headers.get("Content-Length")
            if content_length is not None and int(content_length) > max_pdf_bytes:
                raise IOError(f"PDF过大：{content_length} bytes")
            data = response.content
            if len(data) > max_pdf_bytes:
                raise IOError(f"PDF过大：{len(data)} bytes")
            if content_length is not None and data and len(data) < int(content_length):
                raise IOError(f"下载不完整：{len(data)}/{content_length} 字节")
            if not data:
                raise IOError("下载为空")
            return data
        except Exception as exc:
            last = exc
            if attempt + 1 < tries:
                sleep_fn(3 * (attempt + 1))
    raise last


def extract_pdf_text(pdf_bytes):
    """Return per-page extracted text and page count."""
    import fitz
    document = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        pages = [page.get_text() for page in document]
        return pages, document.page_count
    finally:
        document.close()


def pdf_sha256(pdf_bytes):
    return hashlib.sha256(pdf_bytes).hexdigest()


def cache_extracted_text(pdf_bytes, page_texts, cache_dir=DEFAULT_CACHE_DIR,
                         arxiv_id=None, title=None):
    digest = pdf_sha256(pdf_bytes)
    path = Path(cache_dir) / f"{digest}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(json.dumps({"pdf_sha256": digest, "arxiv_id": arxiv_id,
                                    "normalized_title": normalize_title(title),
                                    "page_texts": page_texts,
                                    "page_count": len(page_texts),
                                    "extracted_text_length": len("\n".join(page_texts))},
                                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return digest, path


def load_cached_text(pdf_digest, cache_dir=DEFAULT_CACHE_DIR):
    path = Path(cache_dir) / f"{pdf_digest}.json"
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("pdf_sha256") != pdf_digest or not isinstance(value.get("page_texts"), list):
        return None
    return value


def normalize_text(value):
    text = unicodedata.normalize("NFKC", str(value or "")).replace("\u00ad", "")
    text = re.sub(r"[-‐‑‒–—]\s*\n\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_title(value):
    """Case-fold a title and ignore punctuation and whitespace."""
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return "".join(re.findall(r"[\w\u4e00-\u9fff]+", text))


def _abstract_page(page_texts):
    for index, text in enumerate(page_texts[:2]):
        if re.search(r"\babstract\b|摘要", text, re.IGNORECASE):
            return index
    return 0


def _reference_page(page_texts):
    matches = []
    heading = re.compile(
        r"^\s*(?:\d+\.?\s*)?(?:[IVXLCDM]+\.\s*)?"
        r"(?:references|bibliography|参考文献)(?:\s*\[\d+\])?\s*$",
        re.IGNORECASE,
    )
    for index, text in enumerate(page_texts):
        if any(heading.match(line) for line in str(text or "").splitlines()):
            matches.append(index)
    if not matches:
        return None
    last = matches[-1]
    if len(page_texts) > 10 and last < len(page_texts) * 0.20:
        return None
    return last


def _title_similarity(title, page_texts):
    target_tokens = re.findall(r"[\w\u4e00-\u9fff]+", normalize_text(title).casefold())
    page_tokens = re.findall(r"[\w\u4e00-\u9fff]+", normalize_text(" ".join(page_texts[:2])).casefold())
    target = " ".join(target_tokens)
    first_pages = " ".join(page_tokens)
    if not target_tokens or not page_tokens:
        return 0.0
    if target in first_pages:
        return 1.0
    target_set = set(target_tokens)
    distinct_target_count = len(target_set)
    best = 0.0
    width = len(target_tokens)
    for start in range(max(1, len(page_tokens) - width + 2)):
        window = page_tokens[start:start + width]
        if not window:
            continue
        common = len(target_set & set(window))
        if common >= max(distinct_target_count - 1, 1) and distinct_target_count >= 4:
            score = 0.95
        else:
            score = common / max(len(target_set | set(window)), 1)
        best = max(best, score)
    return best


def _surname(author):
    tokens = re.findall(r"[\w\u4e00-\u9fff]+", normalize_text(author))
    return tokens[-1].casefold() if tokens else ""


def _author_match(authors, page_texts):
    haystack = normalize_text(" ".join(page_texts[:2])).casefold()
    surnames = [_surname(author) for author in (authors or [])]
    surnames = [x for x in surnames if x]
    return bool(surnames and surnames[0] in haystack), surnames[:1]


def compute_support_flags(claim, quoted_span):
    """List numbers and all-caps acronyms in a claim absent from its quote."""
    claim_text = str(claim or "")
    quote_text = str(quoted_span or "")
    pattern = re.compile(r"(?<![A-Za-z0-9])(?:\d+(?:\.\d+)+|\d+)(?![A-Za-z0-9])|(?<![A-Za-z0-9])[A-Z][A-Z0-9]{1,}(?![A-Za-z0-9])")
    flags = []
    for match in pattern.finditer(claim_text):
        token = match.group(0)
        if match.end() < len(claim_text) and claim_text[match.end()] in "年月日号":
            continue
        if token not in quote_text and token not in flags:
            flags.append(token)
    return flags


def _find_verified_evidence(evidence, page_texts):
    abstract_page = _abstract_page(page_texts)
    reference_page = _reference_page(page_texts)
    accepted, rejected = [], []
    for index, entry in enumerate(evidence if isinstance(evidence, list) else []):
        if not isinstance(entry, dict) or not isinstance(entry.get("claim"), str):
            rejected.append({"index": index, "reason": "invalid_claim",
                             "quoted_span": str((entry or {}).get("quoted_span", ""))[:120]
                             if isinstance(entry, dict) else "", "page": None})
            continue
        quote = entry.get("quoted_span")
        normalized_quote = normalize_text(quote)
        found_page = None
        if normalized_quote:
            for page_index, page_text in enumerate(page_texts):
                if normalized_quote in normalize_text(page_text):
                    found_page = page_index + 1
                    break
        if len(normalized_quote) < 40:
            rejected.append({"index": index, "reason": "quoted_span_too_short",
                             "quoted_span": str(quote or "")[:120], "page": found_page})
            continue
        if found_page is None:
            reason = "span_not_found"
        elif found_page - 1 <= abstract_page:
            reason = "on_abstract_page"
        elif reference_page is not None and found_page - 1 >= reference_page:
            reason = "on_or_after_reference_page"
        else:
            reason = None
        if reason is not None:
            rejected.append({"index": index, "reason": reason,
                             "quoted_span": str(quote or "")[:120], "page": found_page})
            continue
        claim = entry["claim"].strip()
        accepted.append({"claim": claim, "quoted_span": str(quote).strip(),
                         "page": found_page, "locator": f"p.{found_page}",
                         "support_flags": compute_support_flags(claim, quote)})
    return accepted, rejected, abstract_page + 1


def _default_evidence_command():
    configured = os.environ.get("PAPERBOT_EVIDENCE_COMMAND")
    if configured:
        command = json.loads(configured)
        if not isinstance(command, list) or not command or not all(isinstance(x, str) for x in command):
            raise ValueError("PAPERBOT_EVIDENCE_COMMAND must be a JSON string array")
        return command
    return [sys.executable, str(BASE / "adapters" / "deepseek_evidence.py")]


def _redact_command_stderr(stderr):
    text = str(stderr or "")[-500:]
    api_key = os.environ.get("DS_API_KEY")
    if api_key:
        text = text.replace(api_key, "[REDACTED]")
    return re.sub(r"Bearer\s+\S+", "Bearer [REDACTED]", text, flags=re.IGNORECASE)


def request_evidence(request, command=None, runner=None, timeout=300):
    """Use the same JSON-stdin/JSON-stdout boundary as run-agent."""
    if runner is not None:
        result = runner(request)
    else:
        completed = subprocess.run(command or _default_evidence_command(),
                                   input=json.dumps(request, ensure_ascii=False), text=True,
                                   capture_output=True, cwd=BASE, timeout=timeout, check=False)
        if completed.returncode:
            stderr = _redact_command_stderr(completed.stderr)
            detail = f"; stderr: {stderr}" if stderr else ""
            raise RuntimeError(f"evidence command failed: {completed.returncode}{detail}")
        result = json.loads(completed.stdout)
    if not isinstance(result, dict) or not isinstance(result.get("evidence"), list):
        raise ValueError("evidence agent must return an object with an evidence array")
    return result["evidence"]


def verify_candidate(candidate, evidence_command=None, evidence_runner=None,
                     requests_module=None, sleep_fn=time.sleep, clock=time.monotonic,
                     cache_dir=DEFAULT_CACHE_DIR):
    """Verify one metadata candidate and return a candidate-shaped record."""
    row = dict(candidate)
    arxiv_id = str(row.get("arxiv_id") or row.get("paper_id", "").removeprefix("arxiv:"))
    pdf_url = row.get("pdf_url") or (f"https://arxiv.org/pdf/{arxiv_id}" if arxiv_id else "")
    verification = {"status": "screened_unverified", "arxiv_id": arxiv_id,
                    "pdf_url": pdf_url, "download_status": "failed",
                    "source_evidence": []}
    try:
        pdf_bytes = download_pdf(pdf_url, requests_module=requests_module,
                                 sleep_fn=sleep_fn, clock=clock)
        digest, cache_path = cache_extracted_text(
            pdf_bytes, extract_pdf_text(pdf_bytes)[0], cache_dir,
            arxiv_id=arxiv_id, title=row.get("title", ""))
        cached = load_cached_text(digest, cache_dir)
        pages = cached["page_texts"]
        verification.update({"download_status": "ok", "page_count": len(pages),
                             "extracted_text_length": len("\n".join(pages)),
                             "pdf_sha256": digest, "cache_path": str(cache_path)})
        similarity = _title_similarity(row.get("title", ""), pages)
        author_ok, matched = _author_match(row.get("authors", []), pages)
        verification["title_match"] = {"matched": similarity >= 0.90, "similarity": round(similarity, 4)}
        verification["author_match"] = {"matched": author_ok, "matched_surnames": matched}
        request = {"task": "extract_evidence", "candidate": row,
                   "page_texts": pages, "contract": {"output": "evidence[{claim,quoted_span}]"}}
        proposed = request_evidence(request, evidence_command, evidence_runner)
        accepted, rejected, abstract_page = _find_verified_evidence(proposed, pages)
        for entry in accepted:
            entry["url"] = row.get("source_url", "")
        verification["abstract_page"] = abstract_page
        verification["rejected_evidence"] = rejected
        verification["source_evidence"] = accepted
        after_abstract = sum(1 for item in accepted if item["page"] > abstract_page)
        eligible = (verification["title_match"]["matched"] and author_ok
                    and len(accepted) >= 3 and after_abstract >= 2)
        if eligible:
            verification["status"] = "fulltext_verified"
            row["verification_status"] = "fulltext_verified"
        else:
            failures = []
            if similarity < 0.90:
                failures.append(f"title_match={similarity:.2f} (<0.90)")
            if not author_ok:
                failures.append("author_match=false")
            if len(accepted) < 3:
                failures.append(f"accepted_evidence={len(accepted)} (<3)")
            if after_abstract < 2:
                failures.append(f"post_abstract_evidence={after_abstract} (<2)")
            verification["failure_reason"] = "; ".join(failures)
            row["verification_status"] = "screened_unverified"
    except Exception as exc:
        verification["failure_reason"] = f"{type(exc).__name__}: {exc}"
        row["verification_status"] = "screened_unverified"
    verification["verified_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    row["tier"] = row["verification_status"]
    row["verification"] = verification
    return row


def recheck_evidence_entries(verification, paper_id=None, title=None,
                             cache_dir=DEFAULT_CACHE_DIR):
    """Return only source evidence whose quoted span still matches the cache."""
    if not isinstance(verification, dict):
        return []
    digest = verification.get("pdf_sha256")
    entries = verification.get("source_evidence")
    if not digest or not isinstance(entries, list) or not paper_id or not title:
        return []
    cached = load_cached_text(digest, cache_dir)
    if not cached:
        return []
    if cached.get("arxiv_id") != str(paper_id).removeprefix("arxiv:"):
        return []
    if normalize_title(cached.get("normalized_title")) != normalize_title(title):
        return []
    accepted, _, _ = _find_verified_evidence(entries, cached["page_texts"])
    return accepted
