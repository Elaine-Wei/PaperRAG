#!/usr/bin/env python3
"""Default evidence extractor adapter; stdin/stdout are one JSON object each."""
import json
import os
import re
import sys

import requests


DEFAULT_MODEL = "deepseek-v4-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
MAX_REQUEST_CHARS = 60_000


def strip_code_fences(content):
    text = str(content or "").strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else text


def parse_json_response(content):
    return json.loads(strip_code_fences(content))


def _is_reference_heading(text):
    return bool(re.search(
        r"^\s*(?:\d+\.?\s*)?(?:[IVXLCDM]+\.\s*)?(?:references|bibliography|参考文献)(?:\s*\[\d+\])?\s*$",
        text.strip(), re.IGNORECASE))


def _page_is_reference(page):
    return any(_is_reference_heading(line) for line in str(page or "").splitlines())


def build_prompt(request, max_chars=MAX_REQUEST_CHARS):
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    pages = request.get("page_texts", [])
    instructions = (
        "从给定论文正文中提取最多5条可核验研究事实。只返回JSON对象，格式为 "
        '{"evidence":[{"claim":"...","quoted_span":"..."}]}。'
        "每条claim必须用中文描述；必须保持quoted_span中的数字、符号和技术术语原样，不得自行改写或补充。"
        "如果正文包含相关内容，至少提取一条关于研究方法的claim、一条关于报告结果的claim，"
        "此外再提取数据描述；不要只返回数据描述。"
        "quoted_span必须是正文中的连续原文，不要填写页码，不要改写引文。\n"
    )
    candidate = request.get("candidate", {}) or {}
    header = json.dumps({"title": candidate.get("title", ""),
                         "authors": candidate.get("authors", []),
                         "paper_id": candidate.get("paper_id", "")}, ensure_ascii=False)
    fixed_prefix = instructions + "候选元数据(JSON)：\n" + header + "\n正文：\n"
    page_budget = max_chars - len(fixed_prefix)
    if page_budget <= 0:
        raise ValueError("max_chars is too small for the evidence prompt envelope")
    chunks = []
    used = 0
    reference_started = False
    for index, page in enumerate(pages):
        if _page_is_reference(page):
            reference_started = True
        if reference_started:
            continue
        label = f"[PAGE {index + 1}]\n"
        join_cost = 1 if chunks else 0
        remaining = page_budget - used - join_cost
        if remaining <= len(label):
            break
        available = remaining - len(label)
        segments = [segment for segment in re.split(r"\n\s*\n|\n", str(page or "")) if segment]
        page_parts = []
        truncated_page = False
        for segment in segments:
            separator = "\n" if page_parts else ""
            if len(separator) + len(segment) <= available - sum(len(part) for part in page_parts):
                page_parts.append(separator + segment)
                continue
            truncated_page = True
            break
        if not page_parts:
            break
        body = "".join(page_parts)
        chunks.append(label + body)
        used += join_cost + len(label) + len(body)
        if truncated_page:
            break
    prompt = fixed_prefix + "\n".join(chunks)
    if len(prompt) > max_chars:  # defensive guard for future envelope edits
        raise ValueError("evidence prompt exceeds max_chars")
    return prompt


def call_api(request, http_client=requests, api_key=None, model=None, base_url=None):
    key = api_key if api_key is not None else os.environ.get("DS_API_KEY")
    if not key:
        raise RuntimeError("DS_API_KEY is missing")
    model = model or os.environ.get("DS_MODEL", DEFAULT_MODEL)
    base_url = (base_url or os.environ.get("DS_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You extract exact evidence spans. Return JSON only."},
            {"role": "user", "content": build_prompt(request)},
        ],
        "temperature": 0,
        "max_tokens": 8000,
        "response_format": {"type": "json_object"},
    }
    for attempt in range(2):
        response = http_client.post(
            base_url + "/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=payload, timeout=180)
        response.raise_for_status()
        response_body = response.json()
        choice = response_body["choices"][0]
        if choice.get("finish_reason") == "length":
            raise RuntimeError("DeepSeek evidence response truncated: finish_reason=length")
        content = choice["message"]["content"]
        try:
            return parse_json_response(content)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            if attempt == 1:
                raise ValueError(f"DeepSeek returned invalid JSON after one retry: {exc}") from exc
    raise RuntimeError("unreachable")


def main():
    request = json.load(sys.stdin)
    result = call_api(request)
    json.dump(result, sys.stdout, ensure_ascii=False)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[deepseek-evidence] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
