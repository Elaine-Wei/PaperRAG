#!/usr/bin/env python3
"""Small token-protected HTTP service for cached, on-demand Pass-2 sections.

This intentionally uses only the standard library. It has no TLS, accounts, or
multi-process coordination; place it behind a trusted reverse proxy for real
internet exposure and run one process per database/cache namespace.
"""

import argparse
import hmac
import html
import json
import os
import re
import threading
import time
import urllib.parse
from collections import defaultdict, deque
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import db
import deep_study

PROMPT_VERSION = "pass2-v1"
DAILY_CAP = int(os.environ.get("READER_DAILY_SECTION_CAP", "150"))
CONCURRENCY = 2

READER_CSS = """
/* Reader-only layout; the academic article CSS below supplies typography,
   callout colors, table defaults, and SVG sizing. */
.reader-table-wrap { overflow-x: auto; -webkit-overflow-scrolling: touch; margin: 24px 0; }
.reader-table-wrap table { margin: 0; min-width: 520px; }
.reader-result { margin: 8px 0; padding: 10px; background: var(--bg-warm); border-radius: 8px; }
svg { max-width: 100%; height: auto; }
button.reader-section { width: 100%; text-align: left; padding: 12px; border: 0;
    border-radius: 9px; background: var(--blue-light); margin: 5px 0; font-size: 1rem; }
"""


READER_SCRIPT = r"""<script>
const mathOptions = {delimiters: [
  {left:'$$', right:'$$', display:true},
  {left:'\\[', right:'\\]', display:true},
  // Keep single-dollar math for article parity, even in currency like "$5 and $10".
  {left:'$', right:'$', display:false},
  {left:'\\(', right:'\\)', display:false}
], throwOnError:false};

function insertFragment(box, fragment) {
  box.innerHTML = fragment;
  for (const table of box.querySelectorAll('table')) {
    if (table.closest('.reader-table-wrap, code, pre, svg')) continue;
    const wrap = document.createElement('div');
    wrap.className = 'reader-table-wrap';
    table.before(wrap);
    wrap.append(table);
  }
  if (window.renderMathInElement) renderMathInElement(box, mathOptions);
}

function loadSection(button) {
  const index = Number(button.dataset.index);
  const box = document.getElementById('result-' + index);
  if (box.dataset.started) return;
  box.dataset.started = '1';
  box.textContent = '已排队，正在生成…';

  const t = new URLSearchParams(location.search).get('t');
  const section = {arxiv_id:button.dataset.aid, section_index:index};
  const controller = new AbortController();
  const signal = controller.signal;
  let failures = 0, timer;
  const deadline = setTimeout(() => stop('生成超时（10 分钟），请刷新后重试。'), 600000);

  function stop(message) {
    clearTimeout(deadline);
    clearTimeout(timer);
    controller.abort();
    if (message) box.textContent = message;
  }

  async function update(first) {
    let data;
    try {
      const response = first
        ? await fetch('/api/section?' + new URLSearchParams({t}), {
            method:'POST', headers:{'Content-Type':'application/json'},
            body:JSON.stringify(section), signal
          })
        : await fetch('/api/section?' + new URLSearchParams({t, ...section}), {signal});
      data = await response.json();
      if (!response.ok && data.status !== 'failed') {
        return stop(data.error || '请求失败');
      }
    } catch (error) {
      if (signal.aborted) return;
      // Never replay a POST whose result is uncertain.
      if (first || ++failures >= 3) return stop('网络请求失败，请刷新后重试。');
      timer = setTimeout(() => update(false), 3000);
      return;
    }
    if (signal.aborted) return;
    failures = 0;
    if (data.status === 'failed') return stop(data.error || '生成失败');
    if (data.html) insertFragment(box, data.html);
    if (data.status === 'done') return stop(data.html ? '' : '生成失败');
    timer = setTimeout(() => update(false), 3000);
  }
  update(true);
}

document.querySelectorAll('button.reader-section').forEach(button => {
  button.onclick = () => loadSection(button);
});
</script>"""


def _reader_models():
    raw = os.environ.get("READER_MODELS", "ds-direct")
    models = tuple(item.strip() for item in raw.split(",") if item.strip())
    return models or ("ds-direct",)


def _conn():
    return db.ensure(db.get_connection())


class ReaderStore:
    def list_outlines(self):
        conn = _conn()
        try:
            with conn.cursor() as cur:
                cur.execute("""SELECT o.arxiv_id, p.title, o.outline, o.source_fingerprint,
                                      o.model, o.created_at
                                 FROM reader_outline o JOIN papers p USING (arxiv_id)
                                ORDER BY o.created_at DESC""")
                return cur.fetchall()
        finally:
            conn.close()

    def get_outline(self, arxiv_id):
        conn = _conn()
        try:
            with conn.cursor() as cur:
                cur.execute("""SELECT p.title, o.outline, o.source_fingerprint, o.model
                                 FROM reader_outline o JOIN papers p USING (arxiv_id)
                                WHERE o.arxiv_id=%s""", (arxiv_id,))
                return cur.fetchone()
        finally:
            conn.close()

    def get_cache(self, key):
        conn = _conn()
        try:
            with conn.cursor() as cur:
                cur.execute("""SELECT status, html, error, updated_at
                                 FROM reader_section_cache
                                WHERE arxiv_id=%s AND section_index=%s
                                  AND source_fingerprint=%s AND prompt_version=%s""", key)
                return cur.fetchone()
        finally:
            conn.close()

    def claim_cache(self, key):
        """Atomically claim a new/expired section; return (claimed, row)."""
        conn = _conn()
        try:
            with conn.cursor() as cur:
                cur.execute("""INSERT INTO reader_section_cache
                    (arxiv_id, section_index, source_fingerprint, prompt_version, status)
                    VALUES (%s,%s,%s,%s,'queued') ON CONFLICT DO NOTHING""", key)
                inserted = cur.rowcount == 1
                cur.execute("""SELECT status, html, error, updated_at
                                 FROM reader_section_cache
                                WHERE arxiv_id=%s AND section_index=%s
                                  AND source_fingerprint=%s AND prompt_version=%s
                                FOR UPDATE""", key)
                row = cur.fetchone()
                claimed = False
                if inserted:
                    claimed = True
                elif row[0] in ("queued", "running", "failed"):
                    cur.execute("""UPDATE reader_section_cache SET status='queued',
                                      html=NULL, error=NULL, updated_at=NOW()
                                    WHERE arxiv_id=%s AND section_index=%s
                                      AND source_fingerprint=%s AND prompt_version=%s
                                      AND updated_at < NOW() - INTERVAL '10 minutes'""", key)
                    claimed = cur.rowcount == 1
                if claimed:
                    row = ("queued", None, None, None)
            conn.commit()
            return claimed, row
        finally:
            conn.close()

    def mark_running(self, key):
        self._mark(key, "running", None, None)

    def mark_done(self, key, fragment):
        self._mark(key, "done", fragment, None)

    def mark_failed(self, key, error):
        self._mark(key, "failed", None, str(error)[:500])

    def _mark(self, key, status, fragment, error):
        conn = _conn()
        try:
            with conn.cursor() as cur:
                cur.execute("""UPDATE reader_section_cache
                                  SET status=%s, html=%s, error=%s, updated_at=NOW()
                                WHERE arxiv_id=%s AND section_index=%s
                                  AND source_fingerprint=%s AND prompt_version=%s""",
                            (status, fragment, error, *key))
            conn.commit()
        finally:
            conn.close()

    def consume_daily_cap(self):
        conn = _conn()
        try:
            with conn.cursor() as cur:
                cur.execute("""INSERT INTO reader_section_usage(usage_date, generated_count)
                    VALUES (CURRENT_DATE, 1)
                    ON CONFLICT (usage_date) DO UPDATE
                    SET generated_count=reader_section_usage.generated_count+1
                    WHERE reader_section_usage.generated_count < %s
                    RETURNING generated_count""", (DAILY_CAP,))
                accepted = cur.fetchone() is not None
            conn.commit()
            return accepted
        finally:
            conn.close()


class RequestLimiter:
    def __init__(self, per_ip=10):
        self.per_ip = per_ip
        self.lock = threading.Lock()
        self.requests = defaultdict(deque)

    def allow(self, ip):
        now = time.time()
        with self.lock:
            q = self.requests[ip]
            while q and now - q[0] >= 60:
                q.popleft()
            if len(q) >= self.per_ip:
                return False
            q.append(now)
            return True


class SectionCoordinator:
    def __init__(self, store, generator=None, daily_cap=True, models=None):
        self.store = store
        self.generator = generator
        self.models = tuple(models) if models is not None else _reader_models()
        self.slots = threading.BoundedSemaphore(CONCURRENCY)
        self.limiter = RequestLimiter(10)
        self.daily_cap = daily_cap

    def request(self, arxiv_id, section_index, ip="unknown"):
        outline_row = self.store.get_outline(arxiv_id)
        if not outline_row:
            return 404, {"status": "failed", "error": "outline not found"}
        _, outline, fingerprint, model = outline_row
        sections = outline.get("big_sections") or []
        if not isinstance(section_index, int) or section_index < 0 or section_index >= len(sections):
            return 400, {"status": "failed", "error": "invalid section index"}
        if not self.limiter.allow(ip):
            return 429, {"status": "failed", "error": "per-IP section request limit exceeded"}
        key = (arxiv_id, section_index, fingerprint, PROMPT_VERSION)
        cached = self.store.get_cache(key)
        if cached and cached[0] == "done":
            return _completed(cached[1])
        if cached and cached[0] in ("queued", "running"):
            return 202, {"status": cached[0]}
        if cached and cached[0] == "failed" and cached[3] is not None:
            age = time.time() - cached[3].timestamp() if hasattr(cached[3], "timestamp") else 0
            if age < 60:
                return 200, {"status": "failed", "error": cached[2] or "generation failed"}
        if not self.slots.acquire(blocking=False):
            return 429, {"status": "failed", "error": "reader generation busy; retry shortly"}
        claimed, row = self.store.claim_cache(key)
        if not claimed:
            self.slots.release()
            if row[0] == "done":
                return _completed(row[1])
            return 202, {"status": row[0]}
        if self.daily_cap and not self.store.consume_daily_cap():
            self.store.mark_failed(key, "daily reader generation cap reached")
            self.slots.release()
            return 429, {"status": "failed", "error": "daily reader generation cap reached"}
        thread = threading.Thread(target=self._worker,
                                  args=(key, outline, section_index), daemon=True)
        thread.start()
        return 202, {"status": "queued"}

    def _worker(self, key, outline, section_index):
        try:
            self.store.mark_running(key)
            fragment = self._generate_with_fallback(outline, section_index)
            self.store.mark_done(key, _sanitize_fragment(fragment))
        except Exception as exc:
            self.store.mark_failed(key, exc)
        finally:
            self.slots.release()

    def _generate_with_fallback(self, outline, section_index):
        errors = []
        for model in self.models:
            try:
                if self.generator is None:
                    fragment = self._generate(outline, section_index, model)
                else:
                    fragment = self.generator(outline, section_index, model)
                if not fragment:
                    raise RuntimeError("section contained no explainable source text")
                print(f"[reader][section] model={model} outcome=success", flush=True)
                return fragment
            except Exception as exc:
                errors.append(f"{model}: {type(exc).__name__}")
                print(f"[reader][section] model={model} outcome=failed error={type(exc).__name__}",
                      flush=True)
        raise RuntimeError("all reader models failed (" + ", ".join(errors) + ")")

    @staticmethod
    def _generate(outline, section_index, model):
        section = outline["big_sections"][section_index]
        chunks = {item["index"]: item for item in outline.get("source_chunks") or []}
        html_parts = []
        for mapped in section.get("chunks") or []:
            chunk = chunks.get(mapped["index"])
            if chunk:
                fragment, _ = deep_study.pass2_explain(chunk, model)
                if fragment:
                    html_parts.append(fragment)
        return deep_study.strip_dollar_in_svg_text("\n".join(html_parts))


_ARTICLE_TAGS = set("""
    p h1 h2 h3 h4 ul ol li table caption colgroup col thead tbody tfoot tr th td
    div span a strong em code pre sup sub br
""".split())
_ARTICLE_CLASSES = set("""
    algo algo-label box box-label cm container danger footer green header header-meta
    header-subtitle info kw paper-ref paper-title proof red section-num steps success
    tag theorem-block theorem-label toc toc-label reader-table-wrap
""".split())
_SVG_TAGS = {name.lower(): name for name in """
    svg g defs marker path rect circle ellipse line polyline polygon text tspan
    linearGradient radialGradient stop clipPath title desc
""".split()}
_SVG_ATTRS = {name.lower(): name for name in """
    viewBox preserveAspectRatio width height x y x1 x2 y1 y2 cx cy r rx ry dx dy
    d points transform fill-rule fill-opacity stroke-width stroke-opacity
    stroke-linecap stroke-linejoin stroke-dasharray stroke-dashoffset opacity
    font-size font-weight font-family font-style text-anchor dominant-baseline
    markerWidth markerHeight markerUnits refX refY orient offset stop-opacity
    gradientUnits gradientTransform role aria-label
""".split()}
_SVG_PAINT = {"fill", "stroke", "stop-color", "marker-start", "marker-end", "marker-mid", "clip-path"}


def _safe_attribute(tag, name, value):
    if name == "class" and tag == "ol" and "steps" in value.split():
        return name, "steps"
    if name == "class" and tag in {"div", "span"}:
        classes = " ".join(c for c in value.split() if c in _ARTICLE_CLASSES)
        if classes:
            return name, classes
    if tag == "a" and name == "href":
        # Check the decoded value, including entities and embedded whitespace.
        url = value.strip()
        if re.match(r"(?i)^(?:https?://|mailto:|[#/?])", url) and not re.search(r"[\x00-\x20]", url):
            return name, url
    if tag in {"td", "th", "col", "colgroup"} and name in {"rowspan", "colspan", "span", "scope"}:
        return name, value
    if tag in _SVG_TAGS:
        if name in _SVG_ATTRS:
            return _SVG_ATTRS[name], value
        if name == "id" and re.fullmatch(r"[A-Za-z_][\w.-]*", value):
            return name, value
        if name in _SVG_PAINT and re.fullmatch(
                r"#[0-9a-fA-F]{3,8}|[a-zA-Z]+|rgba?\([\d.,% ]+\)|var\(--[\w-]+\)|url\(#[\w.-]+\)", value):
            return name, value


class _ArticleParser(HTMLParser):
    """Rebuild a fragment using only passive article and vector markup."""

    def __init__(self):
        super().__init__()
        self.parts = []
        self.stack = []
        self.blocked = []

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "iframe", "object", "foreignobject", "template"}:
            self.blocked.append(tag)
            return
        if self.blocked:
            return
        if tag == "svg" or "svg" in self.stack:
            if tag not in _SVG_TAGS:
                return
        elif tag not in _ARTICLE_TAGS:
            return
        self.parts.append("<" + _SVG_TAGS.get(tag, tag))
        for name, value in attrs:
            attr = _safe_attribute(tag, name, value or "")
            if attr:
                self.parts.append(f' {attr[0]}="{html.escape(attr[1])}"')
        self.parts.append(">")
        if tag not in {"br", "col"}:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if self.blocked:
            if tag == self.blocked[-1]:
                self.blocked.pop()
            return
        if tag in self.stack:
            while self.stack:
                end = self.stack.pop()
                self.parts.append("</" + _SVG_TAGS.get(end, end) + ">")
                if end == tag:
                    break

    def handle_data(self, data):
        if not self.blocked:
            self.parts.append(html.escape(data, quote=False))


def _sanitize_fragment(fragment):
    parser = _ArticleParser()
    # HTMLParser otherwise consumes a closing tag as part of literal "<table" or "$x<y$".
    parser.feed(re.sub(r"""<(?=[a-zA-Z][^<>"']*</)""", "&lt;", fragment or ""))
    parser.close()
    return "".join(parser.parts)


def _completed(fragment):
    # Rows generated before sanitization was introduced also pass through here.
    return 200, {"status": "done", "html": _sanitize_fragment(fragment)}


def _page(title, body, token):
    css = deep_study.load_css()
    katex_head = deep_study.katex_inline.head_block()
    return f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>{katex_head}<style>
{css}
{READER_CSS}
.reader-card{{background:#fff;border:1px solid var(--border);border-radius:12px;padding:14px;margin:12px 0}}
.reader-meta{{color:var(--ink-caption);font-size:.9rem}}
</style></head><body><main class="container">{body}</main></body></html>'''


class ReaderHandler(BaseHTTPRequestHandler):
    server_version = "PaperReader/1.0"

    def _app(self):
        return self.server.reader_app

    def _authorized(self):
        token = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).get("t", [""])[0]
        return hmac.compare_digest(token.encode(), self._app().token.encode())

    def log_message(self, format, *args):
        message = re.sub(r"(?i)([?&](?:t|%74)=)[^&\s]*", r"\1...", format % args)
        super().log_message("%s", message)

    def end_headers(self):
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _json(self, status, payload):
        data = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _html(self, status, data):
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self._authorized():
            return self._json(401, {"error": "invalid reader token"})
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            cards = []
            for aid, title, outline, fp, model, created in self._app().store.list_outlines():
                href = f"/p/{urllib.parse.quote(aid, safe='')}?t={urllib.parse.quote(self._app().token)}"
                cards.append(f'<div class="reader-card"><a href="{href}"><b>{html.escape(title or aid)}</b></a>'
                             f'<div class="reader-meta">{html.escape(aid)} · model {html.escape(model)}</div></div>')
            body = "<h1>论文导读</h1>" + ("".join(cards) or "<p>暂无大纲</p>")
            return self._html(200, _page("论文导读", body, self._app().token).encode())
        if parsed.path.startswith("/p/"):
            aid = urllib.parse.unquote(parsed.path[3:])
            row = self._app().store.get_outline(aid)
            if not row:
                return self._json(404, {"error": "outline not found"})
            title, outline, _, _ = row
            buttons = []
            for section in outline.get("big_sections") or []:
                idx = section["index"]
                result_id = f"result-{idx}"
                buttons.append(f'<div class="reader-card"><button class="reader-section" data-index="{idx}" data-aid="{html.escape(aid)}">'
                               f'{idx + 1}. {html.escape(section.get("title") or "未命名章节")}</button>'
                               f'<div id="{result_id}" class="reader-result"></div></div>')
            body = f'<p><a href="/?t={urllib.parse.quote(self._app().token)}">← 返回列表</a></p>'
            body += f'<h1>{html.escape(title or aid)}</h1><p class="reader-meta">{html.escape(aid)}</p>'
            body += f'<p>{html.escape(outline.get("hook") or "")}</p><p>{html.escape(outline.get("takeaway") or "")}</p>'
            return self._html(200, _page(title or aid, body + "".join(buttons) + READER_SCRIPT, self._app().token).encode())
        if parsed.path == "/api/section":
            qs = urllib.parse.parse_qs(parsed.query)
            try:
                status, payload = self._app().status(qs.get("arxiv_id", [""])[0], int(qs.get("section_index", [""])[0]))
            except (TypeError, ValueError):
                return self._json(400, {"status": "failed", "error": "invalid section index"})
            return self._json(status, payload)
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self._authorized():
            return self._json(401, {"error": "invalid reader token"})
        if urllib.parse.urlparse(self.path).path != "/api/section":
            return self._json(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            aid, index = body.get("arxiv_id"), int(body.get("section_index"))
        except (ValueError, TypeError, json.JSONDecodeError):
            return self._json(400, {"status": "failed", "error": "invalid JSON request"})
        status, payload = self._app().request(aid, index, self.client_address[0])
        return self._json(status, payload)


class ReaderApp:
    def __init__(self, token, store=None, coordinator=None):
        if not token:
            raise ValueError("READER_TOKEN is required")
        self.token = token
        self.store = store or ReaderStore()
        self.coordinator = coordinator or SectionCoordinator(self.store)

    def request(self, aid, index, ip):
        return self.coordinator.request(aid, index, ip)

    def status(self, aid, index):
        row = self.store.get_outline(aid)
        if not row:
            return 404, {"status": "failed", "error": "outline not found"}
        _, outline, fp, _ = row
        if not isinstance(index, int) or index < 0 or index >= len(outline.get("big_sections") or []):
            return 400, {"status": "failed", "error": "invalid section index"}
        row = self.store.get_cache((aid, index, fp, PROMPT_VERSION))
        if not row:
            return 404, {"status": "failed", "error": "section has not been requested"}
        if row[0] == "done":
            return _completed(row[1])
        if row[0] == "failed":
            return 200, {"status": "failed", "error": row[2]}
        return 200, {"status": row[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    token = os.environ.get("READER_TOKEN")
    app = ReaderApp(token)
    server = ThreadingHTTPServer((args.host, args.port), ReaderHandler)
    server.reader_app = app
    print(f"reader service listening on {args.host}:{args.port}; TLS is not provided", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
