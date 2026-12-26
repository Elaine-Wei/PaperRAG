"""Offline tests for reader outline skipping and on-demand section coordination."""

import datetime as dt
import hmac
import io
import json
import os
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import reader_outline
import reader_service


class FakeStore:
    def __init__(self):
        self.outlines = {"p": ("Paper", {
            "big_sections": [{"index": 0, "title": "Methods", "chunks": [{"index": 0}]}],
            "source_chunks": [{"index": 0, "label": "1", "title": "Methods", "text": "content"}],
        }, "fp", "ds-direct")}
        self.cache = {}
        self.lock = threading.Lock()
        self.generated_count = 0
        self.allow_daily = True

    def list_outlines(self):
        return [(aid, *row, None) for aid, row in self.outlines.items()]

    def get_outline(self, aid):
        return self.outlines.get(aid)

    def get_cache(self, key):
        with self.lock:
            return self.cache.get(key)

    def claim_cache(self, key):
        with self.lock:
            if key in self.cache:
                return False, self.cache[key]
            row = ["queued", None, None, dt.datetime.now(dt.timezone.utc)]
            self.cache[key] = row
            return True, row

    def mark_running(self, key):
        with self.lock:
            self.cache[key][0] = "running"

    def mark_done(self, key, fragment):
        with self.lock:
            self.cache[key] = ["done", fragment, None, dt.datetime.now(dt.timezone.utc)]

    def mark_failed(self, key, error):
        with self.lock:
            self.cache[key] = ["failed", None, str(error), dt.datetime.now(dt.timezone.utc)]

    def consume_daily_cap(self):
        if not self.allow_daily:
            return False
        self.generated_count += 1
        return True


def request(app, path, *, post=False):
    """Exercise the HTTP handler without binding a port."""
    body = b'{"arxiv_id":"p","section_index":0}' if post else b''
    head = (f"{'POST' if post else 'GET'} {path} HTTP/1.0\r\n"
            f"Content-Length: {len(body)}\r\n\r\n").encode()
    response = io.BytesIO()
    sock = SimpleNamespace(makefile=lambda *_: io.BytesIO(head + body),
                           sendall=response.write)
    reader_service.ReaderHandler(sock, ("127.0.0.1", 1234), SimpleNamespace(reader_app=app))
    headers, data = response.getvalue().split(b"\r\n\r\n", 1)
    return headers.decode(), data.decode()


KEY = ("p", 0, "fp", reader_service.PROMPT_VERSION)
API = "/api/section?arxiv_id=p&t=test-token&section_index=0"


class ReaderHTTPTests(unittest.TestCase):
    def setUp(self):
        self.store = FakeStore()
        self.app = reader_service.ReaderApp("test-token", self.store)

    def test_empty_index(self):
        self.store.outlines.clear()
        _, body = request(self.app, "/?t=test-token")
        self.assertIn("<h1>论文导读</h1><p>暂无大纲</p>", body[-300:])

    def test_log_redacts_tokens(self):
        log = io.StringIO()
        with redirect_stderr(log):
            request(self.app, API)
            request(self.app, "/p/p?t=test-token")
            request(self.app, "/api/section?%74=wrong-token", post=True)
        self.assertNotIn("test-token", log.getvalue())
        self.assertNotIn("wrong-token", log.getvalue())
        self.assertIn("arxiv_id=p&t=...&section_index=0", log.getvalue())

    def test_protected_responses(self):
        self.store.mark_done(KEY, "<p>cached</p>")
        for url, post in [("/?t=test-token", False), ("/p/p?t=test-token", False),
                          (API, False), (API, True)]:
            with self.subTest(url=url, post=post):
                headers, _ = request(self.app, url, post=post)
                self.assertIn("200 OK", headers)
                self.assertIn("Referrer-Policy: no-referrer", headers)
                self.assertIn("Cache-Control: no-store", headers)
                for invalid in ("", "wrong", "%E4%B8%AD"):
                    headers, _ = request(self.app, url.replace("test-token", invalid), post=post)
                    self.assertIn("401 Unauthorized", headers)
                    self.assertIn("Cache-Control: no-store", headers)

    def test_constant_time_token_check(self):
        with patch("hmac.compare_digest", wraps=hmac.compare_digest) as compare:
            request(self.app, API)
            request(self.app, API.replace("test-token", "bad"), post=True)
        self.assertEqual(compare.call_count, 2)

    def test_concurrent_posts_generate_once_and_cache_safe_html(self):
        start = threading.Barrier(2)
        release = threading.Event()
        finished = threading.Event()
        calls = []

        def generate(*_):
            calls.append(1)
            release.wait(5)
            return '<p onclick="evil()">ok</p><script>evil()</script>'

        def post():
            start.wait(5)
            return request(self.app, API, post=True)[0]

        def done(key, fragment):
            FakeStore.mark_done(self.store, key, fragment)
            finished.set()

        self.app.coordinator.generator = generate
        self.store.mark_done = done
        with ThreadPoolExecutor(2) as pool:
            try:
                results = list(pool.map(lambda _: post(), range(2)))
            finally:
                release.set()
        self.assertTrue(finished.wait(5))
        self.assertTrue(all("202 Accepted" in h for h in results))
        self.assertEqual(calls, [1])
        self.assertEqual(self.store.generated_count, 1)
        self.assertEqual(self.store.get_cache(KEY)[1], "<p>ok</p>")

    def test_legacy_cache_sanitized_on_get_post_and_claim_race(self):
        hostile = (
            '<div class="box danger bogus" onload="evil" style="color:red">'
            '<iframe srcdoc="evil">evil</iframe><embed src="evil">'
            '<object>evil</object><script>evil</script><img onerror="evil">'
            '<a href="java&#x09;script:evil">bad</a><a href="data:text/html,evil">data</a>'
            '<a href="https://example.org/">ok</a><svg viewBox="0 0 10 10">'
            '<foreignObject><p>evil</p></foreignObject><use href="evil"/>'
            '<rect width="4" fill="url(https://evil)" onclick="evil"/>'
            '<animate attributeName="href" to="evil"/></svg></div>')
        self.store.mark_done(KEY, hostile)
        for mode in ("GET", "POST", "claim"):
            with self.subTest(mode=mode):
                if mode == "claim":
                    self.store.get_cache = lambda _: None
                _, data = request(self.app, API, post=mode != "GET")
                fragment = json.loads(data)["html"]
                for bad in ("evil", "script", "iframe", "embed", "object", "style=", "bogus", "onload"):
                    self.assertNotIn(bad, fragment.lower())
                for good in ('class="box danger"', '<a href="https://example.org/">ok</a>',
                             '<svg viewBox="0 0 10 10">', '<rect width="4"'):
                    self.assertIn(good, fragment)

    def test_article_markup_survives_sanitizing(self):
        fragment = (r'<p>$x^2$ $$\int_0^1 f$$ \(x\) \[y\]</p>'
                    '<svg viewBox="0 0 1 1"><path d="M0 0L1 1"/></svg>'
                    '<table><tr><td colspan="2">a</td></tr></table>'
                    '<pre><code>&lt;table&gt;</code></pre>'
                    '<div class="box info"><span class="box-label">x</span></div>')
        self.store.mark_done(KEY, fragment + '<script>bad</script>')
        clean = self.app.status("p", 0)[1]["html"]
        self.assertEqual(clean.replace('/>', '></path>'), fragment.replace('/>', '></path>'))
        self.store.mark_done(KEY, clean)
        self.assertEqual(self.app.status("p", 0)[1]["html"], clean)

    def test_literal_angle_brackets_and_steps_in_cached_markup(self):
        fragment = '<pre><code>start with <table</code></pre><ol class="steps fake"><li>$x<y$</li></ol>'
        self.store.mark_done(KEY, fragment)
        self.assertEqual(self.app.status("p", 0)[1]["html"],
                         '<pre><code>start with &lt;table</code></pre><ol class="steps"><li>$x&lt;y$</li></ol>')

    def test_local_checkpoint_fragment(self):
        cache = Path(__file__).parent / 'output/.checkpoint/2208.00952_gpt-5-6-sol.json'
        if not cache.exists():
            self.skipTest("local deep-study checkpoint unavailable")
        examples = json.loads(cache.read_text(encoding="utf-8"))["explanations"].values()
        fragment = next(s for s in examples if "$" in s and "<table" in s and "<svg" in s)
        self.store.mark_done(KEY, fragment + '<script>bad</script>')
        clean = self.app.status("p", 0)[1]["html"]
        self.assertNotIn("<script>", clean)
        for piece in ("<svg", "<table", "$", "box info", "box success", "box danger"):
            self.assertGreater(fragment.count(piece), 0)
            self.assertEqual(clean.count(piece), fragment.count(piece))


class ReaderBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            raise unittest.SkipTest("Playwright unavailable")
        pw = sync_playwright().start()
        cls.addClassCleanup(pw.stop)
        if not Path(pw.chromium.executable_path).exists():
            raise unittest.SkipTest("Chromium unavailable")
        cls.browser = pw.chromium.launch(headless=True, args=["--disable-background-networking"])
        cls.addClassCleanup(cls.browser.close)
        cls.store = FakeStore()
        cls.app = reader_service.ReaderApp("test-token", cls.store)
        _, cls.html = request(cls.app, "/p/p?t=test-token")

    def setUp(self):
        self.page = self.browser.new_page(viewport={"width": 375, "height": 800}, offline=True)
        self.addCleanup(self.page.close)
        self.page.set_content(self.html)

    def test_raw_cached_nested_and_already_wrapped_tables(self):
        table = ('<table><tr><td>' + 'wide' * 80 +
                 '<table><tr><td>nested</td></tr></table></td></tr></table>')
        self.store.mark_done(KEY, '<code>&lt;table</code>' + table +
                             '<div class="reader-table-wrap">' + table + '</div>')
        fragment = self.app.status("p", 0)[1]["html"]
        result = self.page.evaluate("""html => {
            const box = document.querySelector('.reader-result');
            insertFragment(box, '$x$');
            insertFragment(box, html + '$y$');
            const wraps = [...box.querySelectorAll('.reader-table-wrap')];
            return [wraps.length, box.querySelectorAll('td > table').length,
                    box.querySelector('code').textContent, box.querySelectorAll('.katex').length,
                    wraps.every(w => w.scrollWidth > w.clientWidth &&
                        getComputedStyle(w).overflowX === 'auto'),
                    document.documentElement.scrollWidth <= innerWidth];
        }""", fragment)
        self.assertEqual(result, [2, 2, "<table", 1, True, True])

    def test_currency_still_uses_single_dollar_math(self):
        formula = self.page.evaluate("""() => {
            const box = document.querySelector('.reader-result');
            insertFragment(box, 'price is $5 and $10');
            return box.querySelector('.katex annotation').textContent.trim();
        }""")
        self.assertEqual(formula, "5 and")

    def start_poll(self, responses):
        self.page.clock.install()
        self.page.evaluate("""responses => {
            window.calls = [];
            window.fetch = async (url, opts) => {
                calls.push(opts?.method || 'GET');
                const status = responses.shift() || 'running';
                if (status === 'error') throw Error('offline');
                if (status === 'hang') return new Promise(() => {});
                return {ok: true, json: async () => ({status})};
            };
            document.querySelector('button[data-index]').click();
        }""", responses)

    def test_poll_timeout_even_with_pending_fetch(self):
        self.start_poll(["queued", "hang"])
        self.page.clock.fast_forward(3100)
        self.page.clock.fast_forward(600000)
        self.page.clock.fast_forward(10000)
        self.assertIn("超时", self.page.text_content(".reader-result"))
        self.assertEqual(self.page.evaluate("calls"), ["POST", "GET"])

    def test_poll_stops_after_three_consecutive_errors(self):
        self.start_poll(["queued", "error", "error", "running", "error", "error", "error"])
        self.page.clock.run_for(25000)
        self.assertIn("网络", self.page.text_content(".reader-result"))
        self.assertEqual(self.page.evaluate("calls"), ["POST"] + ["GET"] * 6)


class ReaderTests(unittest.TestCase):
    def test_first_model_failure_retries_whole_section_with_second_model(self):
        store = FakeStore()
        calls = []

        def pass2(chunk, model):
            calls.append(model)
            if model == "gpt-5.6-sol":
                raise RuntimeError("relay unavailable")
            return f"<p>{model}</p>", {}

        coordinator = reader_service.SectionCoordinator(
            store, daily_cap=False, models=("gpt-5.6-sol", "ds-direct"))
        with patch.object(reader_service.deep_study, "pass2_explain", side_effect=pass2):
            coordinator.request("p", 0, "1.2.3.4")
            time.sleep(0.03)

        row = next(iter(store.cache.values()))
        self.assertEqual(row[0], "done")
        self.assertEqual(row[1], "<p>ds-direct</p>")
        self.assertEqual(calls, ["gpt-5.6-sol", "ds-direct"])

    def test_all_models_failure_marks_row_failed(self):
        store = FakeStore()
        calls = []

        def pass2(chunk, model):
            calls.append(model)
            raise RuntimeError("unavailable")

        coordinator = reader_service.SectionCoordinator(
            store, daily_cap=False, models=("gpt-5.6-sol", "ds-direct"))
        with patch.object(reader_service.deep_study, "pass2_explain", side_effect=pass2):
            coordinator.request("p", 0, "1.2.3.4")
            time.sleep(0.03)

        row = next(iter(store.cache.values()))
        self.assertEqual(row[0], "failed")
        self.assertEqual(calls, ["gpt-5.6-sol", "ds-direct"])

    def test_default_reader_models_is_ds_direct_only(self):
        with patch.dict(os.environ, {}, clear=True):
            coordinator = reader_service.SectionCoordinator(FakeStore(), daily_cap=False)
        self.assertEqual(coordinator.models, ("ds-direct",))

    def test_reader_page_reuses_deep_study_math_and_css(self):
        page = reader_service._page("Reader", '<div class="box info">$x$</div>', "token")
        self.assertIn("renderMathInElement", page)
        self.assertIn("0.16.11", page)
        self.assertIn(".box.info", page)
        self.assertIn(".box.success", page)
        self.assertIn(".box.danger", page)
        self.assertIn(".reader-table-wrap", page)
        self.assertIn("svg { max-width: 100%", page)

    def test_cache_hit_makes_no_generator_call(self):
        store = FakeStore()
        coordinator = reader_service.SectionCoordinator(store, generator=lambda *_: "bad")
        status, _ = coordinator.request("p", 0, "1.2.3.4")
        time.sleep(0.02)
        calls = []
        coordinator.generator = lambda *_: calls.append(1) or "new"
        status, payload = coordinator.request("p", 0, "1.2.3.4")
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "done")
        self.assertEqual(calls, [])

    def test_concurrent_identical_requests_generate_once(self):
        store = FakeStore()
        calls = []
        def generator(*_):
            calls.append(1)
            time.sleep(0.05)
            return "<p>done</p>"
        coordinator = reader_service.SectionCoordinator(store, generator=generator)
        results = []
        threads = [threading.Thread(target=lambda: results.append(
            coordinator.request("p", 0, "1.2.3.4"))) for _ in range(2)]
        for thread in threads: thread.start()
        for thread in threads: thread.join()
        time.sleep(0.08)
        self.assertEqual(len(calls), 1)
        self.assertTrue(all(code in (202, 200) for code, _ in results))

    def test_daily_cap_returns_429(self):
        store = FakeStore()
        store.allow_daily = False
        coordinator = reader_service.SectionCoordinator(store)
        status, payload = coordinator.request("p", 0, "1.2.3.4")
        self.assertEqual(status, 429)
        self.assertIn("cap", payload["error"])

    def test_invalid_section_is_rejected(self):
        coordinator = reader_service.SectionCoordinator(FakeStore())
        status, payload = coordinator.request("p", 99, "1.2.3.4")
        self.assertEqual(status, 400)
        self.assertIn("invalid", payload["error"])

    def test_outline_batch_skips_matching_fingerprint(self):
        class FakeConn:
            def cursor(self):
                class Cursor:
                    def __enter__(self): return self
                    def __exit__(self, *args): return False
                    def execute(self, *_args): pass
                return Cursor()
            def commit(self): pass
            def close(self): pass
        with patch.object(reader_outline, "_connection", return_value=FakeConn()), \
             patch.object(reader_outline.db, "get_window_batch",
                          return_value=[{"arxiv_id": "p", "composite": 8.0}]), \
             patch.object(reader_outline, "_existing_outline",
                          return_value={"source_fingerprint": "fp", "model": "ds-direct"}), \
             patch.object(reader_outline, "_checkpoint_fingerprint", return_value="fp"), \
             patch.object(reader_outline.deep_study, "generate_study") as generate:
            result = reader_outline.generate_outlines(top=1, model="ds-direct")
        self.assertEqual(result["skipped"], ["p"])
        generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
