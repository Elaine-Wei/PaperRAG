import importlib.util
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("paperbot_render_tests", BASE / "render.py")
render = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = render
SPEC.loader.exec_module(render)

FIXTURE = BASE / "fixtures" / "synthetic_formulas_publication.json"


def block(expression, after=None, mathml=None, symbols=None, status="verified_from_text"):
    value = {"expression": expression, "symbols": symbols or [f"{expression}：符号"],
             "interpretation": f"{expression}的含义", "formula_status": status,
             "mathml": mathml or f"<math><mi>{expression}</mi></math>"}
    if after is not None:
        value["after_paragraph"] = after
    return value


def positions(html, needles):
    found = []
    for needle in needles:
        index = html.find(needle)
        if index < 0:
            raise AssertionError(f"missing in HTML: {needle}")
        found.append(index)
    return found


class FormulaRenderTests(unittest.TestCase):
    def test_blocks_interleave_after_their_anchor_paragraphs(self):
        section = {"id": "mathematics", "title": "数学基础",
                   "body": ["PARA0", "PARA1", "PARA2", "PARA3"],
                   "formulas": [block("ANCHOR0", after=0), block("ANCHOR2", after=2), block("FREE")],
                   "table": {"headers": ["TABLEHEAD"], "rows": [["cell"]]},
                   "code": {"source": "CODESRC", "explanations": ["说明"], "execution_status": "not_run"}}
        html = render.section_html(section, 5)
        order = positions(html, ["PARA0", "<mi>ANCHOR0</mi>", "PARA1", "PARA2", "<mi>ANCHOR2</mi>",
                                 "PARA3", "<mi>FREE</mi>", "TABLEHEAD", "CODESRC"])
        self.assertEqual(sorted(order), order)
        self.assertEqual(3, html.count('class="formula-block"'))

    def test_labels_follow_render_order_per_section(self):
        section = {"id": "mathematics", "title": "数学基础", "body": ["P0", "P1", "P2"],
                   "formula": block("OLD"),
                   "formulas": [block("NEWA", after=1), block("NEWB")]}
        html = render.section_html(section, 5)
        labels = re.findall(r'<span class="formula-label">(式\(\d\))</span>', html)
        self.assertEqual(["式(1)", "式(2)", "式(3)"], labels)
        order = positions(html, ["式(1)", "<mi>NEWA</mi>", "式(2)", "<mi>OLD</mi>", "式(3)", "<mi>NEWB</mi>"])
        self.assertEqual(sorted(order), order)
        anchored_old = dict(section, formula=block("OLD", after=0))
        html = render.section_html(anchored_old, 5)
        self.assertLess(html.find("<mi>OLD</mi>"), html.find("<mi>NEWA</mi>"))
        other = render.section_html({"id": "method", "title": "方法", "body": ["Q0"],
                                     "formulas": [block("M1")]}, 4)
        self.assertEqual(["式(1)"], re.findall(r'<span class="formula-label">(式\(\d\))</span>', other))

    def test_display_block_scroll_wrapper_and_source_details(self):
        accepted = render.section_html({"id": "mathematics", "title": "数学基础", "body": ["P0"],
                                        "formulas": [block("x_t", after=0)]}, 5)
        self.assertIn('display="block"', accepted)
        self.assertRegex(accepted, r'<div class="formula formula-scroll"><div class="formula-inner"><math [^>]*display="block"')
        self.assertIn('<details class="formula-source"><summary>查看公式源码</summary><div class="expression">x_t</div></details>', accepted)
        self.assertNotIn('<details class="formula-source" open>', accepted)
        self.assertIn(".formula-scroll{", render.CSS)
        self.assertIn("local", render.CSS.split(".formula-scroll{", 1)[1].split("}", 1)[0])

        rejected = render.section_html({"id": "mathematics", "title": "数学基础", "body": ["P0"],
                                        "formulas": [block("y <script>", after=0,
                                                           mathml="<math><script>alert(1)</script></math>")]}, 5)
        self.assertIn('<details class="formula-source" open><summary>查看公式源码</summary>', rejected)
        self.assertIn('<div class="expression">y &lt;script&gt;</div>', rejected)
        self.assertIn("MathML未通过安全检查", rejected)
        self.assertNotIn("<script>alert", rejected)
        self.assertNotIn("formula-scroll", rejected)

    def test_symbol_latex_examples_from_lessons(self):
        cases = {
            "\\theta_t：ATM 隐含总方差": "θ<sub>t</sub>：ATM 隐含总方差",
            "\\phi(\\theta_t)：形状函数": "ϕ(θ<sub>t</sub>)：形状函数",
            "\\rho：相关参数": "ρ：相关参数",
            "\\sigma_{BS}(k, t)：BS 隐含波动率": "σ<sub>BS</sub>(k, t)：BS 隐含波动率",
            "\\hat{C}_j(K)：拟合价格": "C\u0302<sub>j</sub>(K)：拟合价格",
            "\\varphi：另一形状": "φ：另一形状",
            "\\Delta \\Sigma \\Theta \\Phi \\Omega：大写": "Δ Σ Θ Φ Ω：大写",
            "\\partial_t w \\cdot \\infty \\times \\leq \\le \\geq \\ge \\neq \\pm \\sum：算子":
                "∂<sub>t</sub> w · ∞ × ≤ ≤ ≥ ≥ ≠ ± ∑：算子",
            "\\sqrt{t}：根号": "√t：根号",
            "\\bar{x} \\tilde{y} \\dot{z}：重音": "x\u0304 y\u0303 z\u0307：重音",
            "k^2_{i}：上下标": "k<sup>2</sup><sub>i</sub>：上下标",
            "x_{a_{b}}：嵌套": "x<sub>a<sub>b</sub></sub>：嵌套",
            "\\sigma_{\\mathrm{ATM}} \\text{vol} \\mathbf{v} \\operatorname{Var}：文本": "σ<sub>ATM</sub> vol v Var：文本",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(expected, render.symbol_html(source))

    def test_symbol_latex_nabla(self):
        self.assertEqual("∇ W(λ\u0302)：梯度", render.symbol_html("\\nabla W(\\hat{\\lambda})：梯度"))

    def test_symbol_latex_unsupported_stays_literal_and_escaped(self):
        for source in ("\\foo{x}：说明", "x_{ab：说明", "x}_t：说明", "_t：说明", "\\hat：说明", "\\：说明",
                       "e^{-\\frac{1}{2}}：说明"):
            with self.subTest(source=source):
                self.assertEqual(render.esc(source), render.symbol_html(source))
        self.assertEqual("\\foo{x}&lt;b&gt;：说明", render.symbol_html("\\foo{x}<b>：说明"))
        self.assertEqual("a&amp;b<sub>&lt;script&gt;</sub>：x&amp;y", render.symbol_html("a&b_{<script>}：x&y"))
        self.assertEqual("\\alpha<sup>&lt;script&gt;alert(1)&lt;/script&gt;</sup>：&amp;".replace("\\alpha", "α"),
                         render.symbol_html("\\alpha^{<script>alert(1)</script>}：&"))
        for source in ("\\alpha_{<img src=x onerror=1>}：<b>&</b>", "x^{\"'&}：t", "\\text{<i>}：<u>"):
            with self.subTest(source=source):
                out = render.symbol_html(source)
                self.assertEqual([], [t for t in re.findall(r"</?([A-Za-z][^\s>/]*)", out) if t not in ("sub", "sup")])
                self.assertNotIn("<script", out)
        self.assertIn("<li>ϕ(θ<sub>t</sub>)：形状函数</li>",
                      render.section_html({"id": "mathematics", "title": "数学基础", "body": ["P0"],
                                           "formula": block("x", symbols=["\\phi(\\theta_t)：形状函数"])}, 5))

    def test_symbol_subscript_heuristic_is_conservative_and_escaped(self):
        self.assertEqual("θ<sub>t</sub>：ATM总方差", render.symbol_html("θ_t：ATM总方差"))
        self.assertEqual("σ<sub>BS</sub>(k,t)：隐含波动率", render.symbol_html("σ_BS(k,t)：隐含波动率"))
        self.assertEqual("θ_t no colon", render.symbol_html("θ_t no colon"))
        self.assertEqual("x<sub>t</sub>：&lt;script&gt;alert(1)&lt;/script&gt;",
                         render.symbol_html("x_t：<script>alert(1)</script>"))
        self.assertEqual("&lt;script&gt;_t：说明", render.symbol_html("<script>_t：说明"))
        html = render.section_html({"id": "mathematics", "title": "数学基础", "body": ["P0"],
                                    "formula": block("x", symbols=["θ_t：总方差", "<b>_x：坏</b>"])}, 5)
        self.assertIn("<li>θ<sub>t</sub>：总方差</li>", html)
        self.assertIn("<li>&lt;b&gt;_x：坏&lt;/b&gt;</li>", html)

    def test_old_single_formula_renders_after_body_with_cosmetics_only(self):
        section = {"id": "mathematics", "title": "数学基础", "body": ["OLD0", "OLD1"],
                   "formula": block("w_t", symbols=["w_t：总方差"], status="needs_review")}
        html = render.section_html(section, 5)
        order = positions(html, ["OLD0", "OLD1", "式(1)", "公式状态：待人工核验", "<mi>w_t</mi>",
                                 "查看公式源码", "<li>w<sub>t</sub>：总方差</li>", "<p>w_t的含义</p>"])
        self.assertEqual(sorted(order), order)
        self.assertEqual(1, html.count('class="formula-block"'))
        self.assertEqual(1, html.count("<math"))

    def test_synthetic_publication_renders_offline(self):
        publication = json.loads(FIXTURE.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory(prefix="paperbot-render-") as directory:
            render.render_release(publication, directory)
            html = (Path(directory) / "01-core.html").read_text(encoding="utf-8")
        mathematics = html.split('id="mathematics"', 1)[1].split("</section>", 1)[0]
        self.assertEqual(["式(1)", "式(2)", "式(3)", "式(4)"],
                         re.findall(r'<span class="formula-label">(式\(\d\))</span>', mathematics))
        self.assertEqual(3, mathematics.count('display="block"'))
        self.assertEqual(1, mathematics.count('<details class="formula-source" open>'))
        self.assertNotIn("<script src", html)
        self.assertNotIn("<link", html)


if __name__ == "__main__":
    unittest.main()
