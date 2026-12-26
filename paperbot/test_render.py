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

    def test_symbol_subscript_heuristic_is_conservative_and_escaped(self):
        self.assertEqual("θ<sub>t</sub>：ATM总方差", render.symbol_html("θ_t：ATM总方差"))
        self.assertEqual("σ<sub>BS</sub>(k,t)：隐含波动率", render.symbol_html("σ_BS(k,t)：隐含波动率"))
        self.assertEqual("\\hat{C}_j(K)：说明", render.symbol_html("\\hat{C}_j(K)：说明"))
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
