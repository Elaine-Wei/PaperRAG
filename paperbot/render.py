"""Deterministic, offline HTML renderer for PaperBot teaching releases.

This module renders supplied evidence and lesson content. It does not verify
academic claims, run displayed code, call a model, or send messages.
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path
from urllib.parse import urlparse
import xml.etree.ElementTree as ET


CSS = """
:root{--ink:#17283b;--muted:#5b6b7d;--navy:#163451;--teal:#126b65;--line:#d9e2ea;--paper:#fff;--bg:#f3f5f7;--amber:#875518}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.8 -apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans CJK SC','Microsoft YaHei',sans-serif}a{color:#185d94;text-underline-offset:3px}a:focus,button:focus,summary:focus{outline:3px solid #d5a453;outline-offset:3px}.top{background:var(--navy);color:white;padding:24px max(24px,calc((100vw - 1240px)/2));font-size:12px;letter-spacing:2px}.top strong{display:block;font-size:22px;letter-spacing:0;margin-top:4px}.shell{max-width:1240px;margin:32px auto;display:grid;grid-template-columns:222px minmax(0,1fr);gap:28px;padding:0 22px}.nav{align-self:start;position:sticky;top:20px;background:#fff;border:1px solid var(--line);border-radius:10px;padding:18px 16px}.nav h2{font-size:14px;margin:0 0 10px}.nav a{display:block;font-size:13px;padding:5px 0;text-decoration:none}.nav a:hover{text-decoration:underline}.main{min-width:0}.hero,.card{background:var(--paper);border:1px solid var(--line);border-radius:12px;padding:30px 34px;margin-bottom:20px}.eyebrow{font-size:12px;font-weight:700;letter-spacing:1px;color:var(--teal)}h1{font-size:29px;line-height:1.4;margin:10px 0 16px;overflow-wrap:anywhere}h2{font-size:21px;line-height:1.5;margin:0 0 16px}h3{font-size:17px;margin:20px 0 10px}p{margin:0 0 14px;overflow-wrap:anywhere}ul,ol{padding-left:24px}li{margin:6px 0}.meta{font-size:13px;color:var(--muted);display:flex;flex-wrap:wrap;gap:7px 18px}.badge{display:inline-block;border:1px solid #c5d8d5;background:#edf7f4;color:#18554d;padding:3px 9px;border-radius:20px;font-size:12px;font-weight:600}.warning{border:1px solid #dec393;background:#fff5e2;color:#674210;padding:16px 20px;border-radius:9px;margin-bottom:20px}.small{font-size:13px;color:var(--muted)}.table-wrap{overflow-x:auto;margin:14px 0 20px}.table-wrap table{min-width:560px}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid var(--line);padding:10px 12px;text-align:left;vertical-align:top;overflow-wrap:normal;word-break:normal;white-space:normal}th{background:#edf2f7;font-weight:650}tr:nth-child(even) td{background:#fafbfd}.formula{background:#edf6f5;border-left:4px solid var(--teal);padding:16px 18px;margin:18px 0;overflow-x:auto}.formula math{font-size:1.2em}.expression{font:16px/1.8 ui-monospace,SFMono-Regular,Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere}pre{background:#122739;color:#e8f0f7;padding:20px;border-radius:9px;overflow-x:auto;font:13px/1.7 ui-monospace,SFMono-Regular,Consolas,monospace;tab-size:4;max-width:100%}code{font-family:ui-monospace,SFMono-Regular,Consolas,monospace}.code-label{display:flex;align-items:center;justify-content:space-between;gap:12px;font-size:13px}.copy{background:#edf3f7;border:1px solid #c7d6e2;border-radius:6px;padding:5px 12px;cursor:pointer;color:#173c5b}.explain{border-left:3px solid #c6d6e4;padding-left:16px;margin:14px 0}details{border:1px solid var(--line);border-radius:7px;padding:12px 16px;margin:12px 0}summary{cursor:pointer;font-weight:600}details p{margin:12px 0 0}.release-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}.release-item{border:1px solid var(--line);border-radius:10px;padding:22px;min-width:0}.release-item h2{font-size:19px;margin-top:10px}.footer{text-align:center;font-size:12px;color:var(--muted);padding:20px}.skip{position:absolute;left:-10000px}.skip:focus{left:12px;top:12px;background:#fff;padding:12px;z-index:100}.status{font-size:12px;color:var(--teal);font-weight:600}.narrow{max-width:1080px;margin:32px auto;padding:0 22px}.source{font-size:13px;word-break:break-word}
@media(max-width:800px){.shell{grid-template-columns:1fr;padding:0 14px;margin-top:18px}.nav{position:static}.nav a{display:inline-block;margin-right:14px}.hero,.card{padding:23px 20px}h1{font-size:25px}.release-grid{grid-template-columns:1fr}.top{padding:20px}.narrow{padding:0 14px}}
@media print{body{background:#fff;font-size:11pt}.top,.nav,.copy,.skip,.footer{display:none}.shell{display:block;max-width:none;padding:0;margin:0}.hero,.card{border:0;padding:10px 0;border-radius:0;break-inside:auto}.card h2{break-after:avoid}table,pre,.formula{break-inside:avoid}pre{color:#111;background:#f4f4f4;white-space:pre-wrap}a{color:#111}.narrow{max-width:none;margin:0;padding:0}details{border:0}details>*{display:block!important}.release-grid{display:block}.release-item{margin-bottom:15px}}
"""

CSS += """
.formula-block{margin:18px 0 22px}.formula-head{display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 12px;margin-bottom:6px}.formula-label{font-weight:700;color:var(--teal)}.formula-scroll{padding:14px 12px;background:linear-gradient(to right,#edf6f5 30%,rgba(237,246,245,0)) left/40px 100% no-repeat local,linear-gradient(to left,#edf6f5 30%,rgba(237,246,245,0)) right/40px 100% no-repeat local,radial-gradient(farthest-side at 0 50%,rgba(18,52,81,.28),rgba(18,52,81,0)) left/14px 100% no-repeat scroll,radial-gradient(farthest-side at 100% 50%,rgba(18,52,81,.28),rgba(18,52,81,0)) right/14px 100% no-repeat scroll,#edf6f5;margin:0}.formula-inner{width:max-content;min-width:100%}.formula-inner math{font-size:1.25em}.formula-source{margin:8px 0;padding:8px 12px}.formula-source summary{font-size:13px;color:var(--muted)}.formula-source .expression{margin-top:8px;font-size:14px}.formula-fallback{font-size:13px;color:var(--amber);margin:0 0 6px}.formula-symbols{margin:8px 0}.formula-symbols li{margin:4px 0}
.candidate-list{display:grid;gap:14px}.candidate-card{border:1px solid var(--line);border-radius:10px;padding:16px;background:#fff}.candidate-card h2{font-size:18px;margin:0 0 6px}.candidate-meta{font-size:13px;color:var(--muted);display:flex;flex-wrap:wrap;gap:5px 14px}.candidate-source{font-size:13px}.candidate-score-grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:6px;margin:12px 0}.candidate-score{background:#f3f7fa;border-radius:6px;padding:5px;text-align:center;font-size:12px}.candidate-score strong{display:block;font-size:15px;color:var(--ink)}.candidate-reason{margin-top:10px}.candidate-status{font-weight:700;color:var(--teal)}.candidate-status.unverified{color:#875518}@media(max-width:600px){.candidate-score-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.candidate-card{padding:13px}}
"""

SCRIPT = """document.querySelectorAll('[data-copy]').forEach(b=>{b.addEventListener('click',async()=>{const el=document.getElementById(b.dataset.copy);const s=el?el.textContent:'';try{await navigator.clipboard.writeText(s);b.textContent='已复制'}catch(e){const r=document.createRange();r.selectNodeContents(el);const sel=window.getSelection();sel.removeAllRanges();sel.addRange(r);b.textContent='已选中 请复制'}setTimeout(()=>{b.textContent='复制代码'},1800)})});"""


def esc(value):
    return html.escape(str(value), quote=True)


def safe_url(value):
    try:
        p = urlparse(str(value))
        return str(value) if p.scheme in ('https', 'http') and p.netloc else ''
    except ValueError:
        return ''


def link(url, label):
    url = safe_url(url)
    return f'<a href="{esc(url)}" target="_blank" rel="noopener noreferrer">{esc(label)}</a>' if url else esc(label)


def safe_mathml(value, display=None):
    allowed = {'math','mrow','mi','mn','mo','mtext','mfrac','msup','msub','msubsup','msqrt','mroot','mover','munder','munderover','mtable','mtr','mtd','mfenced','mspace','mpadded','mstyle'}
    attrs = {'display','mathvariant','stretchy','columnalign','rowspacing','columnspacing','width','height','depth','lspace','rspace','open','close','separators'}
    try:
        root = ET.fromstring(value)
        for n in root.iter():
            n.tag = n.tag.rsplit('}',1)[-1]
            if n.tag not in allowed or any(a not in attrs for a in n.attrib):
                return ''
        if root.tag != 'math':
            return ''
        root.set('xmlns','http://www.w3.org/1998/Math/MathML')
        if display:
            root.set('display', display)
        return ET.tostring(root, encoding='unicode')
    except (ET.ParseError, TypeError, ValueError):
        return ''


def safe_svg(value):
    """Keep a small, presentation-only inline SVG subset."""
    allowed_tags = {"svg", "g", "rect", "circle", "line", "path", "polygon", "text", "defs", "marker"}
    allowed_attrs = {"viewBox", "width", "height", "x", "y", "x1", "y1", "x2", "y2",
                     "rx", "ry", "r", "d", "points", "fill", "stroke", "stroke-width",
                     "marker-end", "markerWidth", "markerHeight", "refX", "refY", "orient", "role",
                     "font-size", "text-anchor", "id", "transform"}
    try:
        root = ET.fromstring(value)
        for node in root.iter():
            node.tag = node.tag.rsplit('}', 1)[-1]
            if node.tag not in allowed_tags or any(attr not in allowed_attrs for attr in node.attrib):
                return ''
        if root.tag != 'svg':
            return ''
        return ET.tostring(root, encoding='unicode')
    except (ET.ParseError, TypeError, ValueError):
        return ''


def document(title, content):
    return '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+esc(title)+'</title><style>'+CSS+'</style></head><body><a class="skip" href="#main">跳到正文</a><header class="top">QUANT RESEARCH ACADEMY<strong>PaperBot 论文研讨与研究实践</strong></header>'+content+'<footer class="footer">量化学者会 · 来源可追溯 · 解释可理解 · 实验可复查</footer><script>'+SCRIPT+'</script></body></html>'


def table_html(table):
    heads=table.get('headers',[])
    rows=table.get('rows',[])
    return '<div class="table-wrap"><table><thead><tr>'+''.join('<th scope="col">'+esc(v)+'</th>' for v in heads)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def candidate_table_rows(candidate_document):
    rows = []
    for tier_name, tier_label in (("fulltext_verified", "可选择：fulltext_verified"),
                                  ("screened_unverified", "不可选择：screened/unverified")):
        for item in candidate_document.get(tier_name, []):
            scores = item.get("scores", item.get("score", {}))
            reasons = item.get("score_evidence", {})
            reason = "；".join(f"{key}: {value}" for key, value in reasons.items())
            rows.append([item.get("number", ""), item.get("title", ""),
                         ", ".join(item.get("authors", [])), item.get("year", ""),
                         item.get("source_url", ""), scores.get("relevance", ""),
                         scores.get("pedagogy", ""), scores.get("method_evidence", ""),
                         scores.get("readability_transparency", ""), scores.get("complementarity", ""),
                         item.get("total_score", sum(v for v in scores.values() if isinstance(v, (int, float)))),
                         item.get("role_suggestion", ""), tier_label, reason])
    return rows


def render_candidates(candidate_document, output_path):
    labels = {
        "relevance": "相关度",
        "pedagogy": "教学价值",
        "method_evidence": "方法与证据",
        "readability_transparency": "可读与透明",
        "complementarity": "互补",
    }
    tier_labels = {"strict": "严格", "relaxed": "放宽", "core": "仅核心"}
    cards = []
    for tier_name, tier_label, unverified in (("fulltext_verified", "可选择：fulltext_verified", False),
                                              ("screened_unverified", "不可选择：screened/unverified", True)):
        for item in candidate_document.get(tier_name, []):
            scores = item.get("scores", item.get("score", {})) or {}
            reasons = item.get("score_evidence", {}) or {}
            score_cells = []
            for key, label in labels.items():
                value = scores.get(key)
                display = "未评分" if value is None else esc(value)
                score_cells.append(f'<div class="candidate-score"><span>{label}</span><strong>{display}</strong></div>')
            reason_rows = ''.join(f'<li><strong>{labels[key]}</strong>：{esc(value)}</li>'
                                 for key, value in reasons.items() if value)
            verification = item.get("verification") if isinstance(item.get("verification"), dict) else {}
            evidence = verification.get("source_evidence", [])
            rejected_evidence = verification.get("rejected_evidence", [])
            source = link(item.get("source_url", ""), "原文") if item.get("source_url") else "无来源链接"
            role = item.get("role_suggestion") or "未建议"
            status_class = " unverified" if unverified else ""
            cards.append(
                '<article class="candidate-card">'
                f'<h2>#{esc(item.get("number", ""))} · {esc(item.get("title", ""))}</h2>'
                f'<div class="candidate-meta"><span>{esc(", ".join(item.get("authors", [])))}</span>'
                f'<span>{esc(item.get("year", item.get("first_publication_date", "")))}</span>'
                f'<span class="candidate-status{status_class}">{tier_label}</span>'
                f'<span class="small">检索层级：{esc(tier_labels.get(item.get("discovery_tier"), "未记录"))}</span>'
                f'<span>建议角色：{esc(role)}</span></div>'
                f'<div class="candidate-source">{source}</div>'
                f'<div class="candidate-score-grid">{"".join(score_cells)}</div>'
                '<details class="candidate-reason"><summary>查看评分理由</summary>'
                f'<ul>{reason_rows or "<li>未提供评分理由</li>"}</ul>'
                f'<p><strong>摘要：</strong>{esc(item.get("abstract") or "未提供摘要")}</p>'
                f'<p><strong>发现检索式：</strong>{esc(item.get("discovery_query") or "未记录")}</p>'
                + ("<h4>全文证据</h4><ul>" + "".join(
                    f'<li><strong>{esc(e.get("claim", ""))}</strong> · p.{esc(e.get("page", ""))}<br>'
                    f'<q>{esc(e.get("quoted_span", ""))}</q>'
                    + (f'<br><span class="small">论断含引文中没有的词：{esc(", ".join(e.get("support_flags", [])))}</span>'
                       if e.get("support_flags") else "")
                    + '</li>'
                    for e in evidence
                ) + "</ul>" if evidence else "")
                + ("<h4>被拒证据</h4><ul>" + "".join(
                    f'<li><strong>{esc(e.get("reason", ""))}</strong>'
                    f' · ' + (f'p.{esc(e.get("page"))}' if e.get("page") else "未定位") +
                    f'<br><q>{esc(e.get("quoted_span", ""))}</q></li>'
                    for e in rejected_evidence
                ) + "</ul>" if rejected_evidence else "")
                + '</details></article>'
            )
    body = '<main class="narrow"><section class="hero"><div class="eyebrow">PAPERBOT · CANDIDATE REVIEW</div><h1>'+esc(candidate_document.get("session_key", ""))+'</h1><p>候选表仅供负责人离线审阅；标记为不可选择的条目不能进入selection。分数缺失显示为“未评分”，不会按0处理。</p></section><section class="candidate-list">'+''.join(cards)+'</section></main>'
    Path(output_path).write_text(document("候选材料审阅表", body), encoding="utf-8")
    return str(output_path)


def render_selection_preview(candidate_document, selection, output_path):
    by_number = {item.get("number"): item for item in candidate_document.get("fulltext_verified", []) + candidate_document.get("screened_unverified", [])}
    rows = [[entry.get("number", ""), entry.get("role", ""), entry.get("presenter", ""),
             by_number.get(entry.get("number"), {}).get("title", ""),
             by_number.get(entry.get("number"), {}).get("source_url", "")] for entry in selection.get("selected", [])]
    body = '<main class="narrow"><section class="hero"><div class="eyebrow">PAPERBOT · SELECTED PREVIEW</div><h1>'+esc(candidate_document.get("session_key", ""))+'</h1><p>这是selection gate的离线选中清单预览，不是最终教学HTML。</p></section><section class="card">'+table_html({"headers": ["编号", "角色", "主讲人", "标题", "来源"], "rows": rows})+'</section></main>'
    Path(output_path).write_text(document("已选材料预览", body), encoding="utf-8")
    return str(output_path)


# Safe LaTeX subset for formula symbol names.  \phi renders as ϕ (U+03D5) and
# \varphi as φ (U+03C6), matching LaTeX's own glyphs; likewise \epsilon ϵ /
# \varepsilon ε.  Anything outside this subset leaves the name escaped verbatim.
_GREEK = dict(zip(
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho "
    "sigma tau upsilon phi chi psi omega".split(), "αβγδϵζηθικλμνξοπρστυϕχψω"))
_GREEK.update(zip("Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega".split(), "ΓΔΘΛΞΠΣΥΦΨΩ"))
_GREEK.update(varepsilon="ε", vartheta="ϑ", varphi="φ", varrho="ϱ", varsigma="ς", varpi="ϖ")
_LATEX_SYMBOLS = dict(_GREEK, partial="∂", infty="∞", cdot="·", times="×", leq="≤", le="≤",
                      geq="≥", ge="≥", neq="≠", ne="≠", sum="∑", pm="±", nabla="∇")
_LATEX_ACCENTS = {"hat": "\u0302", "bar": "\u0304", "tilde": "\u0303", "dot": "\u0307"}
_LATEX_TEXT = {"mathrm", "text", "mathbf", "operatorname"}
_SYMBOL_BASE = re.compile(r'[A-Za-z0-9α-ωΑ-Ωϑϕϱϵςϖ)\]]')


class _LatexUnsupported(Exception):
    pass


def _latex_html(src):
    """Escaped HTML for a safe LaTeX subset; raises _LatexUnsupported otherwise.

    Only <sub>/<sup> tags are ever produced; every other character is escaped.
    An unbraced _x/^x takes a run of ASCII letters or of digits (σ_BS -> BS).
    """
    out, i, n, has_base = [], 0, len(src), False

    def group(start):  # src[start] == '{': return (inner, index after '}')
        depth = 0
        for j in range(start, n):
            if src[j] == '{':
                depth += 1
            elif src[j] == '}':
                depth -= 1
                if depth == 0:
                    return src[start + 1:j], j + 1
        raise _LatexUnsupported

    def command(start):  # src[start] == '\\'
        match = re.match(r'\\([A-Za-z]+)', src[start:])
        if not match:
            raise _LatexUnsupported
        return match.group(1), start + match.end()

    def argument(start):  # one argument: {group}, \command or single char
        while start < n and src[start] == ' ':  # LaTeX skips spaces before an argument
            start += 1
        if start >= n:
            raise _LatexUnsupported
        if src[start] == '{':
            inner, end = group(start)
            return _latex_html(inner), end
        if src[start] == '\\':
            name, end = command(start)
            if name not in _LATEX_SYMBOLS:
                raise _LatexUnsupported
            return esc(_LATEX_SYMBOLS[name]), end
        if src[start] in '}_^':
            raise _LatexUnsupported
        return esc(src[start]), start + 1

    while i < n:
        ch = src[i]
        if ch == '\\':
            name, i = command(i)
            if name in _LATEX_SYMBOLS:
                out.append(esc(_LATEX_SYMBOLS[name]))
            elif name in _LATEX_ACCENTS:
                inner, i = argument(i)
                out.append(inner + _LATEX_ACCENTS[name])
            elif name in _LATEX_TEXT:
                if i >= n or src[i] != '{':
                    raise _LatexUnsupported
                inner, i = group(i)
                out.append(_latex_html(inner))
            elif name == 'sqrt':
                inner, end = argument(i)
                wrap = src[i] == '{' and end - i > 3  # braced argument longer than one char
                out.append('√' + ('(' + inner + ')' if wrap else inner))
                i = end
            else:
                raise _LatexUnsupported
            has_base = True
        elif ch in '_^':
            if not has_base:
                raise _LatexUnsupported
            run = re.match(r'[A-Za-z]+|[0-9]+', src[i + 1:])
            if run and i + 1 < n and src[i + 1] not in '{\\':
                inner, i = esc(run.group(0)), i + 1 + run.end()
            else:
                inner, i = argument(i + 1)
            tag = 'sub' if ch == '_' else 'sup'
            out.append(f'<{tag}>{inner}</{tag}>')
            has_base = True
        elif ch == '{':
            inner, i = group(i)
            out.append(_latex_html(inner))
            has_base = True
        elif ch == '}':
            raise _LatexUnsupported
        else:
            out.append(esc(ch))
            has_base = bool(_SYMBOL_BASE.match(ch))
            i += 1
    return ''.join(out)


def symbol_html(symbol):
    """Escaped symbol line; the name before the first '：' gets a safe LaTeX
    subset converted (Greek, a few operators, accents, sub/superscripts).
    Unsupported or unbalanced input keeps the whole name escaped verbatim."""
    text = str(symbol)
    head, sep, tail = text.partition('：')
    if not sep:
        return esc(text)
    try:
        head_html = _latex_html(head)
    except (_LatexUnsupported, RecursionError):
        head_html = esc(head)
    return head_html + esc(sep + tail)


def formula_blocks(section):
    """Blocks in render order: anchored by paragraph, then list order; unanchored last."""
    body = section.get('body') or []
    candidates = []
    if isinstance(section.get('formula'), dict):
        candidates.append(section['formula'])
    candidates.extend(f for f in (section.get('formulas') or []) if isinstance(f, dict))
    ordered = []
    for order, block in enumerate(candidates):
        anchor = block.get('after_paragraph')
        if isinstance(anchor, bool) or not isinstance(anchor, int) or not 0 <= anchor < len(body):
            anchor = None
        ordered.append((anchor is None, anchor or 0, order, anchor, block))
    ordered.sort(key=lambda row: row[:3])
    return [(anchor, block) for _, _, _, anchor, block in ordered]


def formula_html(block, label, anchor_id):
    m = safe_mathml(block.get('mathml', ''), display='block')
    status = ('待人工核验' if block.get('formula_status') == 'needs_review'
              else '符号与数字在正文中出现（仍需对照原文）')
    result = (f'<div class="formula-block" id="{anchor_id}"><div class="formula-head">'
              f'<span class="formula-label">{esc(label)}</span>'
              f'<span class="small">公式状态：{esc(status)}</span></div>')
    expression = '<div class="expression">' + esc(block.get('expression', '')) + '</div>'
    if m:
        result += ('<div class="formula formula-scroll"><div class="formula-inner">' + m + '</div></div>'
                   '<details class="formula-source"><summary>查看公式源码</summary>' + expression + '</details>')
    else:
        # A rejected MathML must never make the formula disappear silently.
        result += ('<p class="formula-fallback">MathML未通过安全检查，以下显示公式源码。</p>'
                   '<details class="formula-source" open><summary>查看公式源码</summary>' + expression + '</details>')
    result += '<ul class="formula-symbols">' + ''.join('<li>' + symbol_html(x) + '</li>' for x in block.get('symbols', [])) + '</ul>'
    result += '<p>' + esc(block.get('interpretation', '')) + '</p>'
    return result + '</div>'


def section_html(section, number):
    sid = re.sub('[^a-zA-Z0-9_-]','-',str(section['id']))
    result=f'<section class="card" id="{sid}"><div class="eyebrow">{number:02d}</div><h2>{esc(section["title"])}</h2>'
    blocks = formula_blocks(section)
    rendered = []
    for n, (anchor, block) in enumerate(blocks, 1):
        rendered.append((anchor, formula_html(block, f'式({n})', f'{sid}-eq-{n}')))
    for index, paragraph in enumerate(section.get('body', [])):
        result += '<p>' + esc(paragraph) + '</p>'
        result += ''.join(html_block for anchor, html_block in rendered if anchor == index)
    result += ''.join(html_block for anchor, html_block in rendered if anchor is None)
    svg = safe_svg(section.get('svg', '')) if section.get('svg') else ''
    if svg:
        result += '<div class="formula" aria-label="流程图">' + svg + '</div>'
    if section.get('table'):
        result += table_html(section['table'])
    if section.get('code'):
        c=section['code']; codeid='code-'+sid
        state='已运行并保留输出' if c.get('execution_status')=='verified' else '代码尚未执行'
        result+=f'<div class="code-label"><span>{esc(state)}</span><button class="copy" data-copy="{codeid}" type="button">复制代码</button></div><pre><code id="{codeid}">'+esc(c.get('source',''))+'</code></pre>'
        result+='<div class="explain">'+''.join('<p>'+esc(x)+'</p>' for x in c.get('explanations',[]))+'</div>'
        if c.get('output'):
            result+='<h3>输出及解释</h3><pre>'+esc(c['output'])+'</pre>'
    for q in section.get('questions',[]):
        result+='<details><summary>'+esc(q.get('question',''))+'</summary><p>'+esc(q.get('answer',''))+'</p></details>'
    return result+'</section>'


def paper_html(pub, item, demo=False):
    lesson=item['lesson']; sections=lesson['sections']
    nav='<nav class="nav" aria-label="页面目录"><h2>学习导航</h2><a href="index.html">返回本批学习包</a>'+''.join('<a href="#'+esc(s['id'])+'">'+esc(s['title'])+'</a>' for s in sections)+'<a href="#glossary">双语术语表</a></nav>'
    banner='<div class="warning"><strong>教学演示</strong>　本页使用自编教学材料与合成数据，用于验证完整HTML流程。它不是已检索论文，不计入正式论文数量。</div>' if demo else '<div class="warning"><strong>本地待发布材料</strong>　内容依据上游核验记录生成；本地程序检查结构、数量和页面，不独立证明论文结论，也未向群组投递。</div>'
    role='核心精读' if item['role']=='core' else '辅助阅读'
    source=link(item.get('source_url',''),'查看原始材料') if item.get('source_url') else '内部教学材料'
    title=esc(item['title'])
    presenter = item.get("presenter") or "待确定"
    header=f'<div class="hero"><div class="eyebrow">{esc(pub["group_id"].upper())} · WEEK {pub["week"]:02d} · BATCH {esc(pub["batch"])}</div><h1>{title}</h1><div class="meta"><span class="badge">{role}</span><span>{esc(item.get("material_type",""))}</span><span>{esc(", ".join(item.get("authors",[])))}</span><span>主讲人：{esc(presenter)}</span><span>{source}</span></div><h3>本页学习目标</h3><ul>'+''.join('<li>'+esc(o)+'</li>' for o in lesson.get('objectives',[]))+'</ul><p class="small">先读学习定位与研究问题，再读方法和关键公式，最后完成实践工单。</p></div>'
    content=''.join(section_html(s,n+1) for n,s in enumerate(sections))
    examples = lesson.get('teaching_examples', [])
    if examples:
        content += '<section class="card"><h2>教学示意</h2>' + ''.join(
            '<div class="explain"><strong>'+esc(example.get('label',''))+'</strong><p>'+esc(example.get('text',''))+'</p></div>'
            for example in examples
        ) + '</section>'
    gloss=lesson.get('glossary',[])
    content+='<section class="card" id="glossary"><h2>双语术语表</h2>'+table_html({'headers':['English','中文','在本页中的含义'],'rows':[[g.get('en',''),g.get('zh',''),g.get('explanation','')] for g in gloss]})+'</section>'
    content+='<section class="card"><h2>核验与评分记录</h2><p class="small">分数表示本批选材判断；来源核验由上游研究助手或研究负责人完成。新评分满分为 relevance 30、pedagogy 25、method_evidence 20、readability_transparency 15、complementarity 10；core 80、supplement 70 是角色推荐参考，不是机械门槛。</p>'+table_html({'headers':['维度','得分','依据'],'rows':[[k,v,item.get('score_evidence',{}).get(k,'')] for k,v in item.get('score',{}).items()]+[['total_score',item.get('total_score',''), '五个维度之和']]})
    for e in item.get('verification',{}).get('source_evidence',[]):
        content+='<p class="source"><strong>'+esc(e.get('locator',''))+'</strong> · '+esc(e.get('claim',''))+' '+link(e.get('url',''),'原始出处')+'</p>'
    content+='</section>'
    return document(item['title'],'<div class="shell">'+nav+'<main class="main" id="main">'+banner+header+content+'</main></div>')


def render_release(publication, outdir, demo=False):
    outdir=Path(outdir); outdir.mkdir(parents=True,exist_ok=True)
    pages=[]
    for n,item in enumerate(publication['items'],1):
        name=f'{n:02d}-{item["role"]}.html'
        (outdir/name).write_text(paper_html(publication,item,demo),encoding='utf-8')
        pages.append({'paper_id':item['paper_id'],'title':item['title'],'role':item['role'],
                      'presenter': item.get('presenter') or '待确定', 'file':name})
    status='demo_only' if demo else 'ready_local'
    warning='教学演示：全部材料为自编内容与合成数据，未作为真实论文发布。' if demo else '本地生成完成，等待已配置的发布端接入；当前没有对外投递。'
    body='<main class="narrow" id="main"><div class="warning">'+esc(warning)+'</div><section class="hero"><div class="eyebrow">八周研究培养 · 第'+str(publication['week'])+'周</div><h1>'+esc(publication['theme'])+'</h1><p>组别 '+esc(publication['group_id'])+' · 批次 '+esc(publication['batch'])+' · '+str(len(pages))+' 项材料</p><p class="status">状态 '+status+'</p><p>依次完成核心阅读、辅助阅读和页面内实践工单。每篇材料包含先修知识、公式解释、输入输出、复现路径和自测。</p></section><section class="card"><h2>本批学习顺序</h2><div class="release-grid">'
    for i,p in enumerate(pages,1):
        role='核心精读' if p['role']=='core' else '辅助阅读'
        body+='<article class="release-item"><span class="badge">'+str(i)+' · '+role+'</span><h2>'+esc(p['title'])+'</h2><p class="small">主讲人：'+esc(p.get('presenter') or '待确定')+'</p><a href="'+p['file']+'">打开完整教学页面 →</a></article>'
    if publication['week'] <= 2:
        agenda=[['0–10分钟','先修检查与本批问题','确认术语、数据时点和阅读中的疑问'],['10–30分钟','核心方法与关键公式','主讲解释假设、推导、变量和适用边界'],['30–45分钟','辅助材料与教学例子','补足先修，完成小例子或代码走查'],['45–55分钟','实践工单与自测','明确输入输出，检查常见错误'],['55–60分钟','答疑与分工','确定提交物、负责人和下次反馈']]
        duration='60分钟'
    else:
        agenda=[['0–10分钟','问题与上次实践回顾','定位待解决的研发问题'],['10–35分钟','两篇核心方法比较','统一数据、假设和评价口径'],['35–55分钟','实验与辅助材料','讨论复现差异、消融和失败案例'],['55–75分钟','研发验证方案','明确基准、对照、成本与验收'],['75–90分钟（可选）','专题答疑与代码走查','按问题难度保留或压缩']]
        duration='75–90分钟'
    body+='</div></section><section class="card"><h2>本批研讨议程 · '+duration+'</h2><p>以下时间分配覆盖整批材料，由组长结合主讲排班调整；每篇页面提供具体讨论题。</p>'+table_html({'headers':['时间','环节','讨论目标'],'rows':agenda})+'</section><section class="card"><h2>本周实践交付</h2><p>以各篇“研发接入与实践工单”部分为准，提交代码或推导、配置、输出结果和失败案例。正面和负面实验结论都需要可复查证据。</p><p class="small">本页面为本地索引。外部托管网址及群通知由部署方配置。</p></section></main>'
    (outdir/'index.html').write_text(document(publication['theme'],body),encoding='utf-8')
    outbox={'release_id':publication['release_id'],'status':status,'delivered':False,'channel':None,'local_index':'index.html','message':f"{publication['group_id']} 第{publication['week']}周 {publication['batch']}批：{publication['theme']}。共{len(pages)}项材料。",'pages':pages}
    (outdir/'outbox.json').write_text(json.dumps(outbox,ensure_ascii=False,indent=2),encoding='utf-8')
    return {'status':status,'index':'index.html','pages':pages,'outbox':'outbox.json','delivered':False}
