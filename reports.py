"""Portable, script-free evaluation reports."""

import json
from html import escape
from pathlib import Path

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f3f5f9;color:#152341;
font:16px/1.5 system-ui,sans-serif}main{max-width:1100px;margin:auto;padding:5vw 4vw}
h1{font-size:clamp(28px,5vw,46px);margin:8px 0;letter-spacing:-.04em}
h2{font-size:20px;margin-top:32px}.tag,th,code{font:600 13px/1.6 monospace}
.tag,th{text-transform:uppercase;letter-spacing:.07em;color:#425777}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:16px}
article,.table{background:white;border:1px solid #dfe4ee;border-radius:12px}
article{padding:20px}strong{font-size:30px;display:block;margin:4px 0}
.table{overflow:auto}table{width:100%;border-collapse:collapse;text-align:left}
td,th{padding:14px;vertical-align:top;border-bottom:1px solid #e6eaf1}
td:first-child{min-width:210px;overflow-wrap:anywhere}code{display:block;color:#385381}
.good,.fixed{color:#067047}.bad,.regressed{color:#af2f32}.unresolved{color:#905200}
footer{margin-top:24px;color:#425777;overflow-wrap:anywhere;font-size:13px}
"""


def render(report: dict) -> str:
    mode = (
        "Offline fixture · illustrative responses"
        if report["mode"] == "fixture"
        else "Live model"
    )
    gate = report["gate"]
    changes = report["changes"]
    verdict = "PASS" if gate["passed"] else "FAIL"
    tone = "good" if gate["passed"] else "bad"
    cards = []
    for role, m in report["metrics"].items():
        version = escape(report["versions"][role])
        cards.append(f"""<article><div class="tag">{role} · {version}</div>
<strong>{m["accuracy"]:.1%}</strong>{m["correct"]} correct · {m["failures"]} failed
<br>{m["errors"]} errors included</article>""")
    rows = []
    for row in report["cases"]:
        cells = []
        for role in ("baseline", "candidate"):
            result = row[role]
            label = escape(result["label"] or result["error"])
            color = "good" if result["correct"] else "bad"
            cells.append(f'<td class="{color}">{label}</td>')
        state = escape(row["change"])
        rows.append(f"""<tr><td><code>{escape(row["id"])}</code>{escape(row["text"])}</td>
<td>{escape(row["expected"])}</td>{"".join(cells)}<td class="{state}">{state}</td></tr>""")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Prompt Regression Lab | {verdict}</title><style>{STYLE}</style></head>
<body><main><div class="tag">{mode} / {len(rows)} tickets</div>
<h1>Prompt Regression Lab</h1>
<p>Paired classification results · {changes["fixed"]} fixed · {changes["regressed"]} regressed
· {changes["stable"]} stable · {changes["unresolved"]} unresolved</p>
<div class="grid">{"".join(cards)}
<article><div class="tag">Release gate</div><strong class="{tone}">{verdict}</strong>
Allowed regressions · {gate["max_regressions"]}<br>Allowed errors · 0</article></div>
<h2>Case comparison</h2><div class="table"><table><thead><tr>
<th>Ticket</th><th>Expected</th><th>Baseline</th><th>Candidate</th><th>Change</th>
</tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<footer>SHA-256 · Suite {report["suite_sha256"]}<br>
Baseline {report["prompt_sha256"]["baseline"]}<br>
Candidate {report["prompt_sha256"]["candidate"]}</footer></main></body></html>"""


def save(report: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, ensure_ascii=False, indent=2)
    html = render(report)
    (directory / "report.json").write_text(data + "\n", encoding="utf-8")
    (directory / "report.html").write_text(html, encoding="utf-8")
