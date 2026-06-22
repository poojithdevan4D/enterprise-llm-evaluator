"""
Step 4 - A plain, printable report.

No JavaScript, no theme toggle, no web server. Just a static HTML file with a simple
table you can open in any browser or print to PDF. It states exactly what was measured
and how, so the numbers are defensible.
"""
import html
import json
import os

from .config import size_str

_CSS = """
body { font-family: Georgia, 'Times New Roman', serif; color: #1a1a1a; line-height: 1.5;
       max-width: 760px; margin: 40px auto; padding: 0 24px; }
h1 { font-size: 1.7em; border-bottom: 2px solid #1a1a1a; padding-bottom: 8px; }
h2 { font-size: 1.2em; margin-top: 32px; border-bottom: 1px solid #bbb; padding-bottom: 4px; }
h3 { font-size: 1.05em; margin-top: 24px; }
table { border-collapse: collapse; width: 100%; margin: 14px 0; font-size: 0.95em; }
th, td { border: 1px solid #ccc; padding: 7px 10px; text-align: left; }
th { background: #f0f0f0; }
.win { font-weight: bold; }
.muted { color: #666; font-size: 0.9em; }
.rec { background: #f6f6f6; border-left: 4px solid #1a1a1a; padding: 12px 16px; margin: 16px 0; }
"""


def _esc(x):
    return html.escape(str(x))


def build_report(use_case, source, daily_volume, regulated, eval_results, tco, out_path):
    """Write the HTML report and return its path."""
    winner = next((r for r in eval_results if r.get("composite") is not None), None)

    def _cell(value):
        return "&mdash;" if value is None else f"{value}%"

    rows = ""
    for i, r in enumerate(eval_results):
        unavailable = r.get("composite") is None
        cls = ' class="win"' if r is winner else ""
        composite = "unavailable" if unavailable else r["composite"]
        rows += (
            f"<tr{cls}><td>{i+1}</td><td>{_esc(r['model'])}</td>"
            f"<td>{_esc(size_str(r.get('params_b')))}</td>"
            f"<td>{_cell(r['format_reliability'])}</td>"
            f"<td>{_cell(r['content_correctness'])}</td>"
            f"<td>{_esc(composite)}</td></tr>"
        )

    deploy = tco["recommendation"].upper() if tco else "N/A"
    reg_text = "regulated (e.g. healthcare/finance)" if regulated else "standard"

    tco_block = ""
    if tco:
        be = f"~{tco['breakeven_daily_queries']:,} queries/day" if tco["breakeven_daily_queries"] else "beyond tested range"
        tco_block = f"""
  <h2>3. Cost of Ownership (approximate)</h2>
  <p class="muted">Ballpark figures only &mdash; these rest on estimated assumptions (below), so
     they are rounded and meant as a directional guide, not exact accounting.</p>
  <table>
    <tr><th>Item</th><th>Approx. value</th></tr>
    <tr><td>Winning model</td><td>{_esc(tco['model'])} ({_esc(size_str(tco.get('params_b')))})</td></tr>
    <tr><td>Local hardware tier</td><td>{_esc(tco['hardware'])}</td></tr>
    <tr><td>Local cost (amortised)</td><td>~${tco['local_monthly_cost']:,}/month</td></tr>
    <tr><td>Cloud cost at ~{tco['daily_volume']:,}/day</td><td>~${tco['cloud_monthly_cost']:,}/month</td></tr>
    <tr><td>Break-even (rough)</td><td>{be}</td></tr>
    <tr><td>Pricing source</td><td>{_esc(tco['pricing_source'])}</td></tr>
  </table>
  <div class="rec">
    <strong>Recommended deployment: {_esc(deploy)}</strong><br>
    {_esc(tco['reason'])}
  </div>
  <p class="muted">Assumptions: electricity ${tco['assumptions']['electricity_per_kwh']}/kWh &middot;
     GPU amortised over {tco['assumptions']['depreciation_months']} months &middot;
     {tco['assumptions']['avg_input_tokens']} input + {tco['assumptions']['avg_output_tokens']} output
     tokens/query &middot; {tco['assumptions']['days_per_month']}-day month.</p>"""

    # Per-test breakdown for the winner - shows the actual tests and how it did on each.
    def _pct(score):
        return "&mdash;" if score is None else f"{round(score * 100)}%"

    per_test_block = ""
    if winner and winner.get("tests"):
        trows = ""
        for t in winner["tests"]:
            valid = "yes" if t.get("valid_json") else "no"
            trows += (f"<tr><td>{_esc(t.get('test', ''))}</td>"
                      f"<td>{_esc(t.get('difficulty', ''))}</td>"
                      f"<td>{valid}</td>"
                      f"<td>{_pct(t.get('content_score'))}</td></tr>")
        per_test_block = f"""
  <h3>Winner's per-test results &mdash; {_esc(winner['model'])}</h3>
  <table>
    <tr><th>Test</th><th>Difficulty</th><th>Valid JSON</th><th>Content (token-F1)</th></tr>
    {trows}
  </table>"""

    body = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>LLM Task Audit - {_esc(use_case or 'Built-in task')}</title>
<style>{_CSS}</style></head>
<body>
  <h1>Enterprise LLM Task Audit</h1>
  <p class="muted">Task: <strong>{_esc(use_case or 'Built-in fallback task')}</strong> &middot;
     Test set: {_esc(source)} &middot; Data profile: {_esc(reg_text)} &middot;
     Volume: {daily_volume:,} queries/day</p>

  <h2>1. What was measured</h2>
  <p>Each model was given the same task-specific prompts and scored on two axes:</p>
  <ul>
    <li><strong>Format reliability</strong> &mdash; share of answers that were valid JSON
        containing every required key.</li>
    <li><strong>Content correctness</strong> &mdash; for the valid answers, the average
        per-field <em>token-level F1</em> of the extracted values against a known-correct
        ground truth. F1 is the standard metric for extractive question answering (SQuAD):
        the word overlap between the answer and the reference, balancing precision and recall.</li>
  </ul>
  <p>The <strong>composite</strong> is the model's overall field-level accuracy across all tests,
     where any output that is not valid JSON with the required keys counts as zero
     (equivalently, format reliability &times; content correctness).</p>

  <h2>2. Results</h2>
  <table>
    <tr><th>Rank</th><th>Model</th><th>Size</th><th>Format reliability</th>
        <th>Content correctness</th><th>Composite</th></tr>
    {rows or '<tr><td colspan="6">No results.</td></tr>'}
  </table>
  {f'<p class="win">Winner: {_esc(winner["model"])} ({_esc(size_str(winner.get("params_b")))}) (composite {winner["composite"]}).</p>' if winner else ''}
{per_test_block}
{tco_block}

  <p class="muted">Generated by the IA4 LLM Task Auditor. Open-weight models were evaluated
     via the OpenRouter API as a stand-in for the same weights self-hosted locally.</p>
</body></html>"""

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(body)
    return out_path


def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return path
