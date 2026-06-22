"""
Minimal local web UI - Python standard library only (no FastAPI, no uvicorn, no new deps).

    python -m audit.webui          # then open http://127.0.0.1:8000

One small form (use case, volume, industry) runs the SAME pipeline as the CLI and shows
the generated report. Deliberately plain: no theme toggle, no streaming, no framework -
just enough to click through a demo.
"""
import html
import os
import secrets
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import config, run as runner

HOST, PORT = "127.0.0.1", 8000

# One-time form tokens. Each rendered form embeds a fresh token; a POST only runs an
# audit if it carries a token this server issued and has not consumed yet. This makes
# stale browser tabs and accidental re-submits harmless - they get a fresh form, not a run.
_valid_tokens = set()


def _new_token():
    t = secrets.token_hex(8)
    _valid_tokens.add(t)
    return t

_CSS = """
 body{font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:640px;margin:40px auto;
      padding:0 20px;color:#1a1a1a;line-height:1.5}
 h1{font-size:1.5em}
 label{display:block;margin:16px 0 4px;font-weight:600}
 input,select{width:100%;padding:8px;font-size:1em;box-sizing:border-box}
 button{margin-top:22px;padding:10px 20px;font-size:1em;cursor:pointer}
 .muted{color:#666;font-size:.9em}
 .models{display:grid;grid-template-columns:1fr 1fr;gap:6px 18px;margin-top:4px}
 .cb{font-weight:400;margin:0;display:flex;align-items:center;gap:8px}
 .cb input{width:auto}
 .err{background:#fff0f0;border:1px solid #f0b0b0;padding:14px;border-radius:4px;margin-top:18px}
 .bar{background:#f3f3f3;padding:10px 16px;border-bottom:1px solid #ccc;font-family:system-ui,Arial}
 a{color:#0645ad}
"""


def _page(body):
    n = len(config.CANDIDATE_MODELS)
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<title>LLM Task Auditor</title><style>" + _CSS + "</style></head><body>"
        "<h1>Enterprise LLM Task Auditor</h1>"
        f"<p class='muted'>Tests up to {n} open-weight models for valid, correct JSON on your task, "
        "then prices self-host vs cloud.</p>" + body + "</body></html>"
    )


def _model_checkboxes():
    rows = ["<div class='models'>"]
    for m in config.CANDIDATE_MODELS:
        rows.append(
            f"<label class='cb'><input type='checkbox' name='models' value='{m['key']}' checked> "
            f"{html.escape(m['name'])} <span class='muted'>({m['params_b']}B)</span></label>"
        )
    rows.append("</div>")
    return "".join(rows)


def _form(error=""):
    err_html = f"<div class='err'>{html.escape(error)}</div>" if error else ""
    return (
        # NOTE: the submit handler must NOT remove the <form> from the DOM (e.g. via
        # document.body.innerHTML) - doing so cancels the POST and nothing reaches the
        # server. Instead we overlay a fixed div, leaving the form in place to submit.
        "<form method='post' action='/run' "
        "onsubmit=\"this.querySelector('button').disabled=true;"
        "var o=document.createElement('div');"
        "o.style.cssText='position:fixed;inset:0;background:#fff;display:flex;"
        "align-items:center;justify-content:center;text-align:center;padding:24px;"
        "font-family:system-ui,Arial';"
        "o.innerHTML='<div><h1>Running the audit…</h1><p>Testing the models and pricing "
        "it out — about a minute. Please keep this tab open and do not refresh.</p></div>';"
        "document.body.appendChild(o);\">"
        f"<input type='hidden' name='token' value='{_new_token()}'>"
        "<label>Your AI use case</label>"
        "<input name='use_case' placeholder='Extract fields from supplier invoices' required>"
        "<label>Expected volume (queries/day)</label>"
        "<input name='volume' type='number' value='50000' min='1'>"
        "<label>Industry</label>"
        "<select name='industry'>"
        "<option value='general'>General</option>"
        "<option value='engineering'>Engineering</option>"
        "<option value='regulated'>Regulated (healthcare/finance) - forces local</option>"
        "</select>"
        "<label>Models to test</label>"
        + _model_checkboxes() +
        "<label>Custom model ids "
        "<span class='muted'>(optional, comma-separated OpenRouter ids)</span></label>"
        "<input name='custom_models' placeholder='mistralai/mistral-7b-instruct, deepseek/deepseek-chat'>"
        "<button type='submit'>Run audit</button>"
        "</form>" + err_html
    )


class Handler(BaseHTTPRequestHandler):
    def _send(self, body, status=200):
        data = body.encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (ConnectionError, OSError):
            # The browser closed the tab / navigated away / timed out during a long run.
            # The audit and its report file are unaffected - nothing to do here.
            pass

    def _redirect(self, location):
        try:
            self.send_response(303)  # See Other: the browser follows with a GET
            self.send_header("Location", location)
            self.send_header("Content-Length", "0")
            self.end_headers()
        except (ConnectionError, OSError):
            pass

    def _report_page(self):
        """Return the last generated report (a GET, so refreshing never re-runs anything)."""
        path = os.path.join(runner.RESULTS_DIR, "audit_report.html")
        if not os.path.exists(path):
            return _page("<p>No report yet. <a href='/'>Run an audit</a>.</p>")
        with open(path, encoding="utf-8") as f:
            report_html = f.read()
        bar = "<div class='bar'><a href='/'>&larr; Run another audit</a></div>"
        return bar + report_html

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(_page(_form()))
        elif self.path == "/report":
            self._send(self._report_page())
        else:
            self._send(_page("<p>Not found. <a href='/'>Back</a></p>"), status=404)

    def do_POST(self):
        if self.path != "/run":
            self._send(_page("<p>Not found. <a href='/'>Back</a></p>"), status=404)
            return

        length = int(self.headers.get("Content-Length", 0))
        fields = urllib.parse.parse_qs(self.rfile.read(length).decode("utf-8"))

        # Reject stale/duplicate submits: only a fresh, server-issued, unused token runs an
        # audit. A stale browser tab or an accidental re-submit lands here and just gets a
        # new form - it never silently launches a run in the terminal.
        token = fields.get("token", [""])[0]
        if token not in _valid_tokens:
            self._send(_page(_form(error="That form was stale or already submitted - nothing was run. "
                                         "Here is a fresh form; fill it in and click Run audit.")))
            return
        _valid_tokens.discard(token)  # one-time use

        use_case = fields.get("use_case", [""])[0].strip()
        industry = fields.get("industry", ["general"])[0]
        try:
            volume = int(fields.get("volume", ["50000"])[0])
        except ValueError:
            volume = 50000

        # Selected catalog keys (checkboxes) + any custom ids typed in the box.
        selection = list(fields.get("models", []))
        selection += [s for s in fields.get("custom_models", [""])[0].split(",") if s.strip()]
        models = config.resolve_models(selection)  # empty selection -> full catalog

        # 1) Run the audit. Only a genuine pipeline failure becomes an error page.
        try:
            runner.run(use_case, volume, industry, models=models)  # writes results/audit_report.html
        except Exception as exc:  # noqa: BLE001 - show the problem instead of a blank 500
            msg = str(exc)
            if "OPENROUTER_API_KEY" in msg:
                msg = ("OPENROUTER_API_KEY is not set. Easiest fix: create a file named .env in "
                       "the project folder containing  OPENROUTER_API_KEY=sk-or-...  then stop "
                       "the server (Ctrl+C) and start it again.")
            self._send(_page(_form(error=f"Audit failed: {msg}")), status=500)
            return

        # 2) Post/Redirect/Get: send the browser to GET /report instead of returning the
        #    report from this POST. That way refreshing the result page re-GETs the saved
        #    report - it never silently re-runs the audit.
        self._redirect("/report")

    def log_message(self, *_):  # keep the console quiet except for our own prints
        pass


def main():
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"LLM Task Auditor web UI running at  http://{HOST}:{PORT}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
        server.shutdown()


if __name__ == "__main__":
    main()
