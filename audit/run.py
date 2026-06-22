"""
Command-line entry point. Runs the four steps in order and writes a report.

Usage:
  python -m audit.run --use-case "Extract fields from invoices" --volume 50000 --industry regulated
  python -m audit.run --selftest      # offline: proves scoring/TCO/report work without any API calls

Industry values:
  general | engineering   -> recommendation follows the cost break-even
  regulated               -> recommendation is forced to LOCAL (documented compliance rule)
"""
import argparse
import os
import types

from . import config, evaluate, generate_tests, report, tco

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def run(use_case, volume, industry, models=None):
    regulated = (industry == "regulated")
    models = models or config.CANDIDATE_MODELS

    print("=" * 60)
    print("IA4 ENTERPRISE LLM TASK AUDIT")
    print("=" * 60)
    print(f"Use case : {use_case or '(built-in fallback task)'}")
    print(f"Volume   : {volume:,} queries/day   Industry: {industry}")

    print("\n[1/4] Generating task-specific test set ...")
    tests, source = generate_tests.generate_tests(use_case)
    print(f"      {len(tests)} tests ready (source: {source}).")

    print(f"\n[2/4] Evaluating {len(models)} candidate model(s) ...")
    eval_results = evaluate.evaluate_all(tests, models)

    # Winner = best model that actually ran (composite is not None).
    winner = next((r for r in eval_results if r.get("composite") is not None), None)
    if winner:
        print(f"\n      Winner: {config.model_label(winner['model'], winner.get('params_b'))} "
              f"(composite {winner['composite']})")
    else:
        print("\n      No model produced a usable result.")

    print("\n[3/4] Cost-of-ownership analysis ...")
    tco_result = tco.analyze(winner, volume, regulated) if winner else None
    if tco_result:
        print(f"      Recommendation: {tco_result['recommendation'].upper()} - {tco_result['reason']}")

    print("\n[4/4] Writing report ...")
    report.save_json(os.path.join(RESULTS_DIR, "eval_results.json"), eval_results)
    if tco_result:
        report.save_json(os.path.join(RESULTS_DIR, "tco_result.json"), tco_result)
    out = report.build_report(use_case, source, volume, regulated, eval_results, tco_result,
                              os.path.join(RESULTS_DIR, "audit_report.html"))
    print(f"      Report: {out}")
    print("\nDone.")
    return eval_results, tco_result


# --------------------------------------------------------------------------
# Offline self-test: feeds canned model outputs through the REAL scoring code
# so the pipeline (scoring -> TCO -> report) can be verified without any API.
# --------------------------------------------------------------------------
def _fake_client(canned):
    """A stand-in client whose .chat.completions.create returns canned text per model id."""
    def create(model, messages, **_):
        text = canned.get(model, "")
        msg = types.SimpleNamespace(content=text)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])
    completions = types.SimpleNamespace(create=create)
    return types.SimpleNamespace(chat=types.SimpleNamespace(completions=completions))


def selftest():
    print("SELFTEST (offline) - exercising scoring, TCO, and report with canned outputs.\n")
    tests = generate_tests.FALLBACK_TESTS
    # Fixed, catalog-independent stand-in models so this test stays valid as the
    # real catalog grows. Each name describes the canned answer it will receive.
    models = [
        {"id": "test/perfect",      "name": "Perfect",     "params_b": 7},
        {"id": "test/wrong-values", "name": "WrongValues", "params_b": 8},
        {"id": "test/broken-json",  "name": "BrokenJSON",  "params_b": 12},
        {"id": "test/missing-key",  "name": "MissingKey",  "params_b": 70},
    ]
    canned = {
        "test/perfect":      '{"invoice": "4421", "vendor": "CloudSoft", "amount": "$320"}',
        "test/wrong-values": '{"invoice": "9999", "vendor": "WrongCorp", "amount": "$1"}',
        "test/broken-json":  'Here you go: invoice 4421, vendor CloudSoft, amount $320',
        "test/missing-key":  '{"invoice": "4421", "vendor": "CloudSoft"}',
    }

    client = _fake_client(canned)
    # Use only the first (single-answer) test so canned outputs line up cleanly.
    results = evaluate.evaluate_all([tests[0]], models, client=client)

    print("\nRanked results:")
    for r in results:
        print(f"  {config.model_label(r['model'], r.get('params_b')):<22} "
              f"format {r['format_reliability']:>5}%  "
              f"content {r['content_correctness']:>5}%  composite {r['composite']}")

    # Sanity checks on the new, honest scoring.
    by_name = {r["model"]: r for r in results}
    assert by_name["Perfect"]["composite"] == 100.0, "perfect answer should score 100"
    assert by_name["BrokenJSON"]["format_reliability"] == 0.0, "broken JSON should fail format"
    assert by_name["MissingKey"]["format_reliability"] == 0.0, "missing key should fail format"
    # The key improvement over TF-IDF: valid JSON with WRONG values must score low.
    assert by_name["WrongValues"]["format_reliability"] == 100.0, "valid JSON should pass format"
    assert by_name["WrongValues"]["composite"] < 50, "wrong values should sink the composite"
    assert results[0]["model"] == "Perfect", "perfect model should rank first"

    winner = results[0]
    tco_result = tco.analyze(winner, 50000, regulated=True)
    assert tco_result["recommendation"] == "local", "regulated must force local"
    print(f"\nTCO (regulated): {tco_result['recommendation'].upper()} - {tco_result['reason']}")

    out = report.build_report("Invoice extraction (selftest)", "fallback", 50000, True,
                              results, tco_result,
                              os.path.join(RESULTS_DIR, "selftest_report.html"))
    print(f"Report written: {out}")
    print("\nSELFTEST PASSED - all assertions held, report generated offline.")


def check_key():
    """Report whether the API key is found (and from where), and whether OpenRouter accepts it."""
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        print("API key: NOT FOUND.")
        print("  Fix: put your key in a file named .env in the project folder:")
        print("       OPENROUTER_API_KEY=sk-or-...")
        print("  (looked for .env / .env.txt in this folder and the project root)")
        return
    masked = f"{key[:6]}...{key[-4:]}" if len(key) > 12 else "(too short)"
    print(f"API key: FOUND  [{masked}]   source: {config.KEY_SOURCE}")
    try:
        import requests
        r = requests.get(config.BASE_URL + "/key",
                         headers={"Authorization": f"Bearer {key}"}, timeout=10)
        if r.status_code == 200:
            print("OpenRouter auth: OK (200) - the key works. You're ready to run an audit.")
        elif r.status_code == 401:
            print("OpenRouter auth: REJECTED (401) - the key is invalid or revoked. "
                  "Generate a fresh one at https://openrouter.ai/keys and update your .env.")
        else:
            print(f"OpenRouter auth: unexpected HTTP {r.status_code}.")
    except Exception as exc:  # noqa: BLE001
        print(f"OpenRouter auth: could not reach OpenRouter ({exc}).")


def _catalog_help():
    keys = ", ".join(m["key"] for m in config.CANDIDATE_MODELS)
    return (f"Comma-separated models to test: catalog keys ({keys}) and/or any OpenRouter id "
            "(e.g. mistralai/mistral-7b-instruct). Default: the whole catalog.")


def main():
    parser = argparse.ArgumentParser(description="IA4 Enterprise LLM Task Auditor")
    parser.add_argument("--use-case", default="", help="The task to evaluate models on")
    parser.add_argument("--volume", type=int, default=50000, help="Queries per day at scale")
    parser.add_argument("--industry", default="general",
                        choices=["general", "engineering", "regulated"],
                        help="'regulated' forces a local-deployment recommendation")
    parser.add_argument("--models", default="", help=_catalog_help())
    parser.add_argument("--list-models", action="store_true",
                        help="List open-weight models available on OpenRouter, then exit")
    parser.add_argument("--check", action="store_true",
                        help="Check that the API key is found and valid, then exit")
    parser.add_argument("--selftest", action="store_true",
                        help="Run an offline self-test (no API calls)")
    args = parser.parse_args()

    if args.check:
        check_key()
        return

    if args.list_models:
        for m in config.list_available():
            print(f"{m['id']:<50} {m['name']}")
        return

    if args.selftest:
        selftest()
        return

    models = config.resolve_models(args.models.split(",")) if args.models else None
    run(args.use_case, args.volume, args.industry, models=models)


if __name__ == "__main__":
    main()
