"""
Step 2 - Score each candidate model on two axes, then combine them into one number.

  Format reliability  : did the model return valid JSON containing every required key?
                        A pure structural pass/fail - the thing enterprises care about first.

  Content correctness : GIVEN valid JSON, how close are the field VALUES to the ground truth?
                        Measured per field with token-level F1 - the standard metric for
                        extractive question answering (SQuAD; Rajpurkar et al., 2016). F1 is the
                        balance of precision (of the words the model returned, how many are
                        correct?) and recall (of the words it should have returned, how many did
                        it include?). It gives principled partial credit and ignores word order.
                        Values are normalised (lowercase; punctuation and articles removed)
                        before comparison.

Composite score = the model's field-level accuracy across ALL tests, where any output that is
not valid JSON with the required keys counts as zero. We compute it directly as the mean
per-test score, so its meaning is explicit: "what fraction of the field values did the model get
right overall?" (This equals format_reliability x content_correctness, because content
correctness is conditioned on validity - the two are just a breakdown of the same quantity.)
"""
import json
import re
import time
from collections import Counter

from .config import get_client, model_label


def extract_json(text):
    """Pull the first JSON object/array out of a model response. Returns the parsed
    object, or None if nothing parses."""
    if not text:
        return None
    clean = re.sub(r"```(?:json)?|```", "", text).strip()
    starts = [i for i in (clean.find("{"), clean.find("[")) if i != -1]
    ends = [i for i in (clean.rfind("}"), clean.rfind("]")) if i != -1]
    if starts and ends:
        clean = clean[min(starts): max(ends) + 1]
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        return None


_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = re.compile(r"[^\w\s]")
_WS = re.compile(r"\s+")


def _to_text(value):
    """Render any field value as a string (dicts/lists become canonical JSON)."""
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    return str(value)


def _tokens(value):
    """SQuAD-style normalisation: lowercase, drop articles + punctuation, split on whitespace."""
    s = _to_text(value).lower()
    s = _ARTICLES.sub(" ", s)
    s = _PUNCT.sub(" ", s)
    return _WS.sub(" ", s).strip().split()


def field_f1(predicted, expected):
    """Token-level F1 between a predicted and an expected field value (the SQuAD metric).
    Returns a value in [0, 1]: 1.0 = the same words, 0.0 = no word overlap."""
    pred, gold = _tokens(predicted), _tokens(expected)
    if not pred and not gold:        # both empty -> trivially equal
        return 1.0
    if not pred or not gold:         # one side empty -> no overlap possible
        return 0.0
    overlap = sum((Counter(pred) & Counter(gold)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def score_response(text, required_keys, ground_truth):
    """
    Score one model response against one test.
    Returns: {valid_json, missing_keys, content_score, detail}
      - valid_json   : True if it parsed AND every required key is present
      - content_score: mean per-field similarity in [0,1], or None if not valid_json
    """
    parsed = extract_json(text)
    if parsed is None:
        return {"valid_json": False, "missing_keys": list(required_keys),
                "content_score": None, "detail": "did not parse as JSON"}

    # We asked for a flat object; if a list slipped through, take its first object.
    if isinstance(parsed, list):
        parsed = next((x for x in parsed if isinstance(x, dict)), {})

    missing = [k for k in required_keys if k not in parsed]
    if missing:
        return {"valid_json": False, "missing_keys": missing,
                "content_score": None, "detail": f"missing keys: {missing}"}

    gt = ground_truth if isinstance(ground_truth, dict) else {}
    sims = {k: round(field_f1(parsed.get(k), gt.get(k, "")), 3) for k in required_keys}
    content = sum(sims.values()) / len(sims) if sims else 0.0
    return {"valid_json": True, "missing_keys": [],
            "content_score": content, "detail": sims}


def evaluate_model(client, model, tests, max_tokens=800):
    """Run every test through one model and aggregate its two axis scores."""
    per_test = []
    valid_flags = []
    valid_content_scores = []
    per_test_scores = []  # field accuracy per test, with invalid outputs scored 0
    errors = 0

    for t in tests:
        api_error = None
        try:
            start = time.time()
            resp = client.chat.completions.create(
                model=model["id"],
                messages=[{"role": "user", "content": t["prompt"]}],
                temperature=0.0,
                max_tokens=max_tokens,
            )
            elapsed = time.time() - start
            text = (resp.choices[0].message.content or "").strip()
            result = score_response(text, t["required_keys"], t.get("ground_truth", {}))
        except Exception as exc:  # noqa: BLE001 - transport/availability error, NOT a task failure
            elapsed = 0.0
            api_error = str(exc)
            result = {"valid_json": False, "missing_keys": list(t["required_keys"]),
                      "content_score": None, "detail": f"API error: {exc}"}

        # An API/availability error means we never measured the model on this test.
        # Exclude it from the score denominators instead of counting it as a failure,
        # so an unreachable model is reported as "unavailable", not "scored 0".
        if api_error is not None:
            errors += 1
            per_test.append({"test": t["name"], "difficulty": t.get("difficulty", ""),
                             "valid_json": False, "content_score": None,
                             "detail": result["detail"], "seconds": round(elapsed, 2),
                             "api_error": True})
            continue

        valid_flags.append(result["valid_json"])
        if result["valid_json"]:
            valid_content_scores.append(result["content_score"])
            per_test_scores.append(result["content_score"])
        else:
            per_test_scores.append(0.0)  # malformed output = zero field accuracy for this test
        per_test.append({"test": t["name"], "difficulty": t.get("difficulty", ""),
                         "valid_json": result["valid_json"],
                         "content_score": result["content_score"],
                         "detail": result["detail"], "seconds": round(elapsed, 2)})

    attempted = len(valid_flags)  # tests that actually ran (errors were skipped)
    if attempted == 0:
        # Every call failed (e.g. the model id is retired/unavailable). Report as
        # unavailable rather than inventing a score of 0.
        return {
            "model": model["name"],
            "model_id": model["id"],
            "params_b": model.get("params_b"),
            "status": "unavailable",
            "format_reliability": None,
            "content_correctness": None,
            "composite": None,
            "errors": errors,
            "tests": per_test,
        }

    format_reliability = 100.0 * sum(valid_flags) / attempted
    content_correctness = (100.0 * sum(valid_content_scores) / len(valid_content_scores)
                           if valid_content_scores else 0.0)
    # Composite = overall field accuracy across all tests, invalid outputs counting as 0.
    # Computed directly (mean per-test score) for transparency; equals format x content.
    composite = round(100.0 * sum(per_test_scores) / attempted, 1)

    return {
        "model": model["name"],
        "model_id": model["id"],
        "params_b": model.get("params_b"),
        "status": "ok",
        "format_reliability": round(format_reliability, 1),
        "content_correctness": round(content_correctness, 1),
        "composite": composite,
        "errors": errors,
        "tests": per_test,
    }


def evaluate_all(tests, models, client=None):
    """Evaluate every model. Returns a list ranked by composite score (best first)."""
    client = client or get_client()
    results = []
    for m in models:
        print(f"  - evaluating {model_label(m['name'], m.get('params_b'))} ...", end=" ", flush=True)
        r = evaluate_model(client, m, tests)
        if r["composite"] is None:
            print(f"UNAVAILABLE ({r['errors']} API errors) - excluded from ranking")
        else:
            print(f"format {r['format_reliability']}% | content {r['content_correctness']}% "
                  f"| composite {r['composite']}")
        results.append(r)
    # Rank by composite; unavailable models (None) sort to the bottom.
    results.sort(key=lambda r: (r["composite"] is not None, r["composite"] or 0), reverse=True)
    return results
