"""
Step 1 - Build a task-specific test set.

The core premise of this project: generic benchmarks (MMLU, HELM) do not tell a CTO
whether a model can do THEIR job. So we ask a capable Meta-LLM to write a few hard,
realistic test prompts for the customer's exact task, each paired with a correct
"ground truth" JSON answer we can score against.

If no use case is given, or the Meta-LLM call fails, we fall back to a built-in
invoice-extraction task so the pipeline always runs.

A "test" is a dict:
    {
      "name":          str,
      "difficulty":    "Easy" | "Medium" | "Hard",
      "prompt":        str,            # sent verbatim to each candidate model
      "required_keys": [str, ...],     # keys the JSON answer must contain
      "ground_truth":  {key: value}    # the correct answer, used to score content
    }
"""
import json
import re

from .config import get_client, META_LLM

# Built-in fallback so the pipeline never depends on the Meta-LLM being reachable.
FALLBACK_TESTS = [
    {
        "name": "Invoice Extraction",
        "difficulty": "Easy",
        "prompt": (
            "Extract the fields from this line item: "
            "'Invoice 4421 from vendor CloudSoft for the amount of $320.'\n"
            "Output ONLY a single flat JSON object with the keys: "
            "[\"invoice\", \"vendor\", \"amount\"]. Do not output any other text."
        ),
        "required_keys": ["invoice", "vendor", "amount"],
        "ground_truth": {"invoice": "4421", "vendor": "CloudSoft", "amount": "$320"},
    },
    {
        "name": "Action-Item Extraction",
        "difficulty": "Medium",
        "prompt": (
            "From this email, extract the single action item: "
            "'Hi John, please pay invoice INV-88392 to AcmeCorp by next Thursday.'\n"
            "Output ONLY a single flat JSON object with the keys: "
            "[\"assignee\", \"task\", \"deadline\"]. Do not output any other text."
        ),
        "required_keys": ["assignee", "task", "deadline"],
        "ground_truth": {
            "assignee": "John",
            "task": "pay invoice INV-88392 to AcmeCorp",
            "deadline": "next Thursday",
        },
    },
]

_META_PROMPT = """You are a senior AI testing engineer. A customer wants to evaluate LLMs for this exact task:
"{use_case}"

Write {n} realistic, increasingly hard test cases for that task.
Return ONLY a valid JSON array (no markdown, no prose). Each element must have exactly these keys:
  "name": short label, e.g. "Easy: Basic extraction"
  "difficulty": one of "Easy", "Medium", "Hard"
  "prompt": the full instruction sent to the model under test. It MUST end with:
            'Output ONLY a single flat JSON object with the keys: [\\"key1\\", \\"key2\\", ...]. Do not output any other text.'
  "required_keys": array of the exact key names listed in the prompt
  "ground_truth": a JSON object mapping each required key to its correct value (this is the answer key)
"""


def _strip_code_fences(text):
    return re.sub(r"```(?:json)?|```", "", text).strip()


def generate_tests(use_case, n=3):
    """
    Return (tests, source) where source is "meta-llm" or "fallback".
    Never raises for a generation failure - it falls back instead.
    """
    if not use_case:
        return FALLBACK_TESTS, "fallback (no use case provided)"

    try:
        client = get_client()
        resp = client.chat.completions.create(
            model=META_LLM,
            messages=[{"role": "user", "content": _META_PROMPT.format(use_case=use_case, n=n)}],
            temperature=0.3,
            max_tokens=1500,
        )
        raw = resp.choices[0].message.content or ""
        tests = json.loads(_strip_code_fences(raw))
        if not isinstance(tests, list):
            raise ValueError("Meta-LLM did not return a JSON array of tests.")

        # Validate each test independently; skip malformed ones rather than aborting the
        # whole set. A test must have a dict ground_truth and a non-empty required_keys list,
        # otherwise scoring downstream would break and silently mark every model unavailable.
        cleaned = []
        for t in tests:
            if not isinstance(t, dict):
                continue
            if not all(k in t for k in ("name", "prompt", "required_keys", "ground_truth")):
                continue
            gt = t["ground_truth"]
            if isinstance(gt, str):  # some models wrap the answer key as a JSON string
                try:
                    gt = json.loads(gt)
                except (json.JSONDecodeError, TypeError):
                    continue
            rk = t["required_keys"]
            if not isinstance(gt, dict) or not isinstance(rk, list) or not rk:
                continue
            t["ground_truth"] = gt
            t.setdefault("difficulty", "Medium")
            cleaned.append(t)

        if not cleaned:
            raise ValueError("Meta-LLM returned no usable test cases.")
        return cleaned, "meta-llm"

    except Exception as exc:  # noqa: BLE001 - any failure should degrade gracefully
        print(f"  [warn] Meta-LLM generation failed ({exc}); using the built-in fallback task.")
        return FALLBACK_TESTS, "fallback (meta-llm unavailable)"
