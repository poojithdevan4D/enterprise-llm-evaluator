"""
Step 3 - Total Cost of Ownership: self-host vs cloud API.

For the winning model we answer a DIRECTIONAL question: at roughly this query volume, is it
cheaper to amortise a local GPU or to keep paying per-token cloud API costs? The output is a
ballpark - the underlying assumptions (electricity, hardware price, tokens per query) are
estimates, so we round to a couple of significant figures rather than quoting false precision.

Cloud pricing is fetched live from OpenRouter (it changes often); a conservative fallback table
is used if the fetch fails.

Compliance override (an intentional, documented business rule):
  If the data is "regulated" (e.g. healthcare/finance), we recommend LOCAL regardless of cost.
  Sending regulated records to a third-party API is a data-residency risk that cost savings do
  not justify. This is a policy decision, stated plainly, not hidden math.
"""
import math

import requests

from .config import get_api_key


def _round_sig(n, sig=2):
    """Round to `sig` significant figures so we present a ballpark, not false precision."""
    if not n:
        return n
    digits = sig - 1 - math.floor(math.log10(abs(n)))
    factor = 10 ** digits
    return int(round(n * factor) / factor) if digits <= 0 else round(n, digits)

# --- assumptions, all in one place so they are easy to audit ---
ELECTRICITY_PER_KWH = 0.12      # USD
DEPRECIATION_MONTHS = 36
AVG_INPUT_TOKENS = 150
AVG_OUTPUT_TOKENS = 100
DAYS_PER_MONTH = 30
HOURS_PER_MONTH = DAYS_PER_MONTH * 24   # 720 - same month basis as the cloud cost

# Local hardware tiers, chosen by model size (params in billions).
HARDWARE_TIERS = [
    {"max_params_b": 4,   "name": "RTX 3050 8GB",   "gpu_cost": 300,   "watts": 130},
    {"max_params_b": 13,  "name": "RTX 4090 24GB",  "gpu_cost": 1700,  "watts": 450},
    {"max_params_b": 34,  "name": "RTX A6000 48GB", "gpu_cost": 4500,  "watts": 300},
    {"max_params_b": 999, "name": "2x A100 80GB",   "gpu_cost": 30000, "watts": 700},
]

# Conservative fallback cloud prices (USD per million tokens), used ONLY if the live
# fetch fails. Kept roughly in step with the model catalog in config.py.
FALLBACK_PRICING = {
    "qwen/qwen-2.5-7b-instruct":         {"prompt": 0.20, "completion": 0.20},
    "qwen/qwen-2.5-72b-instruct":        {"prompt": 0.90, "completion": 0.90},
    "meta-llama/llama-3.1-8b-instruct":  {"prompt": 0.20, "completion": 0.20},
    "meta-llama/llama-3.1-70b-instruct": {"prompt": 0.90, "completion": 0.90},
    "meta-llama/llama-3.3-70b-instruct": {"prompt": 0.90, "completion": 0.90},
    "mistralai/mistral-nemo":            {"prompt": 0.30, "completion": 0.30},
    "google/gemma-3-12b-it":             {"prompt": 0.30, "completion": 0.30},
    "google/gemma-3-27b-it":             {"prompt": 0.40, "completion": 0.40},
}
_DEFAULT_PRICE = {"prompt": 0.50, "completion": 0.50}


def hardware_for(params_b):
    """Pick the smallest hardware tier that can host a model of this size."""
    for tier in HARDWARE_TIERS:
        if (params_b or 0) <= tier["max_params_b"]:
            return tier
    return HARDWARE_TIERS[-1]


def fetch_live_pricing():
    """Return {model_id: {prompt, completion}} in USD per million tokens, or None on failure."""
    try:
        resp = requests.get(
            "https://openrouter.ai/api/v1/models",
            headers={"Authorization": f"Bearer {get_api_key()}"},
            timeout=10,
        )
        if resp.status_code != 200:
            return None
        pricing = {}
        for m in resp.json().get("data", []):
            p = m.get("pricing", {})
            try:
                prompt = float(p.get("prompt", 0)) * 1_000_000
                completion = float(p.get("completion", 0)) * 1_000_000
            except (TypeError, ValueError):
                continue
            if prompt or completion:
                pricing[m.get("id", "")] = {"prompt": round(prompt, 4),
                                            "completion": round(completion, 4)}
        return pricing or None
    except Exception:  # noqa: BLE001 - any network failure -> use fallback
        return None


def price_for(model_id, live):
    base = model_id.split(":")[0]
    if live and model_id in live:
        return live[model_id]
    if live and base in live:
        return live[base]
    return FALLBACK_PRICING.get(model_id, FALLBACK_PRICING.get(base, _DEFAULT_PRICE))


def local_monthly_cost(tier):
    """Amortised GPU depreciation + electricity for one month."""
    depreciation = tier["gpu_cost"] / DEPRECIATION_MONTHS
    electricity = (tier["watts"] / 1000) * HOURS_PER_MONTH * ELECTRICITY_PER_KWH
    return round(depreciation + electricity, 2)


def cloud_monthly_cost(price, queries_per_day):
    """Per-token cloud cost for a month at the given daily volume."""
    in_cost = (queries_per_day * AVG_INPUT_TOKENS * DAYS_PER_MONTH / 1_000_000) * price["prompt"]
    out_cost = (queries_per_day * AVG_OUTPUT_TOKENS * DAYS_PER_MONTH / 1_000_000) * price["completion"]
    return round(in_cost + out_cost, 2)


def find_breakeven(price, tier):
    """Smallest daily volume at which cloud cost >= local cost. None if never within range."""
    local = local_monthly_cost(tier)
    for q in range(100, 2_000_001, 100):
        if cloud_monthly_cost(price, q) >= local:
            return q
    return None


def analyze(model, daily_volume, regulated):
    """
    Produce the TCO analysis + deployment recommendation for one (winning) model.
    `regulated` triggers the documented local-mandatory compliance override.
    """
    live = fetch_live_pricing()
    price = price_for(model["model_id"], live)
    tier = hardware_for(model.get("params_b"))

    local = local_monthly_cost(tier)
    cloud = cloud_monthly_cost(price, daily_volume)
    breakeven = find_breakeven(price, tier)

    # Round everything to a ballpark - these rest on estimated assumptions, so exact
    # figures would imply a precision we do not have.
    local_approx = _round_sig(local)
    cloud_approx = _round_sig(cloud)
    breakeven_approx = _round_sig(breakeven) if breakeven else None
    be_text = f"~{breakeven_approx:,}" if breakeven_approx else "more than ~2,000,000"

    cost_favours_local = breakeven is not None and daily_volume >= breakeven

    if regulated:
        recommendation = "local"
        reason = ("Regulated data: self-host to keep records in-house "
                  "(roughly cost-effective here too)." if cost_favours_local
                  else "Regulated data: self-host to keep records in-house, "
                       "even though cloud looks cheaper at this volume.")
    elif cost_favours_local:
        recommendation = "local"
        reason = (f"At ~{daily_volume:,} queries/day you are above the rough break-even "
                  f"of {be_text}/day, so self-hosting is roughly cheaper.")
    else:
        recommendation = "cloud"
        reason = (f"At ~{daily_volume:,} queries/day you are below the rough break-even "
                  f"of {be_text}/day, so cloud is roughly cheaper.")

    return {
        "model": model["model"],
        "params_b": model.get("params_b"),
        "daily_volume": daily_volume,
        "hardware": tier["name"],
        "local_monthly_cost": local_approx,
        "cloud_monthly_cost": cloud_approx,
        "breakeven_daily_queries": breakeven_approx,
        "pricing_source": "live" if live else "fallback",
        "price_per_million_input": price["prompt"],
        "regulated": regulated,
        "recommendation": recommendation,
        "reason": reason,
        "assumptions": {
            "electricity_per_kwh": ELECTRICITY_PER_KWH,
            "depreciation_months": DEPRECIATION_MONTHS,
            "avg_input_tokens": AVG_INPUT_TOKENS,
            "avg_output_tokens": AVG_OUTPUT_TOKENS,
            "days_per_month": DAYS_PER_MONTH,
        },
    }
