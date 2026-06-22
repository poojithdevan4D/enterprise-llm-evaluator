# Enterprise LLM Evaluator

**A task-specific framework for evaluating open-weight LLMs on structured JSON extraction — and deciding whether to self-host or use a cloud API.**

Public benchmarks (MMLU, HELM) measure a model's *general* ability. They don't answer the question a company actually has: **can this model do *my* task, reliably, in valid JSON — and is it cheaper to self-host or call a cloud API?** This tool answers exactly that.

> Originally built as an MSc Artificial Intelligence & Data Science capstone project.

---

## What it does

A four-stage pipeline:

1. **Generate tests** — a capable meta-model writes realistic, task-specific prompts, each with a correct ground-truth JSON answer (falls back to a built-in task if offline).
2. **Evaluate** — every candidate model is scored on two axes (below).
3. **Cost of ownership** — an approximate self-host-vs-cloud break-even for the winning model.
4. **Report** — a plain, printable HTML report with the ranking and recommendation.

### How models are scored

- **Format reliability** — did the output parse as valid JSON containing every required key? (objective, binary)
- **Content correctness** — for valid outputs, the per-field **token-level F1** of the values against the ground truth. F1 is the standard metric for extractive QA (SQuAD; Rajpurkar et al., 2016): word overlap balancing precision and recall, order-independent, with principled partial credit.
- **Composite** = the model's overall field-level accuracy across all tests, where any output that isn't valid JSON counts as zero. (Equivalently, format reliability × content correctness.)

---

## Screenshots

**Command-line run**

![CLI run](screenshots/cli_run.png)

**Web interface**

![Web form](screenshots/web_form.png)

**Generated report**

![Report](screenshots/report.png)

---

## Quick start

```bash
pip install -r requirements.txt
```

Provide an [OpenRouter](https://openrouter.ai/keys) API key in a `.env` file (see `.env.example`):

```
OPENROUTER_API_KEY=sk-or-...
```

Run it:

```bash
# Full audit on your task:
python -m audit.run --use-case "Extract fields from supplier invoices" --volume 50000 --industry general

# Regulated data (forces a local-deployment recommendation):
python -m audit.run --use-case "Extract diagnoses from clinical notes" --industry regulated

# Test specific models, or any OpenRouter id:
python -m audit.run --use-case "..." --models qwen7,llama70,mistralai/mistral-7b-instruct

# Minimal local web UI:
python -m audit.webui            # http://127.0.0.1:8000

# Offline self-test (no API key needed):
python -m audit.run --selftest

# Check your key / discover available models:
python -m audit.run --check
python -m audit.run --list-models
```

Outputs are written to `results/`.

---

## Example results

A live run on a supplier-invoice extraction task across eight open-weight models:

| Rank | Model | Size | Format | Content (F1) | Composite |
|-----:|-------|------|-------:|-------------:|----------:|
| 1 | Gemma 3 12B | 12B | 100% | 100% | **100.0** |
| 2 | Gemma 3 27B | 27B | 100% | 100% | 100.0 |
| 3 | Qwen 2.5 7B | 7B | 100% | 99.3% | 99.3 |
| 4 | Qwen 2.5 72B | 72B | 100% | 98.8% | 98.8 |
| 5 | Llama 3.1 70B | 70B | 100% | 85.4% | 85.4 |
| 6 | Mistral Nemo | 12B | 100% | 84.8% | 84.8 |
| 7 | Llama 3.3 70B | 70B | 100% | 79.8% | 79.8 |
| 8 | Llama 3.1 8B | 8B | **33.3%** | 100% | 33.3 |

Two findings a leaderboard can't give you:

- **A 12B model matched the 70B flagships** — bigger bought nothing for this task.
- **Llama 3.1 8B was accurate but unreliable** — valid JSON only 1 of 3 times. Format reliability is a distinct, necessary axis that accuracy-only benchmarks miss.

---

## Project structure

```
audit/        the pipeline (config, generate_tests, evaluate, tco, report, run, webui)
data/         model catalogue + built-in evaluation dataset
results/      example evaluation output (scores, report, self-test)
screenshots/  figures used above
docs/         technical documentation (PDF)
```

Only two runtime dependencies: an OpenAI-compatible client and an HTTP library. The web UI uses the Python standard library only.

---

## Limitations

- Models are evaluated through a cloud API as a stand-in for the same open weights self-hosted; this measures model quality, not local inference latency or quantization loss.
- A small generated test set is a focused probe, not a statistically powered benchmark.
- Token-level F1 is a lexical (word-overlap) measure, not deep semantic similarity.
- The cost analysis is an approximate, directional break-even based on stated assumptions.

---

## License

MIT — see [LICENSE](LICENSE).

## Author

**Poojith Devan** — MSc Artificial Intelligence & Data Science.
