# Data and Model Artifacts

This project is an **evaluation framework**, not a model-training project, so it does not
produce trained model weight files (e.g. `.pkl`, `.h5`, `.gguf`). The artifacts below are the
equivalent saved assets that define and drive the evaluation:

- **`model_catalog.json`** — the catalogue of open-weight candidate models that are evaluated
  (id, display name, parameter size). These are the "models under test". They are evaluated
  through the OpenRouter API as a stand-in for the same open weights run locally.
- **`test_dataset.json`** — the built-in evaluation dataset: task prompts, the required JSON
  keys, and the correct ground-truth answers used to score the models. (At run time the tool
  can also generate a task-specific dataset with a meta-model; the run reported in
  `results/` used such a generated set, and the per-test outcomes are saved in
  `results/eval_results.json`.)

See `results/` for the scored outputs of an actual evaluation run.
