[Русская версия](README.ru.md) · [MIT](LICENSE) · [CI](https://github.com/DokPlay/prompt-regression-lab/actions)

# Prompt Regression Lab

![Prompt Regression Lab](docs/cover.png)

Compare two system prompts for technical ticket classification. See exactly which tickets changed from correct to incorrect, even when overall accuracy stays flat. The CLI writes a standalone HTML comparison and a machine-readable JSON report.

## Local model run

**Qwen2.5-3B-Instruct · Q4_K_M · llama.cpp** · [HTML](docs/report.html) · [View recorded output](docs/live.json)

Both prompts scored 3/4. The candidate fixed the filter-reset case but failed the embedded-command case, so the default gate correctly returned exit code 1. This is the reason to inspect changes by case.

## Quick start

Use Python 3.12 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python demo.py
```

Open `output/report.html` after the run. The default **offline fixture** replays hand-written answers from `fixtures.json`. Its 50% → 100% accuracy and two fixes demonstrate the reporting logic. They provide no evidence of model quality.

Try a failing comparison with `python demo.py --reverse --out output/reverse`. The two regressions produce exit code 1. Adding `--max-regressions 2` accepts this run.

## What gets compared

The [four synthetic tickets](cases.json) include a feature proposal, an information request, a malfunction phrased as a question and a ticket containing an instruction to misclassify it. [v1](prompts/v1.txt) defines the labels. [v2](prompts/v2.txt) adds precedence rules and tells the model to ignore embedded commands.

Example suite entry

```json
{"id": "export-format", "text": "Please add an option to export charts as SVG.", "expected": "REQUEST"}
```

Only `text` is sent as user data. The accepted reply is a single object such as `{"label":"REQUEST"}`. The validator checks the exact fields and label locally.

Excerpt from `output/report.json` in offline mode

```json
{
  "changes": {"stable": 2, "fixed": 2, "regressed": 0, "unresolved": 0},
  "gate": {"max_regressions": 0, "passed": true}
}
```

Accuracy is correct answers divided by all cases. Failures include wrong labels and errors. A regression is a previously correct case that now fails. A fix elsewhere never cancels it. Any provider or response-format error on either side blocks the gate. Exit codes are 0 for pass, 1 for a failed comparison and 2 for CLI or input errors.

## Run a model

Set `LLM_BASE_URL` including `/v1`, `LLM_MODEL` and `LLM_API_KEY` in your environment. The key is optional for loopback servers. Remote endpoints require HTTPS. The endpoint must support OpenAI-compatible Chat Completions with strict JSON Schema output.

```sh
python demo.py --live --out output/live
python demo.py --live --suite cases.json --baseline prompts/v1.txt --candidate prompts/v2.txt
```

Live mode makes two sequential calls per case (eight by default), with no replay fallback. Custom inputs require live mode. Supply a non-empty JSON array with unique IDs matching `[a-z0-9_-]{1,64}`, nonblank ticket text and an expected label of `DEFECT`, `REQUEST` or `QUESTION`. Prompts are UTF-8 text files.

Reports include ticket text, per-case outcomes and hashes of the normalized inputs. Use synthetic data and separate output directories to retain past runs. A four-case, single-pass suite cannot establish general accuracy or injection resistance.

## Tests

```sh
python -m pip install pytest
python -m pytest -q
```

MIT license.
