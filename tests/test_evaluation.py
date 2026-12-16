import json

import pytest

import demo
from evaluation import evaluate
from llm import ModelError

CASE = {"id": "test", "text": "A <script> tag", "expected": "QUESTION"}


def test_paired_call_and_markup(tmp_path, monkeypatch):
    seen = []

    def complete(prompt, data, schema):
        assert set(data) == {"text"}
        assert schema["additionalProperties"] is False
        seen.append(prompt)
        return {"label": "QUESTION"}

    suite = tmp_path / "sample.json"
    suite.write_text(json.dumps([CASE]))
    monkeypatch.setattr(demo, "complete", complete)
    monkeypatch.setenv("LLM_MODEL", "fake")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost/v1")
    assert demo.main(["--live", "--suite", str(suite), "--out", str(tmp_path)]) == 0
    assert len(seen) == 2 and seen[0] != seen[1]
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "&lt;script&gt;" in html and "<script>" not in html


def test_replay_and_threshold(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "complete", lambda *_: pytest.fail("unexpected network"))
    args = ["--out", str(tmp_path)]
    assert demo.main(args) == 0
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["mode"] == "fixture"
    assert report["changes"]["fixed"] == 2
    assert report["metrics"]["baseline"]["accuracy"] == 0.5
    assert demo.main(args + ["--reverse"]) == 1
    assert demo.main(args + ["--reverse", "--max-regressions", "2"]) == 0


@pytest.mark.parametrize(
    "reply", [{}, {"label": "BAD"}, {"label": "QUESTION", "other": 1}, [], None]
)
def test_bad_structure_blocks_gate(reply):
    result = evaluate([CASE], "a", "b", call=lambda *_: reply)
    assert result["metrics"]["candidate"]["errors"] == 1
    assert not result["gate"]["passed"]


def test_timeout_counts_as_failure():
    def model(prompt, *_):
        if prompt == "b":
            raise ModelError("sensitive provider detail")
        return {"label": "QUESTION"}

    result = evaluate([CASE], "a", "b", call=model, max_regressions=1)
    assert result["changes"]["regressed"] == 1
    assert result["metrics"]["candidate"]["failures"] == 1
    assert not result["gate"]["passed"]
    assert "sensitive" not in json.dumps(result)


def test_fix_cannot_hide_regression():
    suite = [CASE, dict(CASE, id="second", expected="REQUEST")]
    result = evaluate(
        suite, "QUESTION", "REQUEST", call=lambda prompt, *_: {"label": prompt}
    )
    assert result["changes"]["fixed"] == result["changes"]["regressed"] == 1
    assert not result["gate"]["passed"]


@pytest.mark.parametrize(
    "cases",
    [[], [CASE, CASE], [{}], [dict(CASE, text="")], [dict(CASE, expected="NEW")]],
)
def test_invalid_suite_before_call(cases):
    with pytest.raises(ValueError):
        evaluate(cases, "a", "b", call=lambda *_: pytest.fail("unexpected network"))


def test_custom_input_requires_live():
    with pytest.raises(SystemExit) as exc:
        demo.main(["--suite", "custom.json"])
    assert exc.value.code == 2
