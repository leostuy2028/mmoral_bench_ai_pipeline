# Extra tests for paper_analysis/count_headtohead.py
# The main() tests in test_pa_count_headtohead.py only use models that answer the
# "how many" question. These tests cover a model that only answers the findings
# (caption) questions, and a model that answers both kinds.

import json

import pandas as pd

import count_headtohead as ch


def run_main(tmp_path, monkeypatch, model_rows):
    op = pd.DataFrame({
        "index": [0, 1, 2],
        "image_name": ["img1", "img1", "img2"],
        "question": ["How many teeth are visualized?", "Findings", "Findings"],
        "answer": ["24 teeth are visualized in total.", "24 teeth are visualized in the OPG.",
                   "20 teeth are present."],
    })
    op.to_parquet(tmp_path / "data.parquet")
    pd.DataFrame(model_rows).to_csv(tmp_path / "model.csv", index=False)

    monkeypatch.setattr(ch, "OPEN", str(tmp_path / "data.parquet"))
    monkeypatch.setattr(ch, "DETECTOR_CSV_CANDIDATES", [str(tmp_path / "no_detector.csv")])
    monkeypatch.setattr(ch, "MODELS", [("Model X", str(tmp_path / "model.csv"))])
    monkeypatch.setattr(ch, "__file__", str(tmp_path / "count_headtohead.py"))
    ch.main()


def test_model_that_only_answers_findings_questions_is_scored_on_those(tmp_path, monkeypatch, capsys):
    run_main(tmp_path, monkeypatch, {"index": [1, 2], "answer": ["I see 24 teeth visible.", "21 teeth visible."]})

    printed = capsys.readouterr().out
    assert "Model X        2/2   |     50%     100% |     50%     100%   0.50" in printed

    vals = json.loads((tmp_path / "_generated" / "count_headtohead.values.json").read_text(encoding="utf-8"))
    assert vals["rows"]["Model X"] == {"states_count": 2, "exact_pct": 50.0, "within1_pct": 100.0}


def test_explicit_how_many_answer_beats_the_findings_answer(tmp_path, monkeypatch, capsys):
    # img1: the "how many" answer says 25 and the findings answer says 24. The
    # "how many" answer is used, so img1 is wrong by 1 (not exact).
    run_main(tmp_path, monkeypatch, {"index": [0, 1, 2], "answer": ["25", "24 teeth visible.", "20 teeth visible."]})

    printed = capsys.readouterr().out
    assert "Model X        2/2   |     50%     100% |     50%     100%   0.50" in printed

    vals = json.loads((tmp_path / "_generated" / "count_headtohead.values.json").read_text(encoding="utf-8"))
    assert vals["rows"]["Model X"] == {"states_count": 2, "exact_pct": 50.0, "within1_pct": 100.0}
