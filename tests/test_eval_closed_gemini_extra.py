# Extra tests for eval_closed_gemini.py
# Locks in two small things the main test file does not reach: --start/--limit
# picking a slice of the questions, and the "cot" word in the saved config text.

import json

import pandas as pd

import eval_closed_gemini as eg
import dataio.eval_data as eval_data


def make_dataset(n):
    return pd.DataFrame({
        "index": list(range(n)),
        "image_id": [f"img{i}" for i in range(n)],
        "file_name": [f"img{i}.jpg" for i in range(n)],
        "category": ["Teeth"] * n,
        "question": [f"Q{i}?" for i in range(n)],
        "answer": ["A"] * n,
    })


def fake_build_prompt(row, examples=None, cot=False, mode="house", context=None,
                      max_image_px=None, crops=False, chart=None, no_image=False,
                      visual_exemplars=None):
    return {"row_index": row["index"]}


def fake_call(parts, thinking_budget=None, cot=False):
    return "A", "raw"


def set_up_fakes(monkeypatch, tmp_path, rows):
    monkeypatch.chdir(tmp_path)
    df = make_dataset(rows)
    monkeypatch.setattr(eval_data, "read_closed", lambda path: df)
    monkeypatch.setattr(eg, "build_prompt", fake_build_prompt)
    monkeypatch.setattr(eg.gemini_client, "call", fake_call)
    # run() sets gemini_client.MODEL directly; pre-recording it lets monkeypatch restore it
    monkeypatch.setattr(eg.gemini_client, "MODEL", eg.gemini_client.MODEL)


def test_start_and_limit_score_only_that_slice(tmp_path, monkeypatch):
    set_up_fakes(monkeypatch, tmp_path, rows=5)

    eg.run(model="gemini-2.5-flash", k=0, results_path="results/out.csv",
           data_path="d.parquet", start=1, limit=2)

    out_df = pd.read_csv("results/out.csv")
    assert list(out_df["index"]) == [1, 2]


def test_cot_run_saves_cot_and_thinking_budget_in_the_config(tmp_path, monkeypatch):
    set_up_fakes(monkeypatch, tmp_path, rows=1)

    eg.run(model="gemini-2.5-flash", k=0, results_path="results/out.csv",
           data_path="d.parquet", cot=True, thinking_budget=0)

    meta = json.load(open("results/out.csv.meta.json", encoding="utf-8"))
    assert meta["config"] == "house cot think=0"
