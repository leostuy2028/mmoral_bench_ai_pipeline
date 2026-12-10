# Extra tests for eval_closed_gpt.py
# Locks in three small things the main test file does not reach: the "REFUSE"
# progress line, the "cot" word in the saved config text, and the saved config /
# generation-settings text for a reasoning model.

import json

import pandas as pd

import eval_closed_gpt as eg
import dataio.eval_data as eval_data


def make_dataset(n):
    return pd.DataFrame({
        "index": list(range(n)),
        "file_name": [f"img{i}.jpg" for i in range(n)],
        "category": ["Teeth"] * n,
        "question": [f"Q{i}?" for i in range(n)],
        "option1": ["1"] * n, "option2": ["2"] * n, "option3": ["3"] * n, "option4": ["4"] * n,
        "answer": ["A"] * n,
    })


def fake_build_prompt(row, examples=None, cot=False, mode="faithful", detail="high",
                      context=None, chart=None):
    return "system", [{"type": "text", "text": row["question"]}]


def fake_call_with_reply(reply):
    def fake_call(system, content, model=None, cot=False, service_tier=None,
                  reasoning_effort="none"):
        return reply
    return fake_call


def test_refused_wrong_answer_prints_a_refuse_progress_line(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    df = make_dataset(1)
    monkeypatch.setattr(eval_data, "read_closed", lambda path: df)
    monkeypatch.setattr(eg, "build_prompt", fake_build_prompt)
    monkeypatch.setattr(eg.gpt_client, "call", fake_call_with_reply("I cannot help with that."))

    eg.run(model="gpt-4o-2024-11-20", k=0, results_path="results/out.csv",
           data_path="d.parquet", mode="coax")

    out = capsys.readouterr().out
    assert "[1/1] REFUSE | Teeth | acc 0.0%" in out
    with open("results/progress_gpt.txt") as f:
        assert f.read() == "[1/1] REFUSE | Teeth | acc 0.0%\n"


def test_cot_run_on_a_classic_model_saves_cot_in_the_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df = make_dataset(1)
    monkeypatch.setattr(eval_data, "read_closed", lambda path: df)
    monkeypatch.setattr(eg, "build_prompt", fake_build_prompt)
    monkeypatch.setattr(eg.gpt_client, "call", fake_call_with_reply("Answer: A"))

    eg.run(model="gpt-4o-2024-11-20", k=0, results_path="results/out.csv",
           data_path="d.parquet", mode="coax", cot=True)

    meta = json.load(open("results/out.csv.meta.json", encoding="utf-8"))
    assert meta["config"] == "coax cot k=0"
    assert meta["gen_settings"] == ("temperature=0.0 max_tokens=8192 img_detail=high "
                                    "[benchmark-faithful, source config_mmoral_opg.json]")


def test_reasoning_model_saves_its_effort_in_config_and_gen_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df = make_dataset(1)
    monkeypatch.setattr(eval_data, "read_closed", lambda path: df)
    monkeypatch.setattr(eg, "build_prompt", fake_build_prompt)
    monkeypatch.setattr(eg.gpt_client, "call", fake_call_with_reply("Answer: A"))

    eg.run(model="gpt-5.6-luna", k=0, results_path="results/out.csv",
           data_path="d.parquet", mode="coax", reasoning_effort="low")

    meta = json.load(open("results/out.csv.meta.json", encoding="utf-8"))
    assert meta["config"] == "coax direct k=0 reasoning=low"
    assert meta["gen_settings"] == "reasoning_effort=low max_completion_tokens=2000"
