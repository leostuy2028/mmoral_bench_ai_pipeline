#453 old answers + 38 we had to rerun = 491
#imports both parsers so the original and revised runs get scored the right way
import os
import sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
from clients.parsing import extract_letter
from utils.vlmeval_parse import faithful_predict
from utils import results_io

#tehse 38 questions are the ones that had a blank choice
BLANK_OPTION = {41, 50, 58, 73, 77, 87, 91, 105, 113, 114, 116, 125, 175, 188, 199, 205, 230,
                240, 288, 297, 327, 337, 391, 396, 435, 440, 444, 446, 455, 456, 477, 486,
                45, 48, 162, 204, 243, 325}
SUP = "results/closed_ended/_superseded"
OUT = "results/closed_ended"

RUNS = {
    "faithful": {
        "whole491_nan": f"{SUP}/gpt-4o-2024-11-20__faithful-direct-k0__whole__n491.csv",
        "blanks38_none": f"{SUP}/gpt-4o-2024-11-20__faithful-direct-k0__blanks38-none__n38.csv",
        "out": f"{OUT}/gpt-4o-2024-11-20__faithful-direct-k0__whole__n491.csv",
    },
    "coax": {
        "whole491_nan": f"{SUP}/gpt-4o-2024-11-20__coax-direct-k0__whole__n491.csv",
        "blanks38_none": f"{SUP}/gpt-4o-2024-11-20__coax-direct-k0__blanks38-none__n38.csv",
        "out": f"{OUT}/gpt-4o-2024-11-20__coax-direct-k0__whole__n491.csv",
    },
}


#starts the file path at the project folder
def read_csv_relative(rel_path):
    parts = rel_path.split("/")
    path = os.path.join(REPO, *parts)
    return pd.read_csv(path)


def load_run_frames(cfg):
    whole_df = read_csv_relative(cfg["whole491_nan"]).set_index("index")
    blanks_df = read_csv_relative(cfg["blanks38_none"]).set_index("index")
    return whole_df, blanks_df


#gets the letter from the saved response using the parser for that run
def predict_answer(prompt, raw, opts, i):
    if prompt == "faithful":
        index2ans = {}
        #A goes with option1, B goes with option2
        for number, letter in enumerate("ABCD", start=1):
            column = f"option{number}"
            index2ans[letter] = str(opts.loc[i, column])
        return faithful_predict(raw, index2ans, seed=i)
    return extract_letter(raw), False


#if it had a blank option use the rerun, otherwise keep the old reply
def build_row(prompt, i, opts, whole_df, blanks_df):
    is_blank = i in BLANK_OPTION
    if is_blank:
        rows = blanks_df
        source = "blanks38-none"
    else:
        rows = whole_df
        source = "whole491"
    raw = str(rows.loc[i, "raw_response"])
    answer = opts.loc[i, "answer"]
    pred, used_fallback = predict_answer(prompt, raw, opts, i)
    return {
        "index": i, "file_name": opts.loc[i, "file_name"], "category": opts.loc[i, "category"],
        "question": opts.loc[i, "question"], "answer": answer, "predicted": pred,
        "raw_response": raw, "correct": pred == answer,
        "used_fallback": bool(used_fallback), "prompt_mode": prompt,
        "source": source,
    }


#keeps track of which two runs we got the answers from
def build_meta(prompt, cfg, df):
    return {
        "experiment": "E-whole491-none", "paper_section": "§5.1/§5.2",
        "model": "gpt-4o-2024-11-20", "config": f"{prompt} direct k=0",
        "dataset": "closed_ended (canonical, blanks = 'None')", "n": len(df),
        "accuracy_pct": round(float(df["correct"].mean() * 100), 2),
        "gen_settings": "temperature=0 max_tokens=8192 img_detail=high [benchmark-faithful]",
        "description": ("MERGED from committed raw outputs (no API): 453 non-'None' rows from "
                        "the original whole-491 run (identical under nan/None), 38 'None' rows "
                        "from the blanks38-none run; predicted/correct re-derived on canonical data."),
        "source_runs": [cfg["whole491_nan"], cfg["blanks38_none"]],
        "command": "python dataio/build_whole491.py",
    }


#makes one row per question even though the replies came from two files
def build(prompt, cfg, opts):
    whole_df, blanks_df = load_run_frames(cfg)

    rows = []
    for i in opts.index:
        i = int(i)
        rows.append(build_row(prompt, i, opts, whole_df, blanks_df))
    df = pd.DataFrame(rows)

    meta = build_meta(prompt, cfg, df)
    results_io.write_results(df, os.path.join(REPO, *cfg["out"].split("/")), meta)
    return df


#prints the score on all 491 and on just the 38 we reran
def main():
    opts = pd.read_parquet(os.path.join(REPO, "data/closed_ended.parquet")).set_index("index", drop=False)
    for prompt, cfg in RUNS.items():
        df = build(prompt, cfg, opts)
        blank_rows = df["index"].isin(BLANK_OPTION)
        subset = df[blank_rows]
        n_none = subset["correct"].mean() * 100
        print(f"{prompt:9}: {cfg['out'].split('/')[-1]}  n={len(df)}  "
              f"acc={df['correct'].mean()*100:.1f}%  (on the 38 'None' items: {n_none:.1f}%)")


if __name__ == "__main__":
    main()
