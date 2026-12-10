#after shuffling did it stick with the same tooth, the same leter or neither?
#matches a to option1 etc. to find what each letter meant before and after
import os
import sys
import json
import datetime
import pandas as pd

script_path = os.path.abspath(__file__)
HERE = os.path.dirname(script_path)
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
from clients.parsing import is_api_failure
OUT_DIR = os.path.join(HERE, "_generated")
L2OPT = {"A": "option1", "B": "option2", "C": "option3", "D": "option4"}

#pairs the two runs for each model
CE = "results/closed_ended"
PB = f"{CE}/position_bias"
MODELS = {
    "GPT-4o": (f"{CE}/gpt-4o-2024-11-20__coax-direct-k0__whole__n491.csv",
               f"{PB}/gpt-4o-2024-11-20__coax-direct-k0__shuffled__n491.csv"),
    "Gemini-2.5-flash": (f"{PB}/gemini-2.5-flash__coax-direct-k0__whole__n491.csv",
                         f"{PB}/gemini-2.5-flash__coax-direct-k0__shuffled__n491.csv"),
    "Gemini-3.5-flash": (f"{PB}/gemini-3.5-flash__coax-direct-k0__whole__n491.csv",
                         f"{PB}/gemini-3.5-flash__coax-direct-k0__shuffled__n491.csv"),
}

PROMPT_COMPARE = {
    "GPT-4o (revised)": (f"{CE}/gpt-4o-2024-11-20__coax-direct-k0__whole__n491.csv",
                         f"{PB}/gpt-4o-2024-11-20__coax-direct-k0__shuffled__n491.csv"),
    "GPT-4o (original)": (f"{CE}/gpt-4o-2024-11-20__faithful-direct-k0__whole__n491.csv",
                          f"{PB}/gpt-4o-2024-11-20__faithful-direct-k0__shuffled__n491.csv"),
}


#leave out failed calls so the parser cant turn one into a guess
def _rd(path):
    parts = path.split("/")
    filename = os.path.join(REPO, *parts)
    return pd.read_csv(filename)


def _is_failed(raw):
    if is_api_failure(raw):
        return True
    if not isinstance(raw, str):
        return True
    return raw.strip() in ("", "nan")


def accuracy_helper(rows, items):
    correct = rows.loc[items, "correct"]
    average = float(correct.mean())
    return round(100 * average, 1)


def match_type_helper(item, clean_letter, shuf_letter, clean_opts, shuf_opts):
    #we need two letters to compare the answers
    for letter in (clean_letter, shuf_letter):
        if not isinstance(letter, str) or letter not in L2OPT:
            return "neither"

    clean_column = L2OPT[clean_letter]
    shuffled_column = L2OPT[shuf_letter]
    before = str(clean_opts.loc[item, clean_column])
    after = str(shuf_opts.loc[item, shuffled_column])

    #the same words can move from B to D
    if before == after:
        return "content"
    if clean_letter == shuf_letter:
        return "letter"
    return "neither"


def find_valid_items_helper(cl_df, sh_df, shuf_opts):
    clean_pred = cl_df["predicted"]
    shuf_pred = sh_df["predicted"]

    #only compare questions that appear in both runs
    valid = []
    excluded = 0
    for item in shuf_opts.index:
        if item not in clean_pred.index or item not in shuf_pred.index:
            continue
        first = cl_df.loc[item, "raw_response"]
        second = sh_df.loc[item, "raw_response"]
        if _is_failed(first) or _is_failed(second):
            excluded += 1
        else:
            valid.append(item)

    return valid, excluded


def count_match_types_helper(idx, cl_df, sh_df, clean_opts, shuf_opts):
    clean_pred = cl_df["predicted"]
    shuf_pred = sh_df["predicted"]

    #sort each question by what stayed the same after shuffling
    buckets = {"content": 0, "letter": 0, "neither": 0}
    for i in idx:
        clean_letter = clean_pred.get(i)
        shuf_letter = shuf_pred.get(i)
        kind = match_type_helper(i, clean_letter, shuf_letter, clean_opts, shuf_opts)
        buckets[kind] += 1
    return buckets


#same text counts as content stable even if it picked the same wrong tooth twice
def classify(clean_csv, shuf_csv, clean_opts, shuf_opts):
    cl_df = _rd(clean_csv).set_index("index")
    sh_df = _rd(shuf_csv).set_index("index")

    idx, excluded = find_valid_items_helper(cl_df, sh_df, shuf_opts)
    if excluded:
        print(f"  [{os.path.basename(shuf_csv)}] excluded {excluded} item(s) with a "
              f"failed/empty reply; scoring on n={len(idx)}")

    acc_clean = accuracy_helper(cl_df, idx)
    acc_shuffled = accuracy_helper(sh_df, idx)
    buckets = count_match_types_helper(idx, cl_df, sh_df, clean_opts, shuf_opts)

    #turn the counts into percents
    n = len(idx)
    pct = {}
    for name, count in buckets.items():
        pct[name] = round(100 * count / n, 1)

    result = {}
    result["n"] = n
    result["excluded_failed"] = excluded
    result["count"] = buckets
    result["pct"] = pct
    result["acc_clean"] = acc_clean
    result["acc_shuffled"] = acc_shuffled
    result["acc_drop"] = round(acc_clean - acc_shuffled, 1)
    return result


def classify_models_helper(models, clean_opts, shuf_opts):
    vals = {}
    for name, (cc, sc) in models.items():
        #a model is skipped until its shuffled run exists
        if not os.path.exists(os.path.join(REPO, *sc.split("/"))):
            print(f"  [skip {name}] shuffled run not found yet: {sc}")
            continue
        vals[name] = classify(cc, sc, clean_opts, shuf_opts)
    return vals


def make_table_helper(vals, stamp):
    prov = (f"<!-- GENERATED by paper_analysis/position_stability.py on {stamp}. "
            f"Do not hand-edit; run `python paper_analysis/position_stability.py`. -->")
    lines = [prov,
             "| Model | Acc orig | Acc shuffled | Acc drop | Content-stable | Letter-stable | Neither |",
             "|:--|--:|--:|--:|--:|--:|--:|"]

    #add one row for each model
    for name, v in vals.items():
        pct = v["pct"]
        lines.append(f"| {name} | {v['acc_clean']}% | {v['acc_shuffled']}% | {v['acc_drop']} | "
                     f"{pct['content']}% | {pct['letter']}% | {pct['neither']}% |")
    return "\n".join(lines) + "\n"


def save_outputs_helper(tag, table, vals, stamp):
    with open(os.path.join(OUT_DIR, f"{tag}_table.md"), "w", encoding="utf-8") as f:
        f.write(table)

    #copy the numbers so the notes are not added to vals
    out = dict(vals)
    out["_generator"] = "paper_analysis/position_stability.py"
    out["_generated_utc"] = stamp
    with open(os.path.join(OUT_DIR, f"{tag}.values.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


#can compare prompts instead of models using the same check
def main():
    compare_prompts = "--compare-prompts" in sys.argv
    if compare_prompts:
        models = PROMPT_COMPARE
        tag = "prompt_compare"
    else:
        models = MODELS
        tag = "position_stability"

    clean_opts = pd.read_parquet(os.path.join(REPO, "data/closed_ended.parquet")).set_index("index")
    shuf_opts = pd.read_parquet(os.path.join(REPO, "data/closed_ended_shuffled.parquet")).set_index("index")
    vals = classify_models_helper(models, clean_opts, shuf_opts)

    os.makedirs(OUT_DIR, exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc)
    stamp = now.isoformat(timespec="seconds")
    table = make_table_helper(vals, stamp)
    save_outputs_helper(tag, table, vals, stamp)

    print(table)
    for name, v in vals.items():
        print(f"  {name}: n={v['n']}  content {v['pct']['content']}%  "
              f"letter {v['pct']['letter']}%  neither {v['pct']['neither']}%")
    print(f"\nwrote {OUT_DIR}/{tag}_table.md + .values.json")


#only runs the shuffle comparison if run directly
if __name__ == "__main__":
    main()
