#read the reply again since an old saved letter could be wrong
#finds where the run files are and where to save the tables
import os
import sys
import json
import math
import datetime
import pandas as pd

script_path = os.path.abspath(__file__)
HERE = os.path.dirname(script_path)
REPO = os.path.dirname(HERE)
OUT_DIR = os.path.join(HERE, "_generated")
sys.path.insert(0, REPO)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
from clients.parsing import extract_letter, is_api_failure

#2 gemini models, with or without reasoning, and 0, 1, 3 or 5 examples
MODELS = ["2.5-flash", "3.5-flash"]
MODES = ["direct", "cot"]
KS = [0, 1, 3, 5]
CHI2_CRIT_05 = 7.815
CONDENSED = [("2.5-flash", "direct", k) for k in KS] + \
            [("2.5-flash", "cot", 0), ("2.5-flash", "cot", 5),
             ("3.5-flash", "direct", 0), ("3.5-flash", "direct", 5),
             ("3.5-flash", "cot", 0), ("3.5-flash", "cot", 5)]


#uses those 3 settings to find the right csv
def path_for(model, mode, k):
    cot = "_cot" if mode == "cot" else ""
    return f"results/nshot/closed_gemini-{model}_k{k}_cleanshuf_think0{cot}.csv"


#only 100 questions per run so show a range with the score
def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    #find the middle of the range
    rate = k / n
    square = z * z
    scale = 1 + square / n
    center = (rate + square / (2 * n)) / scale

    #go the same distance in both directions
    variance = rate * (1 - rate) / n
    adjustment = square / (4 * n * n)
    margin = z * math.sqrt(variance + adjustment) / scale
    low = 100 * (center - margin)
    high = 100 * (center + margin)
    return round(low), round(high)


#checks how far the a through d counts are from an even split
def chi2_uniform(counts):
    n = sum(counts)
    if n == 0:
        return 0.0
    exp = n / 4
    terms = []
    for count in counts:
        difference = count - exp
        terms.append(difference ** 2 / exp)
    return sum(terms)


def read_letter_helper(reply, cot):
    letter = extract_letter(str(reply), cot=cot)
    if letter in ("A", "B", "C", "D"):
        return letter
    return None


def count_replies_helper(df, cot):
    counts = {"A": 0, "B": 0, "C": 0, "D": 0}
    n = 0
    n_api_fail = 0
    ncorrect = 0
    unparse = 0

    #skip failed calls but keep replies we could not read
    replies = df["raw_response"].tolist()
    answers = df["answer"].tolist()
    for reply, answer in zip(replies, answers):
        if is_api_failure(reply):
            n_api_fail += 1
            continue

        n += 1
        letter = read_letter_helper(reply, cot)
        if letter is None:
            unparse += 1
        else:
            counts[letter] += 1
        if letter == answer:
            ncorrect += 1

    return counts, n, n_api_fail, ncorrect, unparse


#skip failed calls befor figuring out the score for this combination
def cell(model, mode, k):
    filename = path_for(model, mode, k)
    path = os.path.join(REPO, filename)
    df = pd.read_csv(path)
    cot = mode == "cot"
    counts, n, n_api_fail, ncorrect, unparse = count_replies_helper(df, cot)

    #check if the letters are spread evenly
    chi2 = chi2_uniform(list(counts.values()))
    lo, hi = wilson(ncorrect, n)

    result = {}
    result["model"] = model
    result["mode"] = mode
    result["k"] = k
    result["n"] = n
    result["acc"] = round(100 * ncorrect / n, 1)
    result["ci"] = [lo, hi]
    result["counts"] = counts
    result["pctA"] = round(100 * counts["A"] / n)
    result["chi2"] = round(chi2, 1)
    result["sig"] = chi2 > CHI2_CRIT_05
    result["unparseable"] = unparse
    result["api_failures_excluded"] = n_api_fail
    return result


#one row per setup. if the best scores tie highlight both
def _row(v, best_acc):
    mode_lbl = "CoT" if v["mode"] == "cot" else "direct"
    a = f"{v['pctA']}"
    if v["sig"]:
        a = f"**{a}**"
    acc = f"{v['acc']:.1f} [{v['ci'][0]}–{v['ci'][1]}]"
    if abs(v["acc"] - best_acc) < 1e-9:
        acc = f"**{acc}**"
    star = "\\*" if v["sig"] else ""
    return (f"| {v['model']} | {mode_lbl} | {v['k']} | {acc} | {a} | {v['chi2']}{star} |")


#finds the highest accuracy before formatting all the rows
def _table(cells, prov):
    best = cells[0]["acc"]
    for v in cells:
        if v["acc"] > best:
            best = v["acc"]
    lines = [prov,
             "| Model | Mode | k | Acc % [95% CI] | %A | χ² vs uniform |",
             "|-------|------|---|----------------|----|---------------|"]
    for row in cells:
        lines.append(_row(row, best))
    return "\n".join(lines) + "\n"


def run_grid_helper():
    #every model with every mode and number of examples
    grid = {}
    for model in MODELS:
        for mode in MODES:
            for k in KS:
                grid[(model, mode, k)] = cell(model, mode, k)
    return grid


def save_table_helper(filename, cells, prov):
    with open(os.path.join(OUT_DIR, filename), "w", encoding="utf-8") as f:
        f.write(_table(cells, prov))


def save_values_helper(grid, stamp):
    #name each run like 2.5-flash|cot|k5
    vals = {}
    for key, result in grid.items():
        model, mode, k = key
        name = f"{model}|{mode}|k{k}"
        vals[name] = result
    vals["_generator"] = "paper_analysis/nshot_grid.py"
    vals["_generated_utc"] = stamp
    vals["_note"] = "predicted re-derived from raw_response via clients.parsing.extract_letter"
    with open(os.path.join(OUT_DIR, "nshot_grid.values.json"), "w", encoding="utf-8") as f:
        json.dump(vals, f, indent=2)


def show_notes_helper(full):
    #warn about replies we could not read or calls that failed
    for v in full:
        if v["unparseable"]:
            print(f"  note: {v['model']} {v['mode']} k{v['k']} has {v['unparseable']} "
                  f"unparseable reply(ies) (real 'none of the above' output; scored wrong)")
        if v["api_failures_excluded"]:
            print(f"  WARN: {v['model']} {v['mode']} k{v['k']} EXCLUDED "
                  f"{v['api_failures_excluded']} API-failure row(s); scored on n={v['n']}. "
                  f"Re-elicit for a clean n=100.")


#checks all 16 runs and saves both the full and shorter tables
def main():
    grid = run_grid_helper()

    os.makedirs(OUT_DIR, exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc)
    stamp = now.isoformat(timespec="seconds")
    prov = (f"<!-- GENERATED by paper_analysis/nshot_grid.py on {stamp}. "
            f"Predictions RE-DERIVED from raw_response (canonical extract_letter). "
            f"Do not hand-edit; run `python paper_analysis/nshot_grid.py`. -->")

    #the grid already follows the order we ran the models in
    full = list(grid.values())
    save_table_helper("nshot_grid_table.md", full, prov)

    #the shorter table only has the runs listed in CONDENSED
    cond = []
    for key in CONDENSED:
        cond.append(grid[key])
    save_table_helper("nshot_grid_condensed.md", cond, prov)

    save_values_helper(grid, stamp)

    print(_table(cond, prov))
    print("full 16-cell grid + condensed + values.json written to", OUT_DIR)
    show_notes_helper(full)


#only builds the tables when we start this file
if __name__ == "__main__":
    main()
