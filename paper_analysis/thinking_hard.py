#gpt-4o and gemini 2.5 both missed these. gemini 3.5 didnt pick the questions
#5 budgets from thinking off to letting gemini decide
import os
import glob
import json
import datetime
from math import comb
import pandas as pd

DIR = "results/closed_ended/cot_length"
PATTERN = "gemini-3.5-flash__direct-think{b}__hard50-shuffled__n50.csv"
BUDGETS = [("0", "off"), ("512", "512"), ("2048", "2048"), ("8192", "8192"), ("-1", "dynamic")]
OUT_DIR = "paper_analysis/_generated"


#checks the range around each score and which questions actually changed
def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    rate = k / n
    square = z * z
    scale = 1 + square / n
    center = rate + square / (2 * n)

    #work out the low and high ends separately
    variance = rate * (1 - rate) / n
    extra = square / (4 * n * n)
    margin = z * (variance + extra) ** 0.5
    low = 100 * (center - margin) / scale
    high = 100 * (center + margin) / scale
    return low, high


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    ways = 0
    for i in range(k + 1):
        ways += comb(n, i)
    tail = ways / (2 ** n)
    return min(1.0, 2 * tail)


#if this budget isnt done yet return none
def load(repo, b):
    path = os.path.join(repo, DIR, PATTERN.format(b=b))
    if not os.path.exists(path):
        return None
    return pd.read_csv(path).set_index("index", drop=False)


#counts the letters too in case the model just started picking one more often
def budget_row(b, label, d):
    if d is None:
        return f"| {label} | *[pending]* | | |", None
    n = len(d)
    correct = d["correct"].astype(bool)
    k = int(correct.sum())
    lo, hi = wilson(k, n)
    acc = 100 * k / n
    #show the counts in A, B, C, D order
    letters = {}
    parts = []
    for letter in "ABCD":
        matches = d["predicted"] == letter
        count = int(matches.sum())
        letters[letter] = count
        parts.append(str(count))
    ld = "/".join(parts)
    row = f"| {label} | {acc:.1f}% [{lo:.0f}-{hi:.0f}] | {ld} | {n} |"
    entry = {"label": label, "n": n, "correct": k, "acc": round(acc, 1),
             "ci": [round(lo, 1), round(hi, 1)], "letters": letters}
    return row, entry


#46% to 50% is only 2 more right out of 50
def paired_0_vs_8192(runs):
    if runs.get("0") is None or runs.get("8192") is None:
        return None
    #compare the same questions at both budgets
    first = runs["0"]
    second = runs["8192"]
    shared = set(first["index"]) & set(second["index"])
    common = sorted(shared)
    first = first.loc[common]
    second = second.loc[common]
    before = first["correct"].astype(bool)
    after = second["correct"].astype(bool)

    fixed = ~before & after
    lost = before & ~after
    rescued = int(fixed.sum())
    broke = int(lost.sum())
    p = mcnemar_exact(rescued, broke)
    return {"n": len(common), "acc0": round(100 * before.mean(), 1),
            "acc8192": round(100 * after.mean(), 1),
            "rescued": rescued, "broke": broke, "net": rescued - broke,
            "mcnemar_p": round(p, 4)}


#copying just whats between the markers would leave out the paired result
def build_table(rows, paired):
    md = [f"<!-- GEN: thinking_hard (generator: paper_analysis/thinking_hard.py; "
          f"source: {DIR}/gemini-3.5-flash__direct-think*__hard50-shuffled__n50.csv; "
          f"regenerate: python paper_analysis/thinking_hard.py) -->",
          "| Thinking budget | Accuracy [95% CI] | A/B/C/D | n |",
          "|:--|--:|:--|--:|", *rows, "<!-- /GEN: thinking_hard -->"]
    if paired:
        md += ["", f"**Paired budget 0 -> 8192 (same {paired['n']} items):** "
               f"{paired['acc0']}% -> {paired['acc8192']}%; "
               f"thinking rescued {paired['rescued']}, broke {paired['broke']} "
               f"(net {paired['net']:+d}); McNemar exact p = {paired['mcnemar_p']}."]
    return md


def load_runs_helper(repo):
    runs = {}
    found = False
    for budget, label in BUDGETS:
        rows = load(repo, budget)
        runs[budget] = rows
        if rows is not None:
            found = True

    #stop if none of the budgets have been run yet
    if not found:
        raise SystemExit(f"no sweep CSVs found under {DIR}")
    return runs


def score_budgets_helper(runs):
    rows = []
    per_budget = {}
    for b, label in BUDGETS:
        row, entry = budget_row(b, label, runs.get(b))
        rows.append(row)
        if entry is not None:
            per_budget[b] = entry
    return rows, per_budget


def save_values_helper(folder, per_budget, paired, stamp):
    #save the scores for each budget and the paired comparison
    results = {}
    results["_generator"] = "paper_analysis/thinking_hard.py"
    results["_source_dir"] = DIR
    results["_generated_utc"] = stamp
    results["per_budget"] = per_budget
    results["paired_0_vs_8192"] = paired
    json_path = os.path.join(folder, "thinking_hard.values.json")
    with open(json_path, "w") as file:
        json.dump(results, file, indent=2)


#use the runs we have and mark the missing ones pending
def main():
    folder = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(folder)
    runs = load_runs_helper(repo)
    rows, per_budget = score_budgets_helper(runs)
    paired = paired_0_vs_8192(runs)

    folder = os.path.join(repo, OUT_DIR)
    os.makedirs(folder, exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc)
    stamp = now.isoformat()

    #write the table before the numbers
    lines = build_table(rows, paired)
    table = "\n".join(lines)
    table_path = os.path.join(folder, "thinking_hard_table.md")
    with open(table_path, "w") as file:
        file.write(table + "\n")

    save_values_helper(folder, per_budget, paired, stamp)

    print(table)
    print(f"\nwrote {OUT_DIR}/thinking_hard_table.md + .values.json")


if __name__ == "__main__":
    main()
