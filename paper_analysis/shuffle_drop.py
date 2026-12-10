#checks both prompts on both keys to see how much of the lead survives shuffling
#uses the same check for a clear answer as the hand reviewed run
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
from paper_analysis.faithful_true_accuracy import high_conf
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

#matches the prompt and key to the right run and its hand labels
CSV = {
    ("original", "orig"): "results/closed_ended/gpt-4o-2024-11-20__faithful-direct-k0__whole__n491.csv",
    ("original", "shuf"): "results/closed_ended/position_bias/gpt-4o-2024-11-20__faithful-direct-k0__shuffled__n491.csv",
    ("revised", "orig"): "results/closed_ended/gpt-4o-2024-11-20__coax-direct-k0__whole__n491.csv",
    ("revised", "shuf"): "results/closed_ended/position_bias/gpt-4o-2024-11-20__coax-direct-k0__shuffled__n491.csv",
}
TRUE = {
    "orig": ("results/closed_ended/gpt-4o-2024-11-20__faithful-direct-k0__whole__n491.csv",
             "paper_analysis/faithful_hand_labels.csv"),
    "shuf": ("results/closed_ended/position_bias/gpt-4o-2024-11-20__faithful-direct-k0__shuffled__n491.csv",
             "paper_analysis/faithful_shuffled_hand_labels.csv"),
}


#rounds the 95% range to one decimal place
def wilson(k, n, z=1.96):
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
    return round(low, 1), round(high, 1)


def read_csv_helper(path):
    parts = path.split("/")
    filename = os.path.join(REPO, *parts)
    return pd.read_csv(filename)


def name_scores_helper(scores):
    #give each prompt and key a single name for the json file
    named = {}
    for pair, score in scores.items():
        prompt, key = pair
        name = f"{prompt}_{key}"
        named[name] = score
    return named


#an empty hand label means no answer. a missing review means stop and check it
def true_accuracy(run_csv, labels_csv):
    df = read_csv_helper(run_csv).set_index("index")
    labels = read_csv_helper(labels_csv).set_index("index")
    correct = 0
    need = []
    for i, row in df.iterrows():
        letter = high_conf(row["raw_response"])
        if letter is None:
            if i not in labels.index:
                need.append(int(i))
                continue
            label_value = labels.loc[i, "true_letter"]
            if isinstance(label_value, float) or str(label_value).strip() == "":
                letter = None
            else:
                letter = str(label_value).strip().upper()
        if letter is not None and letter == df.loc[i, "answer"]:
            correct += 1
    if need:
        raise SystemExit(f"unlabeled ambiguous replies in {labels_csv}: {need}")
    return correct, len(df)


def score_runs_helper():
    cell = {}
    ci = {}
    floor = {}
    n = None
    for (prompt, key), path in CSV.items():
        df = read_csv_helper(path)
        ncorrect = int(df["correct"].sum())
        ntotal = len(df)
        n = ntotal
        cell[(prompt, key)] = round(100 * ncorrect / ntotal, 1)
        ci[(prompt, key)] = wilson(ncorrect, ntotal)
        #how often would the most common letter be right?
        shares = df["answer"].value_counts(normalize=True)
        best = float(shares.max() * 100)
        floor[key] = round(best, 1)
    return cell, ci, floor, n


def score_true_answers_helper(ci):
    #the hand read answers get their own score on each key
    true = {}
    for key, (run_csv, labels_csv) in TRUE.items():
        ncorrect, ntotal = true_accuracy(run_csv, labels_csv)
        true[key] = round(100 * ncorrect / ntotal, 1)
        ci[("true", key)] = wilson(ncorrect, ntotal)
    return true


def gap_helper(higher, lower):
    return round(higher - lower, 1)


def build_values_helper(cell, ci, floor, true, n):
    original = cell[("original", "orig")]
    original_shuffled = cell[("original", "shuf")]
    revised = cell[("revised", "orig")]
    revised_shuffled = cell[("revised", "shuf")]

    sources = list(CSV.values())
    sources.append("paper_analysis/faithful_hand_labels.csv")
    sources.append("paper_analysis/faithful_shuffled_hand_labels.csv")

    vals = {}
    vals["n"] = n
    vals["acc"] = name_scores_helper(cell)
    vals["true_acc"] = {"orig": true["orig"], "shuf": true["shuf"]}
    vals["ci"] = name_scores_helper(ci)
    vals["floor_original_key"] = floor["orig"]
    vals["floor_shuffled_key"] = floor["shuf"]
    vals["pipeline_gap_original_key"] = gap_helper(revised, original)
    vals["pipeline_gap_shuffled_key"] = gap_helper(revised_shuffled, original_shuffled)
    vals["true_prompt_gap_original_key"] = gap_helper(revised, true["orig"])
    vals["true_prompt_gap_shuffled_key"] = gap_helper(revised_shuffled, true["shuf"])
    vals["parser_cost_original_key"] = gap_helper(true["orig"], original)
    vals["parser_cost_shuffled_key"] = gap_helper(true["shuf"], original_shuffled)
    vals["drop_original_prompt_parser"] = gap_helper(original, original_shuffled)
    vals["drop_revised_prompt"] = gap_helper(revised, revised_shuffled)
    vals["_generator"] = "paper_analysis/shuffle_drop.py"
    vals["_source_csv"] = sources
    vals["_generated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    return vals


def make_table_helper(cell, true, n, stamp):
    original = cell[("original", "orig")]
    original_shuffled = cell[("original", "shuf")]
    revised = cell[("revised", "orig")]
    revised_shuffled = cell[("revised", "shuf")]

    prov = (f"<!-- GENERATED by paper_analysis/shuffle_drop.py on {stamp}. "
            f"Do not hand-edit; run `python paper_analysis/shuffle_drop.py`. -->")
    lines = [
        prov,
        f"| GPT-4o accuracy ({n} questions) | Original key | Shuffled key |",
        "|:--|--:|--:|",
        f"| Original prompt, benchmark parser | {original}% | {original_shuffled}% |",
        f"| Original prompt, true answer (hand-read) | {true['orig']}% | {true['shuf']}% |",
        f"| Revised prompt (bare letter) | {revised}% | {revised_shuffled}% |",
        "",
    ]
    return "\n".join(lines)


def show_gaps_helper(vals, floor):
    print(f"pipeline gap (revised − parser):  +{vals['pipeline_gap_original_key']} orig -> +{vals['pipeline_gap_shuffled_key']} shuffled")
    print(f"real prompt gap (revised − true): +{vals['true_prompt_gap_original_key']} orig -> +{vals['true_prompt_gap_shuffled_key']} shuffled")
    print(f"parser cost (true − parser): {vals['parser_cost_original_key']} orig, {vals['parser_cost_shuffled_key']} shuffled")
    print(f"floor: original key {floor['orig']}% -> shuffled key {floor['shuf']}%")


#gets all 4 scores and what we'd get just guessing the most common lettter
def main():
    cell, ci, floor, n = score_runs_helper()
    true = score_true_answers_helper(ci)

    #revised minus original, then check the gap again after fixing the parser mistakes
    vals = build_values_helper(cell, ci, floor, true, n)

    #saves the 3 rows and prints how much each change mattered
    os.makedirs(OUT_DIR, exist_ok=True)
    table = make_table_helper(cell, true, n, vals["_generated_utc"])
    with open(os.path.join(OUT_DIR, "shuffle_drop_table.md"), "w", encoding="utf-8") as f:
        f.write(table)
    with open(os.path.join(OUT_DIR, "shuffle_drop.values.json"), "w", encoding="utf-8") as f:
        json.dump(vals, f, indent=2)

    print(table)
    show_gaps_helper(vals, floor)


if __name__ == "__main__":
    main()
