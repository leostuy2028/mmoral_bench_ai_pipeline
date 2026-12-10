#482 clear choices read automatically and 9 unclear ones checked by hand
#uses the benchmark's parser to see what it originally scored
import os
import re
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
from utils.vlmeval_parse import faithful_predict
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

FAITHFUL = "results/closed_ended/gpt-4o-2024-11-20__faithful-direct-k0__whole__n491.csv"
COAX = "results/closed_ended/gpt-4o-2024-11-20__coax-direct-k0__whole__n491.csv"


#adds a 95% range next to the accuracy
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


#only need questions where one setup got it rigth and the other got it wrong
def mcnemar(a_right, b_right):
    #count the changes in each direction
    b = 0
    c = 0
    for first, second in zip(a_right, b_right):
        if not first and second:
            b += 1
        if first and not second:
            c += 1

    changes = b + c
    chi2 = 0.0
    if changes > 0:
        difference = abs(b - c) - 1
        chi2 = difference ** 2 / changes

    p = 1.0
    if chi2 > 0:
        distance = math.sqrt(chi2 / 2)
        p = math.erfc(distance)
    return b, c, round(chi2, 2), p


#look for a clear choice first so the word "a" doesn't count as picking a
def high_conf(raw):
    u = str(raw)
    cues = list(re.finditer(r'(?:correct\s+)?answer\W{0,4}(?:is\W{0,4})?[\*_\s]{0,4}([ABCD])(?![A-Za-z0-9])', u, re.I))
    if cues:
        return cues[-1].group(1).upper()
    bolds = list(re.finditer(r'\*\*\s*([ABCD])[\.\):\s]', u))
    if bolds:
        return bolds[-1].group(1).upper()
    return None


#runs the original reader on the same reply so its guesses still count
def paper_pick(i, raw, opts):
    choices = {}
    #A goes with option1, B goes with option2
    for number, letter in enumerate("ABCD", start=1):
        column = f"option{number}"
        choices[letter] = str(opts.loc[i, column])
    return faithful_predict(str(raw), choices, seed=int(i))


#checks the letter gpt actually chose against the one the parser read
def score_faithful_rows(fa, opts, labels):
    true, paper, misread = {}, {}, 0
    need_label = []
    for i, r in fa.iterrows():
        hc = high_conf(r["raw_response"])
        if hc is None:
            if i not in labels.index:
                need_label.append(i)
                continue
            v = labels.loc[i, "true_letter"]
            hc = None
            if not isinstance(v, float):
                label = str(v).strip()
                if label:
                    hc = label.upper()
        true[i] = hc
        pp, _ = paper_pick(i, r["raw_response"], opts)
        paper[i] = pp
        if pp != hc:
            misread += 1
    if need_label:
        raise SystemExit(f"Missing hand-labels for ambiguous rows: {need_label} "
                         f"(add them to faithful_hand_labels.csv)")
    return true, paper, misread


#all 491 replies were just a lettter with the revised prompt so it never had to guess
def score_coax_rows(cx, opts):
    #count replies with just a letter and optional punctuation
    coax_bare = 0
    for reply in cx["raw_response"]:
        if re.fullmatch(r'\s*[ABCD][.)]?\s*', str(reply)):
            coax_bare += 1
    coax_fallback = 0
    coax_right = {}
    for i, r in cx.iterrows():
        pp, fb = paper_pick(i, r["raw_response"], opts)
        coax_right[i] = (pp == cx.loc[i, "answer"])
        coax_fallback += bool(fb)
    return coax_bare, coax_fallback, coax_right


#pairs by question to check the full 11 point difference
def combined_mcnemar(paper, coax_right, fa):
    #keep the same question order for both lists
    faith_right = []
    cx_right = []
    for item in paper:
        if item in coax_right:
            answer = fa.loc[item, "answer"]
            faith_right.append(paper[item] == answer)
            cx_right.append(coax_right[item])
    return mcnemar(faith_right, cx_right)


def count_faithful_results_helper(fa, true, paper):
    true_correct = 0
    paper_correct = 0
    refusals = 0

    #check each reply both ways against the key
    for item in true:
        answer = fa.loc[item, "answer"]
        if true[item] == answer:
            true_correct += 1
        if paper[item] == answer:
            paper_correct += 1
        if true[item] is None:
            refusals += 1

    return true_correct, paper_correct, refusals


#5.3 from the parser + 5.7 from the prompt = 11 points on the same 491 questions
def build_values(fa, cx, true, paper, misread, coax_bare, coax_fallback, coax_right):
    n = len(true)
    true_correct, paper_correct, refusals = count_faithful_results_helper(fa, true, paper)
    coax_paper_correct = sum(coax_right.values())
    mc_b, mc_c, mc_chi2, mc_p = combined_mcnemar(paper, coax_right, fa)

    #turn the counts into percents
    faithful_paper = round(100 * paper_correct / n, 1)
    faithful_true = round(100 * true_correct / n, 1)
    coax_paper = round(100 * coax_paper_correct / len(cx), 1)

    #keep the two change counts together
    mcnemar_counts = {}
    mcnemar_counts["coax_right_faithful_wrong"] = mc_b
    mcnemar_counts["faithful_right_coax_wrong"] = mc_c
    mcnemar_counts["chi2"] = mc_chi2
    mcnemar_counts["p"] = mc_p

    vals = {}
    vals["n"] = n
    vals["faithful_paper_parser_acc"] = faithful_paper
    vals["faithful_paper_parser_ci"] = wilson(paper_correct, n)
    vals["faithful_true_acc"] = faithful_true
    vals["faithful_true_ci"] = wilson(true_correct, n)
    vals["faithful_refusals"] = refusals
    vals["parser_misreads"] = misread
    vals["parser_misread_pct"] = round(100 * misread / n, 1)
    vals["parser_cost_pts"] = round(faithful_true - faithful_paper, 1)
    vals["coax_bare_replies"] = coax_bare
    vals["coax_n"] = len(cx)
    vals["coax_paper_parser_acc"] = coax_paper
    vals["coax_paper_parser_ci"] = wilson(coax_paper_correct, len(cx))
    vals["coax_paper_parser_fallbacks"] = coax_fallback
    vals["prompt_effect_true_pts"] = round(coax_paper - faithful_true, 1)
    vals["combined_pts"] = round(coax_paper - faithful_paper, 1)
    vals["mcnemar_combined"] = mcnemar_counts
    vals["_generator"] = "paper_analysis/faithful_true_accuracy.py"
    vals["_source_csv"] = [FAITHFUL, COAX, "paper_analysis/faithful_hand_labels.csv"]
    vals["_generated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    return vals


#uses orginal and revised in the table so the names match the paper
def format_ci(vals, key):
    lo, hi = vals[key]
    return f"{lo} to {hi}"


def build_table(vals):
    prov = (f"<!-- GENERATED by paper_analysis/faithful_true_accuracy.py on {vals['_generated_utc']}. "
            f"True = high-confidence read + committed hand-labels. Do not hand-edit. -->")
    return "\n".join([
        prov,
        "| GPT-4o on all 491 released questions | Accuracy | 95% Wilson range |",
        "|---|--:|:--|",
        f"| Original prompt, scored by the benchmark's parser | {vals['faithful_paper_parser_acc']}% | {format_ci(vals, 'faithful_paper_parser_ci')} |",
        f"| Original prompt, scored by the model's true answer (hand-verified) | {vals['faithful_true_acc']}% | {format_ci(vals, 'faithful_true_ci')} |",
        f"| Revised prompt, scored by the benchmark's parser | {vals['coax_paper_parser_acc']}% | {format_ci(vals, 'coax_paper_parser_ci')} |",
        "",
    ])


#prints where the change in score came from
def print_summary(vals):
    mc = vals["mcnemar_combined"]
    print(f"parser misreads: {vals['parser_misreads']}/{vals['n']} ({vals['parser_misread_pct']}%); "
          f"parser cost {vals['parser_cost_pts']} pts "
          f"(true {vals['faithful_true_acc']} vs parser {vals['faithful_paper_parser_acc']})")
    print(f"coax: {vals['coax_bare_replies']}/{vals['coax_n']} bare replies; "
          f"benchmark parser {vals['coax_paper_parser_acc']}% "
          f"with {vals['coax_paper_parser_fallbacks']} random fallbacks")
    print(f"true prompt effect (coax - faithful, both scored honestly): {vals['prompt_effect_true_pts']:+} pts")
    print(f"McNemar (benchmark pipeline vs coax pipeline): coax-right={mc['coax_right_faithful_wrong']}, "
          f"faithful-right={mc['faithful_right_coax_wrong']}, chi2={mc['chi2']}, p={mc['p']:.2e}")


#scores both sets of replies and checks the unclear ones with the hand labels
def main():
    opts = pd.read_parquet(os.path.join(REPO, "data/closed_ended.parquet")).set_index("index")
    fa = pd.read_csv(os.path.join(REPO, *FAITHFUL.split("/"))).set_index("index")
    labels = pd.read_csv(os.path.join(HERE, "faithful_hand_labels.csv")).set_index("index")
    cx = pd.read_csv(os.path.join(REPO, *COAX.split("/"))).set_index("index")

    true, paper, misread = score_faithful_rows(fa, opts, labels)
    coax_bare, coax_fallback, coax_right = score_coax_rows(cx, opts)
    vals = build_values(fa, cx, true, paper, misread, coax_bare, coax_fallback, coax_right)

    os.makedirs(OUT_DIR, exist_ok=True)
    table = build_table(vals)
    with open(os.path.join(OUT_DIR, "faithful_true_accuracy_table.md"), "w", encoding="utf-8") as f:
        f.write(table)
    with open(os.path.join(OUT_DIR, "faithful_true_accuracy.values.json"), "w", encoding="utf-8") as f:
        json.dump(vals, f, indent=2)

    print(table)
    print_summary(vals)


if __name__ == "__main__":
    main()
