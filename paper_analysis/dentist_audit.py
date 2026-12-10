#check if questions the models disagree with are more likely to have a wrong key
#uses the same groups as the survey so we dont change which questions go where
import os
import sys
import json
import pandas as pd
from collections import Counter

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataio.make_dentist_survey import buckets, SHUF, ORIG, CLOSED, load

MANIFEST = "results/dentist_audit/survey_manifest.csv"
LETTERS = set("ABCD")


#adds a 95% range since some groups only have a few questions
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


def load_runs_helper(files, repo):
    runs = {}
    for name, path in files.items():
        runs[name] = load(path, repo)
    return runs


#counts the size of each group in all 491 before estimating the total errors
def full_bucket_sizes(repo):
    dsh = load_runs_helper(SHUF, repo)
    dor = load_runs_helper(ORIG, repo)
    idx = dsh["gpt4o"].index
    closed = pd.read_parquet(os.path.join(repo, CLOSED)).set_index("index")
    none_opt = set(closed.index[closed[["option1", "option2", "option3", "option4"]].eq("None").any(axis=1)])
    tsh, tor = buckets(dsh, idx), buckets(dor, idx)
    valid = set(idx) - none_opt
    t1 = (set(tsh[tsh == "T1"].index) & set(tor[tor == "T1"].index)) & valid
    sizes = {"T1": len(t1)}
    for b in ("T2", "T3", "C"):
        sizes[b] = len((set(tsh[tsh == b].index) & valid) - t1)
    return sizes


#keeps the group order the same in the report
BUCKET_ORDER = ["T1", "T2", "T3", "C"]


def print_banner(sub):
    is_test = "test" in str(sub.get("token", "")).lower()
    print("=" * 66)
    print(f"Dentist audit — token '{sub.get('token')}'"
          + ("   *** TEST DATA — numbers meaningless ***" if is_test else ""))
    print("=" * 66)
    return is_test


def count_verdict_helper(counts, verdict_value):
    #the second pass says what kind of disagreement it was
    if verdict_value == "ERROR":
        counts["error"] += 1
    elif verdict_value == "DEFENSIBLE":
        counts["defensible"] += 1
    elif verdict_value == "UNSURE":
        counts["unsure"] += 1


def count_other_choice_helper(counts, choice):
    #a letter here means the dentist picked the same answer as the key
    if choice in LETTERS:
        counts["agree"] += 1
    elif choice == "CANT":
        counts["cant"] += 1
    elif choice == "NONE":
        counts["none"] += 1


#only count it worng if the dentist disagreed and checked the key again to confirm
def aggregate_bucket_counts(sub, man, verdict, order):
    agg = {}
    for group in order:
        agg[group] = Counter()
    xcheck_ok = True

    for answer in sub["answers"]:
        #skip the written questions and anything not in the survey
        if answer["task_type"] != "closed":
            continue
        item = answer["item_id"]
        if item not in man.index:
            continue

        bucket = man.loc[item, "bucket"]
        key = man.loc[item, "answer_key"]
        choice = answer["choice"]
        counts = agg[bucket]
        counts["n"] += 1

        #a different letter than the key is a disagreement
        if choice in LETTERS and choice != key:
            counts["disagree"] += 1
            verdict_value = verdict.get(item)
            if verdict_value is None:
                xcheck_ok = False
            count_verdict_helper(counts, verdict_value)
        else:
            count_other_choice_helper(counts, choice)

    return agg, xcheck_ok


#check that the follow ups match the disagreements exactly
def print_pipeline_check(sub, man, verdict, xcheck_ok):
    #only compare choices that have a letter
    disagree_ids = set()
    for answer in sub["answers"]:
        if answer["task_type"] != "closed":
            continue
        choice = answer["choice"]
        if choice not in LETTERS:
            continue
        item = answer["item_id"]
        if choice != man.loc[item, "answer_key"]:
            disagree_ids.add(item)
    match = disagree_ids == set(verdict) and xcheck_ok
    print(f"\n[pipeline check] {len(disagree_ids)} definite disagreements, "
          f"{len(verdict)} adjudications, exact match: {match}")


#shows how many were reviewed and how many were confirmed wrong in each group
def print_bucket_table(agg, order):
    print("\nPer bucket (certified error = dentist ruled the key WRONG in the 2nd pass):")
    print(f"  {'bucket':7}{'n':>4}{'agree':>7}{'disagree':>10}{'ERROR':>7}{'cant':>6}{'none':>6}"
          f"{'error rate [95% CI]':>26}")
    for b in order:
        c = agg[b]
        n, err = c["n"], c["error"]
        lo, hi = wilson(err, n)
        rate = f"{100*err/n:.0f}% [{lo:.0f}-{hi:.0f}]" if n else "-"
        print(f"  {b:7}{n:>4}{c['agree']:>7}{c['disagree']:>10}{err:>7}{c['cant']:>6}{c['none']:>6}{rate:>26}")


#compares t1 and t2 together against the contorl group
def print_predicts_errors(agg):
    susp_n = agg["T1"]["n"] + agg["T2"]["n"]
    susp_e = agg["T1"]["error"] + agg["T2"]["error"]
    c_n, c_e = agg["C"]["n"], agg["C"]["error"]
    print(f"\n[predicts errors?] suspect T1+T2: {susp_e}/{susp_n} "
          f"({100*susp_e/susp_n:.0f}%) vs control C: {c_e}/{c_n} ({100*c_e/c_n if c_n else 0:.0f}%)")


#multiply by the actual group sizes since we didnt sample them evenly
def print_reweighted_estimate(agg, repo, order):
    sizes = full_bucket_sizes(repo)
    #use each group's error rate on the full group
    estimates = []
    for group in order:
        counts = agg[group]
        rate = 0
        if counts["n"]:
            rate = counts["error"] / counts["n"]
        estimates.append(sizes[group] * rate)
    est = sum(estimates)
    tot = sum(sizes.values())
    print(f"[re-weighted] full-491 bucket sizes {sizes}; estimated key errors in those "
          f"{tot} items ≈ {est:.0f} ({100*est/tot:.0f}%)")


#counts partial agreement separately for the written references
def print_open_endorsement(sub):
    op = Counter()
    for answer in sub["answers"]:
        if answer["task_type"] == "open":
            op[answer["choice"]] += 1
    print(f"\nOpen-ended reference endorsement (n={sum(op.values())}): {dict(op)}")


#matches the dentist's verdicts to the survey before printing each result
def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python paper_analysis/dentist_audit.py <submission.json> [manifest.csv]")
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(sys.argv[1], encoding="utf-8") as file:
        sub = json.load(file)
    filename = MANIFEST
    if len(sys.argv) > 2:
        filename = sys.argv[2]
    path = os.path.join(repo, filename)
    rows = pd.read_csv(path, keep_default_na=False, na_values=[])
    man = rows.set_index("item_id")

    verdict = {}
    for decision in sub.get("adjudications", []):
        item = decision["item_id"]
        verdict[item] = decision["verdict"]

    is_test = print_banner(sub)

    agg, xcheck_ok = aggregate_bucket_counts(sub, man, verdict, BUCKET_ORDER)
    print_pipeline_check(sub, man, verdict, xcheck_ok)
    print_bucket_table(agg, BUCKET_ORDER)
    print_predicts_errors(agg)
    print_reweighted_estimate(agg, repo, BUCKET_ORDER)
    print_open_endorsement(sub)
    if is_test:
        print("\n*** Reminder: TEST DATA — do not report any of the above. ***")


if __name__ == "__main__":
    main()
