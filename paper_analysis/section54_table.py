#same model and questions. frist no help, then notes, then notes and 12 examples
#sets the 3 run files and 5 categories to compare
import os
import sys
from math import comb
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
KC = "results/closed_ended/knowledge_context"
PB = "results/closed_ended/position_bias"

ARMS = [
    ("no primer",        f"{PB}/gemini-3.5-flash__coax-direct-k0__shuffled__n491.csv"),
    ("+ OPG primer",     f"{KC}/gemini-3.5-flash__coax-direct-ctx-opgprimer__shuffled__n491.csv"),
    ("+ primer + v2 exemplars", f"{KC}/gemini-3.5-flash__coax-direct-primerv1+visualex-v2__shuffled__n491.csv"),
]
DIMS = ["Teeth", "Patho", "HisT", "Jaw", "SumRec"]


#only need the question #, category, letter and whether it's right
def load(path):
    rows = pd.read_csv(path)
    df = rows[["index", "category", "predicted", "correct"]]
    return df.set_index("index")


#matches by question # before counting which answers changed
def mcnemar_exact(before, after):
    #match answers by question before counting changes
    pairs = pd.DataFrame({"before": before, "after": after})
    fixed = ~pairs["before"] & pairs["after"]
    lost = pairs["before"] & ~pairs["after"]
    rescued = int(fixed.sum())
    broke = int(lost.sum())
    n = rescued + broke
    if n == 0:
        return rescued, broke, 1.0
    k = min(rescued, broke)
    ways = 0
    for i in range(k + 1):
        ways += comb(n, i)
    probability = 2 * ways / 2 ** n
    p = min(1.0, probability)
    return rescued, broke, p


#stops and says which file is missing if we dont have all 3
def load_arms():
    data = {}
    for name, path in ARMS:
        if not os.path.exists(path):
            print(f"MISSING: {path}")
            return None
        data[name] = load(path)
    return data


#same ids doesnt mean same order. matters for the next comparisons
def print_header_stats(data):
    first_name = ARMS[0][0]
    first_ids = set(data[first_name].index)
    for name, _ in ARMS:
        rows = data[name]
        assert set(rows.index) == first_ids, f"index mismatch in {name}"
        missing = rows["predicted"].isna()
        unp = int(missing.sum())
        print(f"[{name:26s}] n={len(data[name])}  unparseable={unp}")
    print()


#checks all 3 pairs so we can see what the pictures added beyond the notes
def print_overall_accuracy(data):
    print("=== Section 5.4: overall accuracy (shuffled key, n=491) ===")
    for name, _ in ARMS:
        percent = accuracy_helper(data[name])
        print(f"  {name:26s} {percent:6.2f}%")


def accuracy_helper(rows):
    correct = rows["correct"]
    return correct.mean() * 100


def print_paired_mcnemar(data):
    print("\n=== Paired McNemar (exact, 2-sided) ===")
    first = ARMS[0][0]
    second = ARMS[1][0]
    third = ARMS[2][0]
    pairs = [(first, second), (second, third), (first, third)]
    for a, b in pairs:
        r, br, p = mcnemar_exact(data[a]["correct"], data[b]["correct"])
        print(f"  {a:26s} -> {b:26s}  rescued {r:3d} / broke {br:3d}  net {r-br:+4d}  p={p:.4g}")


#these counts can add up to more than 491 since a question can have two tags
def print_per_dimension(data):
    print("\n=== Per-dimension accuracy (item may carry multiple tags) ===")
    header = "  dim     "
    for name, _ in ARMS:
        header += f"{name:>16s}"
    print(header)
    first = ARMS[0][0]
    base = data[first]["category"]
    for dim in DIMS:
        mask = base.str.contains(dim)
        row = f"  {dim:8s}"
        for name, _ in ARMS:
            sub = data[name][mask.values]
            percent = accuracy_helper(sub)
            row += f"{percent:14.1f}% "
        row += f"   (n={int(mask.sum())})"
        print(row)


#examples are for hist and jaw so check if those improved more
def print_specificity_check(data):
    print("\n=== Specificity check: HisT/Jaw (exemplar-covered) vs neither ===")
    first = ARMS[0][0]
    tag = data[first]["category"]
    history = tag.str.contains("HisT")
    jaw = tag.str.contains("Jaw")
    targ = history | jaw
    for label, mask in [("HisT OR Jaw (targeted)", targ), ("neither (control)", ~targ)]:
        row = f"  {label:24s}"
        for name, _ in ARMS:
            sub = data[name][mask.values]
            percent = accuracy_helper(sub)
            row += f"{percent:8.1f}%"
        row += f"   (n={int(mask.sum())})"
        print(row)


#prints the full comparison once we have all the runs
def main():
    data = load_arms()
    if data is None:
        return
    print_header_stats(data)
    print_overall_accuracy(data)
    print_paired_mcnemar(data)
    print_per_dimension(data)
    print_specificity_check(data)


if __name__ == "__main__":
    main()
