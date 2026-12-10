#checks if close ups of each side help find teeth in the full x-ray
#looks for "which tooth" or "how many" to group the questions crops might help
import os
import re
import sys
import pandas as pd
from math import comb

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

DIR = "results/closed_ended/region_crop"
FULL = f"{DIR}/gemini-3.5-flash__coax-direct-full__shuffled__idx0-149.csv"
CROP = f"{DIR}/gemini-3.5-flash__coax-direct-crops__shuffled__idx0-149.csv"
DIMS = ("Teeth", "Patho", "HisT", "Jaw", "SumRec")
LOC = r"which tooth|which teeth|how many|number of|numbering|which site|which region|which of the following (tooth|teeth|wisdom)"


#only looks at questions that chagned from right to wrong or the other way around
def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    #count the ways we could get this few changes on one side
    ways = 0
    for i in range(k + 1):
        ways += comb(n, i)
    probability = 2 * ways / 2 ** n
    return min(1.0, probability)


def read_run_helper(repo, filename):
    path = os.path.join(repo, filename)
    rows = pd.read_csv(path)
    return rows.set_index("index")


#could fix just as many as it messed up and end up with the same score
def flips(full_df, crop_df, mask):
    full_correct = full_df.loc[mask, "correct"].astype(bool)
    crop_correct = crop_df.loc[mask, "correct"].astype(bool)
    #check which questions changed from wrong to right
    fixed = ~full_correct & crop_correct
    lost = full_correct & ~crop_correct
    rescued = int(fixed.sum())
    broke = int(lost.sum())

    total = len(full_correct)
    full_percent = 100 * full_correct.mean()
    crop_percent = 100 * crop_correct.mean()
    return total, full_percent, crop_percent, rescued, broke


def show_overall_helper(full_df, crop_df):
    all_items = pd.Series(True, index=full_df.index)
    n, full_pct, crop_pct, rescued, broke = flips(full_df, crop_df, all_items)
    print("=" * 62)
    print(f"P13 region crops — gemini-3.5-flash, shuffled, {n} items (paired)")
    print("=" * 62)

    #how much did the close ups change the score?
    gain = crop_pct - full_pct
    net = rescued - broke
    probability = mcnemar(rescued, broke)
    print(f"overall: full {full_pct:.1f}%  ->  +crops {crop_pct:.1f}%   (Δ {gain:+.1f})")
    print(f"paired flips: crops rescued {rescued}, broke {broke} (net {net:+d}), "
          f"McNemar p={probability:.3f}")


def show_by_dimension_helper(full_df, crop_df, categories):
    print("\nby DIMENSION (does it help where info is present, not where modality is the floor?):")
    print(f"  {'dim':7}{'n':>4}{'full':>7}{'crops':>7}{'resc':>6}{'broke':>6}")
    for d in DIMS:
        #skip a group if none of the questions are in it
        mask = categories.str.contains(d)
        if mask.sum():
            n_dim, full_dim, crop_dim, rescued_dim, broke_dim = flips(full_df, crop_df, mask)
            print(f"  {d:7}{n_dim:>4}{full_dim:>6.0f}%{crop_dim:>6.0f}%{rescued_dim:>6}{broke_dim:>6}")


def show_by_question_type_helper(full_df, crop_df, questions):
    print("\nby QUESTION TYPE:")
    loc = questions.str.contains(LOC, regex=True)
    groups = [("localization/counting (should help)", loc), ("other (should not hurt)", ~loc)]
    for name, mask in groups:
        n_grp, full_grp, crop_grp, rescued_grp, broke_grp = flips(full_df, crop_df, mask)
        print(f"  {name:38} n={n_grp:3}  full {full_grp:.0f}% -> crops {crop_grp:.0f}%  "
              f"(rescued {rescued_grp}, broke {broke_grp})")


#compares the same 150 questions overall and by type
def main():
    folder = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(folder)
    full_df = read_run_helper(repo, FULL)
    crop_df = read_run_helper(repo, CROP)

    #use the same questions in the same order
    common = set(full_df.index) & set(crop_df.index)
    idx = sorted(common)
    full_df = full_df.loc[idx]
    crop_df = crop_df.loc[idx]
    text = full_df["question"].astype(str)
    questions = text.str.lower()
    categories = full_df["category"].astype(str)

    show_overall_helper(full_df, crop_df)
    show_by_dimension_helper(full_df, crop_df, categories)
    show_by_question_type_helper(full_df, crop_df, questions)


#only starts the crop comparison if run directly
if __name__ == "__main__":
    main()
