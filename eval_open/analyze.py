#same answer with boxes minus the score without boxes gives the coordinate bonus
#uses wilcoxon to compare the scores in pairs
import sys
import pandas as pd
from scipy.stats import wilcoxon

IN = sys.argv[1] if len(sys.argv) > 1 else "results/open/isolation.csv"


#matches the question, judge and rubric so only the answer format changes
def main():
    df = pd.read_csv(IN)
    #put the two grades for a question on the same row
    groups = ["index", "ref_type", "judge", "rubric"]
    pairs = df.pivot_table(index=groups, columns="variant", values="score")
    wide = pairs.reset_index()
    wide = wide.dropna(subset=["prose", "coords"])
    wide["bonus"] = wide["coords"] - wide["prose"]

    print(f"paired items: {len(wide)}  (from {IN})\n")
    print(f"{'judge':8s} {'rubric':10s} {'ref_type':10s} {'n':>4s} "
          f"{'prose':>6s} {'coords':>6s} {'bonus':>7s} {'p(wilcox)':>10s}")
    print("-" * 72)
    for judge in sorted(wide.judge.unique()):
        for ref_type in ["coord_ref", "prose_ref"]:
            for rubric in ["original", "rephrased"]:
                print_row(wide, judge, ref_type, rubric)
        print()

    print_headline(wide)


#checks the bonus for one judge and one rubric at a time
def print_row(wide, judge, ref_type, rubric):
    same_judge = wide.judge == judge
    same_type = wide.ref_type == ref_type
    same_rubric = wide.rubric == rubric
    sub = wide[same_judge & same_type & same_rubric]
    if sub.empty:
        return
    bonus = sub["bonus"]
    try:
        p_value = 1.0
        if bonus.abs().sum():
            test = wilcoxon(bonus, zero_method="zsplit")
            p_value = test.pvalue
    except ValueError:
        p_value = 1.0
    print(f"{judge:8s} {rubric:10s} {ref_type:10s} {len(sub):4d} "
          f"{sub.prose.mean():6.3f} {sub.coords.mean():6.3f} "
          f"{bonus.mean():+7.3f} {p_value:10.3g}")


#looks at just the questions where the key itself gives coordinates
def print_headline(wide):
    print("=== HEADLINE: coordinate bonus on coord_ref items (mean over judges) ===")
    coord_ref = wide[wide.ref_type == "coord_ref"]
    for rubric in ["original", "rephrased"]:
        bonus = coord_ref[coord_ref.rubric == rubric]["bonus"]
        print(f"  {rubric:10s}: mean bonus = {bonus.mean():+.3f}  (n={len(bonus)})")
    original_bonus = coord_ref[coord_ref.rubric == "original"]["bonus"].mean()
    rephrased_bonus = coord_ref[coord_ref.rubric == "rephrased"]["bonus"].mean()
    if original_bonus:
        removed_pct = (1 - rephrased_bonus / original_bonus) * 100
        print(f"  bias removed by rephrase: {original_bonus - rephrased_bonus:+.3f} "
              f"({removed_pct:.0f}% of the original bonus)")
    else:
        print("")


#only comapre if run directly
if __name__ == "__main__":
    main()
