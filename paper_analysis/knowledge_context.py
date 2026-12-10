#wrong to right is a rescue. right to wrong coutns against it
#uses the same selected questions with and without the dental notes
import os
import sys
import pandas as pd
from math import comb

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

DIR = "results/closed_ended/knowledge_context"
NOCTX = f"{DIR}/gemini-3.5-flash__coax-direct-noctx__e11sel__n130.csv"
CTX = f"{DIR}/gemini-3.5-flash__coax-direct-ctx-opgprimer__e11sel__n130.csv"
SEL = f"{DIR}/e11_selection.csv"
DIMS = ("Teeth", "Patho", "HisT", "Jaw")


#checks if the split between fixed and messed up answers could be luck
def mcnemar(count_b, count_c):
    n = count_b + count_c
    if n == 0:
        return 1.0
    smaller = min(count_b, count_c)
    #add the chances for both sides of the test
    ways = 0
    for i in range(smaller + 1):
        ways += comb(n, i)
    probability = 2 * ways / 2 ** n
    return min(1.0, probability)


#adds a range to both rates since we're working with a sample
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


def read_run_helper(repo, filename):
    path = os.path.join(repo, filename)
    rows = pd.read_csv(path)
    return rows.set_index("index")


def show_overall_helper(noctx_correct, ctx_correct, total):
    print("=" * 64)
    print(f"E11 knowledge-context screen — gemini-3.5-flash, {total} items (paired)")
    print("=" * 64)
    print(f"overall acc: no-context {100*noctx_correct.mean():.1f}%  ->  +primer {100*ctx_correct.mean():.1f}%")


def show_rates_helper(noctx_correct, rescued, broke):
    nwrong = int((~noctx_correct).sum())
    nright = int(noctx_correct.sum())

    #a rate only makes sense if there was something to rescue or break
    rescue_rate = 0
    break_rate = 0
    if nwrong:
        rescue_rate = rescued / nwrong
    if nright:
        break_rate = broke / nright

    rlo, rhi = wilson(rescued, nwrong)
    blo, bhi = wilson(broke, nright)
    print(f"\n>>> RESCUE rate (of {nwrong} misses): {100*rescue_rate:.0f}% [{rlo:.0f}-{rhi:.0f}]")
    print(f">>> BREAK  rate (of {nright} correct): {100*break_rate:.0f}% [{blo:.0f}-{bhi:.0f}]")
    print(f">>> SIGNAL = rescue - break = {100*(rescue_rate-break_rate):+.0f} pts "
          f"(churn null ~= 0; clearly positive => dig deeper)")


def show_rescue_by_dimension_helper(sel, noctx_correct, ctx_correct):
    print("\nrescue by dimension (misses only):")
    for dim in DIMS:
        #only the questions in this group that were wrong before
        in_group = sel["category"].str.contains(dim)
        miss_mask = in_group & ~noctx_correct
        fixed_here = miss_mask & ctx_correct
        n_dim = int(miss_mask.sum())
        rescued_dim = int(fixed_here.sum())
        if n_dim:
            print(f"  {dim:6} rescued {rescued_dim}/{n_dim} ({100*rescued_dim/n_dim:.0f}%)")


def show_canary_helper(sel, noctx_correct, ctx_correct):
    canary = sel["is_canary"].astype(bool)
    canary_miss = canary & ~noctx_correct
    print(f"\ncanary (FDI/count Qs whose answer is in the primer): "
          f"misses {int(canary_miss.sum())}, rescued {int((canary_miss & ctx_correct).sum())} "
          f"-> if this is ~0, the model isn't using the context at all")


#only checks questions in both runs before counting what changed
def main():
    folder = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(folder)
    noctx_df = read_run_helper(repo, NOCTX)
    ctx_df = read_run_helper(repo, CTX)
    sel = read_run_helper(repo, SEL)

    #line up the questions before checking answers
    common = set(noctx_df.index) & set(ctx_df.index)
    idx = sorted(common)
    noctx_df = noctx_df.loc[idx]
    ctx_df = ctx_df.loc[idx]
    sel = sel.loc[idx]
    noctx_correct = noctx_df["correct"].astype(bool)
    ctx_correct = ctx_df["correct"].astype(bool)

    show_overall_helper(noctx_correct, ctx_correct, len(idx))

    #count the answers that flipped each way
    fixed = ~noctx_correct & ctx_correct
    lost = noctx_correct & ~ctx_correct
    rescued = int(fixed.sum())
    broke = int(lost.sum())
    print(f"paired flips: rescued {rescued}, broke {broke}, net {rescued-broke:+d}, "
          f"McNemar p={mcnemar(rescued, broke):.3f}")

    show_rates_helper(noctx_correct, rescued, broke)

    #the notes practically give away the canary answers so check those separately
    show_rescue_by_dimension_helper(sel, noctx_correct, ctx_correct)
    show_canary_helper(sel, noctx_correct, ctx_correct)


#only compares the primer runs when started directly
if __name__ == "__main__":
    main()
