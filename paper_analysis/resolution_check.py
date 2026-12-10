#getting the same score at both sizes doesnt mean it got the same questions right
#same 130 questions at both sizes with and wihtout the primer
import os
import sys
import math
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

DIR = "results/closed_ended/knowledge_context"
F = {
    "full_noctx": f"{DIR}/gemini-3.5-flash__coax-direct-noctx__e11sel__n130.csv",
    "full_ctx":   f"{DIR}/gemini-3.5-flash__coax-direct-ctx-opgprimer__e11sel__n130.csv",
    "px768_noctx": f"{DIR}/gemini-3.5-flash__coax-direct-noctx-px768__e11sel__n130.csv",
    "px768_ctx":   f"{DIR}/gemini-3.5-flash__coax-direct-ctx-opgprimer-px768__e11sel__n130.csv",
}


#estimates the tokens from how many image tiles gemini needs
def load(repo, k):
    path = os.path.join(repo, F[k])
    rows = pd.read_csv(path)
    return rows.set_index("index")


def gem_tokens(width, height):
    if max(width, height) <= 384:
        return 258
    #each tile costs 258 tokens
    columns = math.ceil(width / 768)
    rows = math.ceil(height / 768)
    tiles = columns * rows
    return tiles * 258


def accuracy_helper(rows, items):
    correct = rows.loc[items, "correct"]
    return correct.mean() * 100


def predictions_helper(rows, items):
    letters = rows.loc[items, "predicted"]
    return letters.astype(str)


#checks how much the primer changed the score at this size
def signal(noctx, ctx, idx):
    noctx_correct = noctx.loc[idx, "correct"].astype(bool)
    ctx_correct = ctx.loc[idx, "correct"].astype(bool)
    #how many answers changed in each direction?
    fixed = ~noctx_correct & ctx_correct
    lost = noctx_correct & ~ctx_correct
    rescued = int(fixed.sum())
    broke = int(lost.sum())

    result = {}
    result["noctx_acc"] = round(100 * noctx_correct.mean(), 1)
    result["ctx_acc"] = round(100 * ctx_correct.mean(), 1)
    result["rescued"] = rescued
    result["broke"] = broke
    result["net"] = rescued - broke
    return result


def show_accuracy_helper(dfs, idx):
    print("\nAccuracy:")
    for arm in ["noctx", "ctx"]:
        full_acc = accuracy_helper(dfs[f"full_{arm}"], idx)
        px_acc = accuracy_helper(dfs[f"px768_{arm}"], idx)
        print(f"  {arm:6}: full-res {full_acc:5.1f}%   768px {px_acc:5.1f}%   (Δ {px_acc-full_acc:+.1f})")


def show_signal_helper(dfs, idx):
    print("\nSignal (noctx -> +primer):")
    for res in ["full", "px768"]:
        sig = signal(dfs[f"{res}_noctx"], dfs[f"{res}_ctx"], idx)
        print(f"  {res:6}: {sig['noctx_acc']}% -> {sig['ctx_acc']}%   rescued {sig['rescued']} / broke {sig['broke']} (net {sig['net']:+d})")


def show_agreement_helper(dfs, idx):
    print("\nPer-item agreement with full-res (does downscaling change the answer?):")
    cat = dfs["full_noctx"].loc[idx, "category"]
    for arm in ["noctx", "ctx"]:
        full_pred = predictions_helper(dfs[f"full_{arm}"], idx)
        px_pred = predictions_helper(dfs[f"px768_{arm}"], idx)
        agree = (full_pred == px_pred)
        print(f"  {arm:6}: {100*agree.mean():.0f}% ({int(agree.sum())}/{len(idx)})")

        #only break the no primer run down by question group
        if arm == "noctx":
            for dim in ["Teeth", "Patho", "HisT", "Jaw"]:
                mask = cat.str.contains(dim)
                if mask.sum():
                    print(f"          {dim:6} {100*agree[mask].mean():.0f}% (n={int(mask.sum())})")


def show_1024_check_helper(repo, dfs, idx):
    #tries 1024 as a middle size if 768 lost too much detail
    p1024 = os.path.join(repo, DIR, "gemini-3.5-flash__coax-direct-noctx-px1024__e11sel__n130.csv")
    if not os.path.exists(p1024):
        return

    df1024 = pd.read_csv(p1024).set_index("index")
    common_idx = sorted(set(df1024.index) & set(idx))
    full_pred = predictions_helper(dfs["full_noctx"], common_idx)
    smaller_pred = predictions_helper(df1024, common_idx)
    agree = full_pred == smaller_pred
    print(f"\nE11 no-context agreement vs full-res (within-session, clean):")
    print(f"  1024px: {100*agree.mean():.0f}% ({int(agree.sum())}/{len(common_idx)})   "
          f"acc {df1024.loc[common_idx,'correct'].mean()*100:.1f}%   [768px was 76%, acc 33.8%]")


def show_whole_491_check_helper(repo):
    #checks all 491. full size run was a day earlier so that could affect it too
    full_path = os.path.join(repo, "results/closed_ended/position_bias/gemini-3.5-flash__coax-direct-k0__shuffled__n491.csv")
    px_path = os.path.join(repo, "results/closed_ended/resolution/gemini-3.5-flash__coax-direct-noctx-px768__shuffled__n491.csv")
    if not os.path.exists(px_path):
        return

    full_df = pd.read_csv(full_path).set_index("index")
    px_df = pd.read_csv(px_path).set_index("index")
    common_idx = sorted(set(full_df.index) & set(px_df.index))
    original = predictions_helper(full_df, common_idx)
    smaller = predictions_helper(px_df, common_idx)
    agree = original == smaller
    print(f"\nWHOLE-491 (unbiased), 768px vs full-res:")
    print(f"  accuracy: full-res {full_df.loc[common_idx,'correct'].mean()*100:.1f}%  ->  768px {px_df.loc[common_idx,'correct'].mean()*100:.1f}%")
    print(f"  per-item agreement: {100*agree.mean():.0f}% ({int(agree.sum())}/{len(common_idx)})  "
          f"[CAVEAT: full-res baseline is 1 day old, so this mixes resolution + drift]")


def show_token_estimate_helper(repo):
    #adds up the tokens for the same 130 x-rays before and after shrinking them
    closed_e11 = pd.read_parquet(os.path.join(repo, "data/closed_ended_e11_sel.parquet"))
    import base64
    import io
    from PIL import Image
    full_t = px_t = 0
    for img_b64 in closed_e11["image"]:
        #read the image size before shrinking it
        raw = base64.b64decode(str(img_b64))
        image_file = io.BytesIO(raw)
        with Image.open(image_file) as image:
            width, height = image.size
        full_t += gem_tokens(width, height)

        #the longest side becomes 768 unless it is already smaller
        longest_side = max(width, height)
        scale = min(1, 768 / longest_side)
        new_width = int(width * scale)
        new_height = int(height * scale)
        px_t += gem_tokens(new_width, new_height)
    print(f"\nEst. Gemini image tokens over the {len(closed_e11)} items: full {full_t} -> 768px {px_t} "
          f"({full_t/px_t:.1f}x cheaper images)")


#compares the actual letters too. two blank replies would still count as matching
def main():
    folder = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(folder)
    dfs = {}
    for name in F:
        dfs[name] = load(repo, name)

    #keep questions that show up in every file
    all_indexes = []
    for rows in dfs.values():
        all_indexes.append(set(rows.index))
    common = set.intersection(*all_indexes)
    idx = sorted(common)
    print("=" * 60)
    print(f"768px vs full-res — §5.4 E11 reproduction ({len(idx)} items)")
    print("=" * 60)

    show_accuracy_helper(dfs, idx)
    show_signal_helper(dfs, idx)
    show_agreement_helper(dfs, idx)
    show_1024_check_helper(repo, dfs, idx)
    show_whole_491_check_helper(repo)
    show_token_estimate_helper(repo)


#only runs the size check if run directly
if __name__ == "__main__":
    main()
