#keep some it got right too in case the notes mess those up
#20 missed canaries + 80 other misses + 30 corect = 130
import os
import random
import pandas as pd

BASE = "results/closed_ended/position_bias/gemini-3.5-flash__coax-direct-k0__shuffled__n491.csv"
SHUF = "data/closed_ended_shuffled.parquet"
OUT_SEL = "results/closed_ended/knowledge_context/e11_selection.csv"
OUT_PARQUET = "data/closed_ended_e11_sel.parquet"
SEED = 20260707
DIMS = ("Teeth", "Patho", "HisT", "Jaw")
CANARY = "how many|number of|numbering|which tooth|which teeth|fdi"
N_MISS_CANARY, N_MISS_OTHER, N_CORRECT = 20, 80, 30


#only keeps the categories the dental notes cover
def is_relevant_dim(category):
    for dim in DIMS:
        if dim in str(category):
            return True
    return False


def split_misses_helper(miss, canary_idx):
    #keep the missed canary questions in their own group
    miss_canary = []
    miss_other = []
    for item in miss:
        if item in canary_idx:
            miss_canary.append(item)
        else:
            miss_other.append(item)
    return miss_canary, miss_other


def sample_misses_helper(rng, miss_canary, miss_other):
    #take fewer if a group is smaller than we wanted
    canary_count = min(N_MISS_CANARY, len(miss_canary))
    other_count = min(N_MISS_OTHER, len(miss_other))
    sample_miss_canary = rng.sample(miss_canary, canary_count)
    sample_miss_other = rng.sample(miss_other, other_count)
    return set(sample_miss_canary) | set(sample_miss_other)


def save_selection_helper(repo, sel, base, is_correct, canary_idx):
    #saves which questions were canaries and how gemini did the first time
    man = pd.DataFrame({"index": sel})
    man["category"] = man["index"].map(base["category"])
    man["heuristic_correct"] = man["index"].map(is_correct)
    man["is_canary"] = man["index"].isin(canary_idx)
    os.makedirs(os.path.join(repo, os.path.dirname(OUT_SEL)), exist_ok=True)
    man.to_csv(os.path.join(repo, OUT_SEL), index=False)
    return man


#uses gemini's earlier answers to pick the groups before giving it the notes
def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base = pd.read_csv(os.path.join(repo, BASE)).set_index("index")
    shuffled = pd.read_parquet(os.path.join(repo, SHUF)).set_index("index", drop=False)
    base["rel"] = base["category"].map(is_relevant_dim)

    #canary questions are the counting and numbering ones
    questions = shuffled["question"].str.lower()
    matches = questions.str.contains(CANARY)
    canary_idx = set(shuffled.index[matches])

    rng = random.Random(SEED)
    is_correct = base["correct"].astype(bool)
    miss_mask = (~is_correct) & base["rel"]
    corr_mask = is_correct & base["rel"]
    miss = list(base.index[miss_mask])
    corr = list(base.index[corr_mask])
    miss_canary, miss_other = split_misses_helper(miss, canary_idx)

    sel_miss = sample_misses_helper(rng, miss_canary, miss_other)
    sel_corr = set(rng.sample(corr, N_CORRECT))
    sel = sorted(sel_miss | sel_corr)

    man = save_selection_helper(repo, sel, base, is_correct, canary_idx)

    shuffled.loc[sel].reset_index(drop=True).to_parquet(os.path.join(repo, OUT_PARQUET), index=False)
    print(f"selected {len(sel)}: misses {len(sel_miss)} + correct {len(sel_corr)} | canary {int(man['is_canary'].sum())}")
    print(f"wrote {OUT_SEL} + {OUT_PARQUET}")


if __name__ == "__main__":
    main()
