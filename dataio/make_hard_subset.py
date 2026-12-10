#hard here means both gpt-4o and gemini 2.5 got it wrong
#sets the smaple size to 50 and fixes the seed
import os
import random
import pandas as pd

SHUFFLED = "data/closed_ended_shuffled.parquet"
GPT4O = "results/closed_ended/position_bias/gpt-4o-2024-11-20__coax-direct-k0__shuffled__n491.csv"
GEM25 = "results/closed_ended/position_bias/gemini-2.5-flash__coax-direct-k0__shuffled__n491.csv"
OUT_PARQUET = "data/closed_ended_hard50_shuffled.parquet"
OUT_MANIFEST = "results/closed_ended/cot_length/hard50_manifest.csv"
OPTS = ["option1", "option2", "option3", "option4"]
SEED = 20260707
N = 50


#returns the ids of the questions this model missed
def wrong_indices(csv_path, repo):
    df = pd.read_csv(os.path.join(repo, csv_path))
    is_wrong = ~df["correct"].astype(bool)
    ids = df.loc[is_wrong, "index"]
    return set(ids.astype(int))


def missing_options_helper(rows):
    missing = rows[OPTS].isna()
    by_column = missing.sum()
    return int(by_column.sum())

def pick_sample_helper(df, hard):
    #use the same seed so we get the same questions each time
    rng = random.Random(SEED)
    sample = rng.sample(hard, N)
    picked = sorted(sample)
    selected = df.loc[picked]
    sub = selected.reset_index(drop=True).copy()
    assert len(sub) == N
    assert missing_options_helper(sub) == 0
    return picked, sub


def save_subset_helper(repo, sub):
    parquet_dir = os.path.join(repo, os.path.dirname(OUT_PARQUET)) or "."
    os.makedirs(parquet_dir, exist_ok=True)
    sub.to_parquet(os.path.join(repo, OUT_PARQUET), index=False)

    #the manifest lists which questions were picked
    man = sub[["index", "category", "answer", "question"]].copy()
    man = man.rename(columns={"answer": "answer_key_shuffled"})
    os.makedirs(os.path.join(repo, os.path.dirname(OUT_MANIFEST)), exist_ok=True)
    man.sort_values("index").to_csv(os.path.join(repo, OUT_MANIFEST), index=False)


#picks 50 from the questions both missed and checks the mix of letters
def main():
    folder = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(folder)
    path = os.path.join(repo, SHUFFLED)
    rows = pd.read_parquet(path)
    df = rows.set_index("index", drop=False)
    assert missing_options_helper(df) == 0, "shuffled source has NaN options"

    #hard means both models got it wrong
    wrong_gpt4o = wrong_indices(GPT4O, repo)
    wrong_gem25 = wrong_indices(GEM25, repo)
    hard = sorted(wrong_gpt4o & wrong_gem25)
    print(f"gpt-4o wrong {len(wrong_gpt4o)} | gemini-2.5 wrong {len(wrong_gem25)} | "
          f"intersection(hard) {len(hard)}")
    assert len(hard) >= N, f"only {len(hard)} hard items, need {N}"

    picked, sub = pick_sample_helper(df, hard)
    save_subset_helper(repo, sub)

    print(f"wrote {OUT_PARQUET}: {N} items (seed {SEED})")
    print(f"wrote {OUT_MANIFEST}")
    print(f"  indices: {picked}")
    print(f"  key dist on the 50: {sub['answer'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
