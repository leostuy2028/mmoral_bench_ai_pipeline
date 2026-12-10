#groups questions by how the 3 models answered compared to the key
#sets how many questions to take from each group
import os
import re
import random
import pandas as pd
from collections import Counter

CLOSED = "data/closed_ended.parquet"
OPEN = "data/open_ended.parquet"
SHUF = {
    "gpt4o": "results/closed_ended/position_bias/gpt-4o-2024-11-20__coax-direct-k0__shuffled__n491.csv",
    "g25": "results/closed_ended/position_bias/gemini-2.5-flash__coax-direct-k0__shuffled__n491.csv",
    "g35": "results/closed_ended/position_bias/gemini-3.5-flash__coax-direct-k0__shuffled__n491.csv",
}
ORIG = {
    "gpt4o": "results/closed_ended/gpt-4o-2024-11-20__coax-direct-k0__whole__n491.csv",
    "g25": "results/closed_ended/position_bias/gemini-2.5-flash__coax-direct-k0__whole__n491.csv",
    "g35": "results/closed_ended/position_bias/gemini-3.5-flash__coax-direct-k0__whole__n491.csv",
}
OUT = "results/dentist_audit/survey_manifest.csv"
SEED = 20260707
N_T1, N_T2, N_T3, N_C = 25, 15, 10, 10
N_OPEN_PROSE, N_OPEN_COORD = 15, 0


#looks for box coordinates since the dentist needs a written answer to check
def is_coord(value):
    text = str(value)
    if "box_2d" in text:
        return True
    if re.search(r"\[\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\]", text):
        return True
    if text.strip().startswith(("[{", '{"', "{'")):
        return True
    return False


#matches saved answers by question #
def load(rel_path, repo):
    full_path = os.path.join(repo, rel_path)
    return pd.read_csv(full_path).set_index("index")


#checks which models agreed with the key on the same question
def buckets(data_by_model, idx):
    key_series = data_by_model["gpt4o"]["answer"]
    out = {}
    for i in idx:
        key = key_series[i]
        preds = [
            data_by_model["gpt4o"].loc[i, "predicted"],
            data_by_model["g25"].loc[i, "predicted"],
            data_by_model["g35"].loc[i, "predicted"],
        ]
        votes = Counter(preds)
        top, top_count = votes.most_common(1)[0]
        agree_with_key = 0
        for prediction in preds:
            if prediction == key:
                agree_with_key += 1
        if top_count == 3 and top != key:
            out[i] = "T1"
        elif top_count == 2 and top != key and agree_with_key < 2:
            out[i] = "T2"
        elif top_count == 3 and top == key:
            out[i] = "C"
        elif agree_with_key >= 2:
            out[i] = "B"
        else:
            out[i] = "T3"
    return pd.Series(out)


#same seed and starting order gives the same sample
def take(rng, pool, count):
    sorted_pool = sorted(pool)
    size = min(count, len(sorted_pool))
    picked = rng.sample(sorted_pool, size)
    return set(picked)


#reads both option orders for each of the 3 models
def load_model_predictions(repo):
    shuffled_dfs = {}
    for name, path in SHUF.items():
        shuffled_dfs[name] = load(path, repo)
    orig_dfs = {}
    for name, path in ORIG.items():
        orig_dfs[name] = load(path, repo)
    return shuffled_dfs, orig_dfs


def find_items_with_none_option(closed):
    opt_cols = ["option1", "option2", "option3", "option4"]
    has_none = closed[opt_cols].eq("None").any(axis=1)
    return set(closed.index[has_none])


def group_ids_helper(groups, label):
    matches = groups == label
    return set(groups[matches].index)

#checks t1 in both orders first so we dont pick the same question twice
def select_closed_items(rng, shuffled_buckets, orig_buckets, valid):
    original = group_ids_helper(orig_buckets, "T1")
    shuffled = group_ids_helper(shuffled_buckets, "T1")
    t1_pool = shuffled & original & valid
    bucket_t1 = take(rng, t1_pool, N_T1)

    #leave enough room for the last two groups
    remaining = valid - bucket_t1
    t2_pool = group_ids_helper(shuffled_buckets, "T2") & remaining
    t2_size = 60 - len(bucket_t1) - N_T3 - N_C
    bucket_t2 = take(rng, t2_pool, t2_size)

    remaining = remaining - bucket_t2
    t3_pool = group_ids_helper(shuffled_buckets, "T3") & remaining
    bucket_t3 = take(rng, t3_pool, N_T3)

    remaining = remaining - bucket_t3
    c_pool = group_ids_helper(shuffled_buckets, "C") & remaining
    bucket_c = take(rng, c_pool, N_C)

    return bucket_t1, bucket_t2, bucket_t3, bucket_c


#keeps the choices and correct letter together for each survey question
def build_closed_rows(closed, bucket_items):
    rows = []
    for bucket, indexes in bucket_items:
        for i in sorted(indexes):
            row = closed.loc[i]
            rows.append({
                "task_type": "closed", "bucket": bucket, "index": int(i),
                "category": row["category"], "question": row["question"],
                "A": row["option1"], "B": row["option2"], "C": row["option3"], "D": row["option4"],
                "answer_key": row["answer"], "reference_answer": "",
            })
    return rows


#6 pathology questions and 9 others with written answers
def load_open_items(repo):
    open_df = pd.read_parquet(os.path.join(repo, OPEN)).set_index("index", drop=False)
    open_df["coord"] = open_df["answer"].map(is_coord)
    open_df = open_df[open_df["category"] != "Report"]
    return open_df


def select_open_items(rng, open_df):
    prose = open_df[~open_df["coord"]]
    prose_patho = set(prose.index[prose["category"].str.contains("Patho")])
    prose_rest = set(prose.index) - prose_patho
    open_prose_ids = take(rng, prose_patho, 6) | take(rng, prose_rest, N_OPEN_PROSE - 6)
    open_coord_ids = take(rng, set(open_df.index[open_df["coord"]]), N_OPEN_COORD)
    return open_prose_ids, open_coord_ids


def build_open_rows(open_df, open_prose_ids, open_coord_ids):
    rows = []
    for bucket, indexes in [("prose", open_prose_ids), ("coord", open_coord_ids)]:
        for i in sorted(indexes):
            row = open_df.loc[i]
            rows.append({
                "task_type": "open", "bucket": bucket, "index": int(i),
                "category": row["category"], "question": row["question"],
                "A": "", "B": "", "C": "", "D": "",
                "answer_key": "", "reference_answer": row["answer"],
            })
    return rows


#c131 and o131 could be two different questions so keep the letter in the id
def assemble_manifest(rows):
    manifest = pd.DataFrame(rows)
    manifest["_blk"] = (manifest["task_type"] == "open").astype(int)
    manifest = manifest.sample(frac=1, random_state=SEED).sort_values("_blk", kind="stable")
    manifest = manifest.drop(columns="_blk")
    manifest.insert(0, "survey_order", range(1, len(manifest) + 1))
    manifest.insert(1, "item_id", manifest["task_type"].str[0] + manifest["index"].astype(str))
    return manifest


def write_manifest(repo, manifest):
    os.makedirs(os.path.join(repo, os.path.dirname(OUT)), exist_ok=True)
    manifest.to_csv(os.path.join(repo, OUT), index=False)


def print_summary(manifest):
    print(f"wrote {OUT}: {len(manifest)} items")
    closed_rows = manifest[manifest.task_type == "closed"]
    open_rows = manifest[manifest.task_type == "open"]
    print("  closed buckets:", closed_rows["bucket"].value_counts().to_dict())
    print("  open buckets:  ", open_rows["bucket"].value_counts().to_dict())
    print("  unique item_id check (should be 0):", int(manifest["item_id"].duplicated().sum()))
    print("  within-closed dup index (should be 0):", int(closed_rows["index"].duplicated().sum()))


#leaves out "none" since the survey already has a none of these button
def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rng = random.Random(SEED)
    closed = pd.read_parquet(os.path.join(repo, CLOSED)).set_index("index", drop=False)
    shuffled_dfs, orig_dfs = load_model_predictions(repo)
    idx = shuffled_dfs["gpt4o"].index

    valid = set(idx) - find_items_with_none_option(closed)

    shuffled_buckets = buckets(shuffled_dfs, idx)
    orig_buckets = buckets(orig_dfs, idx)
    bucket_t1, bucket_t2, bucket_t3, bucket_c = select_closed_items(
        rng, shuffled_buckets, orig_buckets, valid)
    bucket_items = [("T1", bucket_t1), ("T2", bucket_t2), ("T3", bucket_t3), ("C", bucket_c)]
    rows = build_closed_rows(closed, bucket_items)

    open_df = load_open_items(repo)
    open_prose_ids, open_coord_ids = select_open_items(rng, open_df)
    rows += build_open_rows(open_df, open_prose_ids, open_coord_ids)

    manifest = assemble_manifest(rows)
    write_manifest(repo, manifest)
    print_summary(manifest)


if __name__ == "__main__":
    main()
