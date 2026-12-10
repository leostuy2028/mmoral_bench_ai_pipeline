#key says no bone loss on 88/106. check where both models disagree
#same seed so the survey picks the same images again
import os
import re
import random
import pandas as pd

OPEN = "data/open_ended.parquet"
GPT = "results/open/batched_gpt5mini_answers.csv"
GEM = "results/open/batched_gemini35_plain578_answers.csv"
OUT = "results/dentist_audit/boneloss_manifest.csv"
SEED = 20260718
N_DISAGREE, N_KEY_POS, N_AGREE_NORM = 12, 5, 3

COUNT_TEST = ["016640.jpg", "017148.jpg", "018174.jpg"]


#checks if the sentence actually says there's bone loss
def says_loss(text):
    text = str(text).lower()
    has_loss_word = bool(re.search(r"bone loss|resorption|periodont", text))
    negates_loss = bool(re.search(r"no (apparent )?(bone loss|resorption|significant)", text))
    return has_loss_word and not negates_loss


#gets 28 from "28 teeth are visualized"
def gt_count(text):
    match = re.search(r"\b(\d{1,2})\s+teeth\s+(?:are\s+)?(?:visualized|present|detected)", str(text), re.I)
    if match:
        return int(match.group(1))
    return None


#sorts before picking random images so the seed gives the same ones
def take(rng, pool, count):
    pool = sorted(pool)
    size = min(count, len(pool))
    picked = rng.sample(pool, size)
    return set(picked)


def most_common_count(values):
    return int(values.mode().iloc[0])


def join_refs(values):
    #keep each answer once
    unique = set()
    for value in values:
        unique.add(str(value))
    return " || ".join(sorted(unique))


def stance_helper(has_loss):
    if has_loss:
        return "loss"
    return "none"


def load_answers_helper(repo):
    open_df = pd.read_parquet(os.path.join(repo, OPEN))[["index", "image_name", "question", "answer"]]
    gpt_answers = pd.read_csv(os.path.join(repo, GPT))[["index", "answer"]].rename(columns={"answer": "gpt"})
    gem_answers = pd.read_csv(os.path.join(repo, GEM))[["index", "answer"]].rename(columns={"answer": "gem"})

    #put both models' answers next to the reference
    combined = open_df.merge(gpt_answers, on="index").merge(gem_answers, on="index")
    return open_df, combined


def find_bone_rows_helper(combined):
    #only the questions about bone
    bone_rows = combined[combined.question.str.contains(
        "bone loss|bone architecture|jawbone|bone", case=False)].copy()
    bone_rows["key_loss"] = bone_rows.answer.map(says_loss)
    bone_rows["gpt_loss"] = bone_rows.gpt.map(says_loss)
    bone_rows["gem_loss"] = bone_rows.gem.map(says_loss)
    return bone_rows


def summarize_by_image_helper(bone_rows):
    #an image counts as bone loss if any of its questions say so
    by_image = bone_rows.groupby("image_name").agg(
        key_loss=("key_loss", "max"), gpt_loss=("gpt_loss", "max"), gem_loss=("gem_loss", "max"),
        refs=("answer", join_refs), nq=("index", "size")).reset_index()
    return by_image


def count_by_image_helper(open_df):
    #use the tooth count that shows up most for each image
    open_df["gtc"] = open_df.answer.map(gt_count)
    has_count = open_df.dropna(subset=["gtc"])
    groups = has_count.groupby("image_name")
    common_counts = groups["gtc"].agg(most_common_count)
    return common_counts.to_dict()


def selected_rows_helper(sel, by_image, countmap, selected):
    #keeps why we picked the iamge separate from what the dentist sees
    rows = []
    for bucket, names in sel.items():
        for name in sorted(names):
            row = by_image[by_image.image_name == name].iloc[0]
            selected.add(name)
            entry = {}
            entry["image_name"] = name
            entry["bucket"] = bucket
            entry["key_stance"] = stance_helper(row.key_loss)
            entry["gpt_stance"] = stance_helper(row.gpt_loss)
            entry["gem_stance"] = stance_helper(row.gem_loss)
            entry["n_bone_q"] = int(row.nq)
            entry["gt_count"] = countmap.get(name, "")
            entry["reference_answers"] = row.refs
            rows.append(entry)
    return rows


def count_test_rows_helper(bone_rows, countmap, selected):
    rows = []
    for name in COUNT_TEST:
        if name in selected:
            continue
        sub = bone_rows[bone_rows.image_name == name]
        #some count questions have no bone loss question
        key_stance = "n/a"
        reference_answers = ""
        if len(sub):
            key_stance = stance_helper(sub.key_loss.max())
            reference_answers = join_refs(sub.answer)

        entry = {}
        entry["image_name"] = name
        entry["bucket"] = "COUNT_TEST"
        entry["key_stance"] = key_stance
        entry["gpt_stance"] = "n/a"
        entry["gem_stance"] = "n/a"
        entry["n_bone_q"] = int(len(sub))
        entry["gt_count"] = countmap.get(name, "")
        entry["reference_answers"] = reference_answers
        rows.append(entry)
        selected.add(name)
    return rows


def number_items_helper(rows):
    #mixes the groups before numbering them so the order doesnt give it away
    man = pd.DataFrame(rows).sample(frac=1, random_state=SEED).reset_index(drop=True)
    man.insert(0, "survey_order", range(1, len(man) + 1))
    item_ids = []
    for i in range(1, len(man) + 1):
        item_ids.append("bl%02d" % i)
    man.insert(1, "item_id", item_ids)
    return man


#matches the models' saved answers to the x-ray they were about
def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rng = random.Random(SEED)
    open_df, combined = load_answers_helper(repo)
    bone_rows = find_bone_rows_helper(combined)
    by_image = summarize_by_image_helper(bone_rows)
    countmap = count_by_image_helper(open_df)

    #picks images from the disagreement group and both controls
    key_none = by_image[~by_image.key_loss]
    disagree = set(key_none[key_none.gpt_loss & key_none.gem_loss].image_name)
    agree = set(key_none[~key_none.gpt_loss & ~key_none.gem_loss].image_name)
    keypos = set(by_image[by_image.key_loss].image_name)

    sel = {}
    sel["DISAGREE"] = take(rng, disagree, N_DISAGREE)
    sel["AGREE_NORM"] = take(rng, agree, N_AGREE_NORM)
    sel["KEY_POS"] = take(rng, keypos, N_KEY_POS)

    selected = set()
    rows = selected_rows_helper(sel, by_image, countmap, selected)
    rows += count_test_rows_helper(bone_rows, countmap, selected)
    man = number_items_helper(rows)

    os.makedirs(os.path.join(repo, os.path.dirname(OUT)), exist_ok=True)
    man.to_csv(os.path.join(repo, OUT), index=False)
    print(f"wrote {OUT}: {len(man)} images")
    print("  buckets:", man["bucket"].value_counts().to_dict())
    print("  gt_count present on %d/%d images" % (int((man.gt_count != '').sum()), len(man)))
    print("  (available pools: DISAGREE %d, AGREE_NORM %d, KEY_POS %d)"
          % (len(disagree), len(agree), len(keypos)))


if __name__ == "__main__":
    main()
