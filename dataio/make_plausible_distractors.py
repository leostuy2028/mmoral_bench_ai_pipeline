#could rule out some choices just from reading the question without an x-ray
#checks for tooth numbers when sorting the answer choices
import argparse
import json
import os
import random
import re

import pandas as pd

OPTS = ["option1", "option2", "option3", "option4"]
FDI = re.compile(r"#?\b[1-4][1-8]\b")


#a count like "28 teeth" could get mistaken for tooth #28
def answer_type(text):
    s = str(text).strip().lower()
    if re.fullmatch(r"\d+", s):
        return "count"
    if FDI.search(s):
        return "tooth_codes"
    if re.search(r"\b(no|mild|moderate|severe)\b.*\bloss\b|\bbone loss\b", s):
        return "bone_loss_severity"
    if s in ("yes", "no", "not mentioned", "none", "absent", "present"):
        return "polar"
    if re.search(r"sinus|canal|cavity|condyle|ramus|fossa|septum|arch", s):
        return "anatomy"
    return "prose"


#"no bone loss" and "no apparent bone loss" are basically the smae choice
def word_set(text):
    cleaned = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    return set(cleaned.split())


def restates_key(key_words, candidate_words):
    if not key_words or not candidate_words:
        return False
    overlap = len(key_words & candidate_words) / len(key_words | candidate_words)
    key_joined = " ".join(sorted(key_words))
    candidate_joined = " ".join(sorted(candidate_words))
    return overlap >= 0.5 or key_joined in candidate_joined or candidate_joined in key_joined


def restates_a_picked_option(candidate_words, chosen_words):
    union = candidate_words | chosen_words
    overlap = len(candidate_words & chosen_words) / max(1, len(union))
    return overlap >= 0.5


def uses_seen_code_helper(codes, seen):
    for code in codes:
        number = code.lstrip("#")
        if number in seen:
            return True
    return False


def repeats_choice_helper(words, picked):
    for choice in picked:
        other_words = word_set(choice)
        if restates_a_picked_option(words, other_words):
            return True
    return False


#needs 3 different wrong choices that also aren't true for this x-ray
def pick_distractors(pool, key, seen, rng):
    size = min(len(pool), 120)
    candidates = rng.sample(pool, k=size)
    key_words = word_set(key)
    picked = []
    for cand in candidates:
        candidate_text = cand.strip()
        if candidate_text.lower() == key.strip().lower():
            continue
        codes = FDI.findall(candidate_text.lower())
        if uses_seen_code_helper(codes, seen):
            continue
        if not codes and len(candidate_text) > 12 and candidate_text.lower() in seen:
            continue
        candidate_words = word_set(candidate_text)
        if restates_key(key_words, candidate_words):
            continue
        if repeats_choice_helper(candidate_words, picked):
            continue
        picked.append(candidate_text)
        if len(picked) == 3:
            break
    return picked


#groups real answers by type so a count gets other counts as choices
def compute_key_text_and_type(row):
    letter = str(row.answer).strip().upper()
    option_col = OPTS["ABCD".index(letter)]
    key = str(row[option_col]).strip()
    return key, answer_type(key)


def join_answer_texts(answers):
    texts = [str(answer) for answer in answers]
    return " ".join(texts).lower()


def build_reference_lookup(open_df):
    grouped = open_df.groupby("image_name").answer.apply(join_answer_texts)
    return grouped.to_dict()


def build_pools(key_text_list, key_type_list):
    pools = {}
    for target_type in set(key_type_list):
        matches = set()
        for text, typ in zip(key_text_list, key_type_list):
            if typ == target_type:
                matches.add(text)
        pools[target_type] = sorted(matches)
    return pools


#checks how many choices we actually have for each type
def print_pool_report(pools):
    print("pool of real answers per type:")
    for typ, pool in sorted(pools.items(), key=lambda kv: -len(kv[1])):
        print(f"  {typ:20} {len(pool):4d} distinct real answers")


def other_answers_helper(pools, typ, key):
    #leave the correct answer out of the other choices
    pool = []
    correct_text = key.strip().lower()
    for text in pools.get(typ, []):
        if text.strip().lower() != correct_text:
            pool.append(text)
    return pool


def manifest_row_helper(row, typ, key, opts, ans):
    old_choices = []
    for column in OPTS:
        old_choices.append(str(row[column]))

    manifest_row = {}
    manifest_row["index"] = row["index"]
    manifest_row["key_type"] = typ
    manifest_row["key"] = key
    manifest_row["new_options"] = "|".join(opts)
    manifest_row["new_answer"] = ans
    manifest_row["old_options"] = "|".join(old_choices)
    return manifest_row


#only replace the wrong choices if we found enough of them
def rewrite_item(row, img_col, pools, ref, rng):
    key, typ = row.key_text, row.key_type
    pool = other_answers_helper(pools, typ, key)
    seen = str(ref.get(row[img_col], "")).lower()
    picked = pick_distractors(pool, key, seen, rng)

    #keep the question as it was if there are not three good choices
    if len(picked) < 3:
        opts = []
        for col in OPTS:
            opts.append(row[col])
        ans = str(row.answer).strip().upper()
        return opts, ans, None

    #mix the correct answer in with the new choices
    opts = picked + [key]
    rng.shuffle(opts)
    position = opts.index(key)
    ans = "ABCD"[position]
    manifest_row = manifest_row_helper(row, typ, key, opts, ans)
    return opts, ans, manifest_row


def read_args_helper():
    ap = argparse.ArgumentParser()
    ap.add_argument("--closed", default="data/closed_ended_shuffled.parquet")
    ap.add_argument("--open", default="data/open_ended.parquet")
    ap.add_argument("--out", default="data/closed_ended_plausible.parquet")
    ap.add_argument("--manifest", default="results/closed_ended/plausible_distractors.csv")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def add_key_columns_helper(cl):
    #work out the text and type of each correct answer
    key_text, key_type = [], []
    for _, row in cl.iterrows():
        key, typ = compute_key_text_and_type(row)
        key_text.append(key)
        key_type.append(typ)
    cl["key_text"], cl["key_type"] = key_text, key_type
    return key_text, key_type


def rewrite_all_items_helper(cl, img_col, pools, ref, rng):
    rewritten, untouched = 0, 0
    new_opts = {}
    for col in OPTS:
        new_opts[col] = []
    new_ans = []
    manifest_rows = []

    for _, row in cl.iterrows():
        opts, ans, manifest_row = rewrite_item(row, img_col, pools, ref, rng)
        if manifest_row is None:
            untouched += 1
        else:
            rewritten += 1
            manifest_rows.append(manifest_row)
        for col, value in zip(OPTS, opts):
            new_opts[col].append(value)
        new_ans.append(ans)

    return new_opts, new_ans, manifest_rows, rewritten, untouched


#builds the groups of possible asnwers before changing any questions
def main():
    args = read_args_helper()

    cl = pd.read_parquet(args.closed).copy()
    op = pd.read_parquet(args.open)
    img_col = "image_id"
    if "file_name" in cl.columns:
        img_col = "file_name"

    ref = build_reference_lookup(op)
    key_text, key_type = add_key_columns_helper(cl)
    pools = build_pools(key_text, key_type)
    print_pool_report(pools)

    #keeps a list of what changed so we can check the new choices
    rng = random.Random(args.seed)
    new_opts, new_ans, manifest_rows, rewritten, untouched = rewrite_all_items_helper(
        cl, img_col, pools, ref, rng)

    #put the new choices back and drop the working columns
    for col in OPTS:
        cl[col] = new_opts[col]
    cl["answer"] = new_ans
    cl = cl.drop(columns=["key_text", "key_type"])
    cl.to_parquet(args.out, index=False)
    os.makedirs(os.path.dirname(args.manifest) or ".", exist_ok=True)
    pd.DataFrame(manifest_rows).to_csv(args.manifest, index=False)

    print(f"\nrewrote the distractors of {rewritten} items; left {untouched} untouched "
          f"(fewer than 3 real alternatives of the right type)")
    print(f"-> {args.out}")
    print(f"-> {args.manifest}  (every new option traceable to the item it came from)")
    print("\nEvery option in the rewritten set is verbatim from some item's real answer key. "
          "No option text was authored here.")


if __name__ == "__main__":
    main()
