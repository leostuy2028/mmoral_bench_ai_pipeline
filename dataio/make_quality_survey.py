#dentist can also say theres not enough info in the x-ray
#sets where to save the list of qustions for the survey
import argparse
import glob
import json
import os
import re

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = "results/dentist_audit/quality_manifest.csv"


def p(*path_parts):
    return os.path.join(REPO, *path_parts)


#don't ask the dentist the same question again from round 1
def already_answered():
    sub = p("results/dentist_audit/submission_sandeep.json")
    man = p("results/dentist_audit/survey_manifest.csv")
    if not (os.path.exists(sub) and os.path.exists(man)):
        return set(), set()
    answers = pd.DataFrame(json.load(open(sub, encoding="utf-8"))["answers"])[["item_id"]]
    merged = pd.read_csv(man).merge(answers, on="item_id")
    closed_idx = set(merged[merged.task_type == "closed"]["index"].astype(int))
    open_idx = set(merged[merged.task_type == "open"]["index"].astype(int))
    return closed_idx, open_idx


#more wrong answers for an x-ray puts it closer to the start of the survey
def risk_by_image(closed, keep_closed):
    risk = {}
    keep = closed["index"].isin(keep_closed)
    selected = closed[keep]
    for _, row in selected.iterrows():
        img = str(row["file_name"]).split(".")[0]
        risk[img] = risk.get(img, 0)
    preds = []
    for path in glob.glob(p("results/closed_ended/position_bias/*__shuffled__n491.csv")):
        df = pd.read_csv(path)
        if {"index", "correct"} <= set(df.columns):
            preds.append(df.set_index("index")["correct"].astype(int))
    if preds:
        #each column holds one model's answers
        answers = pd.concat(preds, axis=1)
        right = answers.mean(axis=1)
        wrong = 1 - right
        for _, row in closed.iterrows():
            img = str(row["file_name"]).split(".")[0]
            if img in risk and row["index"] in wrong.index:
                risk[img] += float(wrong.loc[row["index"]])
    return risk


def read_disposition_helper(filename, column):
    rows = pd.read_csv(p("results/corrected_benchmark/" + filename))
    return rows.set_index("index")[column]


def rank_images_helper(risk):
    #highest risk first, then by name so ties stay in the same order
    ranked = []
    for image_name in risk:
        ranked.append((-risk[image_name], image_name))
    ranked.sort()

    rank = {}
    for i, (score, img) in enumerate(ranked):
        rank[img] = i
    return rank


def closed_rows_helper(closed, keep_closed, shuffled, rank):
    #shuffled letter but original choices. #131 showed "both jaws" instead of "lower jaw"
    rows = []
    selected = closed[closed["index"].isin(keep_closed)]
    for _, row in selected.iterrows():
        img = str(row["file_name"]).split(".")[0]
        letter = shuffled.get(row["index"], row["answer"])
        opts = {}
        for i, option_letter in zip(range(1, 5), "ABCD"):
            opts[option_letter] = str(row[f"option{i}"])

        entry = {}
        entry["image"] = img
        entry["index"] = int(row["index"])
        entry["task_type"] = "closed"
        entry["question"] = str(row["question"])
        entry["A"] = opts["A"]
        entry["B"] = opts["B"]
        entry["C"] = opts["C"]
        entry["D"] = opts["D"]
        entry["keyed_answer"] = letter
        entry["keyed_text"] = opts.get(letter, "")
        entry["reference"] = ""
        entry["risk_rank"] = rank.get(img, 999)
        rows.append(entry)
    return rows


def open_rows_helper(open_df, keep_open, repaired, rank):
    #uses the fixed sentence if we could turn the box list into words
    rows = []
    selected = open_df[open_df["index"].isin(keep_open)]
    for _, row in selected.iterrows():
        img = str(row["image_name"]).split(".")[0]
        ref = repaired.get(row["index"])
        if isinstance(ref, str) and ref.strip():
            reference = str(ref)
        else:
            reference = str(row["answer"])

        entry = {}
        entry["image"] = img
        entry["index"] = int(row["index"])
        entry["task_type"] = "open"
        entry["question"] = str(row["question"])
        entry["A"] = ""
        entry["B"] = ""
        entry["C"] = ""
        entry["D"] = ""
        entry["keyed_answer"] = ""
        entry["keyed_text"] = ""
        entry["reference"] = reference
        entry["risk_rank"] = rank.get(img, 999)
        rows.append(entry)
    return rows


def number_surveys_helper(rows, images_per_survey):
    #25 x-rays per survey, starting with the ones the models missed most
    df = pd.DataFrame(rows).sort_values(["risk_rank", "image", "task_type", "index"])
    imgs = list(dict.fromkeys(df.image))
    batch = {}
    for i, image_name in enumerate(imgs):
        batch[image_name] = i // images_per_survey + 1
    df["survey"] = df.image.map(batch)

    #give every question an id like q0001
    ids = []
    for number in range(1, len(df) + 1):
        ids.append(f"q{number:04d}")
    df["item_id"] = ids
    return df, imgs


def show_summary_helper(df, imgs, done_closed, done_open, images_per_survey):
    print(f"skipped as already answered in round 1: {len(done_closed)} closed, {len(done_open)} open")
    print(f"to review: {len(df)} questions over {len(imgs)} images "
          f"({(df.task_type=='closed').sum()} multiple-choice, {(df.task_type=='open').sum()} free-text)")
    print(f"\n{images_per_survey} images per survey -> {df.survey.max()} surveys")
    for survey_num, group in df.groupby("survey"):
        print(f"  survey {survey_num}: {group.image.nunique():3d} images, {len(group):3d} questions "
              f"(~{len(group)*12/60 + group.image.nunique()*1.25:.0f} min)")
    print(f"\nwrote {OUT}")


#loads the shuffled key and the repaired written answrs
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-per-survey", type=int, default=25)
    args = parser.parse_args()

    closed = pd.read_parquet(p("data/closed_ended.parquet"))
    open_df = pd.read_parquet(p("data/open_ended.parquet"))
    manifest_closed = read_disposition_helper("manifest_closed.csv", "disposition")
    manifest_open = read_disposition_helper("manifest_open.csv", "disposition")
    repaired = read_disposition_helper("repaired_references.csv", "repaired_reference")
    shuffled = pd.read_parquet(p("data/closed_ended_shuffled.parquet")).set_index("index")["answer"]

    #skip anything the dentist already answered in the first round
    done_closed, done_open = already_answered()
    keep_closed = set(manifest_closed[manifest_closed.isin(["KEEP", "FLAG"])].index) - done_closed
    keep_open = set(manifest_open[manifest_open.isin(["KEEP", "FLAG", "REPAIR"])].index) - done_open

    risk = risk_by_image(closed, keep_closed)
    rank = rank_images_helper(risk)

    rows = closed_rows_helper(closed, keep_closed, shuffled, rank)
    rows += open_rows_helper(open_df, keep_open, repaired, rank)

    df, imgs = number_surveys_helper(rows, args.images_per_survey)
    os.makedirs(p("results/dentist_audit"), exist_ok=True)
    df.to_csv(p(OUT), index=False)

    show_summary_helper(df, imgs, done_closed, done_open, args.images_per_survey)


if __name__ == "__main__":
    main()
