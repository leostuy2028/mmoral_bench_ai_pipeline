#counts answers that could be affected. 89 at risk doesn't mean 89 confirmed errors
#the word "bone" can match even if the question isn't about bone loss
import os
import re
import json
import datetime
import pandas as pd

script_path = os.path.abspath(__file__)
HERE = os.path.dirname(script_path)
REPO = os.path.dirname(HERE)
OUT_DIR = os.path.join(HERE, "_generated")
BONE = re.compile(r"bone loss|bone architecture|alveolar bone|resorption|periodont|\bbone\b", re.I)
NOLOSS = re.compile(r"no (?:apparent )?(?:bone loss|resorption|significant bone)", re.I)


#looks in the options too in case the question itself doesnt say bone
def row_mentions_bone(row, option_cols):
    #check the question and all four choices
    parts = []
    for column in ["question"] + option_cols:
        parts.append(str(row[column]))
    text = " ".join(parts)
    return bool(BONE.search(text))


def row_keyed_answer(row, letter_to_col):
    col = letter_to_col[row["answer"]]
    return str(row[col])


#checks how many written references say there's no bone loss
def open_half_stats(op):
    answers = op.answer.astype(str)
    in_question = op.question.str.contains(BONE)
    in_answer = answers.str.contains(BONE)

    #only count a row once if both mention bone
    mentions_bone = in_question | in_answer
    bone = int(mentions_bone.sum())
    no_loss = answers.str.contains(NOLOSS)
    return summary_helper(len(op), bone, int(no_loss.sum()))


def summary_helper(total, bone, no_loss):
    #use all questions for the percentage
    percent = 100 * no_loss / total
    result = {}
    result["n"] = total
    result["bone_mentioned"] = bone
    result["keyed_no_bone_loss"] = no_loss
    result["keyed_no_bone_loss_pct"] = round(percent, 1)
    return result


#looks at the answer the key picked on each bone question
def closed_half_stats(cl):
    option_cols = ["option1", "option2", "option3", "option4"]
    letter_to_col = {"A": "option1", "B": "option2", "C": "option3", "D": "option4"}

    def mentions_bone(row):
        return row_mentions_bone(row, option_cols)

    def keyed_answer(row):
        return row_keyed_answer(row, letter_to_col)

    cl = cl.copy()
    cl["bone"] = cl.apply(mentions_bone, axis=1)
    cl["correct"] = cl.apply(keyed_answer, axis=1)
    bone = int(cl["bone"].sum())
    if bone == 0:
        noloss = 0
    else:
        bone_rows = cl[cl["bone"]]
        answers = bone_rows["correct"]
        no_loss = answers.str.contains(NOLOSS)
        noloss = int(no_loss.sum())
    return summary_helper(len(cl), bone, noloss)


#saves the counts for both question types with the time of the run
def main():
    op = pd.read_parquet(os.path.join(REPO, "data/open_ended.parquet"))
    open_stats = open_half_stats(op)

    cl = pd.read_parquet(os.path.join(REPO, "data/closed_ended.parquet"))
    closed_stats = closed_half_stats(cl)

    vals = {
        "open": open_stats,
        "closed": closed_stats,
        "_generator": "paper_analysis/boneloss_footprint.py",
        "_note": "dataset-derived footprint (at-risk items), not confirmed errors",
        "_generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "boneloss_footprint.values.json"), "w", encoding="utf-8") as f:
        json.dump(vals, f, indent=2)
    print(f"OPEN  (n={open_stats['n']}): bone-mentioned {open_stats['bone_mentioned']}, "
          f"keyed 'no bone loss' {open_stats['keyed_no_bone_loss']} "
          f"({open_stats['keyed_no_bone_loss_pct']}%)")
    print(f"CLOSED(n={closed_stats['n']}): bone-mentioned {closed_stats['bone_mentioned']}, "
          f"keyed 'no bone loss' {closed_stats['keyed_no_bone_loss']} "
          f"({closed_stats['keyed_no_bone_loss_pct']}%)")


if __name__ == "__main__":
    main()
