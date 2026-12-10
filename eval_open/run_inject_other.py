#saves one row at a time in case gemini hits the request limit again
#looks for tooth related wrods to split up the results later
import csv
import json
import re
import sys
import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, "paper_analysis")
from question_concreteness import classify
import eval_open.run_batched as rb
import eval_open.test_detector_inject as T
from eval_open.rubrics import build_grading_prompt
from eval_open.judges import grade

load_dotenv(".env")
rb.THINKING_BUDGET = 8192
OUT = "results/open/detector_inject_other139.csv"
TOOTH = r"teeth|tooth|dentition|wisdom|molar|premolar|incisor|canine|restorat|implant|crown|filling|prosthes"


#keeps the other questions the router usually skips
def select_other_concrete(op):
    questions = op[["index", "image_name", "question"]].copy()
    questions["bucket"] = questions.question.map(classify)
    lower_question = questions.question.str.lower()
    questions["dtype"] = "other"
    questions.loc[lower_question.str.contains("how many"), "dtype"] = "count"
    questions.loc[lower_question.str.contains("missing|absent"), "dtype"] = "missing"
    questions.loc[lower_question.str.contains(r"which (?:tooth|teeth)") & lower_question.str.contains(T.FINDING),
                 "dtype"] = "whichtooth"
    questions.loc[lower_question.str.contains(r"#?\b[1-4][1-8]\b") & lower_question.str.contains(T.FINDING),
                 "dtype"] = "cond#N"
    concrete = questions.bucket == "Concrete"
    other = questions.dtype == "other"
    return questions[concrete & other].copy()


#asks all of them but only grades "other". save before printing
def grade_image(op, image_name, tmap, other_idx, group_of, base, writer, out_file):
    sub = op[op.image_name == image_name].sort_values("index")
    questions = sub.question.tolist()
    ground_truths = sub.answer.tolist()
    indices = sub["index"].tolist()
    image_b64 = T.strip_b64(sub.image.iloc[0])
    chart = T.build_chart(tmap[image_name])
    answers = T.run_image("gemini", "gemini-3.5-flash", image_b64, questions, chart)
    for i, (index, question, ground_truth) in enumerate(zip(indices, questions, ground_truths)):
        if index not in other_idx:
            continue
        prompt = build_grading_prompt(question, ground_truth, answers[i], "original")
        score, _ = grade(prompt)
        writer.writerow({"image": image_name, "index": index, "group": group_of[index],
                         "base": base.get(index, ""), "B": score})
        out_file.flush()
        print(f"  {image_name} [{index}] {group_of[index]:8s} base {base.get(index):.1f}  B {score:.1f}  "
              f"| {question[:38]}", flush=True)


def group_questions_helper(other):
    #split the remaining questions by whether they mention a tooth
    group_of = {}
    for index, question in zip(other["index"], other.question):
        group = "nontooth"
        if re.search(TOOTH, str(question), re.I):
            group = "tooth"
        group_of[index] = group
    return group_of


def count_group_helper(group_of, name):
    count = 0
    for value in group_of.values():
        if value == name:
            count += 1
    return count


def show_results_helper(n_other):
    #checks if the chart helped on tooth vs non tooth questions
    graded = pd.read_csv(OUT)
    print(f"\n=== {len(graded)} of {n_other} other-concrete graded ===", flush=True)
    print(f"baseline {graded.base.mean()*100:.1f}%  ->  B (+chart) {graded.B.mean()*100:.1f}%   "
          f"NET {(graded.B.mean()-graded.base.mean())*100:+.1f} pts", flush=True)
    for group, rows in graded.groupby("group"):
        print(f"  {group:8s} n={len(rows):3d}  {rows.base.mean()*100:.1f}% -> {rows.B.mean()*100:.1f}%  "
              f"({(rows.B.mean()-rows.base.mean())*100:+.1f})", flush=True)


#checks whcih of the 139 questions have a map for their x-ray
def main():
    op = pd.read_parquet("data/open_ended.parquet")
    scores = pd.read_csv("results/open/batched_gemini35_plain578_scores.csv")
    tmap = json.load(open("reference/mmoral_map.json"))
    base = dict(zip(scores["index"], scores.score))

    other = select_other_concrete(op)
    other_idx = set(other["index"])
    group_of = group_questions_helper(other)

    #only the x-rays that have a tooth map
    images = []
    for image_name in dict.fromkeys(other.image_name):
        if image_name in tmap:
            images.append(image_name)
    print(f"{len(other_idx)} other-concrete questions across {len(images)} images "
          f"(tooth {count_group_helper(group_of, 'tooth')}, "
          f"non-tooth {count_group_helper(group_of, 'nontooth')})", flush=True)

    #opening with w starts over and replaces the old results
    out_file = open(OUT, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(out_file, fieldnames=["image", "index", "group", "base", "B"])
    writer.writeheader()
    out_file.flush()
    try:
        for image_name in images:
            grade_image(op, image_name, tmap, other_idx, group_of, base, writer, out_file)
    except Exception as err:
        print(f"\nSTOPPED (Gemini cap?): {str(err)[:150]}", flush=True)
    out_file.close()

    show_results_helper(len(other_idx))


#only tests these qustions if this file is run directly
if __name__ == "__main__":
    main()
