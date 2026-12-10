#gemini stopped with 4 images left. add those to the 142 questions already done
#same 8192 thinking tokens as the first run
import json
import pandas as pd
from dotenv import load_dotenv

import eval_open.run_batched as rb
import eval_open.test_detector_inject as T
from eval_open.rubrics import build_grading_prompt
from eval_open.judges import grade

load_dotenv(".env")
rb.THINKING_BUDGET = 8192
CSV = "results/open/detector_inject_gemini35flash_all.csv"
REMAIN = ["018477.jpg", "018494.jpg", "018539.jpg", "019277.jpg"]


#asks all the questions for this x-ray but only grades the ones we picked
def answer_and_grade_image(op, image_name, tmap, target_idx, dtype_of, base):
    matches = op.image_name == image_name
    subset = op[matches].sort_values("index")
    questions = subset.question.tolist()
    ground_truths = subset.answer.tolist()
    indices = subset["index"].tolist()
    image_b64 = T.strip_b64(subset.image.iloc[0])
    chart = T.build_chart(tmap[image_name])
    answers = T.run_image("gemini", "gemini-3.5-flash", image_b64, questions, chart)
    rows = []
    for i, (index, question, ground_truth) in enumerate(zip(indices, questions, ground_truths)):
        if index not in target_idx:
            continue
        prompt = build_grading_prompt(question, ground_truth, answers[i], "original")
        score, _ = grade(prompt)
        rows.append({"image": image_name, "idx": index, "dtype": dtype_of[index],
                    "base": base[index], "B": score})
        print(f"  {image_name} [{index}] {dtype_of[index]:10s} base {base[index]:.1f}  B {score:.1f}  "
              f"| {question[:40]}", flush=True)
    return rows


def save_rows_helper(new):
    columns = ["image", "idx", "dtype", "base", "B"]
    saved = pd.read_csv(CSV)
    old = saved[columns]

    #add the new rows under the ones from the first run
    full = old
    if new:
        extra = pd.DataFrame(new, columns=old.columns)
        full = pd.concat([old, extra], ignore_index=True)
    full.to_csv(CSV, index=False)
    return full


def show_results_helper(full, new):
    #check how much the score changed with the chart
    before = full.base.mean()
    after = full.B.mean()
    gain = (after - before) * 100
    print(f"\n=== {len(full)} of 148 questions ({len(new)} new this run) ===")
    print(f"baseline {before*100:.1f}%  ->  B (+chart) {after*100:.1f}%   NET {gain:+.1f} pts")
    rescued, regressed = full[full.base <= 0.4], full[full.base > 0.4]
    print(f"  rescue        (n={len(rescued)}): {rescued.base.mean()*100:.0f}% -> {rescued.B.mean()*100:.0f}%   ({(rescued.B.mean()-rescued.base.mean())*100:+.0f})")
    print(f"  already-right (n={len(regressed)}): {regressed.base.mean()*100:.0f}% -> {regressed.B.mean()*100:.0f}%   ({(regressed.B.mean()-regressed.base.mean())*100:+.0f})")
    for dtype, group in full.groupby("dtype"):
        print(f"  {dtype:11s} n={len(group):2d}  {group.base.mean()*100:5.1f}% -> {group.B.mean()*100:5.1f}%  "
              f"({(group.B.mean()-group.base.mean())*100:+.1f})")


#finishes the missing images and adds their rows to the saved csv
def main():
    op = pd.read_parquet("data/open_ended.parquet")
    tmap = json.load(open("reference/mmoral_map.json"))
    tgt = T.select_targets(op, wrong_only=False)
    target_idx = set(tgt["index"])
    dtype_of = dict(zip(tgt["index"], tgt.dtype))
    base = dict(zip(tgt["index"], tgt.score))

    #keep whatever finished if gemini stops again
    new = []
    try:
        for image_name in REMAIN:
            new += answer_and_grade_image(op, image_name, tmap, target_idx, dtype_of, base)
    except Exception as err:
        print(f"\nSTOPPED (Gemini still unavailable?): {str(err)[:180]}", flush=True)

    full = save_rows_helper(new)
    show_results_helper(full, new)


#only run the last 4 if we start this file
if __name__ == "__main__":
    main()
