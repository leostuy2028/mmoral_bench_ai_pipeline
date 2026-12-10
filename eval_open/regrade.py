#same answers, different judge. no need to ask the questions again
#uses both versions of the grading rules
import argparse
import pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon

from eval_open.judges import grade
from eval_open.rubrics import build_grading_prompt

RUBRICS = ["original", "rephrased"]


#checks which answer and rubric pairs are already scored
def grade_pairs(answers, judge, model, delay, out_path):
    records, done = [], set()
    if Path(out_path).exists():
        #skip a grade only if the question and rubric both match
        saved = pd.read_csv(out_path)
        records = saved.to_dict("records")
        for record in records:
            item = int(record["index"])
            done.add((item, record["rubric"]))

    for _, row in answers.iterrows():
        for rubric in RUBRICS:
            if (int(row["index"]), rubric) in done:
                continue
            prompt = build_grading_prompt(row["question"], row["gt"], row["answer"], rubric)
            score, raw = grade(prompt, judge=judge, model=model, delay=delay)
            one_line = str(raw).replace("\n", " ")
            records.append({"index": int(row["index"]), "rubric": rubric,
                            "score": score, "judge_raw": one_line[:60]})
            print(f"  idx={row['index']}/{rubric} -> {score}")
            pd.DataFrame(records).to_csv(out_path, index=False)

    return pd.DataFrame(records)


#only compare questions that have both grades
def report(scores, judge, model, source):
    piv = scores.pivot_table(index="index", columns="rubric", values="score").dropna()
    original = piv["original"]
    rephrased = piv["rephrased"]
    delta = rephrased - original
    try:
        p_value = 1.0
        if delta.abs().sum():
            test = wilcoxon(delta, zero_method="zsplit")
            p_value = test.pvalue
    except ValueError:
        p_value = 1.0
    print("\n" + "=" * 56)
    print(f"judge={judge}({model or 'default'})  source={source}  n={len(piv)}")
    print(f"  original : {original.mean()*100:5.1f}%")
    print(f"  rephrased: {rephrased.mean()*100:5.1f}%")
    print(f"  delta    : {delta.mean()*100:+.1f} pts   Wilcoxon p={p_value:.3g}")
    print("=" * 56)


#picks the saved answers and the judge to regrade them with
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, help="answers CSV to re-grade")
    ap.add_argument("--judge", default="gpt-4o", choices=["gpt-4o", "gemini", "claude"])
    ap.add_argument("--model", default=None, help="judge model id override")
    ap.add_argument("--tag", required=True, help="output tag -> results/open/regrade_<tag>_scores.csv")
    ap.add_argument("--delay", type=float, default=0.0, help="pause (s) between grades to stay under rate limits")
    args = ap.parse_args()

    answers = pd.read_csv(args.answers)
    out = f"results/open/regrade_{args.tag}_scores.csv"
    print(f"re-grading {len(answers)} answers x {len(RUBRICS)} rubrics with "
          f"judge={args.judge} model={args.model or 'default'} -> {out}")

    scores = grade_pairs(answers, args.judge, args.model, args.delay, out)
    report(scores, args.judge, args.model, args.answers)


#don't start grading just from importing this file
if __name__ == "__main__":
    main()
