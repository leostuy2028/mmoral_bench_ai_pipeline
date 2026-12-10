#saves the answers and grades separately so either step can pick up where it stopped
#gemini grades its own answers here so the judge could affect the score
import argparse
import pandas as pd
from pathlib import Path

from dataio.data_loader import decode_image
from eval_open.answerer import answer_question, INFERENCE_PROMPT
from eval_open.judges import grade
from eval_open.rubrics import build_grading_prompt

DATA = "data/open_ended.parquet"
PREDS = "eval_open/predictions.parquet"
ANSWER_MODEL = "gemini-3.5-flash"
JUDGE = ("gemini", "gemini-3.5-flash")
RUBRICS = ["original", "rephrased"]

ANS_OUT = SCORE_OUT = None


#picks the same questions each time we use this seed
def get_item_indices(ref_type, n, seed):
    preds = pd.read_parquet(PREDS)
    if ref_type != "all":
        preds = preds[preds.ref_type == ref_type]
    n = min(n, len(preds))
    sample = preds.sample(n, random_state=seed)
    indexes = sample["index"].tolist()
    return sorted(indexes)


#saves right after gemini answers so we dont have to pay for that question again
def phase1_answers(items):
    records, done = [], set()
    if Path(ANS_OUT).exists():
        records = pd.read_csv(ANS_OUT).to_dict("records")
        for record in records:
            item = int(record["index"])
            done.add(item)
    for _, item in items.iterrows():
        if int(item["index"]) in done:
            continue
        img = decode_image(item["image"])
        ans = answer_question(img, item["question"], model=ANSWER_MODEL)
        records.append({"index": int(item["index"]), "question": item["question"],
                        "gt": str(item["answer"]), "answer": ans})
        print(f"  [answer] idx={item['index']}: {ans[:70].replace(chr(10),' ')}...")
        pd.DataFrame(records).to_csv(ANS_OUT, index=False)
    return pd.DataFrame(records)


#checks the same reply with both rubrics and saves each grade
def phase2_grade(answers):
    records, done = [], set()
    if Path(SCORE_OUT).exists():
        records = pd.read_csv(SCORE_OUT).to_dict("records")
        for record in records:
            item = int(record["index"])
            done.add((item, record["rubric"]))
    jname, jmodel = JUDGE
    for _, row in answers.iterrows():
        for rubric in RUBRICS:
            if (int(row["index"]), rubric) in done:
                continue
            prompt = build_grading_prompt(row["question"], row["gt"], row["answer"], rubric)
            score, raw = grade(prompt, judge=jname, model=jmodel)
            records.append({"index": int(row["index"]), "rubric": rubric,
                            "score": score, "judge_raw": str(raw).replace("\n", " ")[:60]})
            print(f"  [grade] idx={row['index']}/{rubric} -> {score}")
            pd.DataFrame(records).to_csv(SCORE_OUT, index=False)
    return pd.DataFrame(records)


#checks how far the average moved when the rules changed
def report(scores):
    from scipy.stats import wilcoxon
    piv = scores.pivot_table(index="index", columns="rubric", values="score")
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
    print("\n" + "=" * 60)
    print("REAL 30-item result — faithful prompt, natural answers")
    print(f"answerer = judge = {ANSWER_MODEL};  n={len(piv)}")
    print("=" * 60)
    print(f"  original rubric : {original.mean()*100:5.1f}%")
    print(f"  rephrased rubric: {rephrased.mean()*100:5.1f}%")
    print(f"  delta (new-orig): {delta.mean()*100:+.1f} pts   (Wilcoxon p={p_value:.3g})")
    print("  (mean judge score x100; per-item deltas in", SCORE_OUT, ")")


#prints the exact prompt before asking and grading the questions
def main():
    global ANS_OUT, SCORE_OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-type", default="coord_ref",
                    choices=["coord_ref", "prose_ref", "all"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None, help="output filename tag (default: <ref-type><n>)")
    args = ap.parse_args()
    tag = args.tag or f"{args.ref_type}{args.n}"
    ANS_OUT = f"results/open/real_{tag}_answers.csv"
    SCORE_OUT = f"results/open/real_{tag}_scores.csv"

    idx = get_item_indices(args.ref_type, args.n, args.seed)
    df = pd.read_parquet(DATA)
    items = df[df["index"].isin(idx)].sort_values("index")
    Path("results/open").mkdir(parents=True, exist_ok=True)
    print(f"ref_type={args.ref_type}  n={len(items)}  seed={args.seed}  ->  {ANS_OUT}")
    print("Inference prompt (verbatim VLMEvalKit):")
    print("  " + INFERENCE_PROMPT.replace("\n", "\n  ") + "\n")
    print(f"Phase 1: answering {len(items)} items ...")
    answers = phase1_answers(items)
    print(f"Phase 2: grading {len(answers)} answers x {len(RUBRICS)} rubrics ...")
    scores = phase2_grade(answers)
    report(scores)


#only starts the test here if we run this file
if __name__ == "__main__":
    main()
