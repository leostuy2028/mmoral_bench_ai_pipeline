#comparng to 37.5%. gpt-4o grades itself here, written refs only
#same gpt-4o model for answering and grading
import argparse
import pandas as pd
from pathlib import Path

from eval_open.answerer import answer_question_openai, INFERENCE_PROMPT
from eval_open.judges import grade
from eval_open.rubrics import build_grading_prompt

DATA = "data/open_ended.parquet"
PREDS = "eval_open/predictions.parquet"
ANSWER_MODEL = "gpt-4o"
JUDGE_MODEL = "gpt-4o"
RUBRICS = ["original", "rephrased"]


#only picks questions where the key is written in words
def prose_ref_indices(n, seed):
    preds = pd.read_parquet(PREDS)
    preds = preds[preds.ref_type == "prose_ref"]
    size = min(n, len(preds))
    sample = preds.sample(size, random_state=seed)
    indexes = sample["index"].tolist()
    return sorted(indexes)


#gets the missing gpt-4o replies and saves each one
def phase1_answers(items, ans_out):
    records, done = [], set()
    if Path(ans_out).exists():
        records = pd.read_csv(ans_out).to_dict("records")
        for record in records:
            item = int(record["index"])
            done.add(item)
    for _, row in items.iterrows():
        if int(row["index"]) in done:
            continue
        answer = answer_question_openai(row["image"], row["question"], model=ANSWER_MODEL)
        records.append({"index": int(row["index"]), "question": row["question"],
                        "gt": str(row["answer"]), "answer": answer})
        print(f"  [gpt-4o answer] idx={row['index']}: {answer[:60].replace(chr(10),' ')}...")
        pd.DataFrame(records).to_csv(ans_out, index=False)
    return pd.DataFrame(records)


#scores the same reply both ways before moving on
def phase2_grade(answers, score_out):
    records, done = [], set()
    if Path(score_out).exists():
        records = pd.read_csv(score_out).to_dict("records")
        for record in records:
            item = int(record["index"])
            done.add((item, record["rubric"]))
    for _, row in answers.iterrows():
        for rubric in RUBRICS:
            if (int(row["index"]), rubric) in done:
                continue
            prompt = build_grading_prompt(row["question"], row["gt"], row["answer"], rubric)
            score, raw = grade(prompt, judge="gpt-4o", model=JUDGE_MODEL, delay=0.2)
            one_line = str(raw).replace("\n", " ")
            item = int(row["index"])
            records.append({"index": item, "rubric": rubric,
                            "score": score, "judge_raw": one_line[:40]})
            pd.DataFrame(records).to_csv(score_out, index=False)
    return pd.DataFrame(records)


#prints both averages next to the original paper's 37.5%
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    tag = f"gpt4o_prose{args.n}"
    ans_out = f"results/open/reproduce_{tag}_answers.csv"
    score_out = f"results/open/reproduce_{tag}_scores.csv"

    indices = prose_ref_indices(args.n, args.seed)
    df = pd.read_parquet(DATA)
    items = df[df["index"].isin(indices)].sort_values("index")
    Path("results/open").mkdir(parents=True, exist_ok=True)
    print(f"Reproduction: GPT-4o answerer + judge, prose_ref, n={len(items)}, seed={args.seed}")
    print("Prompt (verbatim):", repr(INFERENCE_PROMPT))
    answers = phase1_answers(items, ans_out)
    scores = phase2_grade(answers, score_out)

    pivoted = scores.pivot_table(index="index", columns="rubric", values="score").dropna()
    print("\n" + "=" * 56)
    print(f"GPT-4o answerer + GPT-4o judge, prose_ref, n={len(pivoted)}")
    print(f"  ORIGINAL rubric (paper protocol): {pivoted['original'].mean()*100:.1f}%")
    print(f"  rephrased rubric               : {pivoted['rephrased'].mean()*100:.1f}%")
    print(f"  paper GPT-4o open-ended (all items, GPT-4-turbo judge): 37.5%")
    print("  NB: prose_ref-only excludes coord items -> expect >= 37.5%")
    print("=" * 56)


#only runs the reproduction if run directly
if __name__ == "__main__":
    main()
