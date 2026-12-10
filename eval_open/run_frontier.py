#checks if more thinking helps or just cuts the written answer short
#same 100 questions and same grader for both thinking settings
import pandas as pd
from pathlib import Path

from dataio.data_loader import decode_image
from eval_open.answerer import answer_question, INFERENCE_PROMPT
from eval_open.judges import grade
from eval_open.rubrics import build_grading_prompt

DATA = "data/open_ended.parquet"
PREDS = "eval_open/predictions.parquet"
ANSWER_MODEL = "gemini-3.5-flash"
JUDGE = ("gpt-4o", "gpt-4o")
N, SEED = 100, 0
RUBRIC = "original"
CONFIGS = {
    "think_off": dict(thinking_budget=0,  max_output_tokens=12288),
    "think_on":  dict(thinking_budget=-1, max_output_tokens=12288),
}


#seed 0 gets the same written questions as the gpt-4o test
def prose_ref_indices():
    preds = pd.read_parquet(PREDS)
    preds = preds[preds.ref_type == "prose_ref"]
    sample = preds.sample(N, random_state=SEED)
    indexes = sample["index"].tolist()
    return sorted(indexes)


#just checks the last char. ending in a number could look cut off
def is_complete(answer):
    if not answer:
        return False
    text = answer.rstrip()
    last_character = text[-1:]
    return last_character in '.!?)"*'


#saves each new answer and whether it looks finished
def phase1_answers(items, cfg_name, cfg):
    out = f"results/open/frontier_{cfg_name}_answers.csv"
    records, done = [], set()
    if Path(out).exists():
        records = pd.read_csv(out).to_dict("records")
        for record in records:
            item = int(record["index"])
            done.add(item)
    for _, item in items.iterrows():
        if int(item["index"]) in done:
            continue
        img = decode_image(item["image"])
        ans = answer_question(img, item["question"], model=ANSWER_MODEL, **cfg)
        records.append({"index": int(item["index"]), "question": item["question"],
                        "gt": str(item["answer"]), "answer": ans,
                        "complete": is_complete(ans)})
        print(f"  [{cfg_name}] idx={item['index']} len={len(ans)} complete={is_complete(ans)}")
        pd.DataFrame(records).to_csv(out, index=False)
    return pd.DataFrame(records)


#pauses 0.2 seconds betwen gpt-4o grades
def phase2_grade(answers, cfg_name):
    out = f"results/open/frontier_{cfg_name}_scores.csv"
    records, done = [], set()
    if Path(out).exists():
        records = pd.read_csv(out).to_dict("records")
        for record in records:
            item = int(record["index"])
            done.add(item)
    jname, jmodel = JUDGE
    for _, row in answers.iterrows():
        if int(row["index"]) in done:
            continue
        prompt = build_grading_prompt(row["question"], row["gt"], row["answer"], RUBRIC)
        score, raw = grade(prompt, judge=jname, model=jmodel, delay=0.2)
        records.append({"index": int(row["index"]), "score": score,
                        "judge_raw": str(raw).replace("\n", " ")[:30]})
        pd.DataFrame(records).to_csv(out, index=False)
    return pd.DataFrame(records)


#prints how many answers finished along with the score for each setting
def main():
    idx = prose_ref_indices()
    df = pd.read_parquet(DATA)
    items = df[df["index"].isin(idx)].sort_values("index")
    Path("results/open").mkdir(parents=True, exist_ok=True)
    print(f"Frontier: gemini-3.5-flash x {list(CONFIGS)} on {len(items)} prose_ref items, "
          f"judge=GPT-4o, rubric={RUBRIC}\nPrompt: {INFERENCE_PROMPT!r}\n")

    summary = {}
    for cfg_name, cfg in CONFIGS.items():
        print(f"--- {cfg_name} {cfg}: answering ---")
        ans = phase1_answers(items, cfg_name, cfg)
        print(f"--- {cfg_name}: grading with GPT-4o ---")
        scores = phase2_grade(ans, cfg_name)
        merged = ans.merge(scores, on="index")
        summary[cfg_name] = (merged["score"].mean() * 100,
                             merged["complete"].mean() * 100, len(merged))

    print("\n" + "=" * 60)
    print("GEMINI-3.5 OPEN-ENDED FRONTIER (prose_ref, GPT-4o judge, original rubric)")
    print("=" * 60)
    print(f"{'config':10s} {'accuracy':>9s} {'complete':>9s} {'n':>4s}")
    for cfg_name, (acc, comp, n) in summary.items():
        print(f"{cfg_name:10s} {acc:8.1f}% {comp:8.0f}% {n:4d}")
    print("\ncompare: GPT-4o self-answered the same 100 prose_ref items at 29.8% "
          "overall (42.1% on the 68 it didn't refuse).")


#only runs the thinking test if run directly
if __name__ == "__main__":
    main()
