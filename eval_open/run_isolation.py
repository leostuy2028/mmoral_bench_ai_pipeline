#same answer so any extra points could just be from adding the box
#need the question, judge, rubric and answer version to tell grades apart
import os
import argparse
import pandas as pd
from pathlib import Path

from eval_open.judges import grade

PRED = "eval_open/predictions.parquet"
RUBRICS = ["original", "rephrased"]
VARIANTS = {"prose": "pred_prose", "coords": "pred_coords"}
KEY = ["index", "judge", "rubric", "variant"]


#checks which combinations have a savd score
def load_done(out_path):
    if not Path(out_path).exists():
        return set(), []
    df = pd.read_csv(out_path)
    keys = df[KEY]
    done = set(keys.itertuples(index=False, name=None))
    return done, df.to_dict("records")


#can try a few of each question type before paying for the full run
def sample_items(preds, coord_n, prose_n, seed):
    coord = preds[preds.ref_type == "coord_ref"]
    prose = preds[preds.ref_type == "prose_ref"]
    if coord_n is not None:
        coord = coord.sample(min(coord_n, len(coord)), random_state=seed)
    if prose_n is not None:
        prose = prose.sample(min(prose_n, len(prose)), random_state=seed)
    both = pd.concat([coord, prose])
    return both.sort_values("index")


def grade_row_helper(item, judge, rubric, variant, column, model, delay):
    from eval_open.rubrics import build_grading_prompt

    question = item["question"]
    answer = item["answer"]
    reply = item[column]
    prompt = build_grading_prompt(question, answer, reply, rubric)
    score, raw = grade(prompt, judge=judge, model=model, delay=delay)

    row = {}
    row["index"] = int(item["index"])
    row["ref_type"] = item["ref_type"]
    row["category"] = item["category"]
    row["judge"] = judge
    row["model"] = model or "default"
    row["rubric"] = rubric
    row["variant"] = variant
    row["score"] = score
    row["raw"] = str(raw).replace("\n", " ")[:120]
    return row

#skips finished pairs and saves every 20 grades
def grade_all(items, judges, model, delay, out_path, done, records):


    total = len(items) * len(judges) * len(RUBRICS) * len(VARIANTS)
    print(f"{len(items)} items x {len(judges)} judges x {len(RUBRICS)} rubrics x "
          f"{len(VARIANTS)} variants = {total} cells ({len(done)} already done)")

    n = 0
    for _, item in items.iterrows():
        for judge in judges:
            for rubric in RUBRICS:
                for variant, column in VARIANTS.items():
                    n += 1
                    key = (int(item["index"]), judge, rubric, variant)
                    if key in done:
                        continue
                    row = grade_row_helper(item, judge, rubric, variant, column, model, delay)
                    records.append(row)
                    score = row["score"]
                    if len(records) % 20 == 0:
                        pd.DataFrame(records).to_csv(out_path, index=False)
                        print(f"  [{n}/{total}] idx={key[0]} {judge}/{rubric}/{variant} -> {score}")
    pd.DataFrame(records).to_csv(out_path, index=False)
    print(f"done -> {out_path} ({len(records)} rows)")


#chcks for the openai key first if gpt-4o is grading
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", default="gemini,claude",
                    help="comma list of gpt-4o,gemini,claude")
    ap.add_argument("--model", default=None,
                    help="override the judge's default model id (e.g. gemini-3.5-flash); "
                         "applies to every judge in --judges")
    ap.add_argument("--coord-sample", type=int, default=None, help="cap coord_ref items")
    ap.add_argument("--prose-sample", type=int, default=None, help="cap prose_ref items")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--delay", type=float, default=0.0, help="per-call delay (rate limiting)")
    ap.add_argument("--out", default="results/open/isolation.csv")
    args = ap.parse_args()

    judges = []
    for name in args.judges.split(","):
        name = name.strip()
        if name:
            judges.append(name)
    if "gpt-4o" in judges and "OPENAI_API_KEY" not in os.environ:
        raise SystemExit("gpt-4o requested but OPENAI_API_KEY is not set in .env")

    preds = pd.read_parquet(PRED)
    items = sample_items(preds, args.coord_sample, args.prose_sample, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    done, records = load_done(args.out)

    grade_all(items, judges, args.model, args.delay, args.out, done, records)


#only runs the grading test if run directly
if __name__ == "__main__":
    main()
