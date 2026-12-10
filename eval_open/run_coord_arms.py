#getting points for a box doesnt mean the box was in the right place
#gives the box version 2048 tokens since the coordinates take up space
import argparse
import re
import pandas as pd
from pathlib import Path

from dataio.data_loader import decode_image
from eval_open.answerer import answer_openai_custom
from eval_open.judges import grade
from eval_open.rubrics import build_grading_prompt
from eval_open.prompts_open import build_arm, ARMS
from utils.results_io import write_results

DATA = "data/open_ended.parquet"
PREDS = "eval_open/predictions.parquet"
PRIMER = "reference/opg_primer.txt"
RUBRIC = "original"
DETAIL = "high"
MAX_TOKENS = {"coax_primer_coords": 2048}

#only checks the first 200 chars so a refusal later could get missed
_REFUSAL_PAT = re.compile(
    r"\b(i'?m unable|i am unable|cannot (see|view|interpret|analyze|provide)|"
    r"unable to (see|view|interpret|analyze|provide)|i can'?t (see|view|help)|"
    r"as an ai|i cannot assist)\b", re.I)


def looks_refused(answer):
    text = str(answer).strip()
    return (not text) or bool(_REFUSAL_PAT.search(text[:200]))


#same seed so each prompt gets the same questions
def select_items(ref_type, n, seed):
    preds = pd.read_parquet(PREDS)
    if ref_type != "all":
        preds = preds[preds.ref_type == ref_type]
    n = min(n, len(preds))
    sample = preds.sample(n, random_state=seed)
    indexes = sample["index"].tolist()
    return sorted(indexes)


#saves the actual response and whether it looks like a refusal
def finished_pairs_helper(records):
    #each question can have a reply from more than one setup
    done = set()
    for record in records:
        item = int(record["index"])
        done.add((item, record["arm"]))
    return done


def phase1_answer(items, arms, model, ans_out):
    records, done = [], set()
    if Path(ans_out).exists():
        records = pd.read_csv(ans_out).to_dict("records")
        done = finished_pairs_helper(records)
    primer = open(PRIMER, encoding="utf-8").read()
    for _, item in items.iterrows():
        img_b64 = item["image"]
        img_w, img_h = decode_image(img_b64).size
        for arm in arms:
            if (int(item["index"]), arm) in done:
                continue
            system, user = build_arm(arm, item["question"], primer, img_w, img_h)
            ans = answer_openai_custom(img_b64, system, user, model=model,
                                       max_tokens=MAX_TOKENS.get(arm, 1024),
                                       detail=DETAIL)
            records.append({"index": int(item["index"]), "arm": arm,
                            "question": item["question"], "gt": str(item["answer"]),
                            "answer": ans, "refused": int(looks_refused(ans))})
            preview = "REFUSED"
            if not looks_refused(ans):
                preview = ans[:50].replace("\n", " ")
            print(f"  [answer] idx={item['index']:>3} {arm:<20} {preview}")
            pd.DataFrame(records).to_csv(ans_out, index=False)
    return pd.DataFrame(records)


#keps the original grading rules for all the prompts
def phase2_grade(answers, judge, judge_model, score_out):
    records, done = [], set()
    if Path(score_out).exists():
        records = pd.read_csv(score_out).to_dict("records")
        done = finished_pairs_helper(records)
    for _, row in answers.iterrows():
        key = (int(row["index"]), row["arm"])
        if key in done:
            continue
        prompt = build_grading_prompt(row["question"], row["gt"], row["answer"], RUBRIC)
        score, raw = grade(prompt, judge=judge, model=judge_model)
        records.append({"index": int(row["index"]), "arm": row["arm"],
                        "score": score, "judge_raw": str(raw).replace("\n", " ")[:40]})
        print(f"  [grade]  idx={row['index']:>3} {row['arm']:<20} -> {score}")
        pd.DataFrame(records).to_csv(score_out, index=False)
    return pd.DataFrame(records)


#compares each prompt with the one right before it to see what that change did
def report(answers, scores, arms):
    from scipy.stats import wilcoxon
    print("\n" + "=" * 68)
    print(f"COORD-ARMS  n={answers['index'].nunique()}  grader=original (unchanged)")
    print("=" * 68)
    piv = scores.pivot_table(index="index", columns="arm", values="score")
    ref = answers.groupby("arm")["refused"].mean() * 100
    print(f"{'arm':<22}{'score':>8}{'refuse%':>9}")
    for arm in arms:
        arm_score = piv[arm].mean() * 100 if arm in piv else float("nan")
        print(f"{arm:<22}{arm_score:>7.1f}%{ref.get(arm, 0):>8.1f}%")
    print("-" * 68)
    for arm_a, arm_b in zip(arms, arms[1:]):
        if arm_a in piv and arm_b in piv:
            delta = (piv[arm_b] - piv[arm_a]).dropna()
            try:
                p_value = 1.0
                if delta.abs().sum():
                    test = wilcoxon(delta, zero_method="zsplit")
                    p_value = test.pvalue
            except ValueError:
                p_value = 1.0
            print(f"  {arm_b} - {arm_a}: {delta.mean()*100:+.1f} pts  (Wilcoxon p={p_value:.3g})")
    print("=" * 68)


def read_args_helper():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--ref-type", default="coord_ref",
                    choices=["coord_ref", "prose_ref", "all"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="gpt-4o", help="answerer model")
    ap.add_argument("--judge", default="gpt-4o", choices=["gpt-4o", "gemini", "claude"])
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--arms", default=",".join(ARMS), help="comma-separated subset of arms")
    ap.add_argument("--tag", default=None)
    return ap.parse_args()


def build_meta_helper(args, arms, tag, items, answers):
    #saves the command too but could leave out the custom judge
    cmd = (f"python -m eval_open.run_coord_arms --n {args.n} --ref-type {args.ref_type} "
           f"--seed {args.seed} --model {args.model} --judge {args.judge} "
           f"--arms {args.arms} --tag {tag}")

    base_meta = {}
    base_meta["experiment"] = "E-open-coord (coordinate-elicitation arms)"
    base_meta["paper_section"] = "§6.1/§6.2"
    base_meta["model"] = args.model
    base_meta["judge"] = f"{args.judge}/{args.judge_model or 'default'}"
    base_meta["config"] = (f"temperature=0.0, image_detail={DETAIL}, "
                           f"max_tokens=1024 (coords 2048; verified non-binding, no truncation); "
                           f"grader=rubric='original' (verbatim VLMEvalKit, UNCHANGED)")
    base_meta["dataset"] = f"data/open_ended.parquet (ref_type={args.ref_type})"
    base_meta["slice"] = f"{args.ref_type} sample n={len(items)} seed={args.seed}"
    base_meta["arms"] = arms
    base_meta["n"] = int(answers["index"].nunique())
    base_meta["command"] = cmd
    return base_meta


def write_sidecars_helper(ans_out, score_out, base_meta):
    #both files get the same notes with their own description
    answers_meta = dict(base_meta)
    answers_meta["description"] = "REAL model answers, 4 prompt arms (plain/coax/+primer/+coords)"
    write_results(pd.read_csv(ans_out), ans_out, answers_meta)

    scores_meta = dict(base_meta)
    scores_meta["description"] = "judge scores under the benchmark's own unchanged grader"
    write_results(pd.read_csv(score_out), score_out, scores_meta)
    print(f"\nsidecars written: {ans_out}.meta.json, {score_out}.meta.json")


#chooses the questions once before running the prompts
def main():
    args = read_args_helper()

    arms = []
    for arm in args.arms.split(","):
        if arm:
            arms.append(arm)
    tag = args.tag or f"{args.model}_n{args.n}"
    ans_out = f"results/open/coordarms_{tag}_answers.csv"
    score_out = f"results/open/coordarms_{tag}_scores.csv"
    Path("results/open").mkdir(parents=True, exist_ok=True)

    idx = select_items(args.ref_type, args.n, args.seed)
    df = pd.read_parquet(DATA)
    items = df[df["index"].isin(idx)].sort_values("index")
    print(f"ref_type={args.ref_type} n={len(items)} seed={args.seed} arms={arms}")
    print(f"answerer={args.model}  judge={args.judge}  grader={RUBRIC} (unchanged)")
    print(f"-> {ans_out}\n-> {score_out}\n")

    #answer every question with every prompt, then grade the answers
    print(f"Phase 1: {len(items)} items x {len(arms)} arms = {len(items)*len(arms)} answers ...")
    answers = phase1_answer(items, arms, args.model, ans_out)
    print(f"\nPhase 2: grading {len(answers)} answers under '{RUBRIC}' with {args.judge} ...")
    scores = phase2_grade(answers, args.judge, args.judge_model, score_out)
    report(answers, scores, arms)

    base_meta = build_meta_helper(args, arms, tag, items, answers)
    write_sidecars_helper(ans_out, score_out, base_meta)


#only starts the prompt comparison if run directly
if __name__ == "__main__":
    main()
