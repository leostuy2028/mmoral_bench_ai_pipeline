#best possible pick was 63.2%. combining them only got 30.9%
#sets gemini's thinking budget to 12000 and uses gpt-4o to grade
import argparse
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

import eval_open.run_batched as rb
from eval_open.judges import grade
from eval_open.rubrics import build_grading_prompt

sys.path.insert(0, "paper_analysis")
from question_concreteness import classify

DATA = "data/open_ended.parquet"
GEM_ANSWERS = "results/open/batched_gemini35_plain578_answers.csv"
GPT_ANSWERS = "results/open/batched_gpt5mini_answers.csv"
ANS = "results/open/ensemble_gemjudge_concrete_answers.csv"
SCO = "results/open/ensemble_gemjudge_concrete_scores.csv"

MODEL = "gemini-3.5-flash"
THINKING = 12000
JUDGE = "gpt-4o"
RUBRIC = "original"

SYSTEM = "You are an expert dental radiologist examining a panoramic X-ray."


#gives gemini both drafts and the x-ray to check them against
def build_user(question, answer_a, answer_b):
    return (f"Question: {question}\n\n"
            f"Two draft answers were proposed by different readers.\n\n"
            f"Answer A:\n{answer_a}\n\n"
            f"Answer B:\n{answer_b}\n\n"
            f"Examine the panoramic X-ray yourself and determine the most accurate answer to the question. "
            f"You may agree with A, agree with B, or write a corrected answer if both are wrong or incomplete. "
            f"Reply with ONLY your single best final answer to the question.")


def load_saved_answers_helper():
    #pick up the answers saved by an earlier run
    done = {}
    if os.path.exists(ANS):
        saved = pd.read_csv(ANS)
        for _, row in saved.iterrows():
            item = int(row["index"])
            done[item] = row
    return done


def combine_drafts_helper(row, gem_answers, gpt_answers, imgmap):
    #switches which model is a so picking the first draft doesn't always favor gemini
    idx = int(row["index"])
    gem_ans, gpt_ans = str(gem_answers.get(idx, "")), str(gpt_answers.get(idx, ""))
    gem_is_A = random.Random(idx).random() < 0.5
    if gem_is_A:
        answer_a, answer_b = gem_ans, gpt_ans
    else:
        answer_a, answer_b = gpt_ans, gem_ans

    try:
        final = rb._gemini(imgmap[row["image_name"]], SYSTEM,
                           build_user(row["question"], answer_a, answer_b), MODEL)
    except Exception as error:
        print(f"  [skip {idx}] {error}")
        return None
    return {"index": idx, "image_name": row["image_name"], "question": row["question"],
            "gt": str(row["answer"]), "gem_is_A": gem_is_A, "final": final}


#reuses both models' answers on the concrete questions
def answer(workers):
    data = pd.read_parquet(DATA)
    gem_answers = pd.read_csv(GEM_ANSWERS).set_index("index")["answer"]
    gpt_answers = pd.read_csv(GPT_ANSWERS).set_index("index")["answer"]
    data["bucket"] = data.question.map(classify)
    concrete = data[data.bucket == "Concrete"].copy()
    imgmap = data.drop_duplicates("image_name").set_index("image_name")["image"]

    #only ask about the questions we have not finished
    done = load_saved_answers_helper()
    todo = []
    for _, row in concrete.iterrows():
        item = int(row["index"])
        if item not in done:
            todo.append(row)
    print(f"concrete={len(concrete)}  done={len(done)}  todo={len(todo)}")

    #saves every 20 replies and once more for the ones left over
    records = list(done.values())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = []
        for row in todo:
            job = pool.submit(combine_drafts_helper, row, gem_answers, gpt_answers, imgmap)
            futures.append(job)
        for i, future in enumerate(as_completed(futures)):
            result = future.result()
            if result:
                records.append(result)
            if (i + 1) % 20 == 0:
                pd.DataFrame(records).to_csv(ANS, index=False)
                print(f"  answered {i+1}/{len(todo)}")
    pd.DataFrame(records).to_csv(ANS, index=False)
    print(f"phase1 done: {len(records)} answers -> {ANS}")


#grades a few at once but can hit gpt-4o's token limit
def saved_scores_helper(path):
    #keep the last score for each question
    scores = {}
    saved = pd.read_csv(path)
    for _, row in saved.iterrows():
        item = int(row["index"])
        scores[item] = row["score"]
    return scores


def score_rows_helper(scores):
    records = []
    for item, score in scores.items():
        records.append({"index": item, "score": score})
    return records


def grade_parallel(workers):
    answers = pd.read_csv(ANS)
    scored_done = {}
    if os.path.exists(SCO):
        scored_done = saved_scores_helper(SCO)
    records = score_rows_helper(scored_done)

    def grade_one(row):
        idx = int(row["index"])
        if idx in scored_done:
            return None
        score, _ = grade(build_grading_prompt(row["question"], row["gt"], row["final"], RUBRIC), judge=JUDGE)
        return {"index": idx, "score": score}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(grade_one, row) for _, row in answers.iterrows()]
        for i, future in enumerate(as_completed(futures)):
            result = future.result()
            if result:
                records.append(result)
            if (i + 1) % 40 == 0:
                pd.DataFrame(records).to_csv(SCO, index=False)
                print(f"  graded {i+1}")
    scores = pd.DataFrame(records)
    scores.to_csv(SCO, index=False)
    print(f"phase2 done: {len(scores)} scores -> {SCO}")
    print(f"ENSEMBLE concrete score: {scores.score.mean()*100:.1f}%")


#grades one at a time. the delay gets added twice here
def regrade_sequential(delay=1.2):
    answers = pd.read_csv(ANS)
    done = {}
    if os.path.exists(SCO + ".clean"):
        done = saved_scores_helper(SCO + ".clean")
    records = score_rows_helper(done)
    print(f"regrading {len(answers)-len(done)} of {len(answers)} (sequential)")
    for i, row in answers.iterrows():
        idx = int(row["index"])
        if idx in done:
            continue
        score, _ = grade(build_grading_prompt(row["question"], row["gt"], row["final"], RUBRIC),
                     judge=JUDGE, delay=delay)
        records.append({"index": idx, "score": score})
        time.sleep(delay)
        if (i + 1) % 30 == 0:
            pd.DataFrame(records).to_csv(SCO + ".clean", index=False)
            print(f"  graded {len(records)}/{len(answers)}  running mean {pd.DataFrame(records).score.mean()*100:.1f}%")
    scored = pd.DataFrame(records)
    scored.to_csv(SCO + ".clean", index=False)
    scored.to_csv(SCO, index=False)
    print(f"done: clean ensemble concrete score = {scored.score.mean()*100:.1f}%  (n={len(scored)})")


#can just regrade if we have the final answers already
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--regrade", action="store_true",
                    help="skip answering; re-grade the cached answers sequentially (rate-limit safe)")
    ap.add_argument("--delay", type=float, default=1.2, help="seconds between sequential grades")
    args = ap.parse_args()

    rb.THINKING_BUDGET = THINKING
    if args.regrade:
        regrade_sequential(args.delay)
        return
    answer(args.workers)
    grade_parallel(args.workers)


#only starts the draft comparision if run directly
if __name__ == "__main__":
    main()
