#same 49 questions on 39 x-rays with and without the map
#loads the helpers and points to the saved tooth map
import argparse
import json
import os
import re
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

import eval_open.run_batched as rb
from eval_open.prompts_open import COAX_SYSTEM
from eval_open.judges import grade
from eval_open.rubrics import build_grading_prompt

DATA = "data/open_ended.parquet"
PRIMER = "reference/opg_primer.txt"
DET = "reference/teeth_detections.json"
BASELINE = "results/open/batched_gpt5mini_scores.csv"


#looks for "which tooth" or "which teeth" in the teeth questions
def localize_idx(df):
    loc = df[(df.category.astype(str).str.contains("Teeth")) &
             (df.question.str.contains(r"which (tooth|teeth)", case=False, regex=True))]
    return set(loc["index"])


def teeth_set(text):
    return set(re.findall(r"#?\b([1-4][1-8])\b", str(text)))


#gets both sets of answers for the smae image
def answer_both_arms(image_name, df, primer, provider, model, det_map):
    group = df[df.image_name == image_name].sort_values("index")
    image_b64, questions = group.iloc[0]["image"], group["question"].tolist()
    ans_ctrl, _ = rb.answer_image(image_b64, questions, primer, COAX_SYSTEM, provider, model,
                                  detection_text=None)
    ans_det, _ = rb.answer_image(image_b64, questions, primer, COAX_SYSTEM, provider, model,
                                 detection_text=det_map.get(image_name))
    return {int(index): (ctrl, det) for index, ctrl, det in zip(group["index"], ans_ctrl, ans_det)}


#has gpt-4o score both replies to each location question
def grade_localize_items(df, loc_idx, both):
    records = []
    for index in sorted(loc_idx):
        row = df[df["index"] == index].iloc[0]
        ans_ctrl, ans_det = both.get(index, ("", ""))
        score_ctrl, _ = grade(build_grading_prompt(row.question, row["answer"], ans_ctrl, "original"),
                              judge="gpt-4o")
        score_det, _ = grade(build_grading_prompt(row.question, row["answer"], ans_det, "original"),
                             judge="gpt-4o")
        records.append({"index": index, "question": row.question, "gt": str(row["answer"]),
                        "ans_ctrl": ans_ctrl, "ans_det": ans_det,
                        "score_ctrl": score_ctrl, "score_det": score_det})
    return pd.DataFrame(records)


def read_args_helper():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt-5-mini")
    parser.add_argument("--provider", default="openai", choices=["openai", "gemini", "anthropic"])
    parser.add_argument("--effort", default="minimal")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", default="results/open/localize_detection.csv")
    return parser.parse_args()


def answer_all_images_helper(loc_images, df, primer, args, det_map):
    #runs a few x-rays at once. the progress count assumes 6 questions per image
    both = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = []
        for image_name in loc_images:
            job = pool.submit(answer_both_arms, image_name, df, primer, args.provider, args.model, det_map)
            futures.append(job)
        for future in as_completed(futures):
            both.update(future.result())
            print(f"  answered ~{len(both)//6}/{len(loc_images)} images")
    return both


def show_results_helper(out):
    from scipy.stats import wilcoxon
    delta = out.score_det - out.score_ctrl

    #the test needs at least one score that changed
    p_value = 1.0
    if delta.abs().sum():
        p_value = wilcoxon(delta, zero_method="zsplit").pvalue
    print("\n" + "=" * 60)
    print(f"LOCALIZE: baseline (no det, batched) vs +detection map, gpt-5-mini minimal, n={len(out)}")
    print(f"  control (baseline)  : {out.score_ctrl.mean()*100:.1f}%")
    print(f"  + detection map     : {out.score_det.mean()*100:.1f}%")
    print(f"  paired delta        : {delta.mean()*100:+.1f} pts  (Wilcoxon p={p_value:.3g}; "
          f"up {int((delta>0).sum())}, down {int((delta<0).sum())}, same {int((delta==0).sum())})")
    print("=" * 60)


#stop if any x-ray is missing its map or the two runs won't match
def main():
    args = read_args_helper()
    rb.REASONING_EFFORT = args.effort
    primer = open(PRIMER, encoding="utf-8").read()
    det_map = json.load(open(DET, encoding="utf-8"))
    df = pd.read_parquet(DATA)
    loc_idx = localize_idx(df)
    loc_images = sorted(df[df["index"].isin(loc_idx)].image_name.unique())

    missing = []
    for image_name in loc_images:
        if image_name not in det_map:
            missing.append(image_name)
    if missing:
        print(f"ABORT: {len(missing)}/{len(loc_images)} LOCALIZE images still lack a detection map.")
        return
    print(f"{args.model}: {len(loc_idx)} LOCALIZE items across {len(loc_images)} images; BOTH arms (batched)...")

    both = answer_all_images_helper(loc_images, df, primer, args, det_map)

    #checks how many scores went up, down or stayed the same with the map
    out = grade_localize_items(df, loc_idx, both)
    os.makedirs("results/open", exist_ok=True)
    out.to_csv(args.out, index=False)
    show_results_helper(out)


#only tests the maps when we start this file
if __name__ == "__main__":
    main()
