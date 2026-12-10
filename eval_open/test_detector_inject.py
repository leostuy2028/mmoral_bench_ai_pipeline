#a gets no chart and b gets the yolo chart. both get the same time to think
#first digit gives the quadrant, second tells us which tooth
import argparse
import json
import re
import sys
import pandas as pd
from dotenv import load_dotenv

import eval_open.run_batched as rb
from eval_open.run_batched import build_user, parse_numbered, PROVIDERS
from eval_open.prompts_open import COAX_SYSTEM
from eval_open.rubrics import build_grading_prompt
from eval_open.judges import grade

sys.path.insert(0, "paper_analysis")
from question_concreteness import classify

load_dotenv(".env")
DATA = "data/open_ended.parquet"
MAP = "reference/mmoral_map.json"
PRIMER = open("reference/opg_primer.txt", encoding="utf-8").read()
SCORES = "results/open/batched_gemini35_plain578_scores.csv"

QUAD = {"1": "upper-right", "2": "upper-left", "3": "lower-left", "4": "lower-right"}
TOOTH = {"1": "central incisor", "2": "lateral incisor", "3": "canine", "4": "first premolar",
         "5": "second premolar", "6": "first molar", "7": "second molar", "8": "third molar (wisdom)"}
FINDING = (r"caries|cariou|filling|restor|crown|implant|bridge|root canal|endodon|lesion|"
           r"impact|periapical|bone loss|patholog|decay|interven|condition of")


#writes out the tooth name so the model sees more than just a number
def anat(fdi):
    return f"{QUAD[fdi[0]]} {TOOTH[fdi[1]]}"


def build_chart(entry):
    teeth = sorted(entry["teeth"], key=lambda tooth: tooth["fdi"])
    lines = [f"  #{tooth['fdi']} = {anat(tooth['fdi'])}" for tooth in teeth]
    return (f"Total teeth detected on this X-ray: {entry['count']}.\n"
            f"Of these, {len(teeth)} were confidently numbered (FDI code = position):\n"
            + "\n".join(lines)
            + "\n(The other detected teeth were located but not confidently numbered.)")


#remove the base64 label if the image already has one
def strip_b64(s):
    return re.sub(r"^data:image/\w+;base64,", "", str(s))


#keeps the 4 question types where knowing the teeth might help
def select_targets(op, wrong_only=True):
    scores = pd.read_csv(SCORES)
    merged = op.merge(scores, on="index")
    merged["bucket"] = merged.question.map(classify)
    lower_question = merged.question.str.lower()
    merged["dtype"] = "other"
    merged.loc[lower_question.str.contains("how many"), "dtype"] = "count"
    merged.loc[lower_question.str.contains("missing|absent"), "dtype"] = "missing"
    merged.loc[lower_question.str.contains(r"which (?:tooth|teeth)") & lower_question.str.contains(FINDING),
              "dtype"] = "whichtooth"
    merged.loc[lower_question.str.contains(r"#?\b[1-4][1-8]\b") & lower_question.str.contains(FINDING),
              "dtype"] = "cond#N"
    relevant = merged.bucket.eq("Concrete") & merged.dtype.isin(["count", "missing", "whichtooth", "cond#N"])
    selected = merged[relevant]
    if wrong_only:
        selected = selected[selected.score <= 0.4]
    return selected.copy()


#sends one image with all its questions and splits the answers by nubmer
def run_image(provider, model, b64, questions, chart):
    user = build_user(PRIMER, questions, detection_text=chart)
    raw = PROVIDERS[provider](b64, COAX_SYSTEM, user, model)
    return parse_numbered(raw, len(questions))


#gets the chart answer and the plain one unless we only asked for the chart
def run_target_image(provider, model, image_name, op, tmap, target_idx, dtype_of, base, chart_only):
    sub = op[op.image_name == image_name].sort_values("index")
    questions, ground_truths, indices = sub.question.tolist(), sub.answer.tolist(), sub["index"].tolist()
    b64 = strip_b64(sub.image.iloc[0])
    chart = build_chart(tmap[image_name])
    ans_b = run_image(provider, model, b64, questions, chart)
    ans_a = None if chart_only else run_image(provider, model, b64, questions, None)
    rows = []
    for i, (index, question, ground_truth) in enumerate(zip(indices, questions, ground_truths)):
        if index not in target_idx:
            continue
        score_b = grade(build_grading_prompt(question, ground_truth, ans_b[i], "original"))[0]
        row = {"image": image_name, "index": index, "dtype": dtype_of[index], "q": question[:52],
              "base": base[index], "B_chart": score_b, "ansB": ans_b[i][:60]}
        a_tag = ""
        if not chart_only:
            row["A_nochart"] = grade(build_grading_prompt(question, ground_truth, ans_a[i], "original"))[0]
            row["ansA"] = ans_a[i][:60]
            a_tag = f"A {row['A_nochart']:.1f}  "
        rows.append(row)
        print(f"  {image_name} [{index}] {dtype_of[index]:10s} base {base[index]:.1f}  {a_tag}B {score_b:.1f}  "
              f"| {question[:40]}")
    return rows


#if it fixes one and messes up another the score stays the same
def print_summary(df, think, chart_only, out_path):
    print(f"\n=== {len(df)} target questions ===")
    print(f"baseline (committed plain578):         {df.base.mean()*100:.1f}%")
    if not chart_only:
        print(f"A (no chart, think {think}):         {df.A_nochart.mean()*100:.1f}%")
    print(f"B (+ detector chart, think {think}):  {df.B_chart.mean()*100:.1f}%")
    print(f"NET (B - baseline): {(df.B_chart.mean()-df.base.mean())*100:+.1f} pts")
    rescued, regressed = df[df.base <= 0.4], df[df.base > 0.4]
    if len(rescued):
        print(f"  rescue        (base<=0.4, n={len(rescued):2d}): {rescued.base.mean()*100:4.0f}% -> "
              f"{rescued.B_chart.mean()*100:4.0f}%")
    if len(regressed):
        print(f"  already-right (base >0.4, n={len(regressed):2d}): {regressed.base.mean()*100:4.0f}% -> "
              f"{regressed.B_chart.mean()*100:4.0f}%   <- regression check")
    print("\nby type (n | baseline | B+chart | delta):")
    for dtype, group in df.groupby("dtype"):
        print(f"  {dtype:10s} n={len(group):2d}  {group.base.mean()*100:5.1f}%  {group.B_chart.mean()*100:5.1f}%  "
              f"{(group.B_chart.mean()-group.base.mean())*100:+.1f}")
    print(f"wrote {out_path}")


def read_args_helper():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="gemini")
    parser.add_argument("--model", default="gemini-3.5-flash")
    parser.add_argument("--think", type=int, default=8192, help="Gemini thinking budget")
    parser.add_argument("--effort", default="high", help="OpenAI reasoning effort")
    parser.add_argument("--n-images", type=int, default=10, help="max target images (ignored with --all)")
    parser.add_argument("--all", action="store_true",
                        help="all 148 detector-relevant concrete Qs (net effect), not just gemini-wrong")
    parser.add_argument("--chart-only", action="store_true",
                        help="skip the no-chart arm; compare chart directly to the committed baseline")
    return parser.parse_args()


def pick_target_images_helper(tgt, tmap, args):
    #only the x-rays that have a tooth map
    images = []
    for image_name in dict.fromkeys(tgt.image_name):
        if image_name in tmap:
            images.append(image_name)
    if args.all:
        return images
    return images[: args.n_images]


def out_path_helper(args):
    tag_all = ""
    if args.all:
        tag_all = "_all"
    model_name = args.model.replace('.', '').replace('-', '')
    return f"results/open/detector_inject_{model_name}{tag_all}.csv"


#only tests x-rays we have a yolo map for
def main():
    args = read_args_helper()

    rb.THINKING_BUDGET = args.think
    rb.REASONING_EFFORT = args.effort

    op = pd.read_parquet(DATA)
    tmap = json.load(open(MAP))
    tgt = select_targets(op, wrong_only=not args.all)
    target_idx = set(tgt["index"])
    dtype_of = dict(zip(tgt["index"], tgt.dtype))
    base = dict(zip(tgt["index"], tgt.score))
    target_images = pick_target_images_helper(tgt, tmap, args)

    arms = "A=no chart, B=+chart"
    if args.chart_only:
        arms = "B=+chart only"
    print(f"{len(target_idx)} target questions across {tgt.image_name.nunique()} images; "
          f"running {len(target_images)} images.")
    print(f"arms: {arms} | model={args.model} think={args.think} effort={args.effort}\n")

    #run every target x-ray and collect one row per question
    rows = []
    for image_name in target_images:
        rows += run_target_image(args.provider, args.model, image_name, op, tmap, target_idx, dtype_of,
                                 base, args.chart_only)

    df = pd.DataFrame(rows)
    out_path = out_path_helper(args)
    df.to_csv(out_path, index=False)
    print_summary(df, args.think, args.chart_only, out_path)


#only strats the chart test if run directly
if __name__ == "__main__":
    main()
