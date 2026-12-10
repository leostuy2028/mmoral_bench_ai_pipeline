#if hand labeling barely helps the detector might not help much either
#4 iamges left since one couldn't be numbered
import base64
import os
import re
import pandas as pd

import eval_open.run_batched as rb
from eval_open.prompts_open import COAX_SYSTEM
from eval_open.judges import grade
from eval_open.rubrics import build_grading_prompt

DATA = "data/open_ended.parquet"
PRIMER = "reference/opg_primer.txt"
OVDIR = "results/open/overlay_ceiling_5img"
OUT = "results/open/overlay_needle.csv"
NOTE = ("The green numbers printed on this X-ray are FDI tooth codes labeling each tooth; "
        "use them to state which tooth a finding is on.")
IMAGES = ["016690.jpg", "016713.jpg", "016726.jpg", "016655.jpg"]


#same questions on the plain x-ray and the one with numbers drawn in
def grade_image(img, group, primer):
    overlay_path = os.path.join(OVDIR, img.replace(".jpg", "_overlay.jpg"))
    overlay_b64 = base64.b64encode(open(overlay_path, "rb").read()).decode()
    questions = group["question"].tolist()
    plain_answers, _ = rb.answer_image(group.iloc[0]["image"], questions, primer, COAX_SYSTEM,
                                       "gemini", "gemini-3.5-flash")
    overlay_answers, _ = rb.answer_image(overlay_b64, questions, primer, COAX_SYSTEM,
                                         "gemini", "gemini-3.5-flash", detection_text=NOTE)
    rows = []
    for i, (_, row) in enumerate(group.iterrows()):
        plain_score, _ = grade(build_grading_prompt(row["question"], str(row["answer"]),
                                                     plain_answers[i], "original"), judge="gpt-4o")
        overlay_score, _ = grade(build_grading_prompt(row["question"], str(row["answer"]),
                                                       overlay_answers[i], "original"), judge="gpt-4o")
        rows.append({"img": img[:6], "teeth": "Teeth" in str(row["category"]),
                     "isloc": bool(re.search(r"which (tooth|teeth)", str(row["question"]), re.I)),
                     "plain": plain_score, "ov": overlay_score})
    return rows


#prints the change in score for just this group
def print_subset(subset, name):
    if len(subset):
        print(f"  {name:16s} n={len(subset):2d}  {subset.plain.mean()*100:5.1f}% -> {subset.ov.mean()*100:5.1f}%  "
              f"({(subset.ov.mean()-subset.plain.mean())*100:+.1f})")


#non tooth qustions help check if the labels are changing unrelated answers too
def main():
    rb.REASONING_EFFORT = "minimal"
    primer = open(PRIMER, encoding="utf-8").read()
    df = pd.read_parquet(DATA)
    rows = []
    for img in IMAGES:
        group = df[df.image_name == img].sort_values("index")
        rows.extend(grade_image(img, group, primer))
    results = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    results.to_csv(OUT, index=False)

    print("gemini-3.5-flash, plain vs accurate overlay (4 images):")
    print_subset(results, "ALL")
    print_subset(results[results.teeth], "TEETH")
    print_subset(results[results.isloc], "LOCALIZE")
    print_subset(results[~results.teeth], "non-teeth")
    print("\nper image (all Qs):")
    for image_tag, image_rows in results.groupby("img"):
        print(f"  {image_tag}: {image_rows.plain.mean()*100:.0f}% -> "
              f"{image_rows.ov.mean()*100:.0f}%  (n={len(image_rows)})")
    print(f"\nwrote {OUT}  (nondeterministic; exact %s vary run to run)")


#only starts the overlay test here if run directly
if __name__ == "__main__":
    main()
