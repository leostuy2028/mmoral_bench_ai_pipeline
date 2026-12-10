#compares free text scores overall and by how the key was written
#checks which references are sentences and which are lists of boxes
import os
import pandas as pd

predictions = pd.read_parquet("eval_open/predictions.parquet")
RT = predictions[["index", "ref_type"]]


def group_score_helper(rows, kind):
    #only average questions with this type of answer
    matches = rows["ref_type"] == kind
    group = rows[matches]
    average = group["score"].mean()
    return average * 100

#mathces each model and prompt with the file that has its grades
ROWS = [
    ("GPT-4o (prompt-matched)", "primer, no coordinates",
     "results/open/batched_gpt4o_matched_scores.csv"),
    ("GPT-4o (coordinate-elicited)", "primer + coordinate elicitation",
     "results/open/coordarms_gpt4o_cpc_all_scores.csv"),
    ("gpt-5-mini", "primer, no coordinates",
     "results/open/batched_gpt5mini_scores.csv"),
    ("gpt-5-mini + 12 visual exemplars", "primer + exemplars, no coordinates",
     "results/open/batched_gpt5mini_ex_scores.csv"),
    ("gemini-3.5-flash", "primer, no coordinates (thinking 4000)",
     "results/open/batched_gemini35_plain578_scores.csv"),
]


#averages the partial credit for each type of reference separately
def stats(csv):
    #match each score to its question
    scores = pd.read_csv(csv)
    merged = scores.merge(RT, on="index")
    n = len(merged)
    overall = merged.score.mean() * 100
    prose = group_score_helper(merged, "prose_ref")
    coord = group_score_helper(merged, "coord_ref")
    return n, overall, prose, coord


#prints pending if a model's scores aren't saved yet
def main():
    print("| Model | Prompt | Overall | prose-ref (n=477) | coord-ref (n=101) |")
    print("|:--|:--|--:|--:|--:|")
    for label, prompt, csv in ROWS:
        #keep a spot for runs that are still missing
        if not os.path.exists(csv):
            print(f"| {label} | {prompt} | `[PENDING]` | | |")
            continue
        n, overall, prose, coord = stats(csv)
        print(f"| {label} | {prompt} | {overall:.1f}% | {prose:.1f}% | {coord:.1f}% |")
    print(f"\n(all rows: GPT-4o judge, rubric='original' unchanged; n={len(RT)} items, "
          "477 prose-ref + 101 coord-ref)")


#only prints the model table when started directly
if __name__ == "__main__":
    main()
