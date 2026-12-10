import os
import pandas as pd
from dataio.data_loader import load_closed
from prompts.claude import build_prompt
from clients.claude_client import call, looks_like_refusal
from clients.errors import APICallFailed

RESULTS_PATH = "results/closed_results.csv"


def print_summary(df):
    accuracy = df["correct"].mean() * 100
    print(f"\n{'='*55}")
    print(f"Overall accuracy : {accuracy:.2f}%  (GPT-4o baseline: 41.45%)")
    print(f"\nBy category:")
    groups = df.groupby("category")
    cat_acc = groups["correct"].mean() * 100
    ranked = cat_acc.sort_values(ascending=False)
    for cat, acc in ranked.items():
        matches = df["category"] == cat
        n = len(df[matches])
        print(f"  {cat:<40} {acc:.1f}%  (n={n})")


def _load_done(results_path, total):
    """Read an existing results CSV, if any, and report how much of `total` is done."""
    if os.path.exists(results_path):
        done = pd.read_csv(results_path)
        done_indices = set(done["index"].tolist())
        print(f"Resuming — {len(done_indices)}/{total} already done")
    else:
        done = pd.DataFrame()
        done_indices = set()
    return done, done_indices


def _checkpoint(done, results, results_path):
    """Every 10th new result, write the combined (done + new) results to disk."""
    if len(results) % 10 == 0:
        new_rows = pd.DataFrame(results)
        combined = pd.concat([done, new_rows], ignore_index=True)
        combined.to_csv(results_path, index=False)


def result_row_helper(row, predicted, raw, correct):
    #one row of the results file
    result = {}
    result["index"] = row["index"]
    result["file_name"] = row["file_name"]
    result["category"] = row["category"]
    result["question"] = row["question"]
    result["answer"] = row["answer"]
    result["predicted"] = predicted
    result["raw_response"] = raw
    result["correct"] = correct
    result["refused"] = looks_like_refusal(raw)
    return result


def status_helper(row, predicted, correct):
    #show what the model picked when it was wrong
    status = "OK"
    if not correct:
        expected = row["answer"]
        status = f"WRONG (got {predicted}, expected {expected})"
    return status


def run(limit=None):
    df = load_closed()
    if limit:
        df = df.head(limit)

    os.makedirs("results", exist_ok=True)
    done, done_indices = _load_done(RESULTS_PATH, len(df))

    results = []

    for _, row in df.iterrows():
        #skip the questions answered in an earlier run
        if row["index"] in done_indices:
            continue

        system, messages = build_prompt(row)
        try:
            predicted, raw = call(system, messages)
        except APICallFailed as e:
            # skip: leave the item out of the CSV so it is retried on the next resume,
            # never write an error string as if it were a model answer (§1.0 rule 6).
            print(f"  [SKIP index {row['index']}] {e}")
            continue
        correct = predicted == row["answer"]
        results.append(result_row_helper(row, predicted, raw, correct))

        completed = len(done_indices) + len(results)
        total = len(df)
        status = status_helper(row, predicted, correct)
        print(f"[{completed}/{total}] {status} | {row['category']}")

        #save after every question in case the run stops
        _checkpoint(done, results, RESULTS_PATH)

    final = pd.concat([done, pd.DataFrame(results)], ignore_index=True)
    final.to_csv(RESULTS_PATH, index=False)
    print_summary(final)


if __name__ == "__main__":
    run()
