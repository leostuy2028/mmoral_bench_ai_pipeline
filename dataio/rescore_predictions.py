#old parser could read a even when the model clearly said d
#uses the current letter reader on the old responses
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from clients.parsing import extract_letter

DEFAULT_FILES = [
    f"results/nshot/closed_gemini-3.5-flash_k{k}_cleanshuf_think0.csv" for k in (0, 1, 3, 5)
]


def read_letters_again_helper(df, cot):
    #anything that is not a to d counts as no answer
    new_pred = []
    for raw_response in df["raw_response"].tolist():
        letter = extract_letter(str(raw_response), cot=cot)
        if letter not in ("A", "B", "C", "D"):
            letter = None
        new_pred.append(letter)
    return new_pred


def count_changed_helper(df, new_pred):
    valid_old_pred = df["predicted"].isin(list("ABCD"))
    old_pred = df["predicted"].where(valid_old_pred).tolist()

    #an old letter that was not a to d is treated as no answer
    changed = 0
    for old, new in zip(old_pred, new_pred):
        old_letter = None
        if isinstance(old, str):
            old_letter = old
        if old_letter != new:
            changed += 1
    return changed


#checks the saved reply again and updates the letter and whether it was right
def rescore_file(path):
    df = pd.read_csv(path)
    required_columns = {"raw_response", "predicted", "answer"}
    if not required_columns <= set(df.columns):
        print(f"  [skip] {path}: missing required columns")
        return 0

    cot = "_cot" in os.path.basename(path)
    new_pred = read_letters_again_helper(df, cot)
    changed = count_changed_helper(df, new_pred)
    if changed == 0:
        print(f"  [ok, no change] {path}")
        return 0

    #save the old score before replacing the letters
    was_correct = df["predicted"] == df["answer"]
    old_acc = round(100 * was_correct.mean(), 1)
    df["predicted"] = new_pred
    correct = []
    for pred, answer in zip(new_pred, df["answer"].tolist()):
        correct.append(pred == answer)
    df["correct"] = correct
    new_acc = round(100 * df["correct"].mean(), 1)
    df.to_csv(path, index=False)
    print(f"  [rescored] {path}: {changed} rows changed, acc {old_acc} -> {new_acc}")
    return changed


#rescores the 4 default files unless other files are given
def main():
    files = sys.argv[1:] or DEFAULT_FILES
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    total = 0
    for file_path in files:
        full_path = file_path
        if not os.path.isabs(file_path):
            full_path = os.path.join(repo, file_path)
        total += rescore_file(full_path)
    print(f"\ndone: {total} row(s) re-scored across {len(files)} file(s)")


if __name__ == "__main__":
    main()
