#only need to ask the model these 38 questions again
#32 where "none" is correct and 6 where it's a wrong choice
import os
import pandas as pd

CANONICAL = "data/closed_ended.parquet"
OUT_PARQUET = "data/closed_ended_blanks38.parquet"
OUT_MANIFEST = "results/closed_ended/blanks38_manifest.csv"
OPTS = ["option1", "option2", "option3", "option4"]
L = ["A", "B", "C", "D"]

BLANK_CORRECT = {41, 50, 58, 73, 77, 87, 91, 105, 113, 114, 116, 125, 175, 188, 199, 205, 230,
                 240, 288, 297, 327, 337, 391, 396, 435, 440, 444, 446, 455, 456, 477, 486}
BLANK_DISTRACTOR = {45, 48, 162, 204, 243, 325}
BLANK_INDICES = BLANK_CORRECT | BLANK_DISTRACTOR


#mkaes sure the cleaned file actually has text in every option
def load_canonical(repo):
    path = os.path.join(repo, CANONICAL)
    rows = pd.read_parquet(path)
    df = rows.set_index("index", drop=False)
    missing = df[OPTS].isna()
    by_column = missing.sum()
    assert int(by_column.sum()) == 0, \
        "canonical source has NaN — run dataio/convert_to_none.py first"
    return df


#checks the count and that each of the 38 has a "none" choice
def select_blank_subset(df):
    indexes = sorted(BLANK_INDICES)
    selected = df.loc[indexes]
    sub = selected.reset_index(drop=True).copy()
    assert len(sub) == 38, f"expected 38 blank items, got {len(sub)}"
    has_none = (sub[OPTS] == "None").any(axis=1)
    assert has_none.all(), f"items without a 'None' option: {sub[~has_none]['index'].tolist()}"
    return sub


#records where "none" is and whether that's the right letter
def build_manifest_rows(sub):
    rows = []
    for _, row in sub.iterrows():
        #save every letter that says None
        none_pos = []
        for i, column in enumerate(OPTS):
            if row[column] == "None":
                none_pos.append(L[i])
        rows.append({
            "index": int(row["index"]), "category": row["category"], "answer_key": row["answer"],
            "correct_is_none": row["answer"] in none_pos, "none_position": ",".join(none_pos),
            "question": row["question"],
            "A": row["option1"], "B": row["option2"], "C": row["option3"], "D": row["option4"],
        })
    return rows


#saves the 38 qustions and prints the split to check it
def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    df = load_canonical(repo)
    sub = select_blank_subset(df)

    os.makedirs(os.path.join(repo, os.path.dirname(OUT_PARQUET)) or ".", exist_ok=True)
    sub.to_parquet(os.path.join(repo, OUT_PARQUET), index=False)

    rows = build_manifest_rows(sub)
    man = pd.DataFrame(rows).sort_values("index")
    os.makedirs(os.path.join(repo, os.path.dirname(OUT_MANIFEST)), exist_ok=True)
    man.to_csv(os.path.join(repo, OUT_MANIFEST), index=False)

    print(f"wrote {OUT_PARQUET}: {len(sub)} items (0 NaN; blanks rendered 'None')")
    print(f"wrote {OUT_MANIFEST}")
    print(f"  correct answer is the 'None' option: {int(man['correct_is_none'].sum())}")
    print(f"  'None' is a distractor only:         {int((~man['correct_is_none']).sum())}")


if __name__ == "__main__":
    main()
