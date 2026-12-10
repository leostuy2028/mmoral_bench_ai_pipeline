#a blank choice should show up as "none" when the model reads it
#sets the raw file, cleaned file and 4 option columns
import os
import pandas as pd

RAW = "data/closed_ended_raw.parquet"
CANONICAL = "data/closed_ended.parquet"
OPTION_COLUMNS = ["option1", "option2", "option3", "option4"]


def count_cells_helper(matches):
    #count each column first, then add them up
    by_column = matches.sum()
    return int(by_column.sum())


#fills the blanks and checks every choice again before saving
def main():
    folder = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(folder)
    raw_path = os.path.join(repo, RAW)
    if not os.path.exists(raw_path):
        raise SystemExit(f"raw file not found: {RAW}. It must be the frozen HF download.")

    df = pd.read_parquet(raw_path)
    missing = df[OPTION_COLUMNS].isna()
    n_nan_before = count_cells_helper(missing)
    for col in OPTION_COLUMNS:
        df[col] = df[col].fillna("None")
    missing = df[OPTION_COLUMNS].isna()
    n_nan_after = count_cells_helper(missing)

    assert n_nan_after == 0, f"still {n_nan_after} NaN option cells after fillna"
    df.to_parquet(os.path.join(repo, CANONICAL), index=False)

    has_none = df[OPTION_COLUMNS] == "None"
    n_none = count_cells_helper(has_none)
    print(f"raw   : {RAW}  ({len(df)} rows, {n_nan_before} NaN option cells)")
    print(f"canon : {CANONICAL}  ({len(df)} rows, 0 NaN, {n_none} 'None' option cells)")
    print("done: canonical is None-normalized. All derivatives must build from this file.")


#only convert if we run this file
if __name__ == "__main__":
    main()
