#checks the data before any model sees the questions
#these are the 4 columns we need to check
import pandas as pd

OPTION_COLUMNS = ["option1", "option2", "option3", "option4"]


#stop if a choice is empty. it could be the raw file
def read_closed(path):
    df = pd.read_parquet(path)
    #some files only have a few of the option columns
    cols = []
    for column in OPTION_COLUMNS:
        if column in df.columns:
            cols.append(column)
    if cols:
        missing = df[cols].isna()
        by_column = missing.sum()
        n_nan = int(by_column.sum())
        if n_nan:
            raise SystemExit(
                f"{path} has {n_nan} NaN option cell(s). Closed-ended runs must use the "
                f"None-normalized canonical set (data/closed_ended.parquet or a derivative), "
                f"never the raw NaN file. Regenerate with: python dataio/convert_to_none.py")
    return df
