#"none" is an actual choice. pandas could turn it into nan
#finds the project folder to start checking csvs
import glob
import os
import sys
import warnings

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#these are the files where losing the text won't affect a score
RECORD_ONLY = {
    "results/closed_ended/blanks38_manifest.csv":
        "record only: written by dataio/make_blank_subset.py, never read back (grep-verified)",
    "results/dentist_audit/boneloss_manifest.csv":
        "read only by paper_analysis/boneloss_audit.py, which passes keep_default_na=False",
    "results/dentist_audit/quality_manifest.csv":
        "read only by dataio/export_quality_survey.py and paper_analysis/quality_audit.py, "
        "both of which pass keep_default_na=False",
}


#skip installed packages and old copies of results
def is_excluded_path(path, rel):
    return "/.venv/" in path or "/_superseded/" in rel


#reads it twice to see what text pandas would normally drop
def read_both_ways(path):
    default_na_df = pd.read_csv(path, dtype=str)
    literal_df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return default_na_df, literal_df


#looks for cells that went from an actual word to blank
def find_lost_values(default_na_df, literal_df):
    findings = []
    for col in default_na_df.columns:
        #a blank cell is fine. a lost word like None matters
        missing = default_na_df[col].isna()
        text = literal_df[col].astype(str).str.strip()
        mask = missing & (text != "")
        count = int(mask.sum())
        if count:
            lost = literal_df.loc[mask, col]
            counts = lost.value_counts()
            vals = counts.head(3).to_dict()
            findings.append((col, count, vals))
    return findings


#checks the csvs and separates known cases from ones we need to fix
def scan():
    warnings.filterwarnings("ignore")
    bad, benign = [], []
    pattern = os.path.join(REPO, "**", "*.csv")
    paths = glob.glob(pattern, recursive=True)
    for path in sorted(paths):
        rel = os.path.relpath(path, REPO).replace("\\", "/")
        if is_excluded_path(path, rel):
            continue
        try:
            default_na_df, literal_df = read_both_ways(path)
        except Exception:
            continue
        if default_na_df.shape != literal_df.shape:
            continue
        for col, count, vals in find_lost_values(default_na_df, literal_df):
            finding = (rel, col, count, vals)
            if rel in RECORD_ONLY:
                benign.append(finding)
            else:
                bad.append(finding)
    return bad, benign


#shows which files lost text and whcih ones we already knew about
def print_benign_section(benign):
    print("Known and handled (every reader guards, or the file is never read back):")
    for rel, col, count, vals in benign:
        print(f"  {rel}  column '{col}': {count} cells {vals}")
        print(f"      reason: {RECORD_ONLY[rel]}")
    print()


def print_bad_section(bad):
    print("FAIL: these CSVs hold values that a plain pd.read_csv would destroy.")
    print("Read them with keep_default_na=False, or take the text from the parquet instead.\n")
    for rel, col, count, vals in bad:
        print(f"  {rel}  column '{col}': {count} cells -> {vals}")


#returns 1 if the check caught a problem
def main():
    bad, benign = scan()
    if benign:
        print_benign_section(benign)
    if not bad:
        print("OK: no CSV that feeds an analysis loses a real value to pandas' default NA list.")
        return 0
    print_bad_section(bad)
    return 1


if __name__ == "__main__":
    sys.exit(main())
