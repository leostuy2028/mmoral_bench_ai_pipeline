#answers go in the csv, settings go in a separate file
#lists what to save about each run
import os
import json
import subprocess
import datetime
import pandas as pd

META_SUFFIX = ".meta.json"

RECOMMENDED_KEYS = [
    "experiment", "paper_section", "description", "model", "config",
    "dataset", "slice", "n", "judge", "command", "code_commit", "generated_utc",
]


#adds .meta.json to the csv name so the two are easy to match
def meta_path(csv_path):
    return csv_path + META_SUFFIX


#gets the short git id for the code that made the results
def _git_commit():
    try:
        command = ["git", "rev-parse", "--short", "HEAD"]
        output = subprocess.check_output(command, stderr=subprocess.DEVNULL)
        return output.decode().strip()
    except Exception:
        return "unknown"


#saves the table with the time, file name and code version beside it
def write_results(df, path, meta):
    meta = dict(meta)
    meta.setdefault("code_commit", _git_commit())
    now = datetime.datetime.now(datetime.timezone.utc)
    timestamp = now.isoformat(timespec="seconds")
    meta.setdefault("generated_utc", timestamp)
    meta.setdefault("data_file", os.path.basename(path))
    folder = os.path.dirname(path) or "."
    os.makedirs(folder, exist_ok=True)
    df.to_csv(path, index=False)
    settings_path = meta_path(path)
    with open(settings_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


#can load the settings with the results. missing settings give an empty dictionary
def load_results(path, return_meta=False):
    df = pd.read_csv(path)
    if not return_meta:
        return df
    meta = read_meta(path)
    return df, meta


#read just the settings if we do not need the answers
def read_meta(path):
    meta_file = meta_path(path)
    if os.path.exists(meta_file):
        with open(meta_file, encoding="utf-8") as f:
            return json.load(f)
    return {}


#checks that "#44" still reads as "#44" after saving it
if __name__ == "__main__":
    import tempfile
    df = pd.DataFrame({"index": [50, 58], "question": ["Which tooth?", "caries?"],
                       "option1": ["#44", "#45"], "answer": ["A", "D"], "correct": [True, False]})
    meta = {"experiment": "E-selftest", "paper_section": "§5.4",
            "description": "sidecar round-trip demo", "model": "gemini-3.5-flash",
            "config": "direct k=3 think-off", "dataset": "clean-shuffled",
            "slice": "idx50-149", "n": 2,
            "command": "python eval_closed_gemini.py --model gemini-3.5-flash --k 3"}
    sample_path = os.path.join(tempfile.gettempdir(), "results_io_selftest.csv")
    write_results(df, sample_path, meta)
    print("--- CSV on disk (pristine, no comment lines) ---")
    print(open(sample_path).read())
    print("--- sidecar", os.path.basename(meta_path(sample_path)), "---")
    print(open(meta_path(sample_path)).read())
    plain = pd.read_csv(sample_path)
    assert list(plain["option1"]) == ["#44", "#45"], "‼ data changed"
    df2, loaded_meta = load_results(sample_path, return_meta=True)
    assert list(df2["option1"]) == ["#44", "#45"]
    assert loaded_meta["experiment"] == "E-selftest" and loaded_meta["n"] == 2
    assert "code_commit" in loaded_meta and "generated_utc" in loaded_meta
    print("OK: pristine CSV reads with plain pd.read_csv; '#44' intact; sidecar metadata parsed.")
