#same number could mean a different tooth depending on which system the model used
#uses both question files and the saved gemini answers
import os
import re
import sys
import pandas as pd

CLOSED = "data/closed_ended.parquet"
OPEN = "data/open_ended.parquet"
BASELINE = "results/closed_ended/position_bias/gemini-3.5-flash__coax-direct-k0__shuffled__n491.csv"


#checks both digits. this still lets some impossible baby tooth numbers through
def fdi_valid(n):
    t, o = divmod(n, 10)
    return n >= 11 and t in range(1, 9) and o in range(1, 9)


#looks for # followed by a tooth number in the qustion and all 4 choices
def tooth_codes_in_row(cl, i):
    r = cl.loc[i]
    #look in the question and all four choices
    parts = []
    for column in ["question", "option1", "option2", "option3", "option4"]:
        parts.append(str(r[column]))
    text = " ".join(parts)
    return read_codes_helper(text, r"#(\d{1,2})\b")


def read_codes_helper(text, pattern):
    codes = []
    for match in re.findall(pattern, text):
        codes.append(int(match))
    return codes


#a code over 32 gives away that it's fdi since universal ends at 32
def ambiguity_tier(codes):
    #numbers above 32 rule out the US system
    amb = False
    fdi_only = False
    for code in codes:
        if not fdi_valid(code):
            continue
        if code <= 32:
            amb = True
        else:
            fdi_only = True
    if not (amb or fdi_only):
        return "NO_CODES"
    if amb and not fdi_only:
        return "HIGH_RISK"
    if amb and fdi_only:
        return "DISAMBIGUATED"
    return "SAFE_FDI"


#checks how often the number could be confused and how gemini did on those questions
def blast_radius_closed(repo):
    cl = pd.read_parquet(os.path.join(repo, CLOSED)).set_index("index", drop=False)
    base = pd.read_csv(os.path.join(repo, BASELINE)).set_index("index")

    tiers = []
    for item in cl.index:
        codes = tooth_codes_in_row(cl, item)
        tiers.append(ambiguity_tier(codes))
    cl["tier"] = tiers
    n = len(cl)
    print(f"CLOSED ({n} questions):")
    for t in ["HIGH_RISK", "DISAMBIGUATED", "SAFE_FDI", "NO_CODES"]:
        idx = cl.index[cl.tier == t]
        acc = base.loc[base.index.isin(idx), "correct"].mean() * 100
        print(f"  {t:14} {len(idx):4} ({100*len(idx)/n:2.0f}%)   gemini-3.5 acc {acc:.1f}%")


#checks both ways the written references give tooth nubmers
def tooth_codes_in_answer(ans):
    s = str(ans)
    #some answers use a tooth_id field instead of a # sign
    codes = read_codes_helper(s, r"#(\d{1,2})\b")
    other = read_codes_helper(s, r'tooth_id"?\s*:\s*"?(\d{1,2})')
    codes.extend(other)
    return codes


#a universal answer cant match #36 since it only goes up to 32
def has_fdi_only_code(codes):
    for c in codes:
        if fdi_valid(c) and c > 32:
            return True
    return False


def blast_radius_open(repo):
    op = pd.read_parquet(os.path.join(repo, OPEN))

    op["codes"] = op["answer"].map(tooth_codes_in_answer)
    has = op["codes"].map(len) > 0
    fdi_only = op["codes"].map(has_fdi_only_code)
    n = len(op)
    print(f"\nOPEN ({n} questions):")
    print(f"  reference contains a tooth code:        {int(has.sum()):4} ({100*has.mean():.0f}%)")
    print(f"  reference has an FDI-only (>32) code:   {int(fdi_only.sum()):4} ({100*fdi_only.mean():.0f}%)"
          f"  <- a Universal-writing model can never reproduce these")


#the saved runs are enough to get the results. probe just prints a message
def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if len(sys.argv) > 1 and sys.argv[1] == "probe":
        print("API probes are recorded in the module docstring / PAPER_DRAFT §5.4; "
              "re-run manually against the clients if needed.")
        return
    blast_radius_closed(repo)
    blast_radius_open(repo)


if __name__ == "__main__":
    main()
