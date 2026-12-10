#sets the rule for checking bone loss before looking at the dentist's answers
#the hidden list tells us which images were controls
import sys
import glob
import json
from math import comb
import pandas as pd

MANIFEST = "results/dentist_audit/boneloss_manifest.csv"


#checks how likely at least k yes answers would be out of n tries
def binom_tail(n, k, p):
    #add the chance of each possible count
    chances = []
    for yes in range(k, n + 1):
        no = n - yes
        ways = comb(n, yes)
        chance = ways * p**yes * (1 - p)**no
        chances.append(chance)
    return sum(chances)


#2 through 4 mean loss. leave out 5 since the dentist couldn't tell
def loss_call(rating):
    if rating in (None, "", "5"):
        return None
    return str(rating) in ("2", "3", "4")


#matches each x-ray with the dentist's answer for that image
def build_rows_df(man, resp):
    rows = []
    for item_id, item in man.iterrows():
        #some questions were skipped
        reply = resp.get(item_id, {})
        rating = reply.get("rating")

        row = {}
        row["item_id"] = item_id
        row["bucket"] = item["bucket"]
        row["image"] = item["image_name"]
        row["key"] = item["key_stance"]
        row["rating"] = rating
        row["dentist_loss"] = loss_call(rating)
        row["key_count"] = item.get("gt_count")
        row["dentist_count"] = reply.get("teeth_count")
        row["conf"] = reply.get("confidence")
        row["note"] = reply.get("note", "")
        rows.append(row)
    return pd.DataFrame(rows)


#only divide by how many images the dentist could actully judge
def rate(df, bucket):
    #skip answers where the dentist could not tell
    in_group = df.bucket == bucket
    answered = df.dentist_loss.notna()
    rows = df[in_group & answered]
    yes = int(rows.dentist_loss.sum())
    return yes, len(rows)


#check that the dentist can spot loss and doesn't mark every image as loss
def print_controls(df):
    kp, np_ = rate(df, "KEY_POS")
    an, nn = rate(df, "AGREE_NORM")
    print("CONTROLS (calibration):")
    print(f"  KEY_POS   (key says loss)   -> dentist sees loss on {kp}/{np_}   [want HIGH: dentist detects real loss]")
    print(f"  AGREE_NORM(all say normal)  -> dentist sees loss on {an}/{nn}   [want LOW: dentist not over-calling]")


#tries 15% and 10% to see if rating errors alone could explain it
def print_adjudication(df):
    kd, nd = rate(df, "DISAGREE")
    p15 = 1.0
    p10 = 1.0
    if nd:
        p15 = binom_tail(nd, kd, 0.15)
        p10 = binom_tail(nd, kd, 0.10)
    print("\nADJUDICATION (DISAGREE: key='no loss', both models='loss'):")
    print(f"  dentist CONFIRMS bone loss on {kd}/{nd} images")
    print(f"  one-sided binomial vs rater noise:  P(>= {kd} | p0=.15) = {p15:.3f}   P(>= {kd} | p0=.10) = {p10:.3f}")
    if nd:
        if kd / nd >= 5 / 12 and p15 < 0.05:
            verdict = "KEY BIAS: the benchmark key under-reports bone loss (models were right on these)."
        elif kd <= max(1, int(0.25 * nd)):
            verdict = "MODEL OVER-CALL: the key looks sound; our models over-call bone loss."
        else:
            verdict = "MIXED / underpowered: neither hypothesis is clearly supported."
        print(f"  => {verdict}")


#a blank tooth count should stay missing instead of becoming 0
def as_num(x):
    try:
        return float(str(x).strip())
    except (ValueError, TypeError):
        return None


#cheks if the dentist and key counted the same number of teeth
def print_tooth_count_audit(df):
    cc = df.copy()
    cc["kc"] = cc.key_count.map(as_num)
    cc["dc"] = cc.dentist_count.map(as_num)
    cc = cc.dropna(subset=["kc", "dc"])
    if not len(cc):
        return
    cc["diff"] = cc.dc - cc.kc
    big = cc[cc["diff"].abs() >= 4]
    print("\nTOOTH-COUNT KEY AUDIT (dentist's count vs the benchmark's key count):")
    print(f"  mean |dentist - key| = {cc['diff'].abs().mean():.1f} teeth over {len(cc)} images")
    print(f"  images differing by >= 4 teeth (key likely over-counts): {len(big)}/{len(cc)}")
    for _, r in cc.sort_values("diff").iterrows():
        flag = ""
        if abs(r["diff"]) >= 4:
            flag = "  <== KEY LIKELY WRONG"
        tag = ""
        if r.bucket == "COUNT_TEST":
            tag = "[count-test] "
        print(f"    {tag}{r.image:14s} key={int(r.kc):2d}  dentist={int(r.dc):2d}  diff={r['diff']:+.0f}{flag}")


#shows her confidence and note next to the answer for each x-ray
def print_per_image(df):
    print("\nper-image (bone):")
    for _, r in df.sort_values(["bucket", "item_id"]).iterrows():
        d = {True: "LOSS", False: "none", None: "n/a"}[r.dentist_loss]
        conf = r.conf if isinstance(r.conf, str) else "-"
        print(f"  {r.item_id} {r.bucket:11s} key={str(r.key):4s} dentist={d:4s} conf={conf:6s} {str(r.note)[:50]}")


#joins the returned survey to the image list before running the checks
def main():
    subs = sys.argv[1:] or sorted(glob.glob("results/dentist_audit/boneloss_submission_*.json"))
    if not subs:
        print("No submission JSON yet. Expected: results/dentist_audit/boneloss_submission_<token>.json")
        print("(The dentist's survey emails/downloads that file; drop it in results/dentist_audit/ then re-run.)")
        return
    sub = subs[0]
    man = pd.read_csv(MANIFEST, keep_default_na=False).set_index("item_id")
    with open(sub, encoding="utf-8") as file:
        data = json.load(file)

    resp = {}
    for reply in data["responses"]:
        item_id = reply["item_id"]
        resp[item_id] = reply
    print(f"submission: {sub}  |  dentist: {data.get('dentist_name','?')}  "
          f"|  answered {data.get('n_answered','?')}/{len(man)}\n")

    df = build_rows_df(man, resp)

    print_controls(df)
    print_adjudication(df)
    print_tooth_count_audit(df)
    print_per_image(df)


if __name__ == "__main__":
    main()
