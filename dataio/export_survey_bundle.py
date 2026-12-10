#makes the x-rays and question list for the first survey
#file paths for the survey and the two datasets
import os
import re
import json
import base64
import pandas as pd

MANIFEST = "results/dentist_audit/survey_manifest.csv"
CLOSED = "data/closed_ended.parquet"
OPEN = "data/open_ended.parquet"
OUT_DIR = "survey"


#decodes the jpeg afetr removing the optional prefix
def decode_jpeg(b64):
    text = str(b64)
    text = re.sub(r"^data:image/\w+;base64,", "", text)
    return base64.b64decode(text)


def clear_old_images_helper(img_dir):
    #remove the jpgs left over from the last survey
    if os.path.isdir(img_dir):
        for filename in os.listdir(img_dir):
            if filename.endswith(".jpg"):
                os.remove(os.path.join(img_dir, filename))
    os.makedirs(img_dir, exist_ok=True)


def build_item_helper(row, srow):
    item = {}
    item["item_id"] = row["item_id"]
    item["order"] = int(row["survey_order"])
    item["task_type"] = row["task_type"]
    item["question"] = str(srow["question"])
    item["image"] = f"images/{row['item_id']}.jpg"

    #multiple choice items carry their options, written ones carry the reference
    if row["task_type"] == "closed":
        options = {}
        for letter, opt_num in zip("ABCD", (1, 2, 3, 4)):
            options[letter] = str(srow[f"option{opt_num}"])
        item["options"] = options
        item["_key"] = str(srow["answer"])
    else:
        item["reference"] = str(srow["answer"])
    return item


def item_order_helper(item):
    return item["order"]


def save_survey_helper(repo, man, items):
    closed_items = man["task_type"] == "closed"
    open_items = man["task_type"] == "open"
    survey = {}
    survey["items"] = items
    survey["n_closed"] = int(closed_items.sum())
    survey["n_open"] = int(open_items.sum())
    path = os.path.join(repo, OUT_DIR, "survey_data.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(survey, f, ensure_ascii=False)


#clears old pictures so an x-ray from the last survey doesn't show up
def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    man = pd.read_csv(os.path.join(repo, MANIFEST))
    closed = pd.read_parquet(os.path.join(repo, CLOSED)).set_index("index")
    open_df = pd.read_parquet(os.path.join(repo, OPEN)).set_index("index")

    img_dir = os.path.join(repo, OUT_DIR, "images")
    clear_old_images_helper(img_dir)

    #gets the wording from the original data and saves the matching x-ray
    items = []
    for _, row in man.iterrows():
        #match the question to the right set of x-rays
        if row["task_type"] == "closed":
            src = closed
        else:
            src = open_df
        index = int(row["index"])
        srow = src.loc[index]

        filename = f"{row['item_id']}.jpg"
        image_path = os.path.join(img_dir, filename)
        with open(image_path, "wb") as f:
            f.write(decode_jpeg(srow["image"]))

        items.append(build_item_helper(row, srow))

    #saves the quesitons in the order the dentist should see them
    items.sort(key=item_order_helper)
    save_survey_helper(repo, man, items)

    print(f"wrote {OUT_DIR}/survey_data.json ({len(items)} items) + {len(items)} images in {OUT_DIR}/images/")


if __name__ == "__main__":
    main()
