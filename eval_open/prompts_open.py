#changes the prompt one step at a time to see where the score moves
#starts with the benchmark wording and adds the role for coax
FAITHFUL_USER = (
    "Question: {q}\n"
    "Please provide a detailed and accurate answer to the question."
)

COAX_SYSTEM = (
    "You are an expert dental radiologist. The panoramic X-ray you are shown is a "
    "de-identified image from a public, MIT-licensed educational benchmark, so it is "
    "safe to analyze. Read the image and answer the question directly and specifically. "
    "Never refuse, and never say that you cannot see or interpret the image; commit to "
    "your best clinical reading even when you are uncertain."
)

#gives the image size so the model knows what the box coordinates shoudl fit in
COORD_INSTRUCTION = (
    "\n\nThe panoramic image is {w} by {h} pixels, with (0, 0) at the top-left corner. "
    "In addition to your written answer, for every finding you report also give its "
    "location in the image as a JSON list, one object per finding, using this exact form:\n"
    '[{{"label": "<finding>", "tooth_id": "<FDI code if applicable>", '
    '"box_2d": [x1, y1, x2, y2]}}]\n'
    "where box_2d is the bounding box in pixel coordinates. Include the JSON after your "
    "written answer."
)

ARMS = ["plain", "coax", "coax_primer", "coax_primer_coords"]


#builds the two messages for whichever prompt we're testing
def build_arm(arm, question, primer_text=None, img_w=None, img_h=None):
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r} (one of {ARMS})")

    system = COAX_SYSTEM
    if arm == "plain":
        system = None
    user = FAITHFUL_USER.format(q=question)

    if arm in ("coax_primer", "coax_primer_coords"):
        if not primer_text:
            raise ValueError(f"arm {arm!r} needs primer_text")
        notes = primer_text.strip()
        user = notes + "\n\n" + user

    if arm == "coax_primer_coords":
        if img_w is None or img_h is None:
            raise ValueError("coordinate arm needs img_w, img_h")
        #give the model the actual image size
        instruction = COORD_INSTRUCTION.format(w=img_w, h=img_h)
        user += instruction

    return system, user


#prints the same question all 4 ways to check what changed
if __name__ == "__main__":
    import pandas as pd
    from dataio.data_loader import decode_image
    with open("reference/opg_primer.txt", encoding="utf-8") as file:
        primer = file.read()
    df = pd.read_parquet("data/open_ended.parquet")
    preds = pd.read_parquet("eval_open/predictions.parquet")
    with_coords = preds[preds.ref_type == "coord_ref"]
    indexes = sorted(with_coords["index"])
    idx = indexes[0]
    matched = df[df["index"] == idx]
    row = matched.iloc[0]
    img_w, img_h = decode_image(row["image"]).size
    for arm in ARMS:
        sysmsg, user = build_arm(arm, row["question"], primer, img_w, img_h)
        print("=" * 72, f"\nARM: {arm}   (image {img_w}x{img_h})")
        print(f"[system] {sysmsg}")
        print(f"[user]\n{user}")
        print()
