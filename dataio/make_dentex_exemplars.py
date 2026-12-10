#all the markings here come from the dentex labels
#sets which x-rays to use as examples
import os
import sys
import json
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont

CHOSEN = ["val_9", "val_20", "val_39", "val_34", "val_19", "val_37"]
MAX_PX = 1024


#joins the quadrant and tooth postiion to get the fdi number
def load_findings(src):
    path = os.path.join(src, "validation_triple.json")
    with open(path) as file:
        ann = json.load(file)
    quadrant_names = names_helper(ann["categories_1"], "name")
    tooth_names = names_helper(ann["categories_2"], "name")
    diagnosis_names = names_helper(ann["categories_3"], "name")
    image_filenames = names_helper(ann["images"], "file_name")

    findings_by_file = defaultdict(list)
    for annotation in ann["annotations"]:
        #the quadrant comes first in the tooth number
        quadrant = quadrant_names[annotation["category_id_1"]]
        tooth = tooth_names[annotation["category_id_2"]]
        fdi = f"{quadrant}{tooth}"
        diagnosis = diagnosis_names[annotation["category_id_3"]]
        file_name = image_filenames[annotation["image_id"]]
        findings_by_file[file_name].append((fdi, diagnosis, annotation["bbox"]))
    return findings_by_file


def names_helper(items, field):
    names = {}
    for item in items:
        number = item["id"]
        names[number] = item[field]
    return names

#uses the default font if arial isn't available
def load_font():
    try:
        return ImageFont.truetype("arial.ttf", 40)
    except Exception:
        return ImageFont.load_default()


#red box around the finding, tooth number and diagnosis above it
def draw_findings(img, findings):
    draw = ImageDraw.Draw(img)
    font = load_font()
    for fdi, diagnosis, (left, top, width, height) in findings:
        draw.rectangle([left, top, left + width, top + height], outline=(255, 40, 40), width=6)
        label = f"#{fdi} {diagnosis}"
        draw.rectangle([left, max(0, top - 46), left + 12 + len(label) * 20, top], fill=(255, 40, 40))
        draw.text((left + 4, max(0, top - 44)), label, fill=(255, 255, 255), font=font)


#only shrinks it if the long side is over 1024 pixels
def downscale_if_too_big(img):
    if max(img.size) > MAX_PX:
        scale = MAX_PX / max(img.size)
        width = int(img.width * scale)
        height = int(img.height * scale)
        return img.resize((width, height))
    return img


#draws the findings on one x-ray and saves its caption with it
def build_exemplar(stem, xrays, findings_by_file, out):
    file_name = stem + ".png"
    findings = findings_by_file[file_name]
    img = Image.open(os.path.join(xrays, file_name)).convert("RGB")
    draw_findings(img, findings)
    img = downscale_if_too_big(img)
    img.save(os.path.join(out, stem + ".jpg"), quality=90)
    labels = []
    for fdi, diagnosis, _ in findings:
        labels.append(f"#{fdi} {diagnosis.lower()}")
    caption = "Labeled findings (red boxes, FDI numbering): "
    caption += "; ".join(labels) + "."
    print(f"{stem}: {caption}")
    return {"image": f"dentex_exemplars/{stem}.jpg", "caption": caption}


#saves all 6 exampels with the source and license
def main():
    src = sys.argv[1]
    findings_by_file = load_findings(src)

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(repo, "reference", "dentex_exemplars")
    os.makedirs(out, exist_ok=True)
    xrays = os.path.join(src, "valimg", "validation_data", "quadrant_enumeration_disease", "xrays")

    manifest = []
    for stem in CHOSEN:
        manifest.append(build_exemplar(stem, xrays, findings_by_file, out))

    manifest_data = {
        "_source": "DENTEX (ibrahimhamamci/DENTEX), CC-BY; validation set; labels verbatim from annotations",
        "exemplars": manifest,
    }
    json.dump(manifest_data, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    print(f"\nwrote {len(manifest)} exemplars + manifest.json to reference/dentex_exemplars/")


if __name__ == "__main__":
    main()
