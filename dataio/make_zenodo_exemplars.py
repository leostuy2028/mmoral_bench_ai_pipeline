#only draws boxes for the condition we're trying to show
#lists each finding and how many examples to get for it
import os
import sys
import glob
import json
from PIL import Image, ImageDraw, ImageFont

TARGETS = [
    (0, "a dental implant", "implant", 1),
    (1, "a prosthetic crown / restoration", "crown", 1),
    (2, "a dental filling (obturation)", "filling", 1),
    (3, "root canal treatment (endodontic filling)", "rct", 1),
    (5, "periodontal bone loss (bone resorption)", "boneloss", 2),
]
PIN = {5: ["57", "591"]}
MAX_PX = 1024


#groups boxes by condition and compares how much of the x-ray they cover
def box_corners_helper(parts, width, height):
    #the label gives the center and size as fractions
    center_x = float(parts[1])
    center_y = float(parts[2])
    half_width = float(parts[3]) / 2
    half_height = float(parts[4]) / 2

    left = (center_x - half_width) * width
    top = (center_y - half_height) * height
    right = (center_x + half_width) * width
    bottom = (center_y + half_height) * height
    return [left, top, right, bottom]


def read_labels_by_class_helper(root):
    #remember the box size so the biggest examples come first
    lbls = glob.glob(os.path.join(root, "train", "labels", "*.txt"))
    by_cls = {}
    for label_path in lbls:
        for line in open(label_path):
            parts = line.split()
            if len(parts) == 5:
                class_id = int(parts[0])
                area = float(parts[3]) * float(parts[4])
                by_cls.setdefault(class_id, []).append((area, label_path))
    return by_cls


def candidates_helper(class_id, by_cls):
    if class_id not in PIN:
        return sorted(by_cls.get(class_id, []), reverse=True)

    #look up the hand picked images by their file name
    lookup = {}
    for area, path in by_cls.get(class_id, []):
        stem_key = os.path.splitext(os.path.basename(path))[0]
        lookup[stem_key] = (area, path)
    cands = []
    for pinned_stem in PIN[class_id]:
        if pinned_stem in lookup:
            cands.append(lookup[pinned_stem])
    return cands


def draw_example_helper(image_path, label_path, class_id, caption):
    img = Image.open(image_path).convert("RGB")
    width, height = img.size
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 38)
    except Exception:
        font = ImageFont.load_default()

    #draw a red box around every finding of this class
    for line in open(label_path):
        parts = line.split()
        if len(parts) == 5 and int(parts[0]) == class_id:
            corners = box_corners_helper(parts, width, height)
            draw.rectangle(corners, outline=(255, 40, 40), width=6)

    #write the name of the finding in the corner
    caption_label = caption.split("(")[0].strip()
    draw.rectangle([8, 8, 12 + len(caption_label) * 19, 54], fill=(255, 40, 40))
    draw.text((12, 10), caption_label, fill=(255, 255, 255), font=font)

    #shrink big images so the file stays small
    if max(img.size) > MAX_PX:
        scale = MAX_PX / max(img.size)
        new_width = int(img.width * scale)
        new_height = int(img.height * scale)
        img = img.resize((new_width, new_height))
    return img


def save_examples_for_class_helper(root, out, target, cands, used, manifest):
    class_id, caption, stem, count = target

    #converts the boxes to pixels and skips any iamge we already used
    picked = 0
    for _, label_path in cands:
        if label_path in used:
            continue
        img_stem = os.path.splitext(os.path.basename(label_path))[0]
        imgs = glob.glob(os.path.join(root, "train", "images", img_stem + ".*"))
        if not imgs:
            continue
        used.add(label_path)
        picked += 1
        img = draw_example_helper(imgs[0], label_path, class_id, caption)

        #number the file if this class has more than one example
        name = str(stem)
        if count > 1:
            name += str(picked)
        img.save(os.path.join(out, name + ".jpg"), quality=90)
        manifest.append({"image": f"zenodo_exemplars/{name}.jpg",
                         "caption": f"This panoramic X-ray shows {caption} (red box)."})
        print(f"{name}.jpg -> {caption}")
        if picked >= count:
            break


def main():
    root = sys.argv[1]
    by_cls = read_labels_by_class_helper(root)

    #uses the hand picked images first for the classes where size alone didn't work
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(repo, "reference", "zenodo_exemplars")
    os.makedirs(out, exist_ok=True)
    manifest = []
    used = set()
    for target in TARGETS:
        class_id = target[0]
        cands = candidates_helper(class_id, by_cls)
        save_examples_for_class_helper(root, out, target, cands, used, manifest)

    #saves the source with the examples so we know where the labels came from
    json.dump({"_source": "Zenodo 15487430 panoramic condition dataset, CC-BY-4.0; labels verbatim from YOLO annotations (no tooth numbers annotated)",
               "exemplars": manifest}, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    print(f"\nwrote {len(manifest)} exemplars + manifest.json to reference/zenodo_exemplars/")


if __name__ == "__main__":
    main()
