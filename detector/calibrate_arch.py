#miss one tooth counting outward and every number after it can be off by one
#smae label check as training so we're using the same clean images
import argparse
import json
import os
import random
import statistics as st
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from number_teeth import (QUADRANT, _arc_len, _centre, _fit_quadratic, assign_fdi,
                          assign_fdi_positional, find_midline, split_arches)
from prepare_data import ENUM, HF_URL, qc_image

ANN = f"{ENUM}/train_quadrant_enumeration.json"


#looks for the saved labels first so we don't have to get the whole zip
def load_annotations(cache, source):
    if os.path.exists(cache):
        return json.load(open(cache))
    from remotezip import RemoteZip
    print(f"streaming {ANN} out of the DENTEX zip (~6 MB, images not touched)...", flush=True)
    with RemoteZip(source) as z:
        raw = z.read(ANN)
    os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
    with open(cache, "wb") as f:
        f.write(raw)
    return json.loads(raw)


#keeps each box next to its actual tooth number
def per_image(ann):
    quad = category_names_helper(ann["categories_1"])
    tooth = category_names_helper(ann["categories_2"])
    per = defaultdict(list)
    for a in ann["annotations"]:
        code = quad[a["category_id_1"]] + tooth[a["category_id_2"]]
        x, y, w, h = a["bbox"]
        per[a["image_id"]].append((code, (x, y, x + w, y + h)))
    clean = []
    for i in sorted(per):
        codes = [c for c, _ in per[i]]
        if qc_image(codes)[0] == "ok":
            clean.append(i)
    return per, clean


#measures along the arch in tooth widths so iamge size matters less
def category_names_helper(categories):
    names = {}
    for category in categories:
        names[category["id"]] = str(category["name"])
    return names


def positions_with_truth(items):
    boxes = []
    codes = []
    centres = []
    for code, box in items:
        boxes.append(box)
        codes.append(code)
        centres.append(_centre(box))
    side = split_arches(centres)
    mid = find_midline(centres, side)
    widths = sorted(abs(b[2] - b[0]) for b in boxes)
    unit = widths[len(widths) // 2] or 1.0
    fits = {}
    for arch in ("upper", "lower"):
        #a curve needs at least three points
        pts = []
        for point, label in zip(centres, side):
            if label == arch:
                pts.append(point)
        fits[arch] = (0.0, 0.0, 0.0)
        if len(pts) >= 3:
            fits[arch] = _fit_quadratic(pts)
    out = []
    for code, (cx, _), s in zip(codes, centres, side):
        hand = "left" if cx < mid else "right"
        d = abs(_arc_len(fits[s], mid, cx)) / unit
        out.append((code, QUADRANT[(s, hand)], d))
    return out


def read_args_helper():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="reference/dentex_quadrant_enumeration.json")
    ap.add_argument("--source", default=HF_URL)
    ap.add_argument("--out", default="detector/arch_prior.json")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def split_images_helper(clean, args):
    #shuffle with the seed, then hold out the first part
    rng = random.Random(args.seed)
    order = clean[:]
    rng.shuffle(order)
    n_val = int(len(order) * args.val_frac)
    val_ids = set(order[:n_val])
    train_ids = order[n_val:]
    return train_ids, val_ids


def learn_prior_helper(per, train_ids):
    #gets the middle distance for each position 1 through 8 from all 4 quadrants
    by_index = defaultdict(list)
    agree = tot = 0
    for i in train_ids:
        for code, q, d in positions_with_truth(per[i]):
            by_index[code[1]].append(d)
            tot += 1
            agree += int(code[0]) == q

    prior = {}
    spread = {}
    for position, distances in sorted(by_index.items()):
        middle = st.median(distances)
        variation = st.pstdev(distances)
        prior[position] = round(middle, 4)
        spread[position] = round(variation, 3)
    print(f"\nquadrant recovered from geometry on the calibration set: "
          f"{100*agree/tot:.1f}% of {tot} teeth")
    return by_index, prior, spread


def show_prior_helper(by_index, prior, spread):
    print("\nprior — distance from the midline, in tooth-widths:")
    for k in map(str, range(1, 9)):
        print(f"   index {k}:  median {prior[k]:5.2f}   sd {spread[k]:4.2f}   n={len(by_index[k])}")

    #each tooth should be further from the middle than the one before it
    gaps = []
    for k in range(1, 8):
        gaps.append(prior[str(k + 1)] - prior[str(k)])
    rounded_gaps = []
    for gap in gaps:
        rounded_gaps.append(round(gap, 2))
    print(f"   step between neighbours: {rounded_gaps}")
    if min(gaps) <= 0:
        print("   !! non-monotonic prior — positional numbering cannot work with this")


def score_numbering_helper(label, use_positional, prior, val_ids, per):
    hit = 0
    tot_t = 0
    w_hit = 0
    w_tot = 0
    for i in val_ids:
        items = per[i]
        boxes = []
        truth = []
        for code, box in items:
            boxes.append(box)
            truth.append(code)

        if use_positional:
            got = assign_fdi_positional(boxes, prior)
        else:
            got = assign_fdi(boxes)

        #count the wisdom teeth on their own too
        for t, g in zip(truth, got):
            tot_t += 1
            hit += (t == g)
            if t.endswith("8"):
                w_tot += 1
                w_hit += (t == g)

    print(f"   {label}:  every tooth {100*hit/tot_t:5.1f}%    "
          f"third molars only {100*w_hit/max(w_tot,1):5.1f}%  (n={w_tot})")
    return (100 * hit / tot_t, 100 * w_hit / max(w_tot, 1))


#uses the same seed and split as training. 557 to learn from and 61 to test on
def main():
    args = read_args_helper()

    ann = load_annotations(args.cache, args.source)
    per, clean = per_image(ann)
    train_ids, val_ids = split_images_helper(clean, args)
    print(f"{len(clean)} clean images -> {len(train_ids)} calibrate / {len(val_ids)} held out")

    by_index, prior, spread = learn_prior_helper(per, train_ids)
    show_prior_helper(by_index, prior, spread)

    json.dump({"unit": "tooth-widths of arc length from the midline",
               "source": "DENTEX set (b) quadrant_enumeration, expert labels",
               "calibrated_on": len(train_ids), "median": prior, "sd": spread},
              open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out}")

    #same 61 iamges for both methods so we can compare the numbering itself
    print(f"\nnumbering accuracy on {len(val_ids)} held-out DENTEX images "
          f"(scored against expert FDI labels, on the TRUE boxes — this isolates the "
          f"numbering method from detector error):")
    ordinal_res = score_numbering_helper("ordinal   (current)", False, prior, val_ids, per)
    positional_res = score_numbering_helper("positional (new)  ", True, prior, val_ids, per)
    print(f"\n   change: every tooth {positional_res[0]-ordinal_res[0]:+.1f} pts, "
          f"third molars {positional_res[1]-ordinal_res[1]:+.1f} pts")


#only learns the distances when this file runs directly
if __name__ == "__main__":
    main()
