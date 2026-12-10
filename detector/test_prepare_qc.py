#checks for bad labels even when yolo gives every tooth the same class
#imports the same two checks the real dataset uses
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_data import FDI2CLS, MIN_BOXES, qc_image, verify_build


#start with all 32 teeth so we know exactly what we changed
def all_32_codes():
    codes = []
    for quadrant in (1, 2, 3, 4):
        for tooth in range(1, 9):
            codes.append(f"{quadrant}{tooth}")
    return codes


FULL = all_32_codes()


#turns the test result into pass or fail
def status_word(good):
    if good:
        return "PASS"
    return "FAIL"


#makes a small set of labels with matching tooth codes for the test
def build(tmp, images, single_class):
    os.makedirs(f"{tmp}/labels/train", exist_ok=True)
    sidecar = {}
    for stem, (codes, written) in images.items():
        sidecar[stem + ".png"] = codes
        label_lines = []
        for code in written:
            if single_class:
                class_id = 0
            else:
                class_id = FDI2CLS[code]
            label_lines.append(f"{class_id} 0.5 0.5 0.1 0.1")
        with open(f"{tmp}/labels/train/{stem}.txt", "w") as f:
            f.write("\n".join(label_lines))
    with open(f"{tmp}/fdi_codes.json", "w") as f:
        json.dump(sidecar, f)


#checks if the finished files passed or failed the way we expected
def check(name, images, single_class, should_pass):
    tmp = tempfile.mkdtemp()
    try:
        build(tmp, images, single_class)
        bad = verify_build(tmp, single_class)
        ok = (not bad) == should_pass
        if single_class:
            mode = "1-class"
        else:
            mode = "32-class"
        print(f"  [{status_word(ok)}] {mode:8} {name}")
        if not ok:
            if should_pass:
                expected = "clean"
            else:
                expected = "a rejection"
            print(f"         expected {expected}, got {bad[:2]}")
        return ok
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


#a mouth with few teeth can be real. a repeated label stil needs to get caught
def check_gate():
    print("qc_image — which images are let in at all:")
    gate_cases = [
        ("32 unique codes (full mouth)", FULL, "ok"),
        ("33 boxes, so one code repeats", FULL + ["11"], "excluded"),
        ("same tooth boxed twice", ["11", "12", "13", "14", "11"], "excluded"),
        ("40 boxes (the worst DENTEX case)", FULL + ["11"] * 8, "excluded"),
        ("genuine sparse mouth", ["11", "12", "21", "22", "31", "41"], "ok"),
        ("broken near-empty annotation", ["11", "21"], "excluded"),
    ]
    ok = True
    for name, codes, want in gate_cases:
        verdict = qc_image(codes)[0]
        good = verdict == want
        ok &= good
        print(f"  [{status_word(good)}] n={len(codes):3d}  {want:8} {name}")
    return ok


#try duplicates, 40 boxes and mismatched codes to check the saved files too
def check_build_defects():
    print("\nverify_build — does a defect that slipped past the gate get caught:")
    good_pair = (FULL, FULL)
    ok = True
    ok &= check("a clean full mouth is accepted", {"a": good_pair}, True, True)
    ok &= check("a clean full mouth is accepted", {"a": good_pair}, False, True)

    duplicate_pair = (FULL[:-1] + ["11"], FULL[:-1] + ["11"])
    ok &= check("duplicate tooth is REJECTED even when flattened to class 0",
                {"a": duplicate_pair}, True, False)

    too_many_pair = (FULL + ["11"] * 8, FULL + ["11"] * 8)
    ok &= check("40-box image is rejected", {"a": too_many_pair}, True, False)

    too_few_pair = (["11", "21"], ["11", "21"])
    ok &= check("near-empty image is rejected", {"a": too_few_pair}, True, False)

    ok &= check("label/sidecar count mismatch is rejected",
                {"a": (FULL, FULL[:20])}, True, False)
    return ok


#adds a label for an image that never passed the first check
def check_unlisted_label_file():
    tmp = tempfile.mkdtemp()
    try:
        build(tmp, {"a": (FULL, FULL)}, True)
        with open(f"{tmp}/labels/train/stowaway.txt", "w") as f:
            f.write("0 0.5 0.5 0.1 0.1\n")
        bad = verify_build(tmp, True)
        good = any("not in the kept set" in message for message in bad)
        print(f"  [{status_word(good)}] 1-class  an unlisted label file is rejected")
        return good
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


#run all the tests even if one already failed
def main():
    ok = True
    ok &= check_gate()
    ok &= check_build_defects()
    ok &= check_unlisted_label_file()

    if ok:
        print("\nALL PASS")
        return 0
    print("\nSOME TESTS FAILED")
    return 1


#passes the test result back as the exit code
if __name__ == "__main__":
    sys.exit(main())
