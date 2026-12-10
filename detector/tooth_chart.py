#counts are more reliable than the tooth numbers so tell the model that
#first digit tells us which quarter of the mouth, second tells us the tooth
ANAT = {"1": "central incisor", "2": "lateral incisor", "3": "canine",
        "4": "first premolar", "5": "second premolar", "6": "first molar",
        "7": "second molar", "8": "third molar (wisdom tooth)"}
QUAD = {"1": "upper right", "2": "upper left", "3": "lower left", "4": "lower right"}

#gives the model the accuracy so it knows how much to trust the hints
PREAMBLE = (
    "A tooth-detection tool was run on this X-ray. You may use its output if you find it "
    "helpful, and you should ignore it wherever it disagrees with what you can see in the "
    "image yourself.\n"
    "\n"
    "How it was produced: a small object detector (YOLOv8-small, 11M parameters) trained on "
    "DENTEX, a public set of panoramic X-rays with expert tooth annotations. It locates each "
    "tooth but does not name it. The FDI numbers below are then assigned by geometry, not by "
    "the network: each arch is fitted, the midline is found, and each tooth is matched to the "
    "position whose typical distance from the midline it sits closest to.\n"
    "\n"
    "How accurate it is, measured on held-out data:\n"
    "  - The TOTAL COUNT is its most reliable output: exactly right on 81% of X-rays, and "
    "within one tooth on 94%.\n"
    "  - The FDI NUMBERS are considerably less reliable: about 54% of teeth get the correct "
    "number on held-out images. Third molars are the strongest case at 77%, because they sit "
    "at the end of the arch. Numbering degrades most where teeth are missing or crowded.\n"
    "  - It was trained on a different X-ray machine than this one. Counting transferred "
    "across that change; numbering transferred less well.\n"
    "\n"
    "So: treat the count as strong evidence, and the individual numbers as a suggestion to "
    "check against the image rather than a fact to rely on.\n")


#36 means lower left first molar
def anat(fdi):
    fdi = str(fdi)
    quadrant = QUAD.get(fdi[0], "?")
    tooth = ANAT.get(fdi[1], "?")
    return f"{quadrant} {tooth}"


#sorts by tooth number and puts the total above the list
def build_chart(entry):
    numbered = entry.get("teeth", [])
    teeth = sorted(numbered, key=lambda tooth: str(tooth["fdi"]))

    #put the tooth number next to its name
    lines = []
    for tooth in teeth:
        code = tooth["fdi"]
        name = anat(code)
        lines.append(f"  #{code} = {name}")
    return (PREAMBLE
            + "\nIts output for this X-ray:\n"
            + f"Total teeth detected: {entry['count']}.\n"
            + f"Of these, {len(teeth)} were numbered:\n"
            + "\n".join(lines)
            + "\n(Teeth located but not confidently numbered are not listed. A tooth absent "
              "from this list is not necessarily missing from the mouth.)")
