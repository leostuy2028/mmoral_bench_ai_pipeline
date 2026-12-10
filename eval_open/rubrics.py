#"crown" gets 0.8 but adding coordinates gets 0.9 or 1 even when it never asks where
#adds one sentence about how to grade coordinates
INSTRUCTION = (
    "Given the question, compare the ground truth and prediction from AI\n"
    "models, to generate a correctness score for the prediction.\n"
    "The correctness score is 0.0 (totally wrong), 0.1, 0.2, 0.3, 0.4, 0.5,\n"
    "0.6, 0.7, 0.8, 0.9, or 1.0 (totally right).\n"
    "Just complete the last space of the correctness score."
)

DEBIAS_RULE = (
    "Scoring rule: judge ONLY the clinical and diagnostic correctness and "
    "completeness of the prediction relative to the ground truth. Coordinates, "
    "bounding boxes, and pixel positions are NOT required unless the question "
    "explicitly asks for them; never add or subtract points based on the presence, "
    "absence, or formatting of coordinate/location data."
)

TABLE_HEADER = "Question | Ground truth | Prediction | Correctness\n--- | --- | --- | ---"

#same 6 exmaples in both so those can't change the score
SHARED_EXAMPLES = [
    ("How many teeth are visualized in the radiograph?",
     "30 teeth are visualized with clear anatomical definition.",
     "30", "1.0"),
    ("How many teeth are visualized in the radiograph?",
     "30 teeth are visualized with clear anatomical definition.",
     "29 teeth are visualized with clear anatomical definition.", "0.0"),
    ("What is the status of the wisdom teeth in the radiograph?",
     "Three wisdom teeth are detected, all of which are impacted: #18, #28, and #48.",
     "#18: impacted, #28: impacted, #48: erupted", "0.7"),
    ("What is the condition of the teeth #26 and #14?",
     "Teeth #26 and #14 show signs of periapical abscesses.",
     "Teeth #26 and #23 show signs of periapical abscesses.", "0.5"),
    ("What is the condition of the bone architecture and visible structures in the jaw?",
     "No apparent bone loss is observed. Bilateral mandibular canals and maxillary sinuses are clearly visible.",
     "Bilateral mandibular canals and maxillary sinuses are clearly visible.", "0.5"),
    ("What is the clinical priority concern regarding the periapical lesions?",
     "Periapical cysts at #11 and #12, and granuloma at #46 require endodontic evaluation.",
     "Periapical lesions at #11, #12, and #46 require endodontic evaluation.", "0.8"),
]

#uses tooth #31 to show what happens to the score when all we add is a box
_COORD_Q = "What radiographic features are visible in tooth #31 on the panoramic X-ray?"
_COORD_GT = ('[{"Teeth position": {"point_2d": [1242, 726]}}, '
             '{"Crown": {"box_2d": [1220, 637, 1266, 741]}}]')

ORIGINAL_COORD_EXAMPLES = [
    (_COORD_Q, _COORD_GT, "Crown", "0.8"),
    (_COORD_Q, _COORD_GT, "Crown at position: [1230, 627, 1276, 750]", "0.9"),
    (_COORD_Q, _COORD_GT,
     'Teeth at position: {"point_2d": [1242, 726]}, '
     '{Crown at position: {"box_2d": [1230, 627, 1276, 750]}}', "1.0"),
]

REPHRASED_COORD_EXAMPLES = [
    (_COORD_Q, _COORD_GT, "Crown", "1.0"),
    (_COORD_Q, _COORD_GT, "Crown at position: [1230, 627, 1276, 750]", "1.0"),
    (_COORD_Q, _COORD_GT, "Root canal treatment", "0.0"),
]


#asks for a reason first so we can tell why it gave that score
INSTRUCTION_V2 = """You are grading how clinically correct an AI model's answer is, for a question about a panoramic dental X-ray. You are given the question, the ground-truth answer, and the model's prediction.

Score from 0.0 to 1.0 using this scale:
  1.0        every finding in the ground truth is present and correct, and nothing incorrect is added
  0.7 - 0.9  the main clinical finding is correct; a minor detail is missing or slightly wrong
  0.4 - 0.6  partly correct: some findings are right, others are missing or wrong
  0.1 - 0.3  mostly wrong, but it touches something the ground truth mentions
  0.0        wrong, or it contradicts the ground truth

Apply these rules:
1. Judge clinical content only. Ignore wording, length, and presentation.
2. Coordinates, bounding boxes and pixel positions are NOT required unless the question explicitly asks where something is. Never raise or lower the score because of their presence, absence, or formatting.
3. Naming the wrong tooth is a clinical error, not a formatting one. Score it as a substantive mistake.
4. Counts are exact. A wrong number of teeth is wrong.
5. If the prediction reports a correct finding that the ground truth omits, do not penalise it. The ground truth may be incomplete.
6. If the ground truth is itself a list of coordinates, score the prediction against the clinical labels inside that list and ignore the numbers.

Reply in exactly two lines:
Reason: <one sentence saying what is right and what is wrong>
Score: <the number>"""

#4 examples of how the reason shoudl match the grade
V2_EXAMPLES = [
    ("How many teeth are visualized in the radiograph?",
     "30 teeth are visualized with clear anatomical definition.",
     "30",
     "The count matches exactly; no coordinates were asked for and none are needed.", "1.0"),
    ("How many teeth are visualized in the radiograph?",
     "30 teeth are visualized with clear anatomical definition.",
     "29 teeth are visualized with clear anatomical definition.",
     "Counts are exact and 29 is not 30, so the answer is wrong despite matching wording.", "0.0"),
    ("What is the condition of the teeth #26 and #14?",
     "Teeth #26 and #14 show signs of periapical abscesses.",
     "Teeth #26 and #23 show signs of periapical abscesses.",
     "The finding is right and one of two teeth is correctly named; #23 is the wrong tooth, "
     "which is a clinical error.", "0.5"),
    (_COORD_Q, _COORD_GT, "Crown",
     "The ground truth is a coordinate list whose clinical label is a crown on #31, and the "
     "prediction names exactly that; the question did not ask for a location.", "1.0"),
]


#joins the examples into rows like the original grading prompt
def _format_examples(examples):
    lines = []
    for question, ground_truth, prediction, score in examples:
        line = f"{question} | {ground_truth} | {prediction} | {score}"
        lines.append(line)
    return "\n".join(lines)


def _format_v2_examples(examples):
    #leave one blank line between examples
    blocks = []
    for question, ground_truth, prediction, reason, score in examples:
        block = f"Question: {question}\nGround truth: {ground_truth}\n"
        block += f"Prediction: {prediction}\nReason: {reason}\nScore: {score}"
        blocks.append(block)
    return "\n\n".join(blocks)


def _prep_gt(ground_truth):
    text = str(ground_truth)
    text = text.replace("<AND>", " <AND> ")
    return text.replace("<OR>", " <OR> ")


#leaves the last score blank for the judge to fill in
def build_grading_prompt(question, ground_truth, prediction, rubric="original"):
    if rubric == "original":
        instruction = INSTRUCTION
        examples = SHARED_EXAMPLES + ORIGINAL_COORD_EXAMPLES
    elif rubric == "rephrased":
        instruction = INSTRUCTION + "\n" + DEBIAS_RULE
        examples = SHARED_EXAMPLES + REPHRASED_COORD_EXAMPLES
    elif rubric == "v2":
        ground_truth = _prep_gt(ground_truth)
        return (f"{INSTRUCTION_V2}\n\n"
                f"Worked examples:\n\n{_format_v2_examples(V2_EXAMPLES)}\n\n"
                f"Now grade this one:\n"
                f"Question: {question}\nGround truth: {ground_truth}\nPrediction: {prediction}\n")
    else:
        raise ValueError(f"unknown rubric {rubric!r} (expected 'original', 'rephrased' or 'v2')")

    ground_truth = _prep_gt(ground_truth)
    real_row = f"{question} | {ground_truth} | {prediction} | "
    return (
        f"{instruction}\n\n"
        f"{TABLE_HEADER}\n"
        f"{_format_examples(examples)}\n"
        f"{real_row}"
    )


#prints both versions of the crown exampl side by side for comparison
if __name__ == "__main__":
    print("=" * 30, "ORIGINAL", "=" * 30)
    print(build_grading_prompt(_COORD_Q, _COORD_GT, "Crown", "original"))
    print("\n" + "=" * 30, "REPHRASED", "=" * 30)
    print(build_grading_prompt(_COORD_Q, _COORD_GT, "Crown", "rephrased"))
