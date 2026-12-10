#only route questions the detector can acutally answer from a count
#uses re to match the wording in the question
import re

#checks for "how many teeth are visible?" and similar wording
COUNT_RE = re.compile(
    r"^how many\s+(?:natural\s+|permanent\s+)?teeth\s+"
    r"(?:are|were|is|was)?\s*"
    r"(?:visualized|visualised|visible|present|detected|seen)\b[^,]*\??$", re.I)

#checks if it just wants the wisdom tooth count
WISDOM_RE = re.compile(
    r"^how many\s+(?:wisdom teeth|third molars)\s+"
    r"(?:are|were|is|was)?\s*"
    r"(?:detected|present|visible|visualized|visualised|seen)\b[^,]*\??$", re.I)

#words like "erupted" mean a count alone can't anwer it
STATUS_RE = re.compile(r"\b(erupt|impact|unerupt|partially|status|condition|suspect)", re.I)


#"how many wisdom teeth are erupted" asks more than just how many
def route(question):
    words = str(question).split()
    q = " ".join(words).strip()
    if STATUS_RE.search(q):
        return None
    if COUNT_RE.match(q):
        return "count"
    if WISDOM_RE.match(q):
        return "wisdom"
    return None


#if they're all numbers pick the closest one. tie goes to the earlier option
def answer_mcq(kind, detector, options):
    vals = []
    for option in options:
        text = str(option).strip()
        if not re.fullmatch(r"\d+", text):
            return None
        vals.append(int(text))

    if kind == "count":
        target = detector["count"]
    else:
        target = len(detector["wisdom"])

    return closest_count_helper(vals, target)


def closest_count_helper(vals, target):
    #keep the earlier choice if both are equally close
    best_index = 0
    best_diff = abs(vals[0] - target)
    for i in range(1, len(vals)):
        diff = abs(vals[i] - target)
        if diff < best_diff:
            best_index = i
            best_diff = diff
    return best_index


#writes the count as a sentence for free text questions
def answer_text(kind, detector):
    if kind == "count":
        return f"{detector['count']} teeth are visualized in the radiograph."

    wisdom = detector["wisdom"]
    if not wisdom:
        return "No wisdom teeth are detected in the radiograph."

    labels = []
    for code in wisdom:
        labels.append("#" + code)
    names = ", ".join(labels)
    if len(wisdom) == 1:
        noun, verb = "tooth", "is"
    else:
        noun, verb = "teeth", "are"
    return f"{len(wisdom)} wisdom {noun} {verb} detected: {names}."
