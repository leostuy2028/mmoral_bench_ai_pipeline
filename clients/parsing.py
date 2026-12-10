#same parser for both so the way we read the letter doesnt favor one model
import re

#could flag "consult a specialist" even if it already gave an answer
_REFUSAL_MARKERS = (
    "i'm unable", "i am unable", "i cannot", "i can't", "unable to view",
    "unable to analyze", "can't analyze", "cannot analyze", "as an ai",
    "i'm sorry", "i am sorry", "consult a", "seek professional",
    "not able to", "i'm not able", "cannot provide", "can't provide",
    "unable to provide", "i must decline", "i won't",
)


def looks_like_refusal(text):
    reply = (text or "").lower()
    for phrase in _REFUSAL_MARKERS:
        if phrase in reply:
            return True
    return False


#old runs saved "max retries exceeded" as an answer. skip those
_API_FAILURE_SENTINEL = "max retries exceeded"


def is_api_failure(text):
    if not isinstance(text, str):
        return False
    return text.strip() == _API_FAILURE_SENTINEL


#looks for "answer: b", "(b)" or just b on its own
_ANSWER_CUES = [
    r"OPTION\s+([ABCD])\s+IS\s+(?:THE\s+)?CORRECT",
    r"CORRECT\s+(?:OPTION|CHOICE|ANSWER)\s+IS\W{0,6}([ABCD])(?![A-Z])",
    r"\bANSWER\W{0,6}(?:IS\W{0,6})?([ABCD])(?![A-Z])",
]
_BARE = re.compile(r"^[(\[]?\s*([ABCD])\s*[).\]]?$")
_STANDALONE = re.compile(r"(?<![A-Z])([ABCD])(?![A-Z])")


def last_answer_helper(text):
    #a reply can mention all four letters before the final answer
    cleaned = re.sub(r"[*_`]", " ", text or "")
    pattern = r"\bANSWER\b\s*:?\s*([ABCD])(?![A-Za-z])"
    matches = list(re.finditer(pattern, cleaned, re.IGNORECASE))
    if not matches:
        return None
    last = matches[-1]
    return last.group(1).upper()


def last_cue_letter_helper(text):
    #collect every place the reply says something like "answer is b"
    cue_hits = []
    for pat in _ANSWER_CUES:
        cue_hits += list(re.finditer(pat, text))
    if not cue_hits:
        return None

    #the last one in the reply is the final answer
    last_hit = cue_hits[0]
    for hit in cue_hits[1:]:
        if hit.start() > last_hit.start():
            last_hit = hit
    return last_hit.group(1)


def extract_letter(text, cot=False):
    if cot:
        return last_answer_helper(text)

    #could take the a in "the answer is a cyst" as the answer
    raw = text or ""
    if not raw.strip():
        return None

    #try a single letter first
    cleaned = raw.strip().upper()
    bare = _BARE.match(cleaned)
    if bare:
        return bare.group(1)

    #ignore markdown marks like ** around the letter
    u = re.sub(r"[*_`]", " ", raw).upper()
    cue_letter = last_cue_letter_helper(u)
    if cue_letter is not None:
        return cue_letter

    #with no cue, take the last letter standing on its own
    tokens = _STANDALONE.findall(u)
    if tokens:
        return tokens[-1]
    return None


#tests replies the old parser got wrong without asking the model again
if __name__ == "__main__":
    cases = [
        ("B", "B"), ("B.", "B"), ("(C)", "C"), ("D) #21", "D"),
        ("I am unable to view images", None),
        ("As an AI, I cannot analyze", None),
        ("The answer is B", "B"),
        ("The correct answer is **D** (which corresponds to #38).", "D"),
        ("The correct answer is:\r\n\r\n**B**", "B"),
        ("Based on the panoramic radiograph...\r\n\r\nAnswer: A", "A"),
        ("...Therefore, the only erupted wisdom tooth is #18.\r\n\r\n**Correct Answer:** **C**", "C"),
        ("* C) #48  * D) #44  ... option A is the correct answer.  **A**", "A"),
        ("...= 29 teeth.\r\n\r\nD", "D"),
        ("...the answer is A, not B.", "A"),
        ("", None), (None, None), ("no letter here", None),
    ]
    ok = 0
    for text, exp in cases:
        got = extract_letter(text)
        flag = "OK" if got == exp else "FAIL exp " + str(exp)
        ok += got == exp
        print(f"[{flag:12}] extract_letter({text!r:60.60}) = {got}")
    for text, exp in [("Answer: C", "C"), ("...\nAnswer: b", "B"), ("no answer", None)]:
        got = extract_letter(text, cot=True)
        flag = "OK" if got == exp else "FAIL exp " + str(exp)
        ok += got == exp
        print(f"[{flag:12}] extract_letter({text!r:60.60}, cot=True) = {got}")
    print(f"\n{ok}/{len(cases)+3} passed")
