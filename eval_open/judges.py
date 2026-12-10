#last score between 0 and 1. gives it a 0 if all the tries fail
#sets which temperatures to try if the judge doesnt give a score
import os
import re
import time
from dotenv import load_dotenv

load_dotenv()

TEMP_SCHEDULE = [0.0, 0.2, 0.4, 0.6, 0.8]

DEFAULT_MODELS = {
    "gpt-4o": "gpt-4o",
    "gemini": "gemini-2.5-flash",
    "claude": "claude-haiku-4-5-20251001",
}

_clients = {}


#checks the numbers from the end in case the judge explained before giving the score
def parse_score(text):
    if not text:
        return None
    #read the last valid score in the reply
    pattern = r"(?<![\d.])(?:0(?:\.\d+)?|1(?:\.0+)?|\.\d+)(?![\d])"
    candidates = re.findall(pattern, text.strip())
    for candidate in reversed(candidates):
        try:
            value = float(candidate)
        except ValueError:
            continue
        if 0.0 <= value <= 1.0:
            return value
    return None


#16 tokens since the orignal rubric just asks for one number
def _call_openai(prompt, model, temperature):
    import openai
    if "gpt-4o" not in _clients:
        _clients["gpt-4o"] = openai.OpenAI(
            api_key=os.environ["OPENAI_API_KEY"], timeout=60.0, max_retries=5)
    resp = _clients["gpt-4o"].chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=16,
        temperature=temperature,
    )
    return resp.choices[0].message.content


#turns thinking off or gemini could spend all 16 tokens before answering
def _call_gemini(prompt, model, temperature):
    from google import genai
    from google.genai import types
    if "gemini" not in _clients:
        _clients["gemini"] = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    resp = _clients["gemini"].models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=16,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )
    return resp.text


#tells claude to give just the number so it fits
def _call_claude(prompt, model, temperature):
    import anthropic
    if "claude" not in _clients:
        _clients["claude"] = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    resp = _clients["claude"].messages.create(
        model=model,
        max_tokens=16,
        temperature=temperature,
        system="Respond with ONLY the correctness score as a single number such as 0.0, 0.5, or 1.0. No words, no markdown, no explanation.",
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text


_CALLERS = {"gpt-4o": _call_openai, "gemini": _call_gemini, "claude": _call_claude}


#checks the judge name before trying to call it
def cannot_retry_helper(message):
    #trying again will not fix a bad key or a missing model
    errors = ("insufficient_quota", "model_not_found", "does not exist",
              "invalid_api_key", "authentication", "401", "403", "404")
    for error in errors:
        if error in message:
            return True
    return False


def grade(prompt, judge="gpt-4o", model=None, delay=0.0):
    if judge not in _CALLERS:
        raise ValueError(f"unknown judge {judge!r} (one of {list(_CALLERS)})")
    model = model or DEFAULT_MODELS[judge]
    caller = _CALLERS[judge]
    last_raw = ""
    #up to 3 tries per temperature. the else runs if none of them reached break
    for temp in TEMP_SCHEDULE:
        for attempt in range(3):
            try:
                last_raw = caller(prompt, model, temp) or ""
                break
            except Exception as error:
                msg = str(error).lower()
                if cannot_retry_helper(msg):
                    raise RuntimeError(f"[{judge}/{model}] non-retryable API error: {error}")
                wait = 2 ** attempt
                print(f"  [{judge}] API error (t={temp}, try {attempt+1}/3): {error} — {wait}s")
                time.sleep(wait)
        else:
            continue
        score = parse_score(last_raw)
        if score is not None:
            if delay:
                time.sleep(delay)
            return score, last_raw
    return 0.0, last_raw


#cheks the score reader on 6 replies without making new calls
if __name__ == "__main__":
    for text, expected in [("0.8", 0.8), ("Correctness: 1.0", 1.0), (" .5 ", 0.5),
                   ("the score is 0", 0.0), ("nonsense", None), ("2.0 but 0.7", 0.7)]:
        got = parse_score(text)
        print(f"parse_score({text!r}) = {got}  {'OK' if got == expected else 'FAIL exp '+str(expected)}")
