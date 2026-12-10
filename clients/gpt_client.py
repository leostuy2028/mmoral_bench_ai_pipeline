#gpt-4o and gpt-5-mini take different settings
#gets the key from .env and uses the same letter reader as gemini
import os
import re
import time
import openai
from dotenv import load_dotenv

from clients.parsing import looks_like_refusal, extract_letter
from clients.errors import APICallFailed

load_dotenv()

#same settings mmoral-bench used to get the gpt-4o score
MODEL = "gpt-4o-2024-11-20"
DELAY_SECONDS = 0.5

BENCHMARK_TEMPERATURE = 0.0
BENCHMARK_MAX_TOKENS = 8192
BENCHMARK_IMG_DETAIL = "high"

_client = None


#1 call + 2 retries each time, so up to 12 tries for just 1 question
def get_client():
    global _client
    if _client is None:
        _client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"],
                                timeout=120.0, max_retries=2)
    return _client


#checks the name for gpt-5 or an o followed by a number like o3
def is_reasoning_model(model):
    if model.startswith("gpt-5"):
        return True
    #o1 and o3 also use reasoning
    match = re.match(r"^o\d", model)
    return match is not None


#reads the letter here for coax. faithful uses the benchmark's parser
def extract_answer(text, cot=False):
    return extract_letter(text, cot=cot)


#adds the role first if there is one, then the qustion and x-ray
def _build_messages(system, user_content):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user_content})
    return messages


#could spend all 2000 tokens thinking and never actually answer
def _reasoning_token_cap(cot, reasoning_effort):
    if cot:
        base = 4000
    else:
        base = 2000
    #give the longer reasoning settings more room
    if reasoning_effort == "high":
        return 8000
    if reasoning_effort == "xhigh":
        return 24000
    return base


#sets effort for reasoning models and temperature for the others
def _build_request(model, messages, cot, reasoning_effort, service_tier):
    kwargs = dict(model=model, messages=messages)
    if service_tier:
        kwargs["service_tier"] = service_tier
    if is_reasoning_model(model):
        kwargs["max_completion_tokens"] = _reasoning_token_cap(cot, reasoning_effort)
        kwargs["reasoning_effort"] = reasoning_effort
    else:
        kwargs["max_tokens"] = BENCHMARK_MAX_TOKENS
        kwargs["temperature"] = BENCHMARK_TEMPERATURE
    return kwargs


#an empty reply still counts. only skip it if the call itself failed
def call(system, user_content, model=None, cot=False, reasoning_effort="none",
         retries=4, service_tier=None):
    client = get_client()
    model = model or MODEL
    messages = _build_messages(system, user_content)
    kwargs = _build_request(model, messages, cot, reasoning_effort, service_tier)

    last_err = None
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(**kwargs)
            first_choice = resp.choices[0]
            message = first_choice.message
            raw = message.content or ""
            time.sleep(DELAY_SECONDS)
            return raw
        except Exception as e:
            last_err = e
            wait = 2 ** attempt
            #only show the first line of the error
            lines = str(e).splitlines()
            first_line = lines[0][:120]
            print(f"  [gpt:{model}] error (try {attempt+1}/{retries}): "
                  f"{first_line} — {wait}s")
            time.sleep(wait)

    raise APICallFailed(f"gpt {model}: {retries} retries exhausted: {last_err}")
