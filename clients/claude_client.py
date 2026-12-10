import os
import time
import anthropic
from dotenv import load_dotenv

from clients.parsing import extract_letter, looks_like_refusal  # noqa: F401 (re-exported)
from clients.errors import APICallFailed

load_dotenv()

MODEL = "claude-haiku-4-5-20251001"
DELAY_SECONDS = 1

_client = None


def get_client():
    global _client
    if _client is None:
        key = os.environ["ANTHROPIC_API_KEY"]
        _client = anthropic.Anthropic(api_key=key)
    return _client


def extract_answer(text, cot=False):
    """Extract A/B/C/D (shared audit-safe extractor; see clients/parsing.py)."""
    return extract_letter(text, cot=cot)


def _extract_text(response):
    #skip the thinking blocks and take the first visible answer
    for block in response.content:
        if getattr(block, "type", None) == "text":
            return block.text
    return ""


def answer_room_helper(cot):
    #leave room for the answer after thinking
    answer_tokens = 512
    if cot:
        answer_tokens = 2048
    return answer_tokens


def build_request_helper(system, messages, model, cot, thinking_budget, effort):
    #try again if the call takes more than ten minutes
    kwargs = {"model": model, "system": system, "messages": messages, "timeout": 600.0}

    if effort is not None:
        kwargs["thinking"] = {"type": "adaptive"}
        kwargs["output_config"] = {"effort": effort}
        kwargs["max_tokens"] = 32000  # headroom for high/xhigh adaptive reasoning + answer
    elif thinking_budget is not None:
        kwargs["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
        kwargs["temperature"] = 1.0
        kwargs["max_tokens"] = thinking_budget + answer_room_helper(cot)
    else:
        kwargs["temperature"] = 0.0
        kwargs["max_tokens"] = 64
        if cot:
            kwargs["max_tokens"] = 2048

    return kwargs


def send_request_helper(client, kwargs, use_stream):
    #a stream keeps the connection open while the model thinks
    if use_stream:
        with client.messages.stream(**kwargs) as stream:
            response = stream.get_final_message()
    else:
        response = client.messages.create(**kwargs)
    return response


def call(system, messages, model=MODEL, cot=False, thinking_budget=None, effort=None, retries=3):
    """
    Send messages to Claude and return (predicted_letter, raw_response).
    Raises APICallFailed if all retries are exhausted (the harness then skips the
    item rather than recording an error string as a model answer).

    Three thinking modes (checked in this order):
      - effort set  -> Opus-4.8-style ADAPTIVE thinking (thinking.type=adaptive +
        output_config.effort in {low,medium,high,xhigh,max}). The model self-budgets;
        temperature is left at the API default (adaptive manages sampling). max_tokens
        is generous so long high-effort reasoning is not truncated before the answer.
      - thinking_budget set -> legacy ENABLED extended thinking (Haiku/Sonnet): temp
        must be 1.0 and max_tokens must exceed budget_tokens.
      - neither -> greedy (temperature=0) for reproducibility; the API default is
        non-zero, so it MUST be set explicitly.

    CoT writes one sentence per option + a trailing "Answer: X"; give ample room so a
    verbose model is not truncated BEFORE the answer line (which the extractor then reads
    as a non-pick and scores wrong). Direct is a bare letter but still gets headroom.
    """
    client = get_client()
    kwargs = build_request_helper(system, messages, model, cot, thinking_budget, effort)

    #use a stream for longer replies
    use_stream = effort is not None or thinking_budget is not None

    last_err = None
    for attempt in range(retries):
        try:
            response = send_request_helper(client, kwargs, use_stream)
            raw = _extract_text(response)
            time.sleep(DELAY_SECONDS)
            letter = extract_answer(raw, cot=cot)
            return letter, raw
        except Exception as e:
            #wait twice as long after each failed try
            last_err = e
            wait = DELAY_SECONDS * (2 ** attempt)
            print(f"  API error (attempt {attempt + 1}/{retries}): {e} — retrying in {wait}s")
            time.sleep(wait)

    raise APICallFailed(f"claude {model}: {retries} retries exhausted: {last_err}")
