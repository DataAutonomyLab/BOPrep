import json.decoder

import os
import openai
from utils.enums import LLM
import time

_client = None
MAX_OUTPUT_TOKENS = int(os.getenv("DAIL_SQL_MAX_OUTPUT_TOKENS", "2048"))
MAX_API_RETRIES = int(os.getenv("DAIL_SQL_API_RETRIES", "5"))
SQL_ONLY_INSTRUCTIONS = os.getenv(
    "DAIL_SQL_SQL_ONLY_INSTRUCTIONS",
    "You are a text-to-SQL generator. Return exactly one executable SQLite "
    "SELECT query and nothing else. Do not use Markdown, code fences, comments, "
    "explanations, apologies, or prose. If information appears insufficient, "
    "still produce the best executable query using only the provided schema.",
)
RESPONSES_REASONING_EFFORT = os.getenv("DAIL_SQL_RESPONSES_REASONING_EFFORT", "low").strip()


def init_chatgpt(OPENAI_API_KEY, OPENAI_GROUP_ID, model):
    global _client
    # if model == LLM.TONG_YI_QIAN_WEN:
    #     import dashscope
    #     dashscope.api_key = OPENAI_API_KEY
    # else:
    #     openai.api_key = OPENAI_API_KEY
    #     openai.organization = OPENAI_GROUP_ID
    openai.api_key = OPENAI_API_KEY
    openai.organization = OPENAI_GROUP_ID
    try:
        from openai import OpenAI
        kwargs = {"api_key": OPENAI_API_KEY}
        if OPENAI_GROUP_ID:
            kwargs["organization"] = OPENAI_GROUP_ID
        _client = OpenAI(**kwargs)
    except Exception:
        _client = None


def ask_completion(model, batch, temperature):
    if _client is not None:
        response = _client.completions.create(
            model=model,
            prompt=batch,
            temperature=temperature,
            max_tokens=MAX_OUTPUT_TOKENS,
            top_p=1,
            frequency_penalty=0,
            presence_penalty=0,
            stop=[";"],
        )
        response_clean = [choice.text for choice in response.choices]
        usage = getattr(response, "usage", None)
        return dict(
            response=response_clean,
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            total_tokens=int(getattr(usage, "total_tokens", 0) or 0),
        )
    response = openai.Completion.create(
        model=model,
        prompt=batch,
        temperature=temperature,
        max_tokens=MAX_OUTPUT_TOKENS,
        top_p=1,
        frequency_penalty=0,
        presence_penalty=0,
        stop=[";"]
    )
    response_clean = [_["text"] for _ in response["choices"]]
    return dict(
        response=response_clean,
        **response["usage"]
    )


def _extract_responses_text(response):
    text = getattr(response, "output_text", "") or ""
    if text:
        return text

    chunks = []
    for item in getattr(response, "output", []) or []:
        content = getattr(item, "content", None)
        if isinstance(item, dict):
            content = item.get("content", content)
        if not content:
            continue
        for part in content:
            part_text = getattr(part, "text", None)
            if isinstance(part, dict):
                part_text = part.get("text", part_text)
            if hasattr(part_text, "value"):
                part_text = part_text.value
            if isinstance(part_text, str) and part_text:
                chunks.append(part_text)
    return "\n".join(chunks)


def _responses_usage(response):
    usage = getattr(response, "usage", None)
    return {
        "prompt_tokens": int(getattr(usage, "input_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "output_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
    }


def _create_responses_call(model, prompt):
    kwargs = {
        "model": model,
        "instructions": SQL_ONLY_INSTRUCTIONS,
        "input": prompt,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "truncation": "auto",
    }
    if RESPONSES_REASONING_EFFORT:
        kwargs["reasoning"] = {"effort": RESPONSES_REASONING_EFFORT}
    try:
        return _client.responses.create(**kwargs)
    except Exception:
        if "reasoning" not in kwargs:
            raise
        kwargs.pop("reasoning")
        return _client.responses.create(**kwargs)


def ask_chat(model, messages: list, temperature, n):
    if _client is not None:
        if "gpt-5" in model.lower() or "codex" in model.lower():
            responses = []
            usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            for _ in range(n):
                response = _create_responses_call(model, messages[0]["content"])
                text = _extract_responses_text(response)
                if not text:
                    status = getattr(response, "status", "")
                    incomplete = getattr(response, "incomplete_details", "")
                    print(f"[llm-adapter] empty Responses text status={status} incomplete={incomplete}")
                responses.append(text)
                usage = _responses_usage(response)
                usage_total["prompt_tokens"] += usage["prompt_tokens"]
                usage_total["completion_tokens"] += usage["completion_tokens"]
                usage_total["total_tokens"] += usage["total_tokens"]
            response_clean = responses[0] if n == 1 else responses
            return dict(response=response_clean, **usage_total)

        response = _client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_completion_tokens=MAX_OUTPUT_TOKENS,
            n=n,
        )
        response_clean = [choice.message.content for choice in response.choices]
        if n == 1:
            response_clean = response_clean[0]
        usage = getattr(response, "usage", None)
        return dict(
            response=response_clean,
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            total_tokens=int(getattr(usage, "total_tokens", 0) or 0),
        )

    response = openai.ChatCompletion.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=MAX_OUTPUT_TOKENS,
        n=n
    )
    response_clean = [choice["message"]["content"] for choice in response["choices"]]
    if n == 1:
        response_clean = response_clean[0]
    return dict(
        response=response_clean,
        **response["usage"]
    )


def ask_llm(model: str, batch: list, temperature: float, n:int):
    n_repeat = 0
    while True:
        try:
            if model in LLM.TASK_COMPLETIONS:
                # TODO: self-consistency in this mode
                assert n == 1
                response = ask_completion(model, batch, temperature)
            elif model in LLM.TASK_CHAT:
                # batch size must be 1
                assert len(batch) == 1, "batch must be 1 in this mode"
                messages = [{"role": "user", "content": batch[0]}]
                response = ask_chat(model, messages, temperature, n)
                response['response'] = [response['response']]
            else:
                assert len(batch) == 1, "batch must be 1 in this mode"
                messages = [{"role": "user", "content": batch[0]}]
                response = ask_chat(model, messages, temperature, n)
                response['response'] = [response['response']]
            break
        except json.decoder.JSONDecodeError:
            n_repeat += 1
            print(f"Repeat for the {n_repeat} times for JSONDecodeError", end="\n")
            if n_repeat >= MAX_API_RETRIES:
                raise
            time.sleep(1)
            continue
        except Exception as e:
            n_repeat += 1
            print(f"Repeat for the {n_repeat} times for exception: {e}", end="\n")
            if n_repeat >= MAX_API_RETRIES:
                raise
            time.sleep(1)
            continue

    return response
