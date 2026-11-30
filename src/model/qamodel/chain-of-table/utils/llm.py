# Copyright 2024 The Chain-of-Table authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import openai
import time
import numpy as np


def _new_usage():
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "num_calls": 0,
    }


def _normalize_usage_obj(usage, default_num_calls=0):
    out = _new_usage()
    out["num_calls"] = int(default_num_calls or 0)
    if usage is None:
        return out
    if isinstance(usage, dict):
        p = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
        c = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
        t = int(usage.get("total_tokens", 0) or 0)
    else:
        p = int(getattr(usage, "prompt_tokens", getattr(usage, "input_tokens", 0)) or 0)
        c = int(getattr(usage, "completion_tokens", getattr(usage, "output_tokens", 0)) or 0)
        t = int(getattr(usage, "total_tokens", 0) or 0)
    if t <= 0:
        t = p + c
    out["prompt_tokens"] = p
    out["completion_tokens"] = c
    out["total_tokens"] = t
    return out


def _usage_add(a, b):
    a["prompt_tokens"] = int(a.get("prompt_tokens", 0) or 0) + int(b.get("prompt_tokens", 0) or 0)
    a["completion_tokens"] = int(a.get("completion_tokens", 0) or 0) + int(b.get("completion_tokens", 0) or 0)
    a["total_tokens"] = int(a.get("total_tokens", 0) or 0) + int(b.get("total_tokens", 0) or 0)
    a["num_calls"] = int(a.get("num_calls", 0) or 0) + int(b.get("num_calls", 0) or 0)
    return a


def _messages_to_prompt(messages):
    if isinstance(messages, str):
        return messages
    if not isinstance(messages, list):
        return str(messages)
    lines = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "user"))
        content = str(m.get("content", ""))
        lines.append(f"{role}: {content}")
    return "\n\n".join(lines)


def _extract_response_text(resp):
    text = str(getattr(resp, "output_text", "") or "")
    if len(text.strip()) > 0:
        return text
    parts = []
    for item in (getattr(resp, "output", None) or []):
        for content in (getattr(item, "content", None) or []):
            t = getattr(content, "text", None)
            if isinstance(t, str):
                if len(t) > 0:
                    parts.append(t)
            else:
                t2 = getattr(t, "text", None)
                if isinstance(t2, str) and len(t2) > 0:
                    parts.append(t2)
    return "".join(parts)


def _apply_stop(text, stop):
    if stop is None:
        return text
    stops = stop if isinstance(stop, (list, tuple)) else [stop]
    cut = None
    for s in stops:
        if not isinstance(s, str) or len(s) == 0:
            continue
        i = text.find(s)
        if i >= 0:
            cut = i if cut is None else min(cut, i)
    if cut is None:
        return text
    return text[:cut]


def _compat_chatcompletion_create(model, messages, stop=None, api_key=None, **options):
    # New SDK path (openai>=1.0)
    try:
        from openai import OpenAI

        client_kwargs = {}
        if isinstance(api_key, str) and len(api_key.strip()) > 0:
            client_kwargs["api_key"] = api_key
        client = OpenAI(**client_kwargs)

        n = max(1, int(options.get("n", 1) or 1))
        max_tokens = int(options.get("max_tokens", 256) or 256)
        temperature = options.get("temperature", None)
        top_p = options.get("top_p", None)

        model_l = str(model).strip().lower()
        use_responses_only = ("gpt-5" in model_l) or ("codex" in model_l)

        choices = []
        usage_total = _new_usage()
        for _ in range(n):
            text = ""
            if use_responses_only:
                resp_kwargs = {
                    "model": model,
                    "input": _messages_to_prompt(messages),
                    "max_output_tokens": max_tokens,
                }
                # Some reasoning/codex models may reject sampling params.
                try:
                    resp = client.responses.create(**resp_kwargs)
                except Exception:
                    if temperature is not None:
                        resp_kwargs["temperature"] = float(temperature)
                    if top_p is not None:
                        resp_kwargs["top_p"] = float(top_p)
                    resp = client.responses.create(**resp_kwargs)
                _usage_add(usage_total, _normalize_usage_obj(getattr(resp, "usage", None), default_num_calls=1))
                text = _extract_response_text(resp)
                text = _apply_stop(text, stop)
            else:
                chat_kwargs = {
                    "model": model,
                    "messages": messages if isinstance(messages, list) else [{"role": "user", "content": str(messages)}],
                    "max_tokens": max_tokens,
                }
                if stop is not None:
                    chat_kwargs["stop"] = stop
                if temperature is not None:
                    chat_kwargs["temperature"] = float(temperature)
                if top_p is not None:
                    chat_kwargs["top_p"] = float(top_p)
                try:
                    completion = client.chat.completions.create(**chat_kwargs)
                    _usage_add(
                        usage_total,
                        _normalize_usage_obj(getattr(completion, "usage", None), default_num_calls=1),
                    )
                    text = str(getattr(getattr(completion.choices[0], "message", None), "content", "") or "")
                except Exception:
                    resp = client.responses.create(
                        model=model,
                        input=_messages_to_prompt(messages),
                        max_output_tokens=max_tokens,
                    )
                    _usage_add(usage_total, _normalize_usage_obj(getattr(resp, "usage", None), default_num_calls=1))
                    text = _extract_response_text(resp)
                    text = _apply_stop(text, stop)

            choices.append({"message": {"content": text}})
        return {"choices": choices, "usage": usage_total}
    except Exception:
        # Legacy SDK path (openai<1.0)
        return openai.ChatCompletion.create(
            model=model,
            messages=messages,
            stop=stop,
            api_key=api_key,
            **options,
        )


class ChatGPT:
    def __init__(self, model_name, key):
        self.model_name = model_name
        self.key = key
        self.usage = _new_usage()

    def get_model_options(
        self,
        temperature=0,
        per_example_max_decode_steps=150,
        per_example_top_p=1,
        n_sample=1,
    ):
        return dict(
            temperature=temperature,
            n=n_sample,
            top_p=per_example_top_p,
            max_tokens=per_example_max_decode_steps,
        )

    def generate_plus_with_score(self, prompt, options=None, end_str=None):
        if options is None:
            options = self.get_model_options()
        messages = [
            {
                "role": "system",
                "content": "I will give you some examples, you need to follow the examples and complete the text, and no other content.",
            },
            {"role": "user", "content": prompt},
        ]
        gpt_responses = None
        retry_num = 0
        retry_limit = 2
        error = None
        while gpt_responses is None:
            try:
                gpt_responses = _compat_chatcompletion_create(
                    model=self.model_name,
                    messages=messages,
                    stop=end_str,
                    api_key=self.key,
                    **options
                )
                error = None
            except Exception as e:
                print(str(e), flush=True)
                error = str(e)
                if "This model's maximum context length is" in str(e):
                    print(e, flush=True)
                    gpt_responses = {
                        "choices": [{"message": {"content": "PLACEHOLDER"}}]
                    }
                elif retry_num > retry_limit:
                    error = "too many retry times"
                    gpt_responses = {
                        "choices": [{"message": {"content": "PLACEHOLDER"}}]
                    }
                else:
                    time.sleep(60)
                retry_num += 1
        if error:
            raise Exception(error)
        # Maintain cumulative usage on the llm object so outer runners can read per-sample deltas.
        usage_one = _normalize_usage_obj(
            gpt_responses.get("usage", None) if isinstance(gpt_responses, dict) else getattr(gpt_responses, "usage", None),
            default_num_calls=1,
        )
        _usage_add(self.usage, usage_one)
        results = []
        for i, res in enumerate(gpt_responses["choices"]):
            text = res["message"]["content"]
            fake_conf = (len(gpt_responses["choices"]) - i) / len(
                gpt_responses["choices"]
            )
            results.append((text, np.log(fake_conf)))

        return results

    def generate(self, prompt, options=None, end_str=None):
        if options is None:
            options = self.get_model_options()
        options["n"] = 1
        result = self.generate_plus_with_score(prompt, options, end_str)[0][0]
        return result
