import copy
import json
import os
import time

import httpx
from openai import OpenAI

from src.tools.utils import open_json, save_json, cut_cottable_prompt, add_process_time, cal_tokens
from global_values import *

class GPTPOOL:
    def __init__(self, key_file=KEY_FILE, model="gpt-3.5-turbo-0301", temp=LLM_HYPER_PARAMS['temperature'], root_dir = './tmp/gpt', record_log=False, print_key=False):
        self.key_file = key_file
        self.model = model
        self.temp = temp
        self.client = None
        self._client_provider = None
        self._client_key = None
        self._client_base_url = None
        self.root_dir = root_dir
        self.record_log = record_log
        if os.path.exists(os.path.join(root_dir, 'log.json')):
            self.log = open_json(os.path.join(root_dir, 'log.json'))
        else:
            self.log = {}
        self.print_key = False
        self.usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0, 'num_calls': 0}
        # DashScope compatible-mode hard request-body cap is 6,291,456 bytes.
        # Use a smaller soft cap to reserve JSON wrapper overhead.
        self.request_body_soft_limit_bytes = 5_700_000

    def _model_provider(self, model=None):
        m = str(self.model if model is None else model).strip().lower()
        if m.startswith("qwen"):
            return "qwen"
        if m.startswith("gemini"):
            return "gemini"
        if m.startswith("claude"):
            return "claude"
        return "openai"

    def _provider_key_file(self, provider: str):
        p = str(provider).strip().lower()
        if p == "openai":
            return OPENAI_KEY_FILE
        if p == "qwen":
            return QWEN_KEY_FILE
        if p == "gemini":
            return GEMINI_KEY_FILE
        if p == "claude":
            return CLAUDE_KEY_FILE
        return self.key_file

    def _normalize_base_url(self, url):
        if not isinstance(url, str):
            return None
        cleaned = url.strip()
        if len(cleaned) == 0:
            return None
        return cleaned.rstrip("/")

    def _provider_base_url(self, provider: str):
        p = str(provider).strip().lower()
        if p == "openai":
            return self._normalize_base_url(OPENAI_BASE_URL)
        if p == "qwen":
            return self._normalize_base_url(QWEN_BASE_URL)
        if p == "gemini":
            return self._normalize_base_url(GEMINI_BASE_URL)
        return None

    def get_key(self, key_file=None):
        key_file = str(key_file or self.key_file).strip()
        if len(key_file) == 0:
            raise ValueError("E(GPT): key file path is empty.")
        if not os.path.exists(key_file):
            raise ValueError(f"E(GPT): key file not found: {key_file}")

        with open(key_file, 'r', encoding='utf-8') as f:
            keys = []
            for x in f.readlines():
                line = str(x).strip()
                if len(line) == 0:
                    continue
                if line.startswith("#"):
                    continue
                keys.append(line)
        if len(keys) == 0:
            raise ValueError(f"E(GPT): no key found in key file: {key_file}")

        cur_key = copy.deepcopy(keys[0])
        keys = keys[1:]+[cur_key]

        with open(key_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(keys))

        self.cur_key = cur_key

        return cur_key

    def _ensure_openai_client(self, provider: str, key: str):
        base_url = self._provider_base_url(provider)
        if (
            self.client is None
            or self._client_provider != str(provider)
            or self._client_key != str(key)
            or self._client_base_url != str(base_url)
        ):
            kwargs = {"api_key": key}
            if base_url is not None:
                kwargs["base_url"] = base_url
            elif str(provider).strip().lower() == "openai":
                kwargs["base_url"] = "https://api.openai.com/v1"
            self.client = OpenAI(**kwargs)
            self._client_provider = str(provider)
            self._client_key = str(key)
            self._client_base_url = str(base_url)

    def _anthropic_messages_url(self) -> str:
        base = self._normalize_base_url(CLAUDE_BASE_URL)
        if base is None:
            base = "https://api.anthropic.com"
        if base.endswith("/v1/messages"):
            return base
        if base.endswith("/v1"):
            return f"{base}/messages"
        return f"{base}/v1/messages"

    def _query_claude(self, ask: str):
        key = self.get_key(self._provider_key_file("claude"))
        if self.print_key:
            print(f'cur_key: {key}')
        url = self._anthropic_messages_url()
        headers = {
            "x-api-key": key,
            "anthropic-version": CLAUDE_API_VERSION,
            "content-type": "application/json",
        }
        payload = {
            "model": self.model,
            "max_tokens": int(MAX_OUTPUT_LIMIT),
            "messages": [{"role": "user", "content": str(ask)}],
        }
        if self.temp != -1:
            payload["temperature"] = self.temp

        with httpx.Client(timeout=120.0) as client:
            response = client.post(url, headers=headers, json=payload)
        if int(response.status_code) >= 400:
            msg = response.text
            if len(msg) > 500:
                msg = msg[:500] + "..."
            raise ValueError(f"E(GPT): Claude API error {response.status_code}: {msg}")

        data = response.json()
        self.usage['num_calls'] += 1
        usage = data.get("usage", {}) if isinstance(data, dict) else {}
        in_tok = int(usage.get("input_tokens", 0) or 0)
        out_tok = int(usage.get("output_tokens", 0) or 0)
        self.usage['prompt_tokens'] += in_tok
        self.usage['completion_tokens'] += out_tok
        self.usage['total_tokens'] += in_tok + out_tok

        ans_parts = []
        content = data.get("content", []) if isinstance(data, dict) else []
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text":
                    text = block.get("text", "")
                    if isinstance(text, str) and len(text) > 0:
                        ans_parts.append(text)
        return "".join(ans_parts)
    
    def _encode(self, ask, dim):
        provider = self._model_provider()
        if provider != "openai":
            raise ValueError("E(GPT): embeddings currently only support OpenAI models.")
        key = self.get_key(self._provider_key_file("openai"))
        if self.print_key:
            print(f'cur_key: {key}')
        os.environ["OPENAI_API_KEY"] = key
        self._ensure_openai_client("openai", key)
        
        response = self.client.embeddings.create(
            input=ask,
            model=self.model,
            dimensions=dim if 'text-embedding-3' in self.model else None
        )
        if hasattr(response, 'usage') and response.usage:
            self.usage['prompt_tokens'] += response.usage.prompt_tokens
            self.usage['total_tokens'] += response.usage.total_tokens

        return response.data[0].embedding

    def _utf8_len(self, s: str) -> int:
        return len(str(s).encode("utf-8", errors="replace"))

    def _truncate_by_bytes(self, text: str, max_bytes: int) -> str:
        if not isinstance(text, str):
            text = str(text)
        raw = text.encode("utf-8", errors="replace")
        if len(raw) <= int(max_bytes):
            return text

        marker = "\n...[TRUNCATED_FOR_REQUEST_SIZE]...\n"
        marker_b = marker.encode("utf-8")
        remain = max(0, int(max_bytes) - len(marker_b))
        half = max(0, remain // 2)
        head = raw[:half].decode("utf-8", errors="ignore")
        tail = raw[-half:].decode("utf-8", errors="ignore") if half > 0 else ""
        out = head + marker + tail

        # Final guard in case of multi-byte decode drift.
        while self._utf8_len(out) > int(max_bytes) and len(out) > 16:
            out = out[: int(len(out) * 0.9)]
        return out

    def _shrink_prompt_for_request_size(self, ask: str, reserve_bytes: int = 0) -> str:
        if ask is None:
            ask = ""
        if not isinstance(ask, str):
            ask = str(ask)

        max_bytes = max(1024, int(self.request_body_soft_limit_bytes) - int(max(0, reserve_bytes)))
        if self._utf8_len(ask) <= max_bytes:
            return ask

        prompt = ask
        # First try table-aware shrinking.
        for _ in range(6):
            if self._utf8_len(prompt) <= max_bytes:
                break
            if "/*" not in prompt or "*/" not in prompt:
                break
            try:
                cur_tok = max(1, int(cal_tokens(prompt)))
                target_tok = max(512, int(cur_tok * 0.7))
                new_prompt = cut_cottable_prompt(prompt, max_tok=target_tok)
                if not isinstance(new_prompt, str) or new_prompt == prompt:
                    break
                prompt = new_prompt
            except Exception:
                break

        if self._utf8_len(prompt) > max_bytes:
            prompt = self._truncate_by_bytes(prompt, max_bytes=max_bytes)
        return prompt

    def encode(self, ask, dim=None):
        try:
            return self._encode(ask, dim)
        except Exception as e:
            print(type(e).__name__)
            time.sleep(2)
            return self.encode(ask, dim)
    
    def query(self, ask, get_lower=False):
        try:
            ans = self._query(ask, get_lower=get_lower)
            return ans
        except Exception as e:
            print(type(e).__name__)
            err = str(e).lower()
            if 'maximum context length' in str(e):
                raise ValueError(f'E(GPT): Maximum context length exceeded. Please reduce the input length.')
            if 'You exceeded your current quota' in str(e):
                print('!!!!!!!!!!!!!!!! Please change the key file !!!!!!!!!!!!!!!!')
                time.sleep(60*1)
            if 'Content Exists Risk' in str(e):
                raise ValueError(f'E(GPT): Content Exists Risk. Please change the input.')
            if 'could not parse the JSON body' in str(e).lower():
                raise ValueError(f'E(GPT): Invalid JSON request body from upstream payload.')
            if 'max bytes to request body' in err:
                raise ValueError(
                    'E(GPT): Request body exceeded provider byte limit. '
                    'Prompt was too large for this endpoint.'
                )

            # time.sleep(2)
            raise RuntimeError("Model request failed") from e
    
    def query_with_json_schema(self, ask, schema_name, schema, get_lower=False):
        try:
            ans = self._query_with_json_schema(
                ask,
                schema_name,
                schema,
                post_process=False,
                get_lower=get_lower,
            )
            return ans
        except Exception as e:
            print(type(e).__name__)
            err = str(e).lower()
            if 'maximum context length' in str(e):
                raise ValueError(f'E(GPT): Maximum context length exceeded. Please reduce the input length.')
            if 'You exceeded your current quota' in str(e):
                print('!!!!!!!!!!!!!!!! Please change the key file !!!!!!!!!!!!!!!!')
                time.sleep(60*1)
            if 'Content Exists Risk' in str(e):
                raise ValueError(f'E(GPT): Content Exists Risk. Please change the input.')
            if 'could not parse the JSON body' in str(e).lower():
                raise ValueError(f'E(GPT): Invalid JSON request body from upstream payload.')
            if 'max bytes to request body' in err:
                raise ValueError(
                    'E(GPT): Request body exceeded provider byte limit. '
                    'Prompt+schema was too large for this endpoint.'
                )
            return self.query_with_json_schema(ask, schema_name, schema, get_lower)

    def _query(self, ask, post_process=False, get_lower=False):
        if ask is None:
            ask = ''
        if not isinstance(ask, str):
            ask = str(ask)
        # Guard against malformed JSON payload caused by invalid control chars.
        ask = ask.replace('\x00', ' ')
        ask = ask.encode('utf-8', errors='replace').decode('utf-8', errors='replace')
        ask = self._shrink_prompt_for_request_size(ask)

        provider = self._model_provider()
        if provider == "claude":
            ans = self._query_claude(ask)
            if post_process:
                if get_lower:
                    ans = ans.lower().strip().replace('\n', ' ').replace('  ', ' ')
                else:
                    ans = ans.strip().replace('\n', ' ').replace('  ', ' ')
            if self.record_log:
                cur_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                self.log[cur_time] = {'ask': ask, 'ans': ans}
                save_json(self.log, os.path.join(self.root_dir, 'log.json'))
            return ans

        key = self.get_key(self._provider_key_file(provider))
        if self.print_key:
            print(f'cur_key: {key}')
        os.environ["OPENAI_API_KEY"] = key
        base_url = self._provider_base_url(provider)
        if base_url is not None:
            os.environ["OPENAI_BASE_URL"] = base_url
        else:
            os.environ.pop("OPENAI_BASE_URL", None)
        self._ensure_openai_client(provider, key)

        model_lower = str(self.model).lower()
        use_responses_api = ("gpt-5" in model_lower) or ("codex" in model_lower)

        if use_responses_api:
            request_kwargs = {
                "model": self.model,
                "input": ask,
                "max_output_tokens": MAX_OUTPUT_LIMIT,
            }
            try:
                response = self.client.responses.create(**request_kwargs)
            except Exception as e:
                msg = str(e).lower()
                if "unsupported parameter" in msg and "max_output_tokens" in msg:
                    fallback_kwargs = dict(request_kwargs)
                    fallback_kwargs.pop("max_output_tokens", None)
                    response = self.client.responses.create(**fallback_kwargs)
                else:
                    raise
            self.usage['num_calls'] += 1
            if hasattr(response, 'usage') and response.usage:
                self.usage['prompt_tokens'] += getattr(response.usage, 'input_tokens', 0) or 0
                self.usage['completion_tokens'] += getattr(response.usage, 'output_tokens', 0) or 0
                self.usage['total_tokens'] += getattr(response.usage, 'total_tokens', 0) or 0
            ans = getattr(response, "output_text", None)
            if ans is None:
                ans = ""
                output = getattr(response, "output", None) or []
                for item in output:
                    for content in getattr(item, "content", []) or []:
                        txt = getattr(content, "text", None)
                        if txt:
                            ans += txt
            if ans is None:
                ans = ""
        else:
            request_kwargs = {
                "model": self.model,
                "messages": [{"role": "user", "content": ask}],
                "max_completion_tokens": MAX_OUTPUT_LIMIT,
            }
            if self.temp != -1:
                request_kwargs["temperature"] = self.temp
            try:
                completion = self.client.chat.completions.create(**request_kwargs)
            except Exception as e:
                msg = str(e).lower()
                if "unsupported value" in msg and "temperature" in msg:
                    retry_kwargs = dict(request_kwargs)
                    retry_kwargs.pop("temperature", None)
                    completion = self.client.chat.completions.create(**retry_kwargs)
                elif (
                    ("unexpected keyword argument" in msg and "max_completion_tokens" in msg)
                    or ("max_completion_tokens" in msg and "unsupported parameter" in msg)
                ):
                    fallback_kwargs = dict(request_kwargs)
                    fallback_kwargs.pop("max_completion_tokens", None)
                    fallback_kwargs["max_tokens"] = MAX_OUTPUT_LIMIT
                    completion = self.client.chat.completions.create(**fallback_kwargs)
                else:
                    raise
            self.usage['num_calls'] += 1
            if hasattr(completion, 'usage') and completion.usage:
                self.usage['prompt_tokens'] += completion.usage.prompt_tokens
                self.usage['completion_tokens'] += completion.usage.completion_tokens
                self.usage['total_tokens'] += completion.usage.total_tokens
            ans = completion.choices[0].message.content
        
        if post_process:
            if get_lower:
                ans = ans.lower().strip().replace('\n', ' ').replace('  ', ' ')
            else:
                ans = ans.strip().replace('\n', ' ').replace('  ', ' ')
        if self.record_log:
            cur_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            self.log[cur_time] = {'ask': ask, 'ans': ans}
            save_json(self.log, os.path.join(self.root_dir, 'log.json'))
        return ans

    def _query_with_json_schema(self, ask, schema_name, schema, post_process=False, get_lower=False):
        if ask is None:
            ask = ''
        if not isinstance(ask, str):
            ask = str(ask)
        ask = ask.replace('\x00', ' ')
        ask = ask.encode('utf-8', errors='replace').decode('utf-8', errors='replace')
        schema_bytes = self._utf8_len(json.dumps(schema, ensure_ascii=False))
        ask = self._shrink_prompt_for_request_size(ask, reserve_bytes=schema_bytes + 12_000)

        provider = self._model_provider()
        if provider == "claude":
            # Native Anthropic route: enforce schema via instruction text.
            schema_text = json.dumps(schema, ensure_ascii=False)
            schema_prompt = (
                ask
                + "\n\nReturn ONLY a JSON object that strictly follows the schema below.\n"
                + f"Schema Name: {schema_name}\n"
                + f"Schema: {schema_text}\n"
                + "Do not include markdown fences or additional text."
            )
            ans = self._query_claude(schema_prompt)
            if post_process:
                if get_lower:
                    ans = ans.lower().strip().replace('\n', ' ').replace('  ', ' ')
                else:
                    ans = ans.strip().replace('\n', ' ').replace('  ', ' ')
            if self.record_log:
                cur_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                self.log[cur_time] = {'ask': ask, 'ans': ans, 'schema_name': schema_name, 'schema': json.dumps(schema, ensure_ascii=False)}
                save_json(self.log, os.path.join(self.root_dir, 'log.json'))
            return ans

        key = self.get_key(self._provider_key_file(provider))
        if self.print_key:
            print(f'cur_key: {key}')
        os.environ["OPENAI_API_KEY"] = key
        base_url = self._provider_base_url(provider)
        if base_url is not None:
            os.environ["OPENAI_BASE_URL"] = base_url
        else:
            os.environ.pop("OPENAI_BASE_URL", None)
        self._ensure_openai_client(provider, key)

        model_lower = str(self.model).lower()
        use_responses_api = ("gpt-5" in model_lower) or ("codex" in model_lower)

        if use_responses_api:
            request_kwargs = {
                "model": self.model,
                "input": ask,
                "max_output_tokens": MAX_OUTPUT_LIMIT,
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": schema_name,
                        "schema": schema,
                        "strict": True,
                    }
                },
            }
            try:
                response = self.client.responses.create(**request_kwargs)
            except Exception as e:
                msg = str(e).lower()
                if "unsupported parameter" in msg and "max_output_tokens" in msg:
                    fallback_kwargs = dict(request_kwargs)
                    fallback_kwargs.pop("max_output_tokens", None)
                    response = self.client.responses.create(**fallback_kwargs)
                elif "json_schema" in msg or "unsupported parameter" in msg:
                    fallback_kwargs = dict(request_kwargs)
                    fallback_kwargs.pop("text", None)
                    response = self.client.responses.create(**fallback_kwargs)
                else:
                    raise
            self.usage['num_calls'] += 1
            if hasattr(response, 'usage') and response.usage:
                self.usage['prompt_tokens'] += getattr(response.usage, 'input_tokens', 0) or 0
                self.usage['completion_tokens'] += getattr(response.usage, 'output_tokens', 0) or 0
                self.usage['total_tokens'] += getattr(response.usage, 'total_tokens', 0) or 0
            ans = getattr(response, "output_text", None)
            if ans is None:
                ans = ""
                output = getattr(response, "output", None) or []
                for item in output:
                    for content in getattr(item, "content", []) or []:
                        txt = getattr(content, "text", None)
                        if txt:
                            ans += txt
            if ans is None:
                ans = ""
        else:
            request_kwargs = {
                "model": self.model,
                "messages": [{"role": "user", "content": ask}],
                "max_completion_tokens": MAX_OUTPUT_LIMIT,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "schema": schema,
                        "strict": True,
                    }
                },
            }
            if self.temp != -1:
                request_kwargs["temperature"] = self.temp
            try:
                completion = self.client.chat.completions.create(**request_kwargs)
            except Exception as e:
                msg = str(e).lower()
                if "unsupported value" in msg and "temperature" in msg:
                    retry_kwargs = dict(request_kwargs)
                    retry_kwargs.pop("temperature", None)
                    completion = self.client.chat.completions.create(**retry_kwargs)
                elif (
                    ("unexpected keyword argument" in msg and "max_completion_tokens" in msg)
                    or ("max_completion_tokens" in msg and "unsupported parameter" in msg)
                ):
                    fallback_kwargs = dict(request_kwargs)
                    fallback_kwargs.pop("max_completion_tokens", None)
                    fallback_kwargs["max_tokens"] = MAX_OUTPUT_LIMIT
                    completion = self.client.chat.completions.create(**fallback_kwargs)
                elif "response_format" in msg or "json_schema" in msg:
                    fallback_kwargs = dict(request_kwargs)
                    fallback_kwargs.pop("response_format", None)
                    completion = self.client.chat.completions.create(**fallback_kwargs)
                else:
                    raise
            self.usage['num_calls'] += 1
            if hasattr(completion, 'usage') and completion.usage:
                self.usage['prompt_tokens'] += completion.usage.prompt_tokens
                self.usage['completion_tokens'] += completion.usage.completion_tokens
                self.usage['total_tokens'] += completion.usage.total_tokens
            ans = completion.choices[0].message.content
            if isinstance(ans, list):
                parts = []
                for item in ans:
                    if isinstance(item, dict):
                        t = item.get("text", "")
                        if t:
                            parts.append(t)
                ans = "\n".join(parts)

        if post_process:
            if get_lower:
                ans = ans.lower().strip().replace('\n', ' ').replace('  ', ' ')
            else:
                ans = ans.strip().replace('\n', ' ').replace('  ', ' ')
        if self.record_log:
            cur_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            self.log[cur_time] = {'ask': ask, 'ans': ans, 'schema_name': schema_name, 'schema': json.dumps(schema, ensure_ascii=False)}
            save_json(self.log, os.path.join(self.root_dir, 'log.json'))
        return ans
    

gpt = GPTPOOL(key_file=KEY_FILE)
