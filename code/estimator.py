"""Estimate implementation quality and API cost from operator profiling records."""
import json
import math
from pathlib import Path
from typing import Any, Dict, List

from global_values import (
    CODEGEN_SELF_CORRECTION_MAX_ATTEMPTS,
    DIRECT_CRITIC_REFINE_MAX_CALLS,
    MAX_ERR_RAISE_CNT,
)

DIRECT_IMPL_IDS = {
    "direct_reasoning",
    "direct_critic_refine",
}

# Pricing in USD per 1M tokens.
# Keep this file-local so profiling can be reproduced without touching runtime defaults.
MODEL_PRICING_PER_1M = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-4.1": {"input": 2.00, "output": 8.00},
    "gpt-5-mini": {"input": 0.25, "output": 2.00},
    "gpt-5.1-codex-mini": {"input": 0.25, "output": 2.00},
    "gpt-5.1-codex": {"input": 1.25, "output": 10.00},
    "gpt-5.3-codex": {"input": 1.75, "output": 14.00},
    # Keep this alias priced to mini tier so estimator does not default to zero cost.
    "gpt-5.4-mini": {"input": 0.75, "output": 4.50},
    "gpt-5.4-nano": {"input": 0.20, "output": 1.25},
    "gpt-5.4": {"input": 2.50, "output": 15.00},
    "qwen3.6-plus": {"input": 0.50, "output": 3.00},
    "qwen3-max": {"input": 1.20, "output": 6.00},
    "qwen3-coder-flash": {"input": 0.30, "output": 1.50},
    "qwen3-coder-plus": {"input": 1.00, "output": 5.00},
    "gemini-3-flash-preview": {"input": 0.50, "output": 3.00},
    "gemini-3.1-pro-preview": {"input": 2.00, "output": 12.00},
    # Anthropic current model IDs
    "claude-haiku-4-5-20251001": {"input": 1.00, "output": 5.00},
    "claude-sonnet-4-6": {"input": 3.00, "output": 15.00}
}


def _llm_call_budget_for_impl(impl_id: str) -> int:
    impl = str(impl_id).strip().lower()
    if impl in {"direct_reasoning", "direct_codegen", "param_generation"}:
        return 1
    if impl == "direct_critic_refine":
        return int(DIRECT_CRITIC_REFINE_MAX_CALLS)
    if impl == "codegen_self_correction":
        return int(CODEGEN_SELF_CORRECTION_MAX_ATTEMPTS)
    if impl == "param_generation_self_correction":
        return int(MAX_ERR_RAISE_CNT)
    return 1


def _utility(exec_success: int, qa_success: int, beta: float) -> float:
    if exec_success == 0:
        return 0.0
    if qa_success == 0:
        return float(beta)
    return 1.0


def _percentile_95(vals: List[int]) -> int:
    if len(vals) == 0:
        return 0
    arr = sorted(vals)
    k = int(math.ceil(0.95 * len(arr))) - 1
    k = max(0, min(k, len(arr) - 1))
    return int(arr[k])


def aggregate(records: List[Dict[str, Any]], alpha: float, lambda_pair=None):
    # context-wise relative score s_gamma
    by_context = {}
    for r in records:
        cid = r["context_id"]
        if cid not in by_context:
            by_context[cid] = []
        by_context[cid].append(r)

    for cid, recs in by_context.items():
        for r in recs:
            others = [x for x in recs if x["candidate_id"] != r["candidate_id"]]
            if len(others) == 0:
                s = 1.0
            else:
                win = 0
                for o in others:
                    if r["utility"] > o["utility"]:
                        win += 1
                    elif r["utility"] == o["utility"]:
                        # Bundled profiles use the earlier full-credit tie rule.
                        win += float(r["utility"]) if lambda_pair is None else 1.0
                s = float(win) / float(len(others))
            r["s_gamma"] = s

    # Smoothed quality per operator, implementation, and model
    pair_bucket = {}
    global_bucket = {}
    for r in records:
        key = (r["op_type"], r["impl_id"], r["model"])
        pair_bucket.setdefault(key, []).append(r["s_gamma"])
        global_bucket.setdefault(key[1:], []).append(r["s_gamma"])


    quality = {}
    for key, arr in pair_bucket.items():
        op_type, impl_id, model = key
        q = (sum(arr) + alpha) / (len(arr) + 2.0 * alpha)
        quality[f"{op_type}|{impl_id}|{model}"] = {
            "op_type": op_type,
            "impl_id": impl_id,
            "model": model,
            "n_contexts": len(arr),
            "Q": q,
        }

        if lambda_pair is not None:
            # Reconstruct the per-implementation pooling used by the shipped profiles.
            values = global_bucket[(impl_id, model)]
            pooled = (sum(values) + alpha) / (len(values) + 2.0 * alpha)
            quality[f"{op_type}|{impl_id}|{model}"].update({
                "Q_pair": q, "Q_global": pooled, "lambda": lambda_pair,
                "Q": lambda_pair * q + (1.0 - lambda_pair) * pooled,
            })

    # Cost stats
    cost_bucket = {}
    for r in records:
        key = (r["op_type"], r["impl_id"], r["model"])
        cost_bucket.setdefault(key, []).append(r)

    costs = {}
    for key, recs in cost_bucket.items():
        op_type, impl_id, model = key
        succ_recs = [r for r in recs if int(r.get("exec_success", 0)) == 1 and int(max(0, r.get("llm_calls", 0))) > 0]
        prompt_tokens_total = 0
        completion_tokens_total = 0
        call_samples = []
        tout_samples = []
        tin_samples = []
        t_data_samples = []
        t_template_samples = []
        rho_out_per_data_samples = []
        for r in succ_recs:
            tok = r.get("token_cost", {})
            p = int(tok.get("prompt_tokens", 0))
            c = int(tok.get("completion_tokens", 0))
            n = int(max(0, r.get("llm_calls", 0)))
            t_data = max(0.0, float(r.get("t_data_tokens", 0.0)))

            prompt_tokens_total += p
            completion_tokens_total += c
            call_samples.append(n)
            if n > 0:
                tin_per_call = float(p) / float(n)
                tout_per_call = float(c) / float(n)
                tin_samples.append(tin_per_call)
                tout_samples.append(tout_per_call)
                t_data_samples.append(t_data)
                t_template_samples.append(max(0.0, tin_per_call - t_data))
                if str(impl_id) in DIRECT_IMPL_IDS and t_data > 0:
                    rho_out_per_data_samples.append(tout_per_call / t_data)

        total_calls = sum(call_samples)
        if total_calls > 0:
            tin_bar = float(sum(tin_samples)) / float(len(tin_samples)) if len(tin_samples) > 0 else 0.0
            tout_hat = (sum(tout_samples) / float(len(tout_samples))) if len(tout_samples) > 0 else 0.0
            e_calls = float(sum(call_samples)) / float(len(call_samples))
            k_i_p95 = max(1, _percentile_95(call_samples))
        else:
            tin_bar = 0.0
            tout_hat = 0.0
            e_calls = 0.0
            k_i_p95 = 0

        price = MODEL_PRICING_PER_1M.get(model, {"input": 0.0, "output": 0.0})
        lam_in = float(price["input"]) / 1_000_000.0
        lam_out = float(price["output"]) / 1_000_000.0
        t_data_bar = (sum(t_data_samples) / float(len(t_data_samples))) if len(t_data_samples) > 0 else 0.0
        t_template_bar = (
            sum(t_template_samples) / float(len(t_template_samples))
            if len(t_template_samples) > 0
            else 0.0
        )
        direct_output_from_data = str(impl_id) in DIRECT_IMPL_IDS
        rho_out_per_data_token_mean = (
            sum(rho_out_per_data_samples) / float(len(rho_out_per_data_samples))
            if len(rho_out_per_data_samples) > 0
            else 0.0
        )
        t_out_off = tout_hat
        t_out_for_cost = rho_out_per_data_token_mean * t_data_bar if direct_output_from_data else t_out_off
        k_i_budget = int(_llm_call_budget_for_impl(impl_id))
        expected_cost = e_calls * (lam_in * (t_template_bar + t_data_bar) + lam_out * t_out_for_cost)
        upper_bound_cost = float(k_i_budget) * (lam_in * (t_template_bar + t_data_bar) + lam_out * t_out_for_cost)

        costs[f"{op_type}|{impl_id}|{model}"] = {
            "op_type": op_type,
            "impl_id": impl_id,
            "model": model,
            "n_records_all": len(recs),
            "n_records_success_for_cost": len(succ_recs),
            "avg_calls": e_calls,
            "K_i_p95": k_i_p95,
            "K_i_budget": k_i_budget,
            "direct_output_from_data": bool(direct_output_from_data),
            "t_in_bar": tin_bar,
            "t_template_bar": t_template_bar,
            "t_data_bar": t_data_bar,
            "t_out_hat": tout_hat,
            "t_out_off": t_out_off,
            "rho_out_per_data_token_mean": rho_out_per_data_token_mean,
            "prompt_tokens_total": int(prompt_tokens_total),
            "completion_tokens_total": int(completion_tokens_total),
            "total_calls_observed": int(total_calls),
            "expected_cost_usd": expected_cost,
            "upper_bound_cost_usd": upper_bound_cost,
        }

    return quality, costs, records


def rebuild(source, destination):
    payload = json.loads(source.read_bytes())
    meta = payload["meta"]
    records = payload["raw_records"]
    if "beta" in meta:
        for row in records:
            row["utility"] = _utility(row["exec_success"], row["qa_success"], meta["beta"])
    if "alpha" in meta:
        quality, costs, records = aggregate(records, meta["alpha"], meta.get("lambda_pair"))
    else:
        # Bundled profiles store utilities and the mixing weight but omit smoothing metadata.
        saved = payload["quality_estimates"]
        weight, = {entry["lambda"] for entry in saved.values()}
        quality, costs, records = aggregate(records, alpha=1.0, lambda_pair=weight)
        if quality != saved or costs != payload["cost_estimates"]:
            raise ValueError(f"Cannot reproduce bundled profile: {source}")
    output = dict(meta=meta, quality_estimates=quality, cost_estimates=costs, raw_records=records)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"Rebuilt {destination} from {len(records)} records")


if __name__ == "__main__":
    code = Path(__file__).resolve().parent
    for filename in ("operator_estimator.json", "operator_estimator_bird.json"):
        rebuild(code / filename, code.parent / "result" / "estimators" / "rebuilt" / filename)
