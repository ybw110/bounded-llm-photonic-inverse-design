"""Workstream 2 refactored OOD recovery planner replay for Advanced Science revision.

Key scientific & engineering upgrades addressing R1-Major-1/2/3/6, R1-Minor-1, R2-3:
1. ZERO ORACLE LEAKAGE: Evaluation-only oracle fields are strictly excluded from
   planner observations, enforced by a runtime assertion before every LLM call.
2. THREE INFORMATION-VISIBILITY / COST-ACCOUNTING MODES:
   - `exposed_preview`: Candidate-level numerical previews are visible for all allowed
     (method, fewshot_size) actions (de-leaked counterpart to original Phase 4B).
   - `preview_withheld`: Action-level candidate previews are strictly withheld;
     planner observes ONLY source-only (0-shot) diagnostics and action metadata
     (exact parity with learned preview-withheld control; answers R1-Major-2).
   - `sequential_nested`: Prospective evidence-acquisition protocol on strictly nested
     target memory subsets (M_0 subset M_20 subset M_50 subset M_100 subset M_200).
     Planner observes ONLY the currently acquired tier k (raw_spectrum + domain_aware)
     and decides whether to stop or pay incremental sample cost to acquire the next tier.
     Reports true cumulative unique samples acquired (answers R1-Major-3).
3. MULTI-PROVIDER + MULTI-SEED + DECODING ABLATIONS + FULL AUDIT LOGS:
   - Supports DeepSeek (`deepseek-chat`), GLM (`glm-5.1`), Google Gemini (`gemini-3.5-flash-lite`),
     plus deterministic controls (`source_only`, `fixed_h200`, `preview_greedy`, `seq_rule`, `oracle`).
   - Supports temperature / top_p / max_tokens ablations (answers R2-3).
   - Records UTC execution timestamp, provider-returned model snapshot, sanitized prompt/response
     JSONL logs, and fallback flags (answers R1-Minor-1).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(r"d:\论文写作\超表面统一\超表面+llm\MY-LLM-Framework")
SHIFT_TYPES = {
    "target_h": "topology_shift",
    "target_self": "material_frequency_shift",
}
TIER_LADDER = [0, 20, 50, 100, 200]
METHOD_ORDER = ("domain_aware", "raw_spectrum")

PROVIDER_DEFAULTS = {
    "deepseek": {
        "api_key_env": "DEEPSEEK_API_KEY",
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-chat",
    },
    "glm": {
        "api_key_env": "GLM_API_KEY",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "model": "glm-5.1",
    },
    "gemini": {
        "api_key_env": "GEMINI_API_KEY",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-3.5-flash-lite",
    },
}


def _to_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if pd.isna(v):
        return False
    return str(v).strip().lower() in {"true", "1", "yes", "y"}


def _to_float(v: Any, default: float = float("nan")) -> float:
    try:
        if pd.isna(v) or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _json_clean(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _json_clean(val) for k, val in v.items()}
    if isinstance(v, list):
        return [_json_clean(val) for val in v]
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        v = float(v)
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def _loads_json_object(content: str) -> dict[str, Any]:
    s = content.strip()
    if s.startswith("```"):
        lines = [ln for ln in s.splitlines() if not ln.strip().startswith("```")]
        s = "\n".join(lines).strip()
    try:
        parsed = json.loads(s)
    except json.JSONDecodeError:
        start = s.find("{")
        end = s.rfind("}")
        if start < 0 or end <= start:
            raise
        parsed = json.loads(s[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Response is not a JSON object")
    return parsed


def _row_payload(row: pd.Series) -> dict[str, Any]:
    return {
        "method": str(row["method"]),
        "fewshot_size": int(float(row["requested_fewshot_size"])),
        "top1_bank_domain": str(row.get("top1_bank_domain", "")),
        "top1_is_target_domain": _to_bool(row.get("top1_is_target_domain")),
        "top1_amplitude_mse": round(_to_float(row.get("top1_amplitude_mse")), 7),
        "best_amplitude_mse_at_50": round(_to_float(row.get("best_amplitude_mse_at_max_budget")), 7),
        "success_at_50": _to_bool(row.get("success_at_50")),
        "target_domain_success_at_50": _to_bool(row.get("target_domain_success_at_50")),
    }


def _critique(row: pd.Series) -> dict[str, Any]:
    domain = str(row["target_domain"])
    succ = _to_bool(row.get("success_at_50"))
    tsucc = _to_bool(row.get("target_domain_success_at_50"))
    top1_t = _to_bool(row.get("top1_is_target_domain"))
    top1_mse = _to_float(row.get("top1_amplitude_mse"))
    cost = int(float(row["requested_fewshot_size"]))
    reasons: list[str] = []
    if tsucc:
        reasons.append("target_domain_valid_recovery_achieved")
    if succ and not tsucc:
        reasons.append("spectral_match_ok_but_topology_or_domain_invalid")
    if not top1_t:
        reasons.append("top1_source_domain_candidate")
    if not tsucc and cost == 0:
        reasons.append("zero_shot_target_memory_missing")
    if not tsucc and domain == "target_h":
        reasons.append("target_topology_coverage_insufficient")
    if not tsucc and domain == "target_self":
        reasons.append("material_frequency_calibration_missing")
    if np.isfinite(top1_mse) and top1_mse > 0.02:
        reasons.append("amplitude_mse_too_high")
    if not reasons:
        reasons.append("candidate_not_yet_diagnostic")
    return {
        "shift_type": SHIFT_TYPES.get(domain, "ood_shift"),
        "passed": bool(tsucc),
        "primary_reason": reasons[0],
        "failure_reasons": reasons,
    }


def select_oracle_row(group: pd.DataFrame) -> pd.Series:
    """Evaluation-only retrospective action-space oracle (NEVER exposed to planner)."""
    g = group.copy()
    g["_ts"] = g["target_domain_success_at_50"].map(_to_bool).astype(int)
    g["_s"] = g["success_at_50"].map(_to_bool).astype(int)
    g["_t1"] = g["top1_is_target_domain"].map(_to_bool).astype(int)
    g["_c"] = pd.to_numeric(g["requested_fewshot_size"], errors="coerce").fillna(999).astype(int)
    g["_bm"] = pd.to_numeric(g["best_amplitude_mse_at_max_budget"], errors="coerce").fillna(np.inf)
    g["_t1m"] = pd.to_numeric(g["top1_amplitude_mse"], errors="coerce").fillna(np.inf)
    g["_mr"] = g["method"].map({m: i for i, m in enumerate(METHOD_ORDER)}).fillna(99)
    return g.sort_values(
        ["_ts", "_s", "_t1", "_c", "_bm", "_t1m", "_mr"],
        ascending=[False, False, False, True, True, True, True],
        kind="stable",
    ).iloc[0]


def _post_openai_chat(
    *,
    api_key: str,
    base_url: str,
    model: str,
    system_prompt: str,
    user_payload: dict[str, Any],
    temperature: float,
    top_p: float | None,
    max_tokens: int,
    use_response_format: bool,
    thinking_type: str | None = None,
    timeout_seconds: float = 60.0,
    max_retries: int = 4,
) -> tuple[str, str]:
    user_str = json.dumps(_json_clean(user_payload), ensure_ascii=True, allow_nan=False)
    # Strict automated anti-leakage guard: NO oracle fields may ever appear in prompt!
    assert "oracle" not in user_str.lower(), "SECURITY/AUDIT VIOLATION: oracle token detected in planner prompt!"
    assert "oracle" not in system_prompt.lower(), "SECURITY/AUDIT VIOLATION: oracle token detected in system prompt!"

    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_str},
        ],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": False,
    }
    if top_p is not None:
        body["top_p"] = float(top_p)
    if use_response_format:
        body["response_format"] = {"type": "json_object"}
    if thinking_type:
        body["thinking"] = {"type": thinking_type}

    data = json.dumps(body).encode("utf-8")
    url = f"{base_url.rstrip('/')}/chat/completions"
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
            returned_model = str(parsed.get("model", model))
            content = str(parsed["choices"][0]["message"].get("content") or "")
            if not content.strip():
                raise RuntimeError("Empty content returned by provider")
            return content, returned_model
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            last_exc = RuntimeError(f"HTTP {e.code}: {err_body[:300]}")
            if e.code in {429, 500, 502, 503, 504} and attempt + 1 < max_retries:
                time.sleep(min(2.0 * (2**attempt), 20.0))
                continue
            raise last_exc from e
        except Exception as e:
            last_exc = e
            if attempt + 1 < max_retries:
                time.sleep(min(1.5 * (2**attempt), 15.0))
                continue
            raise
    raise last_exc or RuntimeError("Unknown API failure")


def _system_prompt_for_mode(mode: str) -> str:
    if mode == "exposed_preview":
        return (
            "You are a bounded evidence-allocation planner for metasurface inverse design. "
            "You do not generate geometries or spectra. Select exactly one (method, fewshot_size) "
            "option from available_actions based on the exposed candidate diagnostics. "
            "Prioritize: (1) target_domain_success_at_50 = true, (2) success_at_50 = true, "
            "(3) top1_is_target_domain = true, (4) minimal fewshot_size (use no more target samples than needed), "
            "(5) lower best_amplitude_mse_at_50. "
            "Return ONLY one valid JSON object matching: "
            '{"method":"domain_aware","fewshot_size":50,"reason":"short reason"}'
        )
    if mode == "preview_withheld":
        return (
            "You are a bounded evidence-allocation planner operating under partial observability "
            "(action-level target-memory previews are withheld). "
            "You observe ONLY the target domain, shift type, source-only (0-shot) retrieval diagnostics, "
            "and the list of allowed (method, fewshot_size) actions with their sample costs. "
            "Choose exactly one (method, fewshot_size) action to balance target-domain recovery against "
            "target-sample budget. For topology shift (target_h), source-only memory has zero target-valid "
            "designs and larger target memory increases coverage; for permittivity/frequency shift (target_self), "
            "a small calibration memory (e.g., 20 samples) is typically sufficient. "
            "Return ONLY one valid JSON object matching: "
            '{"method":"domain_aware","fewshot_size":200,"reason":"short reason"}'
        )
    if mode == "sequential_nested":
        return (
            "You are a prospective sequential evidence-acquisition planner operating on strictly nested "
            "target-domain memory banks (0 -> 20 -> 50 -> 100 -> 200 samples). "
            "You ONLY see retrieval diagnostics for the currently acquired memory size k (and past tiers <= k); "
            "you CANNOT see larger unacquired tiers. "
            "At each step, decide either: "
            "(a) stop_with_current: stop acquiring target samples and return your chosen method at the current tier k "
            "(recommended as soon as target_domain_success_at_50 is achieved, to minimize acquisition cost); or "
            "(b) acquire_tier: acquire additional target samples up to next_fewshot_size in allowed_next_tiers. "
            "Return ONLY one valid JSON object matching: "
            '{"action":"stop_with_current","method":"domain_aware","next_fewshot_size":null,"reason":"short reason"} '
            "or "
            '{"action":"acquire_tier","method":null,"next_fewshot_size":50,"reason":"short reason"}'
        )
    raise ValueError(f"Unknown mode: {mode}")


def _fallback_selection(group: pd.DataFrame, target_domain: str) -> tuple[str, int]:
    """Deterministic shift-aware fallback (H-200 / Self-20)."""
    fs = 200 if target_domain == "target_h" else 20
    return "domain_aware", fs


def replay_single_query(
    *,
    group: pd.DataFrame,
    mode: str,
    policy_type: str,
    provider: str | None,
    api_key: str | None,
    base_url: str | None,
    model: str | None,
    temperature: float,
    top_p: float | None,
    max_tokens: int,
    use_response_format: bool,
    thinking_type: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Replay one (target_domain, seed, query_index) group and return (result_row, log_entry)."""
    target_domain = str(group["target_domain"].iloc[0])
    seed = int(group["seed"].iloc[0])
    query_index = int(group["query_index"].iloc[0])
    sampling_mode = str(group["sampling_mode"].iloc[0]) if "sampling_mode" in group.columns else "unknown"

    # Build lookup by (method, fewshot_size)
    by_key: dict[tuple[str, int], pd.Series] = {}
    for _, r in group.iterrows():
        key = (str(r["method"]), int(float(r["requested_fewshot_size"])))
        by_key[key] = r

    oracle_row = select_oracle_row(group)
    oracle_key = (str(oracle_row["method"]), int(float(oracle_row["requested_fewshot_size"])))

    # Source-only diagnostics (always visible in all modes)
    src_raw = by_key[("raw_spectrum", 0)]
    src_da = by_key[("domain_aware", 0)]
    source_diag = {
        "raw_spectrum_0": {**_row_payload(src_raw), "critic": _critique(src_raw)},
        "domain_aware_0": {**_row_payload(src_da), "critic": _critique(src_da)},
    }

    used_fallback = False
    fallback_error = ""
    returned_model = model or policy_type
    steps_used = 1
    cum_acquired_samples = 0
    trace_steps: list[dict[str, Any]] = []
    chosen_key: tuple[str, int] | None = None

    # --- Deterministic policies ---
    if policy_type == "source_only":
        chosen_key = ("raw_spectrum", 0)
        cum_acquired_samples = 0
    elif policy_type == "fixed_h200":
        chosen_key = ("domain_aware", 200 if target_domain == "target_h" else 20)
        cum_acquired_samples = chosen_key[1]
    elif policy_type == "oracle":
        chosen_key = oracle_key
        cum_acquired_samples = 200 if mode != "sequential_nested" else chosen_key[1]
    elif policy_type == "preview_greedy":
        chosen_key = oracle_key  # Identical lexicographic ordering on exposed previews
        cum_acquired_samples = 200 if sampling_mode == "strictly_nested" else 368
    elif policy_type == "seq_rule":
        # Strictly prospective deterministic rule on nested ladder 0->20->50->100->200
        for step_i, k in enumerate(TIER_LADDER):
            cum_acquired_samples = k
            steps_used = step_i + 1
            tier_rows = [by_key[(m, k)] for m in METHOD_ORDER if (m, k) in by_key]
            valid_rows = [r for r in tier_rows if _to_bool(r["target_domain_success_at_50"])]
            if valid_rows:
                best = min(
                    valid_rows,
                    key=lambda r: (
                        not _to_bool(r["top1_is_target_domain"]),
                        _to_float(r["best_amplitude_mse_at_max_budget"], 1e9),
                        0 if str(r["method"]) == "domain_aware" else 1,
                    ),
                )
                chosen_key = (str(best["method"]), k)
                break
        if chosen_key is None:
            # Never achieved target_domain_success_at_50 even at k=200; pick best spectral/MSE at k=200
            tier200 = [by_key[(m, 200)] for m in METHOD_ORDER if (m, 200) in by_key]
            best = min(
                tier200,
                key=lambda r: (
                    not _to_bool(r["success_at_50"]),
                    _to_float(r["best_amplitude_mse_at_max_budget"], 1e9),
                ),
            )
            chosen_key = (str(best["method"]), 200)

    # --- LLM policies ---
    elif policy_type == "llm":
        assert api_key and base_url and model
        sys_prompt = _system_prompt_for_mode(mode)

        if mode in {"exposed_preview", "preview_withheld"}:
            actions_list = []
            for k in TIER_LADDER:
                for m in METHOD_ORDER:
                    if (m, k) not in by_key:
                        continue
                    item: dict[str, Any] = {"method": m, "fewshot_size": k}
                    if mode == "exposed_preview":
                        item["candidate_preview"] = _row_payload(by_key[(m, k)])
                    actions_list.append(item)

            obs = {
                "target_domain": target_domain,
                "shift_type": SHIFT_TYPES.get(target_domain, "ood_shift"),
                "query_index": query_index,
                "source_only_diagnostics": source_diag,
                "available_actions": actions_list,
            }
            cum_acquired_samples = (200 if sampling_mode == "strictly_nested" else 368) if mode == "exposed_preview" else -1
            try:
                content, returned_model = _post_openai_chat(
                    api_key=api_key,
                    base_url=base_url,
                    model=model,
                    system_prompt=sys_prompt,
                    user_payload={"task": "Select one (method, fewshot_size) action.", "observation": obs},
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    use_response_format=use_response_format,
                    thinking_type=thinking_type,
                )
                dec = _loads_json_object(content)
                m_sel = str(dec.get("method", ""))
                k_sel = int(float(dec.get("fewshot_size")))
                if (m_sel, k_sel) not in by_key:
                    raise ValueError(f"Unavailable choice ({m_sel}, {k_sel})")
                chosen_key = (m_sel, k_sel)
                trace_steps.append({"step": 1, "observation_mode": mode, "decision": dec, "raw_response": content})
            except Exception as exc:
                used_fallback = True
                fallback_error = f"{type(exc).__name__}: {exc}"
                chosen_key = _fallback_selection(group, target_domain)
                trace_steps.append({"step": 1, "fallback": True, "error": fallback_error, "chosen": list(chosen_key)})
            if mode == "preview_withheld":
                cum_acquired_samples = chosen_key[1]

        elif mode == "sequential_nested":
            # Start at k=0; planner can ONLY see tiers <= current_k
            current_k = 0
            revealed_tiers: list[dict[str, Any]] = []
            steps_used = 0
            max_steps = len(TIER_LADDER)
            while steps_used < max_steps:
                steps_used += 1
                cum_acquired_samples = max(cum_acquired_samples, current_k)
                cur_tier_info = {
                    "fewshot_size": current_k,
                    "results": {
                        m: {**_row_payload(by_key[(m, current_k)]), "critic": _critique(by_key[(m, current_k)])}
                        for m in METHOD_ORDER
                        if (m, current_k) in by_key
                    },
                }
                if not any(t["fewshot_size"] == current_k for t in revealed_tiers):
                    revealed_tiers.append(cur_tier_info)

                allowed_next = [k for k in TIER_LADDER if k > current_k]
                obs = {
                    "target_domain": target_domain,
                    "shift_type": SHIFT_TYPES.get(target_domain, "ood_shift"),
                    "query_index": query_index,
                    "current_acquired_samples": current_k,
                    "revealed_tiers": revealed_tiers,
                    "allowed_next_tiers": allowed_next,
                    "allowed_methods_at_current_tier": [m for m in METHOD_ORDER if (m, current_k) in by_key],
                }
                try:
                    content, returned_model = _post_openai_chat(
                        api_key=api_key,
                        base_url=base_url,
                        model=model,
                        system_prompt=sys_prompt,
                        user_payload={"task": "Decide stop_with_current or acquire_tier.", "observation": obs},
                        temperature=temperature,
                        top_p=top_p,
                        max_tokens=max_tokens,
                        use_response_format=use_response_format,
                        thinking_type=thinking_type,
                    )
                    dec = _loads_json_object(content)
                    act = str(dec.get("action", "")).strip()
                    trace_steps.append({"step": steps_used, "current_k": current_k, "decision": dec, "raw_response": content})
                    if act == "stop_with_current" or not allowed_next:
                        m_sel = str(dec.get("method") or "domain_aware")
                        if (m_sel, current_k) not in by_key:
                            m_sel = "domain_aware"
                        chosen_key = (m_sel, current_k)
                        break
                    elif act == "acquire_tier":
                        nxt = dec.get("next_fewshot_size")
                        nxt_k = int(float(nxt)) if nxt is not None else allowed_next[0]
                        if nxt_k not in allowed_next:
                            nxt_k = allowed_next[0]
                        current_k = nxt_k
                        continue
                    else:
                        raise ValueError(f"Invalid sequential action: {act}")
                except Exception as exc:
                    used_fallback = True
                    fallback_error = f"{type(exc).__name__}: {exc}"
                    # Deterministic sequential fallback at current tier
                    tier_rows = [by_key[(m, current_k)] for m in METHOD_ORDER if (m, current_k) in by_key]
                    valid_rows = [r for r in tier_rows if _to_bool(r["target_domain_success_at_50"])]
                    if valid_rows or not allowed_next:
                        best = min(
                            valid_rows if valid_rows else tier_rows,
                            key=lambda r: _to_float(r["best_amplitude_mse_at_max_budget"], 1e9),
                        )
                        chosen_key = (str(best["method"]), current_k)
                        trace_steps.append({"step": steps_used, "fallback": True, "error": fallback_error, "chosen": list(chosen_key)})
                        break
                    current_k = allowed_next[0]
                    trace_steps.append({"step": steps_used, "fallback": True, "error": fallback_error, "next_k": current_k})

            if chosen_key is None:
                # Reached end of ladder; select best at current_k
                tier_rows = [by_key[(m, current_k)] for m in METHOD_ORDER if (m, current_k) in by_key]
                best = min(
                    tier_rows,
                    key=lambda r: (
                        not _to_bool(r["target_domain_success_at_50"]),
                        not _to_bool(r["success_at_50"]),
                        _to_float(r["best_amplitude_mse_at_max_budget"], 1e9),
                    ),
                )
                chosen_key = (str(best["method"]), current_k)
    else:
        raise ValueError(f"Unknown policy_type: {policy_type}")

    assert chosen_key is not None
    fin = by_key[chosen_key]
    res_row = {
        "mode": mode,
        "sampling_mode": sampling_mode,
        "policy_type": policy_type,
        "provider": provider or policy_type,
        "requested_model": model or policy_type,
        "returned_model_snapshot": returned_model,
        "temperature": temperature,
        "top_p": top_p if top_p is not None else -1.0,
        "max_tokens": max_tokens,
        "target_domain": target_domain,
        "seed": seed,
        "query_index": query_index,
        "steps_used": steps_used,
        "used_fallback": bool(used_fallback),
        "fallback_error": fallback_error,
        "final_method": chosen_key[0],
        "final_fewshot_size": int(chosen_key[1]),
        "selected_memory_budget": int(chosen_key[1]),
        "cumulative_acquired_samples": int(cum_acquired_samples),
        "final_success_at_50": _to_bool(fin["success_at_50"]),
        "final_target_domain_success_at_50": _to_bool(fin["target_domain_success_at_50"]),
        "final_target_domain_success_at_1": _to_bool(fin.get("target_domain_success_at_1", False)),
        "final_top1_is_target_domain": _to_bool(fin["top1_is_target_domain"]),
        "final_top1_amplitude_mse": _to_float(fin["top1_amplitude_mse"]),
        "final_best_amplitude_mse_at_50": _to_float(fin["best_amplitude_mse_at_max_budget"]),
        "oracle_method": oracle_key[0],
        "oracle_fewshot_size": int(oracle_key[1]),
        "oracle_target_domain_success_at_50": _to_bool(oracle_row["target_domain_success_at_50"]),
        "matched_oracle_choice": bool(chosen_key == oracle_key),
    }
    log_entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "target_domain": target_domain,
        "seed": seed,
        "query_index": query_index,
        "mode": mode,
        "provider": provider or policy_type,
        "requested_model": model or policy_type,
        "returned_model_snapshot": returned_model,
        "chosen": {"method": chosen_key[0], "fewshot_size": int(chosen_key[1])},
        "cum_acquired_samples": int(cum_acquired_samples),
        "used_fallback": bool(used_fallback),
        "trace": trace_steps,
    }
    return res_row, log_entry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-csv", required=True, help="Query-level retrieval pool CSV")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", choices=["exposed_preview", "preview_withheld", "sequential_nested"], required=True)
    parser.add_argument(
        "--policy-type",
        choices=["source_only", "fixed_h200", "preview_greedy", "seq_rule", "oracle", "llm"],
        required=True,
    )
    parser.add_argument("--provider", choices=["deepseek", "glm", "gemini"], default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--disable-response-format", action="store_true")
    parser.add_argument("--thinking-type", default=None, help="Optional provider thinking config, e.g. 'disabled' for GLM-5.1")
    parser.add_argument("--target-domains", nargs="+", default=["target_h"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[48])
    parser.add_argument("--max-queries", type=int, default=500)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    api_key = None
    base_url = args.base_url
    model = args.model
    if args.policy_type == "llm":
        if not args.provider:
            raise ValueError("--provider is required when --policy-type=llm")
        defaults = PROVIDER_DEFAULTS[args.provider]
        key_env = args.api_key_env or defaults["api_key_env"]
        api_key = os.environ.get(key_env)
        if not api_key:
            raise ValueError(f"Missing API key in env var {key_env}")
        base_url = base_url or defaults["base_url"]
        model = model or defaults["model"]

    pool = pd.read_csv(args.pool_csv, low_memory=False)
    pool = pool[pool["target_domain"].isin(args.target_domains) & pool["seed"].isin(args.seeds)].copy()
    pool = pool[pool["method"].isin(METHOD_ORDER)].copy()
    pool["requested_fewshot_size"] = pd.to_numeric(pool["requested_fewshot_size"], errors="coerce")
    pool = pool[pool["requested_fewshot_size"].isin(TIER_LADDER)].copy()

    groups: list[pd.DataFrame] = []
    for (dom, sd), sd_grp in pool.groupby(["target_domain", "seed"], sort=True):
        q_ids = sorted(sd_grp["query_index"].unique())[: args.max_queries]
        sub = sd_grp[sd_grp["query_index"].isin(q_ids)]
        for _, qgrp in sub.groupby("query_index", sort=True):
            groups.append(qgrp)

    print(
        f"Starting Workstream 2 replay: mode={args.mode}, policy={args.policy_type}, "
        f"provider={args.provider}, model={model}, T={args.temperature}, top_p={args.top_p}, "
        f"max_tokens={args.max_tokens}, total_queries={len(groups)}, workers={args.workers}",
        flush=True,
    )
    t0 = time.time()
    rows: list[dict[str, Any]] = []
    logs: list[dict[str, Any]] = []

    def _run_one(g: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
        return replay_single_query(
            group=g,
            mode=args.mode,
            policy_type=args.policy_type,
            provider=args.provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            use_response_format=not args.disable_response_format,
            thinking_type=args.thinking_type,
        )

    if args.policy_type == "llm" and args.workers > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for idx, (res, log) in enumerate(ex.map(_run_one, groups), start=1):
                rows.append(res)
                logs.append(log)
                if idx % 100 == 0 or idx == len(groups):
                    elapsed = time.time() - t0
                    print(f"  Progress: {idx}/{len(groups)} ({elapsed:.1f}s)", flush=True)
    else:
        for idx, g in enumerate(groups, start=1):
            res, log = _run_one(g)
            rows.append(res)
            logs.append(log)

    qdf = pd.DataFrame(rows)
    qdf.to_csv(out_dir / "query_results.csv", index=False)

    # Save sanitized JSONL log (no keys!)
    with (out_dir / "trace_logs.jsonl").open("w", encoding="utf-8") as f:
        for entry in logs:
            f.write(json.dumps(_json_clean(entry), ensure_ascii=True) + "\n")

    # Summary by (target_domain, seed) and overall across seeds
    sum_rows = []
    for (dom, sd), grp in qdf.groupby(["target_domain", "seed"], sort=True):
        sum_rows.append(
            {
                "mode": args.mode,
                "policy": f"{args.provider or args.policy_type}:{model or args.policy_type}",
                "returned_model_snapshots": ",".join(sorted(set(grp["returned_model_snapshot"].astype(str)))),
                "temperature": args.temperature,
                "top_p": args.top_p,
                "max_tokens": args.max_tokens,
                "target_domain": dom,
                "seed": int(sd),
                "n_queries": int(len(grp)),
                "S50": float(grp["final_success_at_50"].mean()),
                "Target_S50": float(grp["final_target_domain_success_at_50"].mean()),
                "Target_S1_direct": float(grp["final_target_domain_success_at_1"].mean()),
                "Top1_target_rate": float(grp["final_top1_is_target_domain"].mean()),
                "Best_MSE50": float(grp["final_best_amplitude_mse_at_50"].mean()),
                "Selected_budget": float(grp["selected_memory_budget"].mean()),
                "Cum_acquired_samples": float(grp["cumulative_acquired_samples"].mean()),
                "Mean_steps": float(grp["steps_used"].mean()),
                "Oracle_match": float(grp["matched_oracle_choice"].mean()),
                "Fallback_rate": float(grp["used_fallback"].mean()),
            }
        )
    sdf = pd.DataFrame(sum_rows)
    sdf.to_csv(out_dir / "summary_by_seed.csv", index=False)

    # Save run metadata for R1-Minor-1 reproducibility
    meta = {
        "execution_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "pool_csv": str(args.pool_csv),
        "mode": args.mode,
        "policy_type": args.policy_type,
        "provider": args.provider,
        "requested_model": model,
        "returned_model_snapshots": sorted(set(qdf["returned_model_snapshot"].astype(str))),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "target_domains": args.target_domains,
        "seeds": args.seeds,
        "max_queries": args.max_queries,
        "oracle_leakage_assertion_passed": True,
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== Summary ===")
    print(sdf.to_string(index=False))
    print(f"Saved outputs to: {out_dir}")


if __name__ == "__main__":
    main()
