#!/usr/bin/env python3
"""CASE 4 S0: one stateless Responses API call with Web Search only.

Commands:
  python Case4_S0_Run.py --mode check
  python Case4_S0_Run.py --mode pilot --run 1
  python Case4_S0_Run.py --mode official --run 1

The agent receives ONLY the frozen text prompt; no workbook, gold solution,
previous run outputs, or S1/S2/S3 results are passed to the model.
An official result is never overwritten. A pilot is never an official run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from Case4_S0_Validate import check_prompt_fields, analyze_answer

BASE_DIR = Path(__file__).resolve().parent
PROMPT_FILE = BASE_DIR / "Case4_Benchmark_Prompt_v2.txt"
OUTPUT_DIR = BASE_DIR / "Case4_S0_Outputs"
PROMPT_VERSION = "v2"
EXPECTED_PROMPT_SHA256 = "5298ea7184ac698e78c502eca6697d17c01b354f10bf784d3b8a8fb598e76ebe"

# Preserve the S0 experimental architecture used in Case 3.
MODEL = "gpt-5.6-terra"
REASONING_EFFORT = "low"
TEXT_VERBOSITY = "low"
WEB_SEARCH_CONTEXT_SIZE = "low"
MAX_TOOL_CALLS = 20
MAX_OUTPUT_TOKENS = 16000


def timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")


def run_s0(run_number: int, mode: str, *, client=None, output_dir: Path | None = None,
           print_answer: bool = True) -> dict | None:
    if mode not in {"check", "pilot", "official"}:
        raise ValueError("mode must be check, pilot or official")
    if run_number not in {1, 2, 3}:
        raise ValueError("run must be 1, 2 or 3")
    if not PROMPT_FILE.exists():
        raise FileNotFoundError(f"Missing prompt: {PROMPT_FILE}")

    prompt_bytes = PROMPT_FILE.read_bytes()
    prompt = prompt_bytes.decode("utf-8")
    prompt_hash = hashlib.sha256(prompt_bytes).hexdigest()
    if prompt_hash != EXPECTED_PROMPT_SHA256:
        raise ValueError("Benchmark prompt bytes changed from the reviewed v2 candidate; do not run until intentional versioning")
    prompt_checks = check_prompt_fields(prompt)
    print(f"CASE 4 S0 | {mode.upper()} | Run {run_number}")
    print(f"Prompt: {PROMPT_FILE.name}\nSHA256: {prompt_hash}")
    print("Prompt structure:", "OK" if prompt_checks["valid"] else "FAIL")
    if not prompt_checks["valid"]:
        raise ValueError(f"Prompt field IDs changed/incorrect: {prompt_checks}")
    if mode == "check":
        print("CHECK PASSED — 96 Part A, 37 Part B recommended, 24 Part B alternative, 9 decisions = 166. NO API CALL.")
        return None

    out_dir = Path(output_dir or OUTPUT_DIR)
    official_path = out_dir / f"run_{run_number}.json"
    if mode == "official" and official_path.exists():
        raise FileExistsError(f"Existing official run cannot be overwritten: {official_path}")
    if client is None:
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY not found. Run with --mode check or set it locally before pilot.")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Missing OpenAI Python SDK: python -m pip install --upgrade openai") from exc
        client = OpenAI()

    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    response = client.responses.create(
        model=MODEL,
        reasoning={"effort": REASONING_EFFORT},
        text={"verbosity": TEXT_VERBOSITY},
        tools=[{"type": "web_search", "search_context_size": WEB_SEARCH_CONTEXT_SIZE}],
        include=["web_search_call.action.sources"],
        max_tool_calls=MAX_TOOL_CALLS,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        input=prompt,
        store=False,
    )
    duration = time.perf_counter() - started
    raw = response.model_dump(mode="json")
    answer = response.output_text or ""
    status = response.status
    completed = status == "completed"
    details = getattr(response, "incomplete_details", None)
    incomplete_reason = getattr(details, "reason", None) if details else None
    usage = getattr(response, "usage", None)
    web_calls = sum(getattr(x, "type", None) == "web_search_call"
                    for x in response.output)
    web_requests = (raw.get("tool_usage") or {}).get("web_search", {}).get("num_requests", 0)
    cached_tokens = getattr(getattr(usage, "input_tokens_details", None), "cached_tokens", None)

    result = {
        "system": "S0", "case": 4, "benchmark_version": PROMPT_VERSION, "run": run_number,
        "mode": mode, "official": bool(completed and mode == "official"),
        "eligible_for_evaluation": bool(completed and mode == "official"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": status, "incomplete_reason": incomplete_reason,
        "model": getattr(response, "model", MODEL),
        "workflow": "single stateless model invocation, Web Search only",
        "model_invocations": 1,
        "prompt_file": PROMPT_FILE.name, "prompt_sha256": prompt_hash,
        "prompt_field_counts": {"part_a":96,"part_b_recommended":37,"part_b_alternative":24,"decisions":9},
        "configuration": {
            "reasoning_effort": REASONING_EFFORT, "text_verbosity": TEXT_VERBOSITY,
            "web_search": True, "web_search_context_size": WEB_SEARCH_CONTEXT_SIZE,
            "code_interpreter": False, "max_tool_calls": MAX_TOOL_CALLS,
            "max_output_tokens": MAX_OUTPUT_TOKENS, "store": False,
            "previous_response_id": None, "evaluation_workbook_access": False,
            "gold_standard_access": False, "automatic_retry": False,
        },
        "duration_seconds": duration,
        "input_tokens": getattr(usage, "input_tokens", None),
        "cached_input_tokens": cached_tokens,
        "output_tokens": getattr(usage, "output_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
        "web_search_calls": web_calls, "web_search_requests": web_requests,
        "tool_calls": web_calls, "code_interpreter_calls": 0,
        "structure_diagnostics": analyze_answer(answer),
        "answer": answer, "raw_response": raw,
    }
    if mode == "pilot":
        path = out_dir / f"pilot_run_{run_number}_{timestamp()}.json"
    elif completed:
        path = official_path
    else:
        path = out_dir / f"official_attempt_run_{run_number}_incomplete_{timestamp()}.json"
    with path.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)
    if print_answer:
        print("\n==== MODEL ANSWER ====\n" + answer)
    print("\n==== RUN METADATA ====")
    for label, val in [("Status", status), ("Official", result["official"]),
                       ("Eligible", result["eligible_for_evaluation"]),
                       ("Duration (s)", round(duration, 2)),
                       ("Tokens", result["total_tokens"]),
                       ("Web Search Calls", web_calls),
                       ("Fields", result["structure_diagnostics"]["unique_fields_present"]),
                       ("Structure complete", result["structure_diagnostics"]["structurally_complete"]),
                       ("Output JSON", path)]:
        print(f"{label}: {val}")
    if not completed:
        print("INCOMPLETE — not eligible for official analysis; no automatic retry.")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Case 4 S0 (same architecture as Case 3)")
    parser.add_argument("--mode", choices=["check", "pilot", "official"], default="check")
    parser.add_argument("--run", type=int, choices=[1, 2, 3], default=1)
    args = parser.parse_args()
    run_s0(args.run, args.mode)


if __name__ == "__main__":
    main()
