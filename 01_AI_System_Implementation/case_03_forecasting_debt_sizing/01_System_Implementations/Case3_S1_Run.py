#!/usr/bin/env python3
"""Case 3 — S1: single stateless Responses API call with Web Search + Code Interpreter.

Experimental contrast with Case 3 S0:
    ONLY the additional Code Interpreter tool is enabled.
    The frozen benchmark prompt and all other S0 inference settings are unchanged.

Commands:
    python Case3_S1_Run.py --mode check
    python Case3_S1_Run.py --mode pilot --run 1
    python Case3_S1_Run.py --mode official --run 1

This script reads NO gold standard, spreadsheet, reference solution or prior run.
The model receives ONLY the frozen benchmark prompt and the two built-in tools.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROMPT_FILE = BASE_DIR / "Case3_Benchmark_Prompt_v1.txt"
OUTPUT_DIR = BASE_DIR / "outputs S1"

# Frozen Case 3 task: identical SHA256 to all official Case 3 S0 runs.
EXPECTED_PROMPT_SHA256 = (
    "5e4367bd5c0dc3a7c543af71da77202c9988bc0f013b0e42bc10ebe5142f1763"
)

# EXACTLY the same model/inference configuration as Case3_S0_Run.py.
MODEL = "gpt-5.6-terra"
REASONING_EFFORT = "low"
TEXT_VERBOSITY = "low"
MAX_TOOL_CALLS = 20
MAX_OUTPUT_TOKENS = 16000
WEB_SEARCH_CONTEXT_SIZE = "low"


def timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")


def run_s1(run_number: int, mode: str) -> None:
    if not PROMPT_FILE.is_file():
        raise FileNotFoundError(f"Frozen Case 3 benchmark prompt missing: {PROMPT_FILE}")

    prompt_bytes = PROMPT_FILE.read_bytes()
    prompt_sha256 = hashlib.sha256(prompt_bytes).hexdigest()
    print(f"Case 3 S1 | Mode: {mode} | Run: {run_number}")
    print(f"Prompt: {PROMPT_FILE.name}")
    print(f"Prompt SHA256: {prompt_sha256}")

    if prompt_sha256 != EXPECTED_PROMPT_SHA256:
        raise RuntimeError(
            "STOP: prompt hash differs from frozen official Case 3 S0 prompt. "
            "Do not modify task text between S0 and S1. "
            f"Expected: {EXPECTED_PROMPT_SHA256}; got: {prompt_sha256}"
        )

    if mode == "check":
        print("CHECK OK: frozen prompt verified. No API call, no gold, no evaluation.")
        return

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not set in your terminal environment")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    official_file = OUTPUT_DIR / f"run_{run_number}.json"
    if mode == "official" and official_file.exists():
        raise FileExistsError(
            f"Official S1 run already exists; cannot overwrite/re-run: {official_file}"
        )

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "OpenAI SDK missing. Install with: python -m pip install --upgrade openai"
        ) from exc

    client = OpenAI()
    prompt = prompt_bytes.decode("utf-8")

    # One independent request, exactly as in S0. No manually scripted agents,
    # decomposition, chain orchestration, iterative reviewer, or tool mandates.
    start = time.perf_counter()
    response = client.responses.create(
        model=MODEL,
        reasoning={"effort": REASONING_EFFORT},
        text={"verbosity": TEXT_VERBOSITY},
        tools=[
            {
                "type": "web_search",
                "search_context_size": WEB_SEARCH_CONTEXT_SIZE,
                # No domain whitelist: identical to Case 3 S0.
            },
            {
                "type": "code_interpreter",
                "container": {"type": "auto"},
                # Crucially, no file_ids: NO gold or Excel given to the model.
            },
        ],
        include=[
            "web_search_call.action.sources",
            "code_interpreter_call.outputs",
        ],
        max_tool_calls=MAX_TOOL_CALLS,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        input=prompt,
        store=False,
    )
    duration = time.perf_counter() - start
    raw_response = response.model_dump(mode="json")

    completed = response.status == "completed"
    incomplete_reason = None
    if not completed and response.incomplete_details:
        incomplete_reason = response.incomplete_details.reason

    web_search_items = [
        item for item in response.output
        if getattr(item, "type", None) == "web_search_call"
    ]
    code_interpreter_items = [
        item for item in response.output
        if getattr(item, "type", None) == "code_interpreter_call"
    ]
    container_ids = sorted({
        getattr(item, "container_id", None)
        for item in code_interpreter_items
        if getattr(item, "container_id", None)
    })
    code_snippets = [
        getattr(item, "code", None)
        for item in code_interpreter_items
        if getattr(item, "code", None)
    ]
    web_requests = (
        raw_response.get("tool_usage", {})
        .get("web_search", {})
        .get("num_requests", 0)
    )
    usage = response.usage
    web_calls = len(web_search_items)
    code_calls = len(code_interpreter_items)

    result = {
        "system": "S1",
        "case": 3,
        "run": run_number,
        "mode": mode,
        "official": mode == "official" and completed,
        "eligible_for_evaluation": mode == "official" and completed,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": response.status,
        "incomplete_reason": incomplete_reason,
        "model": response.model,
        "prompt_file": PROMPT_FILE.name,
        "prompt_sha256": prompt_sha256,
        "configuration": {
            "reasoning_effort": REASONING_EFFORT,
            "text_verbosity": TEXT_VERBOSITY,
            "web_search": True,
            "code_interpreter": True,
            "code_interpreter_container": "auto",
            "max_tool_calls": MAX_TOOL_CALLS,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "store": False,
            "previous_response_id": None,
        },
        "duration_seconds": duration,
        "input_tokens": usage.input_tokens if usage else None,
        "output_tokens": usage.output_tokens if usage else None,
        "total_tokens": usage.total_tokens if usage else None,
        "tool_calls": web_calls + code_calls,
        "web_search_calls": web_calls,
        "web_search_requests": web_requests,
        "code_interpreter_calls": code_calls,
        "code_interpreter_container_count": len(container_ids),
        "code_interpreter_container_ids": container_ids,
        "code_interpreter_codes": code_snippets,
        "answer": response.output_text,
        "raw_response": raw_response,
    }

    if mode == "pilot":
        output_file = OUTPUT_DIR / f"pilot_run_{run_number}_{timestamp()}.json"
    elif completed:
        output_file = official_file
    else:
        output_file = OUTPUT_DIR / (
            f"official_attempt_run_{run_number}_incomplete_{timestamp()}.json"
        )

    # Exclusive write protects official results from accidental replacement.
    with output_file.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, default=str)

    print("\n========== MODEL ANSWER ==========\n")
    print(response.output_text)
    print("\n========== RUN INFORMATION ==========")
    print("Status:", response.status)
    print("Official:", result["official"])
    print("Eligible for evaluation:", result["eligible_for_evaluation"])
    print("Duration (seconds):", round(duration, 2))
    print("Input tokens:", result["input_tokens"])
    print("Output tokens:", result["output_tokens"])
    print("Total tokens:", result["total_tokens"])
    print("Total tool calls:", result["tool_calls"])
    print("Web Search calls:", web_calls)
    print("Web Search requests:", web_requests)
    print("Code Interpreter calls:", code_calls)
    print("Code Interpreter containers:", len(container_ids))
    if not completed:
        print("Incomplete reason:", incomplete_reason)
        print("Technical incomplete response: NOT an official evaluation result.")
    print("Saved JSON:", output_file)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Case 3 S1 — S0 + Code Interpreter, frozen task, JSON only"
    )
    parser.add_argument(
        "--mode", choices=["check", "pilot", "official"], default="pilot"
    )
    parser.add_argument("--run", type=int, choices=[1, 2, 3], default=1)
    args = parser.parse_args()
    run_s1(args.run, args.mode)


if __name__ == "__main__":
    main()
