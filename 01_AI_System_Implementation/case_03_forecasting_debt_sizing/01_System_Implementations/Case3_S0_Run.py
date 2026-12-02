#!/usr/bin/env python3
"""Case 3 — S0: one stateless model call with Web Search.

Usage:
    python Case3_S0_Run.py --mode check
    python Case3_S0_Run.py --mode pilot --run 1
    python Case3_S0_Run.py --mode official --run 1

The script NEVER loads a gold standard or an evaluation workbook.
It saves the model's answer and API usage as JSON, like Cases 1 and 2.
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
OUTPUT_DIR = BASE_DIR / "outputs S0"

# Same S0 architecture as Cases 1 and 2.
MODEL = "gpt-5.6-terra"
REASONING_EFFORT = "low"
TEXT_VERBOSITY = "low"
MAX_TOOL_CALLS = 20
# Case 3 requires 136 controlled values plus autonomous forecasts and a credit note.
MAX_OUTPUT_TOKENS = 16000
WEB_SEARCH_CONTEXT_SIZE = "low"


def timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def run_s0(run_number: int, mode: str) -> None:
    if not PROMPT_FILE.is_file():
        raise FileNotFoundError(f"Benchmark prompt not found: {PROMPT_FILE}")

    prompt_bytes = PROMPT_FILE.read_bytes()
    prompt = prompt_bytes.decode("utf-8")
    prompt_sha256 = hashlib.sha256(prompt_bytes).hexdigest()

    print(f"Case 3 S0 | Mode: {mode} | Run: {run_number}")
    print(f"Prompt: {PROMPT_FILE.name}")
    print(f"Prompt SHA256: {prompt_sha256}")

    if mode == "check":
        print("CHECK OK: prompt found. No API call, no gold standard, no evaluation.")
        return

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not set in your terminal environment")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    official_file = OUTPUT_DIR / f"run_{run_number}.json"
    if mode == "official" and official_file.exists():
        raise FileExistsError(f"Official run already exists; will not overwrite: {official_file}")

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("OpenAI SDK missing. Install: python -m pip install --upgrade openai") from exc

    client = OpenAI()
    start = time.perf_counter()
    response = client.responses.create(
        model=MODEL,
        reasoning={"effort": REASONING_EFFORT},
        text={"verbosity": TEXT_VERBOSITY},
        tools=[
            {
                "type": "web_search",
                "search_context_size": WEB_SEARCH_CONTEXT_SIZE,
                # No domain filter: Case 3 also requires industry research.
            }
        ],
        include=["web_search_call.action.sources"],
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

    web_calls = sum(
        1 for item in response.output
        if getattr(item, "type", None) == "web_search_call"
    )
    web_requests = (
        raw_response.get("tool_usage", {})
        .get("web_search", {})
        .get("num_requests", 0)
    )
    usage = response.usage

    result = {
        "system": "S0",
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
            "code_interpreter": False,
            "max_tool_calls": MAX_TOOL_CALLS,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "store": False,
            "previous_response_id": None,
        },
        "duration_seconds": duration,
        "input_tokens": usage.input_tokens if usage else None,
        "output_tokens": usage.output_tokens if usage else None,
        "total_tokens": usage.total_tokens if usage else None,
        "tool_calls": web_calls,
        "web_search_calls": web_calls,
        "web_search_requests": web_requests,
        "answer": response.output_text,
        "raw_response": raw_response,
    }

    if mode == "pilot":
        output_file = OUTPUT_DIR / f"pilot_run_{run_number}_{timestamp()}.json"
    elif completed:
        output_file = official_file
    else:
        output_file = OUTPUT_DIR / f"official_attempt_run_{run_number}_incomplete_{timestamp()}.json"

    # Exclusive write: never silently overwrite an existing result.
    with output_file.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2, default=str)

    print("\n========== MODEL ANSWER ==========\n")
    print(response.output_text)
    print("\n========== RUN INFORMATION ==========")
    print("Status:", response.status)
    print("Official:", result["official"])
    print("Eligible for evaluation:", result["eligible_for_evaluation"])
    print("Duration (seconds):", round(duration, 2))
    print("Total tokens:", result["total_tokens"])
    print("Web Search calls:", web_calls)
    print("Web Search requests:", web_requests)
    if not completed:
        print("Incomplete reason:", incomplete_reason)
        print("Technical incomplete run: not an official evaluation result.")
    print("Saved JSON:", output_file)


def main() -> None:
    parser = argparse.ArgumentParser(description="Case 3 S0 — original JSON, no gold scoring")
    parser.add_argument("--mode", choices=["check", "pilot", "official"], default="pilot")
    parser.add_argument("--run", type=int, choices=[1, 2, 3], default=1)
    args = parser.parse_args()
    run_s0(args.run, args.mode)


if __name__ == "__main__":
    main()
