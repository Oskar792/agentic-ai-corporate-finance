#!/usr/bin/env python3
"""Case 4 S1: single stateless Responses request, Web Search + Code Interpreter.

Frozen paired comparison with Case4 S0 v2. ONLY the tool list differs.
No task-file uploads, gold standard, previous run, evaluation workbook, or
additional system/developer instructions. Model autonomously chooses its tools.

Usage: python Case4_S1_Run.py --mode check|pilot|official --run 1|2|3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from Case4_S0_Validate import analyze_answer, check_prompt_fields

BASE_DIR = Path(__file__).resolve().parent
PROMPT_FILE = BASE_DIR / "Case4_Benchmark_Prompt_v2.txt"
OUTPUT_DIR = BASE_DIR / "Case4_S1_Outputs"
PROMPT_VERSION = "v2"
EXPECTED_PROMPT_SHA256 = "5298ea7184ac698e78c502eca6697d17c01b354f10bf784d3b8a8fb598e76ebe"

# 100% matched to Case 4 S0 frozen inference settings.
MODEL = "gpt-5.6-terra"
REASONING_EFFORT = "low"
TEXT_VERBOSITY = "low"
WEB_SEARCH_CONTEXT_SIZE = "low"
MAX_TOOL_CALLS = 20
MAX_OUTPUT_TOKENS = 16000

# ONLY intentional S0 -> S1 difference: add the built-in Python tool.
# Do not mandate or force its use; no file_ids attached to the container.
S1_TOOLS = [
    {"type": "web_search", "search_context_size": WEB_SEARCH_CONTEXT_SIZE},
    {"type": "code_interpreter", "container": {"type": "auto"}},
]
INCLUDE = ["web_search_call.action.sources", "code_interpreter_call.outputs"]
FIELD_COUNTS = {"part_a": 96, "part_b_recommended": 37, "part_b_alternative": 24,
                "decisions": 9}


def now_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")


def verified_prompt() -> tuple[str, str, dict]:
    if not PROMPT_FILE.is_file():
        raise FileNotFoundError(f"Missing frozen benchmark prompt: {PROMPT_FILE}")
    content = PROMPT_FILE.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != EXPECTED_PROMPT_SHA256:
        raise ValueError(
            "STOP: Case4 prompt differs from the prompt used for official S0 runs. "
            "S1 MUST NOT use a different benchmark. "
            f"Expected {EXPECTED_PROMPT_SHA256}; got {digest}."
        )
    text = content.decode("utf-8")
    checks = check_prompt_fields(text)
    if not checks["valid"]:
        raise ValueError(f"Case4 prompt field structure invalid: {checks}")
    return text, digest, checks


def run_s1(run_number: int, mode: str, *, client=None,
           output_dir: Path | None = None,
           print_answer: bool = True) -> dict | None:
    if mode not in {"check", "pilot", "official"}:
        raise ValueError("mode must be check, pilot, or official")
    if run_number not in {1, 2, 3}:
        raise ValueError("run must be 1, 2, or 3")

    prompt, prompt_hash, _ = verified_prompt()
    print(f"CASE 4 S1 | {mode.upper()} | Run {run_number}")
    print(f"Model: {MODEL} | Prompt SHA-256: {prompt_hash}")
    print("Structure: 96 A + 37 B + 24 BA + 9 decisions = 166")
    if mode == "check":
        print("CHECK PASSED. Frozen prompt and field order verified. NO API CALL.")
        return None

    out_dir = Path(output_dir or OUTPUT_DIR)
    official_file = out_dir / f"run_{run_number}.json"
    if mode == "official" and official_file.exists():
        raise FileExistsError(
            f"Existing official S1 run must NOT be overwritten: {official_file}")

    if client is None:
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Load your existing .env in Terminal "
                "before an API call, or run --mode check."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "OpenAI Python SDK missing: python -m pip install --upgrade openai"
            ) from exc
        client = OpenAI()

    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    # Crucial: ONE stateless invocation. No agent stages, forced tool choice,
    # gold-file uploads, previous_response_id, auto-retry, or reviewer.
    response = client.responses.create(
        model=MODEL,
        reasoning={"effort": REASONING_EFFORT},
        text={"verbosity": TEXT_VERBOSITY},
        tools=S1_TOOLS,
        include=INCLUDE,
        max_tool_calls=MAX_TOOL_CALLS,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        input=prompt,
        store=False,
    )
    elapsed = time.perf_counter() - start

    raw = response.model_dump(mode="json")
    answer = response.output_text or ""
    status = response.status
    completed = status == "completed"
    incomplete = getattr(response, "incomplete_details", None)
    incomplete_reason = getattr(incomplete, "reason", None) if incomplete else None
    usage = getattr(response, "usage", None)
    output = getattr(response, "output", []) or []
    web_items = [x for x in output if getattr(x, "type", None) == "web_search_call"]
    python_items = [x for x in output if getattr(x, "type", None) == "code_interpreter_call"]
    containers = sorted({x.container_id for x in python_items
                         if getattr(x, "container_id", None)})
    code_snippets = [x.code for x in python_items if getattr(x, "code", None)]
    web_requests = ((raw.get("tool_usage") or {}).get("web_search") or {}).get(
        "num_requests", 0)
    cached = getattr(getattr(usage, "input_tokens_details", None),
                     "cached_tokens", None)

    result = {
        "system": "S1", "case": 4, "benchmark_version": PROMPT_VERSION,
        "run": run_number, "mode": mode,
        "official": bool(completed and mode == "official"),
        "eligible_for_evaluation": bool(completed and mode == "official"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": status, "incomplete_reason": incomplete_reason,
        "model": getattr(response, "model", MODEL),
        "workflow": "single stateless model invocation, Web Search + Code Interpreter",
        "model_invocations": 1,
        "prompt_file": PROMPT_FILE.name, "prompt_sha256": prompt_hash,
        "prompt_field_counts": FIELD_COUNTS.copy(),
        "configuration": {
            "reasoning_effort": REASONING_EFFORT,
            "text_verbosity": TEXT_VERBOSITY,
            "web_search": True,
            "web_search_context_size": WEB_SEARCH_CONTEXT_SIZE,
            "code_interpreter": True,
            "code_interpreter_container": "auto",
            "code_interpreter_file_ids": [],
            "max_tool_calls": MAX_TOOL_CALLS,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "store": False,
            "previous_response_id": None,
            "evaluation_workbook_access": False,
            "gold_standard_access": False,
            "automatic_retry": False,
            "forced_code_interpreter_use": False,
        },
        "duration_seconds": elapsed,
        "input_tokens": getattr(usage, "input_tokens", None),
        "cached_input_tokens": cached,
        "output_tokens": getattr(usage, "output_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
        "web_search_calls": len(web_items),
        "web_search_requests": web_requests,
        "code_interpreter_calls": len(python_items),
        "code_interpreter_container_count": len(containers),
        "code_interpreter_container_ids": containers,
        "code_interpreter_codes": code_snippets,
        "tool_calls": len(web_items) + len(python_items),
        "structure_diagnostics": analyze_answer(answer),
        "answer": answer,
        "raw_response": raw,
    }

    if mode == "pilot":
        path = out_dir / f"pilot_run_{run_number}_{now_stamp()}.json"
    elif completed:
        path = official_file
    else:
        path = out_dir / f"official_attempt_run_{run_number}_incomplete_{now_stamp()}.json"

    # Exclusive creation: cannot silently overwrite a prior result.
    with path.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=str)

    if print_answer:
        print("\n==== MODEL ANSWER ====\n" + answer)
    print("\n==== RUN METADATA ====")
    for label, value in (
        ("Status", status),
        ("Official", result["official"]),
        ("Eligible", result["eligible_for_evaluation"]),
        ("Duration (s)", round(elapsed, 3)),
        ("Input tokens", result["input_tokens"]),
        ("Cached input tokens", cached),
        ("Output tokens", result["output_tokens"]),
        ("Web search calls", len(web_items)),
        ("Code Interpreter calls", len(python_items)),
        ("Unique Python containers", len(containers)),
        ("Detected fields", result["structure_diagnostics"]["unique_fields_present"]),
        ("Structurally complete", result["structure_diagnostics"]["structurally_complete"]),
        ("Numeric complete", result["structure_diagnostics"]["numeric_complete"]),
        ("Saved JSON", str(path)),
    ):
        print(f"{label}: {value}")
    if not completed:
        print("INCOMPLETE response saved separately; this is NOT an official run.")
    elif not result["structure_diagnostics"]["structurally_complete"]:
        print("Completed but structural deviations: retain and evaluate as observed; DO NOT rerun.")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Case 4 S1: frozen v2 benchmark, S0 + Code Interpreter")
    parser.add_argument("--mode", choices=["check", "pilot", "official"], default="check")
    parser.add_argument("--run", type=int, choices=[1, 2, 3], default=1)
    args = parser.parse_args()
    run_s1(args.run, args.mode)


if __name__ == "__main__":
    main()
