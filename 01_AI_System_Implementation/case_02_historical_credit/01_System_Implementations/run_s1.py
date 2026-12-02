# run_s1.py — Case 2 v2: 100 fields, same S1 architecture as Case 1
#
# S1 – Tool-Augmented LLM
# Controlled difference vs. S0:
#   S0 tools: web search
#   S1 tools: web search + Code Interpreter
#
# IMPORTANT:
# - Reuses the EXACT frozen S0 prompt.
# - Same model, reasoning, verbosity, source domains, max_tool_calls,
#   max_output_tokens, and stateless request setup as S0.
# - No explicit planning/orchestration and no reviewer/correction loop.
# - Use --official only after the technical smoke test succeeds.

from openai import OpenAI
from pathlib import Path
import argparse
import hashlib
import json
import time
from datetime import datetime

client = OpenAI()

MODEL = "gpt-5.6-terra"

BASE_DIR = Path(__file__).resolve().parent
PROMPT_PATH = BASE_DIR / "prompts" / "S0 Prompt.txt"
OUTPUT_DIR = BASE_DIR / "outputs S1"

PROMPT = PROMPT_PATH.read_text(encoding="utf-8")
PROMPT_SHA256 = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()

# Guardrail against accidentally using a Case 2 v1 / Case 1 task prompt.
# The official S1 experiment must reuse the exact frozen S0 prompt.
EXPECTED_PROMPT_SHA256 = "f49518c435a2a41f6cdfb97c3dc1761df7f47b0c7fd7d486f80fd0ee9c45df77"
if PROMPT_SHA256 != EXPECTED_PROMPT_SHA256:
    raise RuntimeError(
        "Falscher Prompt: prompts/S0 Prompt.txt stimmt NICHT mit dem "
        "eingefrorenen Case-2-v2-S0-Prompt ueberein. "
        "Vergleiche die Datei mit prompts/S1 Prompt.txt aus dem S1-Paket "
        "(identischer Referenztext). Bitte keinen offiziellen Run mit "
        "abweichender Aufgabenstellung starten."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_s1(run_number: int, official: bool = False):
    if run_number not in (1, 2, 3):
        raise ValueError("run_number must be 1, 2, or 3.")

    # Prevent a duplicate official run BEFORE invoking the chargeable API.
    if official and (OUTPUT_DIR / f"run_{run_number}.json").exists():
        raise FileExistsError(
            f"An official S1 run {run_number} already exists in {OUTPUT_DIR}. "
            "It will not be overwritten or rerun."
        )

    print(f"\nSTARTING {'OFFICIAL' if official else 'DRY'} S1 RUN {run_number}")
    print("Prompt:", PROMPT_PATH)
    print("Prompt SHA256:", PROMPT_SHA256)

    start = time.perf_counter()

    response = client.responses.create(
        model=MODEL,

        reasoning={
            "effort": "low"
        },

        text={
            "verbosity": "low"
        },

        tools=[
            {
                "type": "web_search",
                "search_context_size": "low",
                "filters": {
                    "allowed_domains": [
                        "sec.gov",
                        "stockanalysis.com"
                    ]
                }
            },
            {
                "type": "code_interpreter",
                "container": {
                    "type": "auto"
                }
            }
        ],

        include=[
            "web_search_call.action.sources",
            "code_interpreter_call.outputs"
        ],

        # Keep identical to S0. This limit applies across built-in tools.
        max_tool_calls=20,
        max_output_tokens=8000,

        input=PROMPT,

        # Stateless independent run, same as S0.
        store=False
    )

    duration = time.perf_counter() - start
    raw_response = response.model_dump()

    web_search_calls = sum(
        1
        for item in response.output
        if getattr(item, "type", None) == "web_search_call"
    )

    code_interpreter_items = [
        item
        for item in response.output
        if getattr(item, "type", None) == "code_interpreter_call"
    ]

    code_interpreter_calls = len(code_interpreter_items)
    total_tool_calls = web_search_calls + code_interpreter_calls

    code_interpreter_codes = [
        getattr(item, "code", None)
        for item in code_interpreter_items
        if getattr(item, "code", None)
    ]

    code_interpreter_container_ids = sorted({
        getattr(item, "container_id", None)
        for item in code_interpreter_items
        if getattr(item, "container_id", None)
    })

    web_search_requests = (
        raw_response
        .get("tool_usage", {})
        .get("web_search", {})
        .get("num_requests", 0)
    )

    completed = response.status == "completed"

    incomplete_reason = None
    if not completed and response.incomplete_details:
        incomplete_reason = response.incomplete_details.reason

    result = {
        "system": "S1",
        "run": run_number,
        "official": official,
        "model": response.model,
        "timestamp": datetime.now().isoformat(),
        "status": response.status,
        "incomplete_reason": incomplete_reason,

        # A poor-but-completed official answer remains eligible.
        # Only non-official tests or technically incomplete responses are excluded.
        "eligible_for_evaluation": bool(official and completed),

        "prompt_file": str(PROMPT_PATH),
        "prompt_sha256": PROMPT_SHA256,

        "configuration": {
            "reasoning_effort": "low",
            "text_verbosity": "low",
            "web_search_context_size": "low",
            "allowed_domains": [
                "sec.gov",
                "stockanalysis.com"
            ],
            "code_interpreter": True,
            "code_interpreter_container": "auto",
            "max_tool_calls": 20,
            "max_output_tokens": 8000,
            "store": False,
            "previous_response_id": None
        },

        "duration_seconds": duration,
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "total_tokens": response.usage.total_tokens,

        # Total built-in tool calls; for S0 this equals web_search_calls.
        "tool_calls": total_tool_calls,
        "web_search_calls": web_search_calls,
        "web_search_requests": web_search_requests,
        "code_interpreter_calls": code_interpreter_calls,
        "code_interpreter_container_count": len(code_interpreter_container_ids),
        "code_interpreter_container_ids": code_interpreter_container_ids,
        "code_interpreter_codes": code_interpreter_codes,

        "answer": response.output_text,
        "raw_response": raw_response
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if official and completed:
        output_path = OUTPUT_DIR / f"run_{run_number}.json"

        # Never silently overwrite an official experiment run.
        if output_path.exists():
            raise FileExistsError(
                f"{output_path} already exists. "
                "Do not overwrite an official run."
            )
    elif official:
        output_path = (
            OUTPUT_DIR
            / f"official_attempt_{run_number}_incomplete_{timestamp}.json"
        )
    else:
        status_label = "completed" if completed else "incomplete"
        output_path = (
            OUTPUT_DIR
            / f"dryrun_{status_label}_{timestamp}.json"
        )

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(
            result,
            f,
            ensure_ascii=False,
            indent=2,
            default=str
        )

    print(response.output_text)

    print("\n--- RUN INFORMATION ---")
    print("System:", "S1")
    print("Run:", run_number)
    print("Official:", official)
    print("Status:", response.status)
    print("Eligible for evaluation:", result["eligible_for_evaluation"])
    print("Duration:", round(duration, 2), "seconds")
    print("Input tokens:", response.usage.input_tokens)
    print("Output tokens:", response.usage.output_tokens)
    print("Total tokens:", response.usage.total_tokens)
    print("Total tool calls:", total_tool_calls)
    print("Web search calls:", web_search_calls)
    print("Web search requests:", web_search_requests)
    print("Code Interpreter calls:", code_interpreter_calls)
    print("Code Interpreter containers:", len(code_interpreter_container_ids))
    print("Saved as:", output_path)

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run S1 Tool-Augmented LLM benchmark."
    )
    parser.add_argument(
        "--run",
        type=int,
        required=True,
        choices=[1, 2, 3],
        help="Run number: 1, 2, or 3."
    )
    parser.add_argument(
        "--official",
        action="store_true",
        help="Save a completed response as an official experiment run."
    )

    args = parser.parse_args()
    run_s1(args.run, official=args.official)
