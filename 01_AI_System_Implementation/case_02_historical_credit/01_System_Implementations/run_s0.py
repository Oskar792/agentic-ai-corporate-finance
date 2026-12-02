# run_s0.py — Case 2 v2 (100 fields); architecture and logging unchanged

from openai import OpenAI
from pathlib import Path
import json
import time
import sys
from datetime import datetime

client = OpenAI()

MODEL = "gpt-5.6-terra"

PROMPT = Path("prompts/S0 Prompt.txt").read_text(encoding="utf-8")

Path("outputs S0").mkdir(parents=True, exist_ok=True)


def run_s0(run_number):

    # Safety: do not overwrite an already completed official run.
    official_file = Path(f"outputs S0/run_{run_number}.json")
    if official_file.exists():
        raise FileExistsError(f"Existing official run will not be overwritten: {official_file}")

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
            }
        ],

        include=[
            "web_search_call.action.sources"
        ],

        max_tool_calls=20,
        max_output_tokens=8000,

        input=PROMPT,

        store=False
    )

    duration = time.perf_counter() - start

    tool_calls = sum(
        1 for item in response.output
        if getattr(item, "type", None) == "web_search_call"
    )

    raw_response = response.model_dump()

    web_search_requests = (
        raw_response
        .get("tool_usage", {})
        .get("web_search", {})
        .get("num_requests", 0)
    )

    # Check whether run finished successfully
    completed = response.status == "completed"

    incomplete_reason = None

    if not completed and response.incomplete_details:
        incomplete_reason = response.incomplete_details.reason

    result = {
        "system": "S0",
        "run": run_number,
        "model": response.model,
        "timestamp": datetime.now().isoformat(),

        "status": response.status,
        "incomplete_reason": incomplete_reason,
        "eligible_for_evaluation": completed,

        "duration_seconds": duration,

        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "total_tokens": response.usage.total_tokens,

        "tool_calls": tool_calls,
        "web_search_requests": web_search_requests,

        "answer": response.output_text,
        "raw_response": raw_response
    }

    # Incomplete runs must NOT overwrite official runs
    if completed:
        filename = f"outputs S0/run_{run_number}.json"
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"outputs S0/dryrun_incomplete_{timestamp}.json"

    with open(
        filename,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            result,
            f,
            ensure_ascii=False,
            indent=2,
            default=str
        )

    print(response.output_text)

    print("\n--- RUN INFORMATION ---")
    print("Status:", response.status)
    print("Eligible for evaluation:", completed)
    print("Duration:", round(duration, 2), "seconds")
    print("Input tokens:", response.usage.input_tokens)
    print("Output tokens:", response.usage.output_tokens)
    print("Total tokens:", response.usage.total_tokens)
    print("Tool calls:", tool_calls)
    print("Web search requests:", web_search_requests)

    if not completed:
        print("Incomplete reason:", incomplete_reason)
        print("IMPORTANT: This run must NOT be entered into the evaluation.")

    print("Saved as:", filename)

    return result


# Pass 1, 2 or 3 as the first terminal argument. Defaults to Run 1.
run_number = int(sys.argv[1]) if len(sys.argv) > 1 else 1
if run_number not in (1, 2, 3):
    raise ValueError("Run number must be 1, 2 or 3")
run_s0(run_number)

