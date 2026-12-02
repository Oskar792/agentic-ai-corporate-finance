from openai import OpenAI
from pathlib import Path
import argparse
import hashlib
import json
import time
from datetime import datetime

client = OpenAI()

MODEL = "gpt-5.6-terra"
REASONING_EFFORT = "low"
TEXT_VERBOSITY = "low"

BASE_DIR = Path(__file__).resolve().parent
TASK_PROMPT_PATH = BASE_DIR / "prompts" / "S0 Prompt.txt"
STAGE_PROMPTS_PATH = BASE_DIR / "prompts" / "S2 Stage Instructions v2.json"
OUTPUT_DIR = BASE_DIR / "outputs S2"

TASK_PROMPT = TASK_PROMPT_PATH.read_text(encoding="utf-8")
STAGE_CONFIG = json.loads(STAGE_PROMPTS_PATH.read_text(encoding="utf-8"))
STAGES = STAGE_CONFIG["stages"]
COMPANIES = STAGE_CONFIG["research_topics"]

TASK_SHA256 = hashlib.sha256(TASK_PROMPT.encode("utf-8")).hexdigest()
STAGE_SHA256 = hashlib.sha256(STAGE_PROMPTS_PATH.read_bytes()).hexdigest()

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WEB_TOOL = {
    "type": "web_search",
    "search_context_size": "low",
    "filters": {"allowed_domains": ["sec.gov", "stockanalysis.com"]},
}

CODE_TOOL = {
    "type": "code_interpreter",
    "container": {"type": "auto"},
}

# v2: one modest research budget per company.
# This is deliberately larger than v1's single 12-call research bottleneck.
COMPANY_RESEARCH_MAX_TOOL_CALLS = 8
CALCULATE_MAX_TOOL_CALLS = 4
MAX_OUTPUT_TOKENS = 8000


def frozen_task_block():
    return (
        "=== FROZEN BENCHMARK TASK ===\n"
        + TASK_PROMPT
        + "\n=== END FROZEN BENCHMARK TASK ===\n"
    )


def build_company_research_input(company, plan):
    return (
        frozen_task_block()
        + "\n=== EXECUTION PLAN ===\n" + plan
        + "\n=== ASSIGNED LEAR RESEARCH TOPIC ===\n" + company["name"]
        + "\n=== EXCLUSIVE TOPIC SCOPE ===\n" + company["scope"]
        + "\nResearch only this topic about Lear Corporation. Complete the raw-input checklist."
    )


def build_extract_input(evidence_packs):
    parts = [frozen_task_block()]
    for company in COMPANIES:
        parts.append(
            f"\n=== EVIDENCE PACK: {company['name']} ===\n"
            + evidence_packs[company["key"]]
        )
    return "\n".join(parts)


def build_calculate_input(normalized_dataset):
    return (
        frozen_task_block()
        + "\n=== NORMALIZED DATASET ===\n"
        + normalized_dataset
    )


def build_finalize_input(evidence_packs, normalized_dataset, calculation_pack):
    parts = [frozen_task_block()]
    for company in COMPANIES:
        parts.append(
            f"\n=== EVIDENCE PACK: {company['name']} ===\n"
            + evidence_packs[company["key"]]
        )
    parts.append("\n=== NORMALIZED DATASET ===\n" + normalized_dataset)
    parts.append("\n=== CALCULATION PACK ===\n" + calculation_pack)
    return "\n".join(parts)


def summarize_response(response, duration, stage_name, company=None):
    raw = response.model_dump()

    web_search_calls = sum(
        1 for item in response.output
        if getattr(item, "type", None) == "web_search_call"
    )

    code_items = [
        item for item in response.output
        if getattr(item, "type", None) == "code_interpreter_call"
    ]
    code_interpreter_calls = len(code_items)

    code_interpreter_codes = [
        getattr(item, "code", None)
        for item in code_items
        if getattr(item, "code", None)
    ]

    container_ids = sorted({
        getattr(item, "container_id", None)
        for item in code_items
        if getattr(item, "container_id", None)
    })

    web_search_requests = (
        raw.get("tool_usage", {})
        .get("web_search", {})
        .get("num_requests", 0)
    )

    incomplete_reason = None
    if response.status != "completed" and response.incomplete_details:
        incomplete_reason = response.incomplete_details.reason

    usage = response.usage
    input_details = getattr(usage, "input_tokens_details", None)
    cached_tokens = 0
    cache_write_tokens = 0
    if input_details is not None:
        cached_tokens = getattr(input_details, "cached_tokens", 0) or 0
        cache_write_tokens = getattr(input_details, "cache_write_tokens", 0) or 0

    return {
        "stage": stage_name,
        "company": company,
        "status": response.status,
        "incomplete_reason": incomplete_reason,
        "duration_seconds": duration,
        "input_tokens": usage.input_tokens,
        "cached_input_tokens": cached_tokens,
        "cache_write_tokens": cache_write_tokens,
        "output_tokens": usage.output_tokens,
        "total_tokens": usage.total_tokens,
        "web_search_calls": web_search_calls,
        "web_search_requests": web_search_requests,
        "code_interpreter_calls": code_interpreter_calls,
        "tool_calls": web_search_calls + code_interpreter_calls,
        "code_interpreter_container_count": len(container_ids),
        "code_interpreter_container_ids": container_ids,
        "code_interpreter_codes": code_interpreter_codes,
        "output_text": response.output_text,
        "raw_response": raw,
    }


def execute_call(
    *,
    stage_name,
    instructions,
    input_text,
    tools=None,
    max_tool_calls=None,
    include=None,
    company=None,
):
    label = stage_name.upper()
    if company:
        label += f" – {company}"
    print(f"\n--- S2 v2 STAGE: {label} ---")

    kwargs = {
        "model": MODEL,
        "reasoning": {"effort": REASONING_EFFORT},
        "text": {"verbosity": TEXT_VERBOSITY},
        "instructions": instructions,
        "input": input_text,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "store": False,
    }

    if tools:
        kwargs["tools"] = tools
    if max_tool_calls is not None:
        kwargs["max_tool_calls"] = max_tool_calls
    if include:
        kwargs["include"] = include

    started = time.perf_counter()
    response = client.responses.create(**kwargs)
    duration = time.perf_counter() - started

    info = summarize_response(
        response, duration, stage_name, company=company
    )

    print("Status:", info["status"])
    print("Duration:", round(info["duration_seconds"], 2), "seconds")
    print("Tokens:", info["total_tokens"])
    print("Tool calls:", info["tool_calls"])
    if tools:
        print("  Web search calls:", info["web_search_calls"])
        print("  Web search requests:", info["web_search_requests"])
        print("  Code Interpreter calls:", info["code_interpreter_calls"])

    if response.status != "completed":
        raise RuntimeError(
            f"S2 v2 stage '{label}' did not complete. "
            f"Reason: {info['incomplete_reason']}"
        )
    return info


def run_s2(run_number, official=False):
    if run_number not in (1, 2, 3):
        raise ValueError("run_number must be 1, 2, or 3.")

    official_path = OUTPUT_DIR / f"run_{run_number}_v2.json"
    if official and official_path.exists():
        raise FileExistsError(f"Official S2 run already exists: {official_path}")
    if TASK_SHA256 != "f49518c435a2a41f6cdfb97c3dc1761df7f47b0c7fd7d486f80fd0ee9c45df77":
        raise RuntimeError("Case 2 v2 frozen S0 task hash mismatch")
    if STAGE_SHA256 != "75bf5e9cc1ff57ef1744498b885ad65d18ee6132abd00ff382880d901a1590c5":
        raise RuntimeError("Case 2 S2 stage instructions hash mismatch")
    print(f"\nSTARTING {'OFFICIAL' if official else 'DRY'} S2 v2 RUN {run_number}")
    print("Workflow:", STAGE_CONFIG["design"])
    print("Task prompt:", TASK_PROMPT_PATH)
    print("Task SHA256:", TASK_SHA256)
    print("Stage prompts:", STAGE_PROMPTS_PATH)
    print("Stage SHA256:", STAGE_SHA256)
    print("Research max tool calls per topic:", COMPANY_RESEARCH_MAX_TOOL_CALLS)

    workflow_started = time.perf_counter()
    stage_logs = []
    evidence_packs = {}
    plan = None
    normalized_dataset = None
    calculation_pack = None
    final_answer = None

    try:
        # 1. PLAN
        plan_log = execute_call(
            stage_name="plan",
            instructions=STAGES["plan"],
            input_text=frozen_task_block(),
        )
        stage_logs.append(plan_log)
        plan = plan_log["output_text"]

        # 2. FIVE SPECIALIZED LEAR SUBJECT RESEARCH WORKERS
        for company in COMPANIES:
            research_log = execute_call(
                stage_name="company_research",
                company=f"{company['name']}",
                instructions=STAGES["company_research"],
                input_text=build_company_research_input(company, plan),
                tools=[WEB_TOOL],
                max_tool_calls=COMPANY_RESEARCH_MAX_TOOL_CALLS,
                include=["web_search_call.action.sources"],
            )
            stage_logs.append(research_log)
            evidence_packs[company["key"]] = research_log["output_text"]

        # 3. EXTRACT / NORMALIZE
        extract_log = execute_call(
            stage_name="extract",
            instructions=STAGES["extract"],
            input_text=build_extract_input(evidence_packs),
        )
        stage_logs.append(extract_log)
        normalized_dataset = extract_log["output_text"]

        # 4. CALCULATE
        calculate_log = execute_call(
            stage_name="calculate",
            instructions=STAGES["calculate"],
            input_text=build_calculate_input(normalized_dataset),
            tools=[CODE_TOOL],
            max_tool_calls=CALCULATE_MAX_TOOL_CALLS,
            include=["code_interpreter_call.outputs"],
        )
        stage_logs.append(calculate_log)
        calculation_pack = calculate_log["output_text"]

        # 5. FINALIZE
        finalize_log = execute_call(
            stage_name="finalize",
            instructions=STAGES["finalize"],
            input_text=build_finalize_input(
                evidence_packs, normalized_dataset, calculation_pack
            ),
        )
        stage_logs.append(finalize_log)
        final_answer = finalize_log["output_text"]

    except Exception as exc:
        total_duration = time.perf_counter() - workflow_started
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        failure_record = {
            "system": "S2",
            "workflow_version": STAGE_CONFIG["workflow_version"],
            "run": run_number,
            "official": official,
            "status": "technical_failure",
            "eligible_for_evaluation": False,
            "error": repr(exc),
            "timestamp": datetime.now().isoformat(),
            "workflow": STAGE_CONFIG["design"],
            "model": MODEL,
            "task_prompt_sha256": TASK_SHA256,
            "stage_prompts_sha256": STAGE_SHA256,
            "duration_seconds": total_duration,
            "stages_completed": len(stage_logs),
            "stage_logs": stage_logs,
        }
        path = OUTPUT_DIR / (
            f"{'official' if official else 'dryrun'}_v2_attempt_"
            f"{run_number}_technical_failure_{timestamp}.json"
        )
        path.write_text(
            json.dumps(
                failure_record,
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        print("\nTechnical failure saved as:", path)
        raise

    total_duration = time.perf_counter() - workflow_started

    totals = {
        "model_invocations": len(stage_logs),
        "input_tokens": sum(x["input_tokens"] for x in stage_logs),
        "cached_input_tokens": sum(x["cached_input_tokens"] for x in stage_logs),
        "cache_write_tokens": sum(x["cache_write_tokens"] for x in stage_logs),
        "output_tokens": sum(x["output_tokens"] for x in stage_logs),
        "total_tokens": sum(x["total_tokens"] for x in stage_logs),
        "tool_calls": sum(x["tool_calls"] for x in stage_logs),
        "web_search_calls": sum(x["web_search_calls"] for x in stage_logs),
        "web_search_requests": sum(x["web_search_requests"] for x in stage_logs),
        "code_interpreter_calls": sum(
            x["code_interpreter_calls"] for x in stage_logs
        ),
        "code_interpreter_container_count": sum(
            x["code_interpreter_container_count"] for x in stage_logs
        ),
    }

    result = {
        "system": "S2",
        "workflow_version": STAGE_CONFIG["workflow_version"],
        "run": run_number,
        "official": official,
        "status": "completed",
        "eligible_for_evaluation": bool(official),
        "timestamp": datetime.now().isoformat(),
        "workflow": STAGE_CONFIG["design"],
        "model": MODEL,
        "task_prompt_file": str(TASK_PROMPT_PATH),
        "task_prompt_sha256": TASK_SHA256,
        "stage_prompts_file": str(STAGE_PROMPTS_PATH),
        "stage_prompts_sha256": STAGE_SHA256,
        "configuration": {
            "reasoning_effort": REASONING_EFFORT,
            "text_verbosity": TEXT_VERBOSITY,
            "web_search_context_size": "low",
            "web_search_return_token_budget": "default",
            "allowed_domains": ["sec.gov", "stockanalysis.com"],
            "topic_research_max_tool_calls_each":
                COMPANY_RESEARCH_MAX_TOOL_CALLS,
            "number_of_topic_research_workers": len(COMPANIES),
            "calculate_max_tool_calls": CALCULATE_MAX_TOOL_CALLS,
            "code_interpreter": True,
            "code_interpreter_container": "auto",
            "max_output_tokens_per_response": MAX_OUTPUT_TOKENS,
            "store": False,
            "previous_response_id": None,
            "independent_reviewer": False,
            "verification_stage": False,
            "correction_loop": False,
            "resource_budget_note": (
                "Additional research interactions are treated as part of "
                "the orchestrated-agent resource overhead and are measured."
            ),
        },
        "duration_seconds": total_duration,
        **totals,
        "stage_outputs": {
            "plan": plan,
            "company_research": evidence_packs,
            "extract": normalized_dataset,
            "calculate": calculation_pack,
            "finalize": final_answer,
        },
        "answer": final_answer,
        "stage_logs": stage_logs,
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if official:
        output_path = OUTPUT_DIR / f"run_{run_number}_v2.json"
        if output_path.exists():
            raise FileExistsError(
                f"{output_path} already exists. "
                "Do not overwrite an official S2 v2 run."
            )
    else:
        output_path = OUTPUT_DIR / f"dryrun_v2_completed_{timestamp}.json"

    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    print("\n================ FINAL S2 v2 ANSWER ================\n")
    print(final_answer)

    print("\n--- S2 v2 RUN INFORMATION ---")
    print("System: S2")
    print("Workflow version:", STAGE_CONFIG["workflow_version"])
    print("Run:", run_number)
    print("Official:", official)
    print("Status: completed")
    print("Eligible for evaluation:", result["eligible_for_evaluation"])
    print("Model invocations:", totals["model_invocations"])
    print("Workflow duration:", round(total_duration, 2), "seconds")
    print("Total input tokens:", totals["input_tokens"])
    print("Cached input tokens:", totals["cached_input_tokens"])
    print("Cache write tokens:", totals["cache_write_tokens"])
    print("Total output tokens:", totals["output_tokens"])
    print("Total tokens:", totals["total_tokens"])
    print("Total tool calls:", totals["tool_calls"])
    print("Web search calls:", totals["web_search_calls"])
    print("Web search requests:", totals["web_search_requests"])
    print("Code Interpreter calls:", totals["code_interpreter_calls"])
    print("Saved as:", output_path)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the S2 v2 Research Agent benchmark."
    )
    parser.add_argument(
        "--run",
        type=int,
        required=True,
        choices=[1, 2, 3],
    )
    parser.add_argument(
        "--official",
        action="store_true",
        help="Save as an official S2 v2 experiment run.",
    )
    args = parser.parse_args()
    run_s2(args.run, official=args.official)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Case 2 v2 S2 Research Agent, Case1 architecture")
    parser.add_argument("--run", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--official", action="store_true")
    args = parser.parse_args()
    run_s2(args.run, official=args.official)
