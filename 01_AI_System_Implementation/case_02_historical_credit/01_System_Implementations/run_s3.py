from openai import OpenAI
from pathlib import Path
import argparse
import hashlib
import json
import re
import time
from datetime import datetime

client = OpenAI()

# ------------------------------------------------------------
# Frozen model/config carried over from S2 v2
# ------------------------------------------------------------
MODEL = "gpt-5.6-terra"
REASONING_EFFORT = "low"
TEXT_VERBOSITY = "low"

BASE_DIR = Path(__file__).resolve().parent

TASK_PROMPT_PATH = BASE_DIR / "prompts" / "S0 Prompt.txt"
S2_STAGE_PROMPTS_PATH = BASE_DIR / "prompts" / "S2 Stage Instructions v2.json"
S3_STAGE_PROMPTS_PATH = BASE_DIR / "prompts" / "S3 Stage Instructions v1.json"
FIELD_MAP_PATH = BASE_DIR / "prompts" / "S3 Reviewer Field Map.json"

OUTPUT_DIR = BASE_DIR / "outputs S3"

# Exact frozen hashes from the final S2 v2 experiment configuration.
EXPECTED_TASK_SHA256 = "f49518c435a2a41f6cdfb97c3dc1761df7f47b0c7fd7d486f80fd0ee9c45df77"
EXPECTED_S2_STAGE_SHA256 = "75bf5e9cc1ff57ef1744498b885ad65d18ee6132abd00ff382880d901a1590c5"

TASK_PROMPT = TASK_PROMPT_PATH.read_text(encoding="utf-8")
S2_CONFIG = json.loads(S2_STAGE_PROMPTS_PATH.read_text(encoding="utf-8"))
S3_CONFIG = json.loads(S3_STAGE_PROMPTS_PATH.read_text(encoding="utf-8"))
FIELD_MAP = json.loads(FIELD_MAP_PATH.read_text(encoding="utf-8"))

S2_STAGES = S2_CONFIG["stages"]
S3_STAGES = S3_CONFIG["stages"]
COMPANIES = S2_CONFIG["research_topics"]

TASK_SHA256 = hashlib.sha256(TASK_PROMPT.encode("utf-8")).hexdigest()
S2_STAGE_SHA256 = hashlib.sha256(S2_STAGE_PROMPTS_PATH.read_bytes()).hexdigest()
S3_STAGE_SHA256 = hashlib.sha256(S3_STAGE_PROMPTS_PATH.read_bytes()).hexdigest()
FIELD_MAP_SHA256 = hashlib.sha256(FIELD_MAP_PATH.read_bytes()).hexdigest()

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# Same tool definitions used in S2 v2
# ------------------------------------------------------------
WEB_TOOL = {
    "type": "web_search",
    "search_context_size": "low",
    "filters": {
        "allowed_domains": [
            "sec.gov",
            "stockanalysis.com",
        ]
    },
}

CODE_TOOL = {
    "type": "code_interpreter",
    "container": {"type": "auto"},
}

# Frozen S2 v2 analyst budgets
COMPANY_RESEARCH_MAX_TOOL_CALLS = 8
CALCULATE_MAX_TOOL_CALLS = 4

# New S3 capability budgets
# Reviewer gets enough room to inspect cited filings and independently recompute.
REVIEW_MAX_TOOL_CALLS = 28

# Exactly one correction pass; focused only on reviewer-rejected items.
CORRECTION_MAX_TOOL_CALLS = 14

# S2 stages keep the same output ceiling as S2 v2.
S2_MAX_OUTPUT_TOKENS = 8000

# Reviewer/correction reports can be longer because the reviewer must cover 100 fields.
REVIEW_MAX_OUTPUT_TOKENS = 12000
CORRECTION_MAX_OUTPUT_TOKENS = 12000
FINAL_MAX_OUTPUT_TOKENS = 8000


def verify_frozen_inputs():
    problems = []

    if TASK_SHA256 != EXPECTED_TASK_SHA256:
        problems.append(
            f"Frozen task prompt hash mismatch.\n"
            f"Expected: {EXPECTED_TASK_SHA256}\n"
            f"Actual:   {TASK_SHA256}"
        )

    if S2_STAGE_SHA256 != EXPECTED_S2_STAGE_SHA256:
        problems.append(
            f"Frozen S2 stage-prompt hash mismatch.\n"
            f"Expected: {EXPECTED_S2_STAGE_SHA256}\n"
            f"Actual:   {S2_STAGE_SHA256}"
        )

    if S2_CONFIG.get("workflow_version") != "2.0":
        problems.append(
            f"Expected S2 workflow_version 2.0, got "
            f"{S2_CONFIG.get('workflow_version')!r}"
        )

    if len(COMPANIES) != 5:
        problems.append(f"Expected 5 S2 research topics, got {len(COMPANIES)}")

    if len(FIELD_MAP.get("fields", [])) != 100:
        problems.append(
            f"Expected 100 reviewer fields, got "
            f"{len(FIELD_MAP.get('fields', []))}"
        )

    expected_ids = ([f"F{i:02d}" for i in range(1, 69)]
        + [f"N{i:02d}" for i in range(1, 13)]
        + [f"D{i:02d}" for i in range(1, 11)]
        + [f"C{i:02d}" for i in range(1, 11)])
    actual_ids = [f.get("field_id") for f in FIELD_MAP.get("fields", [])]
    if actual_ids != expected_ids:
        problems.append("Reviewer map must list exactly the frozen 100 IDs in order")

    if problems:
        raise RuntimeError(
            "S3 will not run because frozen experimental inputs changed:\n\n"
            + "\n\n".join(problems)
        )


def frozen_task_block():
    return (
        "=== FROZEN BENCHMARK TASK ===\n"
        + TASK_PROMPT
        + "\n=== END FROZEN BENCHMARK TASK ===\n"
    )


def field_map_block():
    return (
        "=== FROZEN 100-FIELD REVIEW MAP ===\n"
        + json.dumps(FIELD_MAP, ensure_ascii=False, indent=2)
        + "\n=== END REVIEW MAP ===\n"
    )


def build_company_research_input(company, plan):
    return (
        frozen_task_block()
        + "\n=== EXECUTION PLAN ===\n" + plan
        + "\n=== ASSIGNED LEAR RESEARCH TOPIC ===\n"
        + company["name"] + "\n"
        + "\n=== EXCLUSIVE TOPIC SCOPE ===\n" + company["scope"] + "\n"
        + "Research only this topic about Lear Corporation. "
          "Complete each raw-input requirement within the allotted budget."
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


def build_initial_finalize_input(
    evidence_packs,
    normalized_dataset,
    calculation_pack,
):
    parts = [frozen_task_block()]
    for company in COMPANIES:
        parts.append(
            f"\n=== EVIDENCE PACK: {company['name']} ===\n"
            + evidence_packs[company["key"]]
        )
    parts.append("\n=== NORMALIZED DATASET ===\n" + normalized_dataset)
    parts.append("\n=== CALCULATION PACK ===\n" + calculation_pack)
    return "\n".join(parts)


def build_review_input(
    analyst_output,
    evidence_packs,
    normalized_dataset,
    calculation_pack,
):
    parts = [
        frozen_task_block(),
        field_map_block(),
        "\n=== FIRST-PASS ANALYST FINAL ANSWER ===\n" + analyst_output,
    ]

    for company in COMPANIES:
        parts.append(
            f"\n=== ANALYST EVIDENCE PACK: {company['name']} ===\n"
            + evidence_packs[company["key"]]
        )

    parts.append(
        "\n=== ANALYST NORMALIZED DATASET ===\n" + normalized_dataset
    )
    parts.append(
        "\n=== ANALYST CALCULATION PACK ===\n" + calculation_pack
    )
    return "\n".join(parts)


def build_correction_input(
    analyst_output,
    evidence_packs,
    normalized_dataset,
    calculation_pack,
    reviewer_report,
):
    parts = [
        frozen_task_block(),
        field_map_block(),
        "\n=== FIRST-PASS ANALYST FINAL ANSWER ===\n" + analyst_output,
        "\n=== INDEPENDENT REVIEWER REPORT ===\n" + reviewer_report,
    ]

    for company in COMPANIES:
        parts.append(
            f"\n=== FIRST-PASS EVIDENCE PACK: {company['name']} ===\n"
            + evidence_packs[company["key"]]
        )

    parts.append(
        "\n=== FIRST-PASS NORMALIZED DATASET ===\n" + normalized_dataset
    )
    parts.append(
        "\n=== FIRST-PASS CALCULATION PACK ===\n" + calculation_pack
    )
    return "\n".join(parts)


def build_final_input(
    analyst_output,
    reviewer_report,
    correction_pack,
):
    return (
        frozen_task_block()
        + "\n=== FIRST-PASS ANALYST FINAL ANSWER ===\n"
        + analyst_output
        + "\n=== INDEPENDENT REVIEWER REPORT ===\n"
        + reviewer_report
        + "\n=== SINGLE CORRECTION PACK ===\n"
        + correction_pack
    )


def reviewer_diagnostics(report_text):
    expected_ids = [f["field_id"] for f in FIELD_MAP["fields"]]
    present = []
    missing = []

    for field_id in expected_ids:
        if re.search(rf"\b{re.escape(field_id)}\b", report_text):
            present.append(field_id)
        else:
            missing.append(field_id)

    # Best-effort counts; final thesis scoring should still be done from
    # the explicit reviewer rows, not solely from these regex summaries.
    accept_count = len(re.findall(r"\|\s*ACCEPT\s*\|", report_text, flags=re.I))
    reject_count = len(re.findall(r"\|\s*REJECT\s*\|", report_text, flags=re.I))

    return {
        "reviewer_field_coverage": len(present),
        "reviewer_fields_present": present,
        "reviewer_fields_missing": missing,
        "reviewer_accept_rows_detected": accept_count,
        "reviewer_reject_rows_detected": reject_count,
    }


def summarize_response(response, duration, stage_name, company=None):
    raw = response.model_dump()

    web_search_calls = sum(
        1
        for item in response.output
        if getattr(item, "type", None) == "web_search_call"
    )

    code_items = [
        item
        for item in response.output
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
    max_output_tokens=8000,
    company=None,
):
    label = stage_name.upper()
    if company:
        label += f" – {company}"

    print(f"\n--- S3 STAGE: {label} ---")

    kwargs = {
        "model": MODEL,
        "reasoning": {"effort": REASONING_EFFORT},
        "text": {"verbosity": TEXT_VERBOSITY},
        "instructions": instructions,
        "input": input_text,
        "max_output_tokens": max_output_tokens,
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
        response,
        duration,
        stage_name,
        company=company,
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
            f"S3 stage '{label}' did not complete. "
            f"Reason: {info['incomplete_reason']}"
        )

    return info


def run_s3(run_number, official=False):
    if run_number not in (1, 2, 3):
        raise ValueError("run_number must be 1, 2, or 3.")

    verify_frozen_inputs()

    # Prevent duplicate billable runs BEFORE starting the 12-stage workflow.
    official_path = OUTPUT_DIR / f"run_{run_number}_s3v1.json"
    if official and official_path.exists():
        raise FileExistsError(f"Official S3 run already exists: {official_path}")

    print(f"\nSTARTING {'OFFICIAL' if official else 'DRY'} S3 v1 RUN {run_number}")
    print("Workflow:", S3_CONFIG["design"])
    print("Task SHA256:", TASK_SHA256)
    print("S2 stage SHA256:", S2_STAGE_SHA256)
    print("S3 stage SHA256:", S3_STAGE_SHA256)
    print("Reviewer field-map SHA256:", FIELD_MAP_SHA256)
    print("Frozen S2 analyst research budget/company:", COMPANY_RESEARCH_MAX_TOOL_CALLS)
    print("Reviewer max tool calls:", REVIEW_MAX_TOOL_CALLS)
    print("Correction max tool calls:", CORRECTION_MAX_TOOL_CALLS)

    workflow_started = time.perf_counter()
    stage_logs = []

    plan = None
    evidence_packs = {}
    normalized_dataset = None
    calculation_pack = None
    analyst_output = None
    reviewer_report = None
    correction_pack = None
    final_answer = None

    try:
        # --------------------------------------------------------
        # S2 v2 ANALYST PIPELINE — intentionally unchanged
        # --------------------------------------------------------

        # 1) PLAN
        plan_log = execute_call(
            stage_name="plan",
            instructions=S2_STAGES["plan"],
            input_text=frozen_task_block(),
            max_output_tokens=S2_MAX_OUTPUT_TOKENS,
        )
        stage_logs.append(plan_log)
        plan = plan_log["output_text"]

        # 2-6) FIVE SPECIALIZED LEAR SUBJECT RESEARCH WORKERS
        for company in COMPANIES:
            research_log = execute_call(
                stage_name="company_research",
                company=f"{company['name']}",
                instructions=S2_STAGES["company_research"],
                input_text=build_company_research_input(company, plan),
                tools=[WEB_TOOL],
                max_tool_calls=COMPANY_RESEARCH_MAX_TOOL_CALLS,
                include=["web_search_call.action.sources"],
                max_output_tokens=S2_MAX_OUTPUT_TOKENS,
            )
            stage_logs.append(research_log)
            evidence_packs[company["key"]] = research_log["output_text"]

        # 7) EXTRACT / NORMALIZE
        extract_log = execute_call(
            stage_name="extract",
            instructions=S2_STAGES["extract"],
            input_text=build_extract_input(evidence_packs),
            max_output_tokens=S2_MAX_OUTPUT_TOKENS,
        )
        stage_logs.append(extract_log)
        normalized_dataset = extract_log["output_text"]

        # 8) CALCULATE
        calculate_log = execute_call(
            stage_name="calculate",
            instructions=S2_STAGES["calculate"],
            input_text=build_calculate_input(normalized_dataset),
            tools=[CODE_TOOL],
            max_tool_calls=CALCULATE_MAX_TOOL_CALLS,
            include=["code_interpreter_call.outputs"],
            max_output_tokens=S2_MAX_OUTPUT_TOKENS,
        )
        stage_logs.append(calculate_log)
        calculation_pack = calculate_log["output_text"]

        # 9) FIRST-PASS FINALIZE = ANALYST OUTPUT
        analyst_finalize_log = execute_call(
            stage_name="analyst_finalize",
            instructions=S2_STAGES["finalize"],
            input_text=build_initial_finalize_input(
                evidence_packs,
                normalized_dataset,
                calculation_pack,
            ),
            max_output_tokens=S2_MAX_OUTPUT_TOKENS,
        )
        stage_logs.append(analyst_finalize_log)
        analyst_output = analyst_finalize_log["output_text"]

        # --------------------------------------------------------
        # NEW S3 CAPABILITY
        # --------------------------------------------------------

        # 10) INDEPENDENT REVIEWER
        verify_log = execute_call(
            stage_name="independent_review",
            instructions=S3_STAGES["verify"],
            input_text=build_review_input(
                analyst_output,
                evidence_packs,
                normalized_dataset,
                calculation_pack,
            ),
            tools=[WEB_TOOL, CODE_TOOL],
            max_tool_calls=REVIEW_MAX_TOOL_CALLS,
            include=[
                "web_search_call.action.sources",
                "code_interpreter_call.outputs",
            ],
            max_output_tokens=REVIEW_MAX_OUTPUT_TOKENS,
        )
        stage_logs.append(verify_log)
        reviewer_report = verify_log["output_text"]
        review_diag = reviewer_diagnostics(reviewer_report)

        print(
            "Reviewer field coverage:",
            f"{review_diag['reviewer_field_coverage']}/100"
        )
        if review_diag["reviewer_fields_missing"]:
            print(
                "Reviewer missing field IDs:",
                ", ".join(review_diag["reviewer_fields_missing"])
            )
            print(
                "NOTE: This is logged as reviewer performance and does NOT "
                "trigger an automatic rerun."
            )

        # 11) ONE CORRECTION PASS
        correction_log = execute_call(
            stage_name="single_correction",
            instructions=S3_STAGES["correct"],
            input_text=build_correction_input(
                analyst_output,
                evidence_packs,
                normalized_dataset,
                calculation_pack,
                reviewer_report,
            ),
            tools=[WEB_TOOL, CODE_TOOL],
            max_tool_calls=CORRECTION_MAX_TOOL_CALLS,
            include=[
                "web_search_call.action.sources",
                "code_interpreter_call.outputs",
            ],
            max_output_tokens=CORRECTION_MAX_OUTPUT_TOKENS,
        )
        stage_logs.append(correction_log)
        correction_pack = correction_log["output_text"]

        # 12) FINAL ASSEMBLY — NO MORE TOOLS / NO RE-REVIEW
        final_log = execute_call(
            stage_name="finalize",
            instructions=S3_STAGES["finalize"],
            input_text=build_final_input(
                analyst_output,
                reviewer_report,
                correction_pack,
            ),
            max_output_tokens=FINAL_MAX_OUTPUT_TOKENS,
        )
        stage_logs.append(final_log)
        final_answer = final_log["output_text"]

    except Exception as exc:
        total_duration = time.perf_counter() - workflow_started
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        failure_record = {
            "system": "S3",
            "workflow_version": S3_CONFIG["workflow_version"],
            "run": run_number,
            "official": official,
            "status": "technical_failure",
            "eligible_for_evaluation": False,
            "error": repr(exc),
            "timestamp": datetime.now().isoformat(),
            "workflow": S3_CONFIG["design"],
            "model": MODEL,
            "task_prompt_sha256": TASK_SHA256,
            "s2_stage_prompts_sha256": S2_STAGE_SHA256,
            "s3_stage_prompts_sha256": S3_STAGE_SHA256,
            "reviewer_field_map_sha256": FIELD_MAP_SHA256,
            "duration_seconds": total_duration,
            "stages_completed": len(stage_logs),
            "stage_logs": stage_logs,
        }

        path = OUTPUT_DIR / (
            f"{'official' if official else 'dryrun'}_s3v1_attempt_"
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

    review_diag = reviewer_diagnostics(reviewer_report)

    result = {
        "system": "S3",
        "workflow_version": S3_CONFIG["workflow_version"],
        "run": run_number,
        "official": official,
        "status": "completed",
        "eligible_for_evaluation": bool(official),
        "timestamp": datetime.now().isoformat(),
        "workflow": S3_CONFIG["design"],
        "model": MODEL,

        "task_prompt_file": str(TASK_PROMPT_PATH),
        "task_prompt_sha256": TASK_SHA256,
        "s2_stage_prompts_file": str(S2_STAGE_PROMPTS_PATH),
        "s2_stage_prompts_sha256": S2_STAGE_SHA256,
        "s3_stage_prompts_file": str(S3_STAGE_PROMPTS_PATH),
        "s3_stage_prompts_sha256": S3_STAGE_SHA256,
        "reviewer_field_map_file": str(FIELD_MAP_PATH),
        "reviewer_field_map_sha256": FIELD_MAP_SHA256,

        "configuration": {
            "reasoning_effort": REASONING_EFFORT,
            "text_verbosity": TEXT_VERBOSITY,

            "s2_analyst_pipeline_frozen": True,
            "s2_topic_research_max_tool_calls_each":
                COMPANY_RESEARCH_MAX_TOOL_CALLS,
            "s2_calculate_max_tool_calls":
                CALCULATE_MAX_TOOL_CALLS,

            "web_search_context_size": "low",
            "allowed_domains": ["sec.gov", "stockanalysis.com"],
            "code_interpreter_container": "auto",

            "reviewer_max_tool_calls": REVIEW_MAX_TOOL_CALLS,
            "reviewer_has_web_search": True,
            "reviewer_has_code_interpreter": True,
            "reviewer_gold_access": False,
            "reviewer_numeric_tolerance": "1% relative error; USDm zero residual absolute tolerance 0.1",

            "correction_max_tool_calls": CORRECTION_MAX_TOOL_CALLS,
            "correction_passes": 1,
            "correction_has_web_search": True,
            "correction_has_code_interpreter": True,

            "second_review_after_correction": False,
            "iterative_review_correction_loop": False,

            "store": False,
            "previous_response_id": None,
        },

        "duration_seconds": total_duration,
        **totals,

        "reviewer_diagnostics": review_diag,

        "stage_outputs": {
            "plan": plan,
            "company_research": evidence_packs,
            "extract": normalized_dataset,
            "calculate": calculation_pack,

            # Critical for S3 evaluation:
            "analyst_output": analyst_output,
            "reviewer_report": reviewer_report,
            "correction_pack": correction_pack,
            "finalize": final_answer,
        },

        # Convenience aliases for evaluation.
        "analyst_output": analyst_output,
        "reviewer_report": reviewer_report,
        "correction_pack": correction_pack,
        "answer": final_answer,

        "stage_logs": stage_logs,
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if official:
        output_path = OUTPUT_DIR / f"run_{run_number}_s3v1.json"
        if output_path.exists():
            raise FileExistsError(
                f"{output_path} already exists. "
                "Do not overwrite an official S3 run."
            )
    else:
        output_path = OUTPUT_DIR / f"dryrun_s3v1_completed_{timestamp}.json"

    output_path.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    print("\n================ FIRST-PASS ANALYST ANSWER ================\n")
    print(analyst_output)

    print("\n================ INDEPENDENT REVIEWER REPORT ================\n")
    print(reviewer_report)

    print("\n================ FINAL S3 ANSWER ================\n")
    print(final_answer)

    print("\n--- S3 v1 RUN INFORMATION ---")
    print("System: S3")
    print("Workflow version:", S3_CONFIG["workflow_version"])
    print("Run:", run_number)
    print("Official:", official)
    print("Status: completed")
    print("Eligible for evaluation:", result["eligible_for_evaluation"])
    print("Model invocations:", totals["model_invocations"])
    print("Workflow duration:", round(total_duration, 2), "seconds")
    print("Total input tokens:", totals["input_tokens"])
    print("Cached input tokens:", totals["cached_input_tokens"])
    print("Total output tokens:", totals["output_tokens"])
    print("Total tokens:", totals["total_tokens"])
    print("Total tool calls:", totals["tool_calls"])
    print("Web search calls:", totals["web_search_calls"])
    print("Web search requests:", totals["web_search_requests"])
    print("Code Interpreter calls:", totals["code_interpreter_calls"])
    print("Reviewer field coverage:", review_diag["reviewer_field_coverage"], "/ 100")
    print("Saved as:", output_path)

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the S3 Verified Research Agent benchmark."
    )
    parser.add_argument(
        "--run",
        type=int,
        required=True,
        choices=[1, 2, 3],
        help="Run number: 1, 2, or 3.",
    )
    parser.add_argument(
        "--official",
        action="store_true",
        help="Save as an official S3 v1 experiment run.",
    )

    args = parser.parse_args()
    run_s3(args.run, official=args.official)
