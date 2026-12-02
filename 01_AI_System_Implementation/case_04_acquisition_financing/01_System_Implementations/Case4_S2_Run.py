#!/usr/bin/env python3
"""Case 4 — S2: Case-1/2-style staged Research Agent (Case-2 S2 v2 topology).

Nine stateless model invocations: Plan; five topic-specific web research workers;
Extract/normalize; calculate using Code Interpreter; first-pass Finalize.
NO reviewer, no correction loop, no gold/evaluation/prior-run file access.

Usage:
    python Case4_S2_Run.py --mode check
    python Case4_S2_Run.py --mode pilot --run 1
    python Case4_S2_Run.py --mode official --run 1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from Case4_S0_Validate import analyze_answer, check_prompt_fields

BASE_DIR = Path(__file__).resolve().parent
PROMPT_FILE = BASE_DIR / 'Case4_Benchmark_Prompt_v2.txt'
STAGE_FILE = BASE_DIR / 'Case4_S2_Stage_Instructions_v1.json'
OUTPUT_DIR = BASE_DIR / 'Case4_S2_Outputs'

# The exact SAME official Case-4 benchmark prompt as S0 and S1.
EXPECTED_PROMPT_SHA256 = '5298ea7184ac698e78c502eca6697d17c01b354f10bf784d3b8a8fb598e76ebe'
# Frozen after adapting the Case-2 S2 stage instructions to Case 4.
EXPECTED_STAGE_SHA256 = '59b77271680ec7c2d356ca94af734c48000abbc051738a7cf8b95e96f13106e9'

MODEL = 'gpt-5.6-terra'
REASONING_EFFORT = 'low'
TEXT_VERBOSITY = 'low'
WEB_SEARCH_CONTEXT_SIZE = 'low'
# Same staged-tool budgets as Case 2 S2 v2.
RESEARCH_MAX_TOOL_CALLS = 8  # Per research topic / worker.
CALCULATE_MAX_TOOL_CALLS = 4
# Case 4 requires 166 structured fields and a <=650-word financing assessment.
MAX_OUTPUT_TOKENS_STAGE = 8000
# Keep the proven Case-3 S2 extraction headroom to avoid length-related technical failures;
# benchmark prompt, stage topology, and worker tool budgets remain unchanged.
MAX_OUTPUT_TOKENS_EXTRACT = 20000
MAX_OUTPUT_TOKENS_CALCULATE = 16000
MAX_OUTPUT_TOKENS_FINAL = 16000

# No domain whitelist: Case-4 task explicitly permits Lear IR and contemporary
# automotive-industry materials, matching the source universe available to S0/S1.
WEB_TOOL = {'type': 'web_search', 'search_context_size': WEB_SEARCH_CONTEXT_SIZE}
CODE_TOOL = {'type': 'code_interpreter', 'container': {'type': 'auto'}}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_timestamp() -> str:
    return datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_frozen():
    if not PROMPT_FILE.is_file() or not STAGE_FILE.is_file():
        raise FileNotFoundError(f'Both {PROMPT_FILE.name} and {STAGE_FILE.name} are required')
    prompt_bytes = PROMPT_FILE.read_bytes()
    stage_bytes = STAGE_FILE.read_bytes()
    task_hash, stage_hash = sha256(prompt_bytes), sha256(stage_bytes)
    if task_hash != EXPECTED_PROMPT_SHA256:
        raise RuntimeError(f'FROZEN TASK PROMPT CHANGED: {task_hash}; expected {EXPECTED_PROMPT_SHA256}')
    if stage_hash != EXPECTED_STAGE_SHA256:
        raise RuntimeError(f'FROZEN S2 STAGE INSTRUCTIONS CHANGED: {stage_hash}; expected {EXPECTED_STAGE_SHA256}')
    stage_config = json.loads(stage_bytes.decode('utf-8'))
    topics = stage_config['research_topics']
    stages = stage_config['stages']
    if len(topics) != 5 or len({t['key'] for t in topics}) != 5:
        raise RuntimeError('S2 must have exactly five distinct research workers')
    if set(stages) != {'plan', 'company_research', 'extract', 'calculate', 'finalize'}:
        raise RuntimeError('Stage configuration does not match frozen Case 2 S2 design')
    prompt = prompt_bytes.decode('utf-8')
    if any(secret in prompt.lower() for secret in ('gold_reference.json', 'goldstandard.xlsx')):
        raise RuntimeError('Unexpected gold-file reference in frozen task')
    fields = check_prompt_fields(prompt)
    if not fields['valid']:
        raise RuntimeError(f'Frozen Case4 prompt field IDs changed or invalid: {fields}')
    return prompt, stage_config, task_hash, stage_hash


def frozen_task_block(prompt: str) -> str:
    return f'=== FROZEN CASE 4 BENCHMARK TASK ===\n{prompt}\n=== END FROZEN CASE 4 TASK ===\n'


def build_research_input(prompt: str, plan: str, topic: dict) -> str:
    return (frozen_task_block(prompt)
            + f'\n=== S2 FIRST-PASS EXECUTION PLAN ===\n{plan}'
            + f'\n=== ASSIGNED LEAR RESEARCH TOPIC ===\n{topic["name"]}'
            + f'\n=== EXCLUSIVE TOPIC SCOPE ===\n{topic["scope"]}'
            + '\nResearch ONLY the assigned first-pass topic; return the evidence pack with dated source URLs.')


def build_extract_input(prompt: str, topics: list, evidence: dict) -> str:
    chunks = [frozen_task_block(prompt)]
    for topic in topics:
        chunks.append(f'\n=== FIRST-PASS EVIDENCE PACK: {topic["name"]} ===\n{evidence[topic["key"]]}')
    return '\n'.join(chunks)


def build_calculate_input(prompt: str, normalized: str) -> str:
    return frozen_task_block(prompt) + '\n=== NORMALIZED SOURCE DATASET ===\n' + normalized


def build_finalize_input(prompt: str, topics: list, evidence: dict,
                         normalized: str, calculations: str) -> str:
    chunks = [frozen_task_block(prompt)]
    for topic in topics:
        chunks.append(f'\n=== FIRST-PASS EVIDENCE PACK: {topic["name"]} ===\n{evidence[topic["key"]]}')
    chunks.extend(['\n=== NORMALIZED SOURCE DATASET ===\n' + normalized,
                   '\n=== FINANCIAL CALCULATION PACK ===\n' + calculations])
    return '\n'.join(chunks)


def summarize_response(response: Any, duration: float, stage: str,
                       *, topic: str | None, input_hash: str) -> dict:
    raw = response.model_dump(mode='json')
    output = getattr(response, 'output', []) or []
    web = [i for i in output if getattr(i, 'type', None) == 'web_search_call']
    code = [i for i in output if getattr(i, 'type', None) == 'code_interpreter_call']
    container_ids = sorted({getattr(i, 'container_id') for i in code if getattr(i, 'container_id', None)})
    reason = None
    if response.status != 'completed' and getattr(response, 'incomplete_details', None):
        reason = getattr(response.incomplete_details, 'reason', None)
    usage = getattr(response, 'usage', None)
    details = getattr(usage, 'input_tokens_details', None)
    return {
        'stage': stage,
        'topic': topic,
        'status': response.status,
        'incomplete_reason': reason,
        'duration_seconds': duration,
        'input_sha256': input_hash,
        'input_tokens': getattr(usage, 'input_tokens', None),
        'cached_input_tokens': getattr(details, 'cached_tokens', 0) or 0,
        'cache_write_tokens': getattr(details, 'cache_write_tokens', 0) or 0,
        'output_tokens': getattr(usage, 'output_tokens', None),
        'total_tokens': getattr(usage, 'total_tokens', None),
        'web_search_calls': len(web),
        'web_search_requests': raw.get('tool_usage', {}).get('web_search', {}).get('num_requests', 0),
        'code_interpreter_calls': len(code),
        'tool_calls': len(web) + len(code),
        'code_interpreter_container_count': len(container_ids),
        'code_interpreter_container_ids': container_ids,
        'code_interpreter_codes': [getattr(i, 'code', None) for i in code if getattr(i, 'code', None)],
        'output_text': getattr(response, 'output_text', '') or '',
        'raw_response': raw,
    }


def execute_call(client: Any, *, stage: str, instructions: str, input_text: str,
                 tools: list | None = None, max_calls: int | None = None,
                 max_output_tokens: int = MAX_OUTPUT_TOKENS_STAGE,
                 topic: str | None = None) -> dict:
    label = f'{stage}: {topic}' if topic else stage
    print(f'\n=== Case 4 S2 STAGE {label} ===', flush=True)
    kwargs = {
        'model': MODEL,
        'reasoning': {'effort': REASONING_EFFORT},
        'text': {'verbosity': TEXT_VERBOSITY},
        'instructions': instructions,
        'input': input_text,
        'max_output_tokens': max_output_tokens,
        'store': False,
    }
    if tools:
        kwargs['tools'] = tools
        kwargs['max_tool_calls'] = max_calls
        kwargs['include'] = (['web_search_call.action.sources'] if tools == [WEB_TOOL]
                             else ['code_interpreter_call.outputs'])
    started = time.perf_counter()
    response = client.responses.create(**kwargs)
    duration = time.perf_counter() - started
    info = summarize_response(response, duration, stage, topic=topic,
                              input_hash=sha256(input_text.encode('utf-8')))
    print(f'  Status={info["status"]}, duration={duration:.2f}s, '
          f'tokens={info["total_tokens"]}, tools={info["tool_calls"]}', flush=True)
    # An incomplete model response is a technical failure, never silently used
    # to create a completed official record. No retry or correction loop.
    if info['status'] != 'completed':
        raise RuntimeError(f'{label}: response status={info["status"]} / {info["incomplete_reason"]}')
    if not info['output_text'].strip():
        raise RuntimeError(f'{label}: completed with an empty answer')
    return info


def total_stats(logs: list[dict]) -> dict:
    names = ('input_tokens', 'cached_input_tokens', 'cache_write_tokens',
             'output_tokens', 'total_tokens', 'tool_calls', 'web_search_calls',
             'web_search_requests', 'code_interpreter_calls', 'code_interpreter_container_count')
    result = {'model_invocations': len(logs)}
    result.update({k: sum((log.get(k) or 0) for log in logs) for k in names})
    return result


def basic_structure(answer: str) -> dict:
    """Case-4-v2 field presence/format diagnostics ONLY; never a scoring gate."""
    return analyze_answer(answer)


def save_exclusive(path: Path, data: dict) -> None:
    with path.open('x', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, default=str)
        handle.write('\n')


def load_resume_checkpoint(path: Path, *, mode: str, run_number: int,
                           task_sha: str, stage_sha: str, prompt: str,
                           topics: list[dict]) -> tuple[list[dict], dict]:
    """Reuse exactly the completed stages of a technical failure, not its failed stage.

    Input fingerprints prove that resumed data correspond to this frozen prompt,
    these five worker scopes, and precisely the existing stage sequence.
    NO gold-standard material, previous completed AI runs or scores is read.
    """
    data = json.loads(path.read_text(encoding='utf-8'))
    expected = {'system': 'S2', 'case': 4, 'run': run_number, 'mode': mode,
                'task_prompt_sha256': task_sha, 'stage_prompts_sha256': stage_sha}
    for k, v in expected.items():
        if data.get(k) != v:
            raise RuntimeError(f'Resume checkpoint mismatch at {k}: {data.get(k)!r} != {v!r}')
    if data.get('status') not in ('technical_failure', 'in_progress'):
        raise RuntimeError('Resume requires an incomplete technical failure/progress snapshot')
    if data.get('eligible_for_evaluation', False):
        raise RuntimeError('Cannot resume an already evaluatable run')

    logs = data.get('stage_logs', [])
    results = data.get('stage_outputs', {})
    if not isinstance(logs, list) or not isinstance(results, dict) or not 1 <= len(logs) <= 8:
        raise RuntimeError('Invalid or empty checkpoint; expected 1-8 completed stage logs')
    evidence = results.get('company_research', {})
    if not isinstance(evidence, dict):
        raise RuntimeError('Invalid research evidence in checkpoint')

    expected_sequence = [('plan', None)] + [('company_research', t) for t in topics] \
                        + [('extract', None), ('calculate', None), ('finalize', None)]
    for i, log in enumerate(logs):
        stage, topic = expected_sequence[i]
        if log.get('stage') != stage or log.get('topic') != (topic['name'] if topic else None):
            raise RuntimeError(f'Unexpected stage at index {i}: {log.get("stage")!r}')
        if log.get('status') != 'completed' or not str(log.get('output_text') or '').strip():
            raise RuntimeError(f'Checkpoint contains an incomplete/empty stage: index {i}')
        if stage == 'plan':
            input_text = frozen_task_block(prompt)
            stored_output = results.get('plan')
        elif stage == 'company_research':
            input_text = build_research_input(prompt, results['plan'], topic)
            stored_output = evidence.get(topic['key'])
        elif stage == 'extract':
            input_text = build_extract_input(prompt, topics, evidence)
            stored_output = results.get('extract')
        elif stage == 'calculate':
            input_text = build_calculate_input(prompt, results['extract'])
            stored_output = results.get('calculate')
        else:
            input_text = build_finalize_input(prompt, topics, evidence,
                                              results['extract'], results['calculate'])
            stored_output = results.get('finalize')
        if log.get('input_sha256') != sha256(input_text.encode('utf-8')):
            raise RuntimeError(f'Resume input hash mismatch at stage {stage} / {i}')
        if stored_output != log.get('output_text'):
            raise RuntimeError(f'Resume output mismatch at stage {stage} / {i}')

    return logs, results


def run_s2(run_number: int, mode: str, *, client: Any = None,
           output_dir: Path | None = None,
           resume_from: Path | None = None) -> dict | None:
    if mode not in {'check', 'pilot', 'official'} or run_number not in {1, 2, 3}:
        raise ValueError('Choose --mode check|pilot|official and --run 1|2|3')
    prompt, config, task_sha, stage_sha = load_frozen()
    print(f'Case 4 S2 | mode={mode} | run={run_number}', flush=True)
    print(f'Task SHA256: {task_sha}\nStage SHA256: {stage_sha}', flush=True)
    print('Design:', config['design'], flush=True)
    print('Case-4-v2 expected fields: 96 A +37 B +24 BA +9 decisions =166',flush=True)
    if mode == 'check':
        print('CHECK OK: frozen 166-field benchmark & stage files verified; five workers; NO API call/gold/evaluation.', flush=True)
        return None
    if client is None:
        if not os.environ.get('OPENAI_API_KEY'):
            raise RuntimeError('OPENAI_API_KEY is missing in the terminal environment')
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError('Install OpenAI SDK with python -m pip install --upgrade openai') from exc
        client = OpenAI()
    out = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    official_path = out / f'run_{run_number}.json'
    if mode == 'official' and official_path.exists():
        raise FileExistsError(f'Official S2 run already exists; cannot overwrite: {official_path}')

    started = time.perf_counter()
    stages = config['stages']
    topics = config['research_topics']
    stage_logs: list[dict] = []
    evidence: dict[str, str] = {}
    results: dict[str, Any] = {'plan': None, 'company_research': evidence,
                               'extract': None, 'calculate': None, 'finalize': None}
    recovery: dict[str, Any] | None = None
    if resume_from is not None:
        checkpoint = Path(resume_from).expanduser()
        if not checkpoint.is_absolute():
            checkpoint = BASE_DIR / checkpoint
        if not checkpoint.is_file():
            raise FileNotFoundError(f'Cannot resume; checkpoint missing: {checkpoint}')
        stage_logs, results = load_resume_checkpoint(checkpoint, mode=mode,
                             run_number=run_number, task_sha=task_sha,
                             stage_sha=stage_sha, prompt=prompt, topics=topics)
        evidence = results['company_research']
        recovery = {'resumed_from': str(checkpoint),
                    'reused_completed_stages': len(stage_logs),
                    'note': ('Technical failure recovery only; upstream completed stage '
                             'responses unchanged. Incomplete attempts are not model outputs '
                             'and their token costs are not included in successful-stage totals.')}
        previous_attempt = json.loads(checkpoint.read_text(encoding='utf-8'))
        if previous_attempt.get('status') == 'technical_failure':
            previous_seconds = previous_attempt.get('duration_seconds')
            successful_seconds = sum((x.get('duration_seconds') or 0) for x in stage_logs)
            recovery['previous_technical_failure_elapsed_seconds'] = previous_seconds
            recovery['failed_stage_duration_seconds_approx'] = (
                max(0, previous_seconds - successful_seconds)
                if isinstance(previous_seconds, (int, float)) else None)
            recovery['additional_incomplete_model_attempts'] = 1
            recovery['failed_stage_token_usage'] = 'See original API/terminal record; not in old failure JSON'
        if results.get('finalize'):
            raise RuntimeError('Cannot resume an already completed Finalization stage')
        print(f'RESUME: reused {len(stage_logs)} completed frozen stages from {checkpoint.name}',
              flush=True)

    def progress_snapshot() -> None:
        # Snapshot each completed stage to avoid losing all evidence after a long
        # run. Never used as input for future experiments or automatic resume.
        path = out / f'{"official" if mode == "official" else "pilot"}_run_{run_number}_progress.json'
        tmp = out / f'.s2_{run_number}_{mode}_{file_timestamp()}.tmp'
        with tmp.open('w', encoding='utf-8') as h:
            json.dump({'system': 'S2', 'case': 4, 'run': run_number, 'mode': mode,
                       'status': 'in_progress', 'eligible_for_evaluation': False,
                       'task_prompt_sha256': task_sha, 'stage_prompts_sha256': stage_sha,
                       'stages_completed': len(stage_logs), 'stage_outputs': results,
                       'stage_logs': stage_logs}, h, ensure_ascii=False, indent=2, default=str)
        tmp.replace(path)

    try:
        if len(stage_logs) == 0:
            plan_log = execute_call(client, stage='plan', instructions=stages['plan'],
                                    input_text=frozen_task_block(prompt))
            stage_logs.append(plan_log)
            results['plan'] = plan_log['output_text']
            progress_snapshot()

        for idx, topic in enumerate(topics):
            if len(stage_logs) >= idx + 2:
                continue  # Previously completed and fingerprint-validated stage.
            log = execute_call(client, stage='company_research', topic=topic['name'],
                               instructions=stages['company_research'],
                               input_text=build_research_input(prompt, results['plan'], topic),
                               tools=[WEB_TOOL], max_calls=RESEARCH_MAX_TOOL_CALLS)
            stage_logs.append(log)
            evidence[topic['key']] = log['output_text']
            progress_snapshot()

        if len(stage_logs) < 7:
            extract_log = execute_call(client, stage='extract', instructions=stages['extract'],
                                       input_text=build_extract_input(prompt, topics, evidence),
                                       max_output_tokens=MAX_OUTPUT_TOKENS_EXTRACT)
            stage_logs.append(extract_log)
            results['extract'] = extract_log['output_text']
            progress_snapshot()

        if len(stage_logs) < 8:
            calc_log = execute_call(client, stage='calculate', instructions=stages['calculate'],
                                    input_text=build_calculate_input(prompt, results['extract']),
                                    tools=[CODE_TOOL], max_calls=CALCULATE_MAX_TOOL_CALLS,
                                    max_output_tokens=MAX_OUTPUT_TOKENS_CALCULATE)
            stage_logs.append(calc_log)
            results['calculate'] = calc_log['output_text']
            progress_snapshot()

        if len(stage_logs) < 9:
            final_log = execute_call(client, stage='finalize', instructions=stages['finalize'],
                                     input_text=build_finalize_input(prompt, topics, evidence,
                                                                     results['extract'], results['calculate']),
                                     max_output_tokens=MAX_OUTPUT_TOKENS_FINAL)
            stage_logs.append(final_log)
            results['finalize'] = final_log['output_text']
            progress_snapshot()
    except Exception as exc:
        failure = {
            'system': 'S2', 'case': 4, 'run': run_number, 'mode': mode,
            'official': False, 'eligible_for_evaluation': False,
            'status': 'technical_failure', 'error': repr(exc), 'timestamp': utc_now(),
            'task_prompt_sha256': task_sha, 'stage_prompts_sha256': stage_sha,
            'workflow': config['design'], 'duration_seconds': time.perf_counter()-started,
            **total_stats(stage_logs), 'stage_outputs': results, 'stage_logs': stage_logs,
            'technical_recovery': recovery,
        }
        path = out / f'{mode}_run_{run_number}_technical_failure_{file_timestamp()}.json'
        save_exclusive(path, failure)
        print(f'Technical failure saved: {path}', flush=True)
        raise

    totals = total_stats(stage_logs)
    result = {
        'system': 'S2', 'case': 4, 'run': run_number, 'mode': mode,
        'official': mode == 'official', 'eligible_for_evaluation': mode == 'official',
        'status': 'completed', 'timestamp': utc_now(), 'incomplete_reason': None,
        'benchmark_version': 'v2',
        'prompt_field_counts': {'part_a': 96, 'part_b_recommended': 37,
                                'part_b_alternative': 24, 'decisions': 9},
        'model': MODEL, 'workflow_version': config['workflow_version'],
        'workflow': config['design'],
        'prompt_file': PROMPT_FILE.name, 'prompt_sha256': task_sha,
        'task_prompt_sha256': task_sha,
        'stage_prompts_file': STAGE_FILE.name, 'stage_prompts_sha256': stage_sha,
        'configuration': {
            'reasoning_effort': REASONING_EFFORT, 'text_verbosity': TEXT_VERBOSITY,
            'web_search': True, 'web_search_context_size': WEB_SEARCH_CONTEXT_SIZE,
            'allowed_domains': None, 'source_universe_note': 'Case 4: Lear IR/SEC and pre-cutoff public acquisition-finance/credit context; hypothetical task inputs override',
            'number_of_topic_research_workers': len(topics),
            'topic_research_max_tool_calls_each': RESEARCH_MAX_TOOL_CALLS,
            'calculate_max_tool_calls': CALCULATE_MAX_TOOL_CALLS,
            'code_interpreter': True, 'code_interpreter_container': 'auto',
            'max_output_tokens_stage': MAX_OUTPUT_TOKENS_STAGE,
            'max_output_tokens_extract': MAX_OUTPUT_TOKENS_EXTRACT,
            'max_output_tokens_calculate': MAX_OUTPUT_TOKENS_CALCULATE,
            'max_output_tokens_final': MAX_OUTPUT_TOKENS_FINAL,
            'store': False, 'previous_response_id': None,
            'gold_standard_access': False, 'evaluation_workbook_access': False,
            'automatic_retry': False, 'forced_code_interpreter_use': False,
            'independent_reviewer': False, 'verification_stage': False, 'correction_loop': False,
            'independent_stateless_stages': True,
            'resource_budget_note': 'Nine orchestrated LLM calls and stage tool overhead are measured, not equated to one-shot S0/S1 limits.',
        },
        'duration_seconds': (sum((x.get('duration_seconds') or 0) for x in stage_logs)
                             if recovery else time.perf_counter()-started),
        'current_invocation_duration_seconds': time.perf_counter()-started,
        'technical_recovery': recovery,
        **totals,
        'structure_diagnostics': basic_structure(results['finalize']),
        'stage_outputs': results,
        'answer': results['finalize'],
        'stage_logs': stage_logs,
    }
    path = official_path if mode == 'official' else out / f'pilot_run_{run_number}_{file_timestamp()}.json'
    save_exclusive(path, result)
    # Complete records already include every stage. Keep checkpoints only for
    # failed/incomplete attempts; otherwise they could be mistaken for runs.
    progress_path = out / f'{"official" if mode == "official" else "pilot"}_run_{run_number}_progress.json'
    progress_path.unlink(missing_ok=True)
    # A completed response with an imperfect table is an EVALUATION outcome.
    # No self-correction/second attempt after seeing its contents.
    print('\n========== FINAL S2 ANSWER ==========\n' + results['finalize'], flush=True)
    print('\n========== S2 RUN INFORMATION ==========', flush=True)
    print(f'Status: completed | Official: {result["official"]} | Eligible: {result["eligible_for_evaluation"]}')
    print(f'Duration: {result["duration_seconds"]:.2f}s | Model invocations: {totals["model_invocations"]}')
    print(f'Input tokens: {totals["input_tokens"]} | Output tokens: {totals["output_tokens"]}')
    print(f'Web calls: {totals["web_search_calls"]} | Code calls: {totals["code_interpreter_calls"]}')
    print(f'Structural: {result["structure_diagnostics"]["unique_fields_present"]}/166; complete={result["structure_diagnostics"]["structurally_complete"]}')
    print(f'Saved: {path}', flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description='Case 4 S2 Research Agent: Case-3 five-worker topology')
    parser.add_argument('--mode', choices=['check', 'pilot', 'official'], default='check')
    parser.add_argument('--run', type=int, choices=[1, 2, 3], default=1)
    parser.add_argument('--resume-from', type=Path, default=None,
                        help='Path to the same run technical_failure or progress JSON; '
                             'reuses validated completed stages without rerunning them')
    args = parser.parse_args()
    run_s2(args.run, args.mode, resume_from=args.resume_from)


if __name__ == '__main__':
    main()
