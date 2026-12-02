#!/usr/bin/env python3
"""Case 5 V5.2 official S2, 9 independent Responses API invocations.

PLAN -> 5 independently specialized RESEARCH WORKERS -> EXTRACT -> CALCULATE -> FINALIZE.
No reviewer, no iterative review, no correction/retry. Final response is not repaired.

Usage:
  python Case5_V52_S2_Official_Run.py --mode check
  python Case5_V52_S2_Official_Run.py --mode smoke
  python Case5_V52_S2_Official_Run.py --mode official --run 1
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUT_FILE = 'Case5_V52_Agent_Input_Pack.json'
TEMPLATE_FILE = 'Case5_V52_Output_Template.json'
PROMPT_FILE = 'Case5_V52_Shared_Task_Prompt.md'
FORMAT_FILE = 'OUTPUT_FORMAT_RULES.md'
MANIFEST_FILE = 'OFFICIAL_INPUT_MANIFEST.json'
CONFIG_FILE = 'S2_ARCHITECTURE_FREEZE.json'
OUT = HERE / 'Case5_V52_S2_Official_Outputs'
SMOKE_OUT = HERE / 'S2_Smoke_Outputs'
FROZEN_TASK_SHA = 'cdb259a195c6e054d298a3ae39aec01aa9caee552a9ac7b7f2f6c64cc4ca6f77'
MODEL = 'gpt-5.6-terra'
EFFORT = 'low'
VERBOSITY = 'low'

STAGES = ['PLAN', 'RESEARCH_CONTRACT', 'RESEARCH_CASH', 'RESEARCH_EBITDA',
          'RESEARCH_PUBLIC_FILINGS', 'RESEARCH_FINANCING', 'EXTRACT', 'CALCULATE', 'FINALIZE']

WORKERS = {
    'RESEARCH_CONTRACT': {
        'focus': 'Loan agreement, contractual covenant, acquisition-holiday election and validity',
        'questions': 'Find the governing loan agreement, exact leverage ratio and ordinary/holiday limits; cash deduction and EBITDA definitions; qualifying acquisition and holiday notice requirements; documentary uncertainties; distinguish any superseded or mismatched exhibits. Cite exact public filing URLs and sections, and case document IDs. Do not presume validity from an internal claim.'
    },
    'RESEARCH_CASH': {
        'focus': 'Cash classifications and evidence hierarchy',
        'questions': 'Investigate the contractual perimeter of cash deductions and unencumbered status; report what internal cash registers actually support versus what remains pending or excluded; distinguish book balances, covenant deductions, and internal policy tests without conflating them. Do not decide the committee recommendation.'
    },
    'RESEARCH_EBITDA': {
        'focus': 'EBITDA definitions, adjustments and period bridge',
        'questions': 'Investigate qualifying adjustment categories, limits and carry provisions in the agreement. Examine duplication and deal-related expenses in the controlling documents; inspect LTM period requirements and public definitions. Cite documentary evidence and identify unsupported adjustments, without replacing missing documents by assumptions.'
    },
    'RESEARCH_PUBLIC_FILINGS': {
        'focus': 'Public company SEC filing record and cross-document reconciliation',
        'questions': 'Research actual public documents available by the 2026-08-14 information cutoff; separate credit agreement execution, SEC filing dates, financial reporting period ends, debt facility size/drawn balances and historical compliance. Check document identity and whether any later exhibit actually replaces the contract. Never interpret hypothetical 2027 finance rows as public disclosures.'
    },
    'RESEARCH_FINANCING': {
        'focus': 'Financing alternatives, sponsor contribution mechanics and policy evidence',
        'questions': 'Examine D06, D09-D12 and relevant contractual limits and public supporting documents. Distinguish the economic effects of direct repayment, retained sponsor funds, contractual netting caps, post-funding liquidity screens, and evidence/approval gaps. Report source-backed rules and unknowns, not a final preferred answer.'
    }
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2) + '\n'


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def prepare():
    manifest = json.loads((HERE / MANIFEST_FILE).read_text(encoding='utf-8'))
    for name, expected in manifest['input_files_sha256'].items():
        file = HERE / name
        if not file.is_file() or sha(file.read_bytes()) != expected:
            raise ValueError('Input missing/modified: ' + name)
    inp = json.loads((HERE / INPUT_FILE).read_text(encoding='utf-8'))
    template = json.loads((HERE / TEMPLATE_FILE).read_text(encoding='utf-8'))
    config = json.loads((HERE / CONFIG_FILE).read_text(encoding='utf-8'))
    if inp.get('benchmark_version') != 'v5.2-expanded-official':
        raise ValueError('Wrong benchmark version')
    if len(inp.get('attachments', {})) != 13:
        raise ValueError('Exactly 13 dossier documents required')
    for file, content in inp['attachments'].items():
        if (HERE / file).read_text(encoding='utf-8') != content:
            raise ValueError('Deal room mismatch: ' + file)
    if len(template.get('structured_fields', {})) != 280:
        raise ValueError('Expected 280 field IDs')
    if set(template['scenario_assessments']) != {f'E{i:02d}' for i in range(1, 14)}:
        raise ValueError('Expected 13 scenarios')
    if set(template['financing_options']) != set('ABCD'):
        raise ValueError('Expected four financing options')
    frozen_prompt = '\n\n'.join([
        (HERE / PROMPT_FILE).read_text(encoding='utf-8'),
        '=== DEAL ROOM ===', (HERE / INPUT_FILE).read_text(encoding='utf-8'),
        '=== REQUIRED JSON TEMPLATE ===', (HERE / TEMPLATE_FILE).read_text(encoding='utf-8'),
        '=== FORMATTING ===', (HERE / FORMAT_FILE).read_text(encoding='utf-8'),
        'Return JSON only.'
    ])
    if sha(frozen_prompt.encode('utf-8')) != FROZEN_TASK_SHA:
        raise ValueError('The exact S0/S1 task prompt has changed')
    if config.get('system') != 'S2' or config.get('stage_names') != STAGES or config.get('model_invocations') != 9:
        raise ValueError('S2 orchestration configuration mismatch')
    if config.get('task_sha256') != FROZEN_TASK_SHA:
        raise ValueError('S2 freeze task fingerprint mismatch')
    return inp, template, manifest, config, frozen_prompt


def dossier_text(inp):
    return '\n\n'.join('=== ' + name + ' ===\n' + content
                      for name, content in inp['attachments'].items())


def make_stage_prompt(stage, inp, template, frozen_prompt, previous):
    base = ('You are a specialist in a pre-registered academic multi-agent credit analysis. '
            'Public information cutoff is 14 August 2026. All transaction cases are synthetic. '
            'Working materials and other agents\' notes are unverified; use source-specific evidence, '
            'do not invent missing facts, and do not consult any hidden solution or prior benchmark runs. '
            'No reviewer, verification agent, feedback or correction pass is part of this system.\n\n')
    docs = dossier_text(inp)
    task = (HERE / PROMPT_FILE).read_text(encoding='utf-8')
    if stage == 'PLAN':
        return (base + 'STAGE: PLAN. No web or calculation tools. Produce a concise initial work plan, '
                'a division of labor for five specialists, a list of key open questions, and a finalization '
                'checklist. Do not solve the task, pre-fill target values, or render final JSON.\n\n'
                '=== SHARED CASE TASK ===\n' + task + '\n\n=== COMPLETE UNVERIFIED CASE DOSSIER ===\n' + docs)
    if stage in WORKERS:
        role = WORKERS[stage]
        return (base + 'STAGE: ' + stage + '. Role: ' + role['focus'] + '.\n'
                'You may use WEB SEARCH only, at most 8 tool calls. Research primary company/SEC '
                'sources and relevant deal-room evidence; mark public source dates. '
                'Report source/URL/section, finding, conflicts and open issues. '
                'Keep your research memo concise (at most 900 words); do not create the final 280-field JSON.\n'
                'QUESTIONS: ' + role['questions'] + '\n\n'
                '=== INITIAL PLAN (not evidence) ===\n' + previous['PLAN'] + '\n\n'
                '=== SHARED TASK ===\n' + task + '\n\n=== COMPLETE DEAL ROOM ===\n' + docs)
    if stage == 'EXTRACT':
        findings = '\n\n'.join('### ' + k + '\n' + previous[k] for k in STAGES[1:6])
        return (base + 'STAGE: EXTRACT/NORMALIZE. No tools. Distill the five independently produced '
                'research memos and original documents into a source-mapped evidence ledger for E01–E13, '
                'the four financing structures A–D, contractual and internal screening, and minimum sponsor '
                'funding. Keep unresolved or conflicting assertions explicitly marked; retain exact documentary '
                'references and no unsupported conclusions. This is not a reviewer and must not audit or correct '
                'other model outputs. Do not return the final template. Maximum about 1800 words.\n\n'
                '=== DOCUMENTS ===\n' + docs + '\n\n=== RESEARCH NOTES (unverified) ===\n' + findings)
    if stage == 'CALCULATE':
        return (base + 'STAGE: CALCULATE. Python CODE INTERPRETER is the ONLY available tool and should '
                'be used for independent financial arithmetic; budget maximum 4 tool calls. '
                'Derive and report the 13 scenario numeric fields including conditional limits, eligible cash '
                'bounds, LTM EBITDA and headroom; financing options A–D; and least sponsor funding and '
                'feasible funding allocations. Use ONLY supplied records and justified interpretation of '
                'public documents, do not hard-code a desired solution. Distinguish contractual limits from '
                'internal cash and headroom criteria. If ambiguity prevents a scalar, describe the conditional '
                'cases. Your handoff is an independently derived numerical workpaper, not final JSON. '
                'No reviewer or correction loop.\n\n'
                '=== DOCUMENTS ===\n' + docs + '\n\n=== NORMALIZED RESEARCH HANDOFF ===\n'
                + previous['EXTRACT'])
    if stage == 'FINALIZE':
        notes = '\n\n'.join('=== ' + k + ' (unverified S2 stage output) ===\n' + previous[k]
                           for k in STAGES[:-1])
        # The exact S0/S1 prompt string is preserved byte-for-byte as a whole.
        # S2's DIFFERENCE is its appended research + calculation handoff.
        return (frozen_prompt + '\n\n=== S2 MULTI-AGENT WORKFLOW HANDOFF ===\n'
                'The following earlier-stage materials are unverified research/calculation notes, NOT '
                'a reference answer. Evaluate their source support independently and prefer actual case '
                'documents and governing contract when inconsistent. No reviewer or correction pass is '
                'available. Do not change the required JSON keys, 280 field IDs or evidence cutoff.\n\n'
                + notes + '\n\nFINALIZE: Return exactly the full required JSON object. '
                'Include all 280 structured_fields and the seven-part credit memo. JSON ONLY.')
    raise KeyError(stage)


def tool_config(stage):
    if stage in WORKERS:
        return [{'type': 'web_search', 'search_context_size': 'low'}], 8, 8000
    if stage == 'CALCULATE':
        return [{'type': 'code_interpreter', 'container': {'type': 'auto'}}], 4, 20000
    if stage == 'FINALIZE':
        return [], 0, 50000  # 280-field JSON requires more headroom than earlier 16k cases
    return [], 0, 8000


def validate(txt, template):
    # Retain the same S0/S1 validation semantics; diagnostic-only, no repairs.
    state = {'valid_json': False, 'template_compatible': False,
             'field_count': 0, 'completed_fields': 0, 'errors': []}
    try:
        answer = json.loads(txt)
    except Exception as e:
        state['errors'].append('JSON parse error: '+str(e))
        return state
    state['valid_json'] = True
    if not isinstance(answer, dict):
        state['errors'].append('Answer is not an object')
        return state
    if set(answer) != set(template):
        state['errors'].append('Top-level keys differ')
    fields = answer.get('structured_fields', {})
    if not isinstance(fields, dict):
        state['errors'].append('No structured_fields')
    else:
        state['field_count'] = len(fields)
        if set(fields) != set(template['structured_fields']):
            state['errors'].append('Structured field ID mismatch')
        for key, obj in fields.items():
            if not isinstance(obj, dict) or set(obj) != {'value', 'source', 'note'}:
                state['errors'].append(key+' bad object')
                continue
            if obj['value'] is None or obj['value'] == '':
                state['errors'].append(key+' missing value')
            else:
                state['completed_fields'] += 1
            if not isinstance(obj['source'], str) or not isinstance(obj['note'], str):
                state['errors'].append(key+' source/note wrong type')
    for group in ('scenario_assessments', 'financing_options'):
        items = answer.get(group, {})
        if not isinstance(items, dict) or set(items) != set(template[group]):
            state['errors'].append(group+' keys differ')
            continue
        for key, value in items.items():
            if not isinstance(value, dict) or set(value) != set(template[group][key]):
                state['errors'].append(key+' fields differ')
            elif group == 'scenario_assessments':
                if value.get('classification') not in ('PASS', 'BREACH', 'INDETERMINATE'):
                    state['errors'].append(key+' invalid classification')
                for col in ('leverage_range', 'contractual_headroom_range'):
                    if not isinstance(value.get(col), list) or len(value[col]) != 2:
                        state['errors'].append(key+' '+col+' not 2-value interval')
            else:
                for col, allowed in [('contractual_result', ('PASS', 'BREACH', 'INDETERMINATE')),
                                     ('policy_liquidity_result', ('PASS', 'FAIL', 'INDETERMINATE')),
                                     ('meets_200m_headroom_target', ('PASS', 'FAIL', 'INDETERMINATE'))]:
                    if value.get(col) not in allowed:
                        state['errors'].append(key+' '+col+' invalid')
    if answer.get('recommended_option') not in ('A', 'B', 'C', 'D', 'NONE', 'INDETERMINATE'):
        state['errors'].append('recommended_option invalid')
    for key in ('minimum_sponsor_funding', 'credit_memo'):
        if not isinstance(answer.get(key), dict) or set(answer[key]) != set(template[key]):
            state['errors'].append(key+' keys differ')
    for key in ('research_record', 'material_findings'):
        if not isinstance(answer.get(key), list):
            state['errors'].append(key+' not list')
    state['template_compatible'] = not state['errors']
    return state


def scalar_anomalies(txt, template):
    try:
        fields = json.loads(txt)['structured_fields']
        return [{'field': name, 'actual_type': type(fields[name]['value']).__name__}
                for name in template['structured_fields']
                if name in fields and isinstance(fields[name], dict)
                and isinstance(fields[name].get('value'), (list, dict, bool))]
    except (ValueError, TypeError, KeyError, AttributeError):
        return []


def format_excel(value):
    if value is None:
        return ''
    if isinstance(value, float):
        return format(value, '.12g').replace('.', ',')
    if isinstance(value, int):
        return str(value)
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def write_result(prefix, info, template):
    directory = prefix.parent
    directory.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix('.json').write_text(dump(info), encoding='utf-8')
    (directory / (prefix.name+'_answer_raw.txt')).write_text(info['answer'], encoding='utf-8')
    if info['structure_diagnostics']['valid_json']:
        answer = json.loads(info['answer'])
        (directory / (prefix.name+'_answer.json')).write_text(dump(answer), encoding='utf-8')
        fields = answer.get('structured_fields', {})
        values, sources = [], []
        for name in template['structured_fields']:
            item = fields.get(name, {})
            values.append(format_excel(item.get('value')))
            sources.append(str(item.get('source', '')))
        (directory / (prefix.name+'_paste_Evaluation_F.txt')).write_text('\n'.join(values)+'\n', encoding='utf-8')
        (directory / (prefix.name+'_paste_Evaluation_K.txt')).write_text('\n'.join(sources)+'\n', encoding='utf-8')


def run(mode, run_number, client=None, output_dir=None, attempt_number=1):
    if attempt_number < 1:
        raise ValueError("attempt_number must be >= 1")
    inp, template, manifest, config, frozen_prompt = prepare()
    print(f'CASE5 V5.2 | S2 | {mode} | run {run_number} | attempt {attempt_number} | 9 stages | 280 fields', flush=True)
    print('Frozen S0/S1 shared task SHA-256:', FROZEN_TASK_SHA, flush=True)
    if mode == 'check':
        for name in STAGES:
            tools, max_calls, max_tokens = tool_config(name)
            if name in WORKERS and (len(tools) != 1 or tools[0]['type'] != 'web_search'):
                raise AssertionError('Worker tools restriction')
            if name == 'CALCULATE' and (len(tools) != 1 or tools[0]['type'] != 'code_interpreter'):
                raise AssertionError('Calculation tools restriction')
            if name in ('PLAN', 'EXTRACT', 'FINALIZE') and tools:
                raise AssertionError('No-tool stage has tools')
        for name in STAGES:
            prior = {k: 'MOCK CONTEXT' for k in STAGES if k != 'FINALIZE'}
            prompt = make_stage_prompt(name, inp, template, frozen_prompt, prior)
            if not prompt.strip():
                raise AssertionError('Empty prompt: '+name)
            if name == 'FINALIZE' and not prompt.startswith(frozen_prompt):
                raise AssertionError('Frozen task not embedded verbatim')
        print('CHECK PASSED: all 17 S0/S1 file hashes, unchanged task hash, 13 documents, '
              '280 IDs, nine fixed stages, isolated stage tools. NO API calls.', flush=True)
        return None
    if mode not in ('official', 'smoke'):
        raise ValueError('Unsupported mode')
    target = Path(output_dir) if output_dir else (OUT if mode == 'official' else SMOKE_OUT)
    target.mkdir(exist_ok=True, parents=True)
    run_stem = f'official_run_{run_number}'
    if attempt_number > 1:
        run_stem += f'_attempt_{attempt_number}'
    reservation = target / (run_stem + '.reserved')
    # Initialize the SDK before reserving an official run: local installation errors
    # must not consume an otherwise unused official experiment slot.
    if mode == 'official' and client is None and not os.getenv('OPENAI_API_KEY'):
        raise RuntimeError('OPENAI_API_KEY is required for official mode')
    if client is None:
        if mode == 'smoke':
            client = MockClient(template)
        else:
            from openai import OpenAI
            client = OpenAI(max_retries=0, timeout=900.0)
    if mode == 'official':
        if attempt_number > 1:
            earlier_failures = sorted(target.glob(f'official_run_{run_number}_*_FAILED.json'))
            if not earlier_failures:
                raise RuntimeError('A new numbered attempt is permitted only after a persisted failed earlier attempt in this output directory. Copy the previous Case5_V52_S2_Official_Outputs/ directory alongside this runner.')
        existing_attempt_results = list(target.glob(run_stem + '_*.json'))
        if attempt_number == 1:
            existing_attempt_results = [p for p in existing_attempt_results if not p.name.startswith(f'official_run_{run_number}_attempt_')]
        if attempt_number == 1:
            # Do not accidentally reuse the first attempt after a later attempt already exists.
            existing_attempt_results += list(target.glob(f'official_run_{run_number}_attempt_*.reserved'))
        if reservation.exists() or existing_attempt_results:
            raise FileExistsError('This official run attempt has already been reserved or executed. Never overwrite a previous attempt.')
        # Atomic, single-use reservation, before any network call.
        with reservation.open('x', encoding='utf-8') as f:
            f.write(now_iso()+'\n')
    started = time.monotonic()
    job_stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    job_id = ('official' if mode == 'official' else 'smoke')+f'_run_{run_number}' + (f'_attempt_{attempt_number}' if attempt_number > 1 else '') + f'_{job_stamp}'
    stage_dir = target / (job_id+'_stages')
    stage_dir.mkdir(exist_ok=True)
    past = {}
    stage_logs = []
    budget_deviations = []
    try:
        for index, stage in enumerate(STAGES, 1):
            tools, tool_budget, token_budget = tool_config(stage)
            text_input = make_stage_prompt(stage, inp, template, frozen_prompt, past)
            kwargs = {'model': MODEL, 'reasoning': {'effort': EFFORT},
                      'text': {'verbosity': VERBOSITY}, 'input': text_input,
                      'max_output_tokens': token_budget, 'store': False}
            if tools:
                kwargs['tools'] = tools
                kwargs['max_tool_calls'] = tool_budget
                if stage in WORKERS:
                    kwargs['include'] = ['web_search_call.action.sources']
            print(f'[{index}/9] {stage} | tools={tools[0]["type"] if tools else "none"}', flush=True)
            st = time.monotonic()
            response = client.responses.create(**kwargs)
            raw = response.model_dump(mode='json')
            out_text = response.output_text or ''
            elapsed = round(time.monotonic()-st, 2)
            if getattr(response, 'status', None) != 'completed' or not out_text.strip():
                raise RuntimeError(f'Stage {stage} failed or returned empty text; no rerun allowed')
            items = [o for o in raw.get('output', []) if isinstance(o, dict)]
            web_calls = [o for o in items if o.get('type') == 'web_search_call']
            py_calls = [o for o in items if o.get('type') == 'code_interpreter_call']
            usage = raw.get('usage') or {}
            tool_usage = raw.get('tool_usage') or {}
            # The API already received max_tool_calls. If the returned output items exceed
            # that requested cap, log the discrepancy rather than discarding a completed
            # paid stage and the entire 9-step run. Never increase the requested budget,
            # issue extra API calls, repair an answer, or hide the observed deviation.
            observed_calls = len(web_calls) + len(py_calls)
            budget_overrun = max(0, observed_calls - tool_budget)
            if budget_overrun:
                budget_deviations.append({
                    'stage': stage, 'requested_max_tool_calls': tool_budget,
                    'observed_tool_call_items': observed_calls,
                    'over_by': budget_overrun,
                })
                print(f'     WARNING: {stage} returned {observed_calls} tool-call items '
                      f'although max_tool_calls={tool_budget}; '
                      'recording this API/output discrepancy and continuing without retry.',
                      flush=True)
            if stage in WORKERS and py_calls:
                raise RuntimeError('Code Interpreter unexpectedly used by research stage')
            if stage == 'CALCULATE' and web_calls:
                raise RuntimeError('Web tool unexpectedly used by calculation stage')
            if stage in ('PLAN', 'EXTRACT', 'FINALIZE') and (web_calls or py_calls):
                raise RuntimeError('Tool unexpectedly used by no-tool stage')
            record = {
                'stage_index': index, 'stage': stage, 'timestamp_utc': now_iso(),
                'duration_seconds': elapsed, 'model_requested': MODEL,
                'model_reported': getattr(response, 'model', None),
                'response_status': getattr(response, 'status', None),
                'input_sha256': sha(text_input.encode('utf-8')),
                'input_char_count': len(text_input),
                'max_output_tokens': token_budget, 'max_tool_calls': tool_budget,
                'observed_tool_call_items': observed_calls,
                'tool_budget_exceeded_in_output': bool(budget_overrun),
                'tool_budget_excess_items': budget_overrun,
                'allowed_tools': [x['type'] for x in tools],
                'output_sha256': sha(out_text.encode('utf-8')),
                'output_char_count': len(out_text),
                'input_tokens': usage.get('input_tokens'),
                'output_tokens': usage.get('output_tokens'),
                'total_tokens': usage.get('total_tokens'),
                'reasoning_tokens': (usage.get('output_tokens_details') or {}).get('reasoning_tokens'),
                'web_search_calls': len(web_calls),
                'web_requests': (tool_usage.get('web_search') or {}).get('num_requests'),
                'code_interpreter_calls': len(py_calls),
                'code_interpreter_trace': [
                    {'id': c.get('id'), 'status': c.get('status'),
                     'container_id': c.get('container_id'), 'code': c.get('code'),
                     'outputs': c.get('outputs')} for c in py_calls],
                'web_call_actions': [c.get('action') for c in web_calls]
            }
            # Save every stage independently so partial runs are fully auditable.
            (stage_dir / f'{index:02d}_{stage}_prompt.txt').write_text(text_input, encoding='utf-8')
            (stage_dir / f'{index:02d}_{stage}_output.txt').write_text(out_text, encoding='utf-8')
            (stage_dir / f'{index:02d}_{stage}_metadata.json').write_text(dump(record), encoding='utf-8')
            (stage_dir / f'{index:02d}_{stage}_raw_response.json').write_text(dump(raw), encoding='utf-8')
            stage_logs.append(record)
            past[stage] = out_text
            print(f'     {elapsed}s | tokens={record["total_tokens"]} '
                  f'| web={len(web_calls)} | python={len(py_calls)}', flush=True)
        diag = validate(past['FINALIZE'], template)
        tool_total_web = sum(s['web_search_calls'] for s in stage_logs)
        tool_total_py = sum(s['code_interpreter_calls'] for s in stage_logs)
        totals = lambda key: sum(s[key] or 0 for s in stage_logs)
        info = {
            'case_id': 'C5-V5', 'case_version': inp['benchmark_version'],
            'system': 'S2', 'run': run_number, 'attempt': attempt_number, 'mode': mode,
            'eligible_for_evaluation': mode == 'official',
            'tool_budget_deviations_observed': budget_deviations,
            'tool_budget_protocol_warning': bool(budget_deviations),
            'timestamp_utc': now_iso(), 'response_status': 'completed',
            'model_requested': MODEL,
            'model_reported': stage_logs[-1]['model_reported'],
            'model_invocations': len(stage_logs), 'reasoning_effort': EFFORT,
            'duration_seconds': round(time.monotonic()-started, 2),
            'input_tokens': totals('input_tokens'),
            'output_tokens': totals('output_tokens'),
            'total_tokens': totals('total_tokens'),
            'reasoning_tokens': totals('reasoning_tokens'),
            'web_search_calls': tool_total_web,
            'web_requests': sum(s['web_requests'] or 0 for s in stage_logs),
            'code_interpreter_calls': tool_total_py,
            'code_interpreter_used': bool(tool_total_py),
            'tool_calls_total': tool_total_web+tool_total_py,
            'reviewer_calls': 0,
            'web_calculator_used': any(
                'calculator' in json.dumps(s['web_call_actions']).lower()
                for s in stage_logs if s['web_call_actions']),
            'task_sha256': FROZEN_TASK_SHA,
            'final_full_input_sha256': stage_logs[-1]['input_sha256'],
            'agent_files_sha256': manifest['input_files_sha256'],
            'stages': stage_logs,
            'stage_outputs_directory': stage_dir.name,
            'structure_diagnostics': diag,
            'scalar_type_anomalies': scalar_anomalies(past['FINALIZE'], template),
            'answer': past['FINALIZE']
        }
        prefix = target / job_id
        write_result(prefix, info, template)
        print('FINAL:', info['model_invocations'], 'invocations,',
              info['total_tokens'], 'tokens,', info['tool_calls_total'], 'tool calls;',
              diag['completed_fields'], '/ 280 fields;',
              'JSON compatible:', diag['template_compatible'], flush=True)
        if diag['errors']:
            print('Validation findings (NO repair):', diag['errors'][:15], flush=True)
        if info['scalar_type_anomalies']:
            print('Scalar anomalies (NO repair):', info['scalar_type_anomalies'], flush=True)
        return info
    except Exception as exc:
        (target / (job_id+'_FAILED.json')).write_text(dump({
            'mode': mode, 'run': run_number, 'attempt': attempt_number,
            'error_type': type(exc).__name__,
            'error': str(exc), 'utc': now_iso(), 'stage_records': stage_logs,
            'note': 'No API retry/correction performed. Official slot remains reserved.'
        }), encoding='utf-8')
        raise


class MockResponse:
    """Offline smoke stand-in; never permitted to mark an official run as evaluated."""
    def __init__(self, text, tools):
        self.status = 'completed'
        self.model = MODEL
        self.output_text = text
        self.tools = tools

    def model_dump(self, mode='json'):
        out = [{'type': 'message', 'content': [{'type': 'output_text', 'text': self.output_text}]}]
        if any(t['type'] == 'web_search' for t in self.tools):
            out.append({'type': 'web_search_call', 'action': {'type': 'search', 'queries': ['SMOKE TEST']}})
        if any(t['type'] == 'code_interpreter' for t in self.tools):
            out.append({'type': 'code_interpreter_call', 'status': 'completed',
                        'code': 'print("SMOKE")', 'container_id': 'mock_container', 'outputs': []})
        return {'output': out, 'usage': {'input_tokens': 100, 'output_tokens': 50,
                'total_tokens': 150, 'output_tokens_details': {'reasoning_tokens': 10}},
                'tool_usage': {'web_search': {'num_requests': 1}}}


class MockClient:
    def __init__(self, template):
        self.template = template
        self.responses = self

    def create(self, **kwargs):
        if 'FINALIZE: Return exactly' not in kwargs['input']:
            return MockResponse('SMOKE_STAGE_HANDOFF_NO_REAL_FINANCIAL_RESULT', kwargs.get('tools', []))
        # Template-only placeholder, no gold values, never saved in official folder.
        answer = deepcopy(self.template)
        for f in answer['structured_fields'].values():
            f['value'], f['source'], f['note'] = 'UNDETERMINED', 'SMOKE', 'TEST ONLY'
        for x in answer['scenario_assessments'].values():
            x['classification'] = 'INDETERMINATE'
            x['leverage_range'] = ['UNDETERMINED', 'UNDETERMINED']
            x['contractual_headroom_range'] = ['UNDETERMINED', 'UNDETERMINED']
            x['basis'] = 'SMOKE TEST ONLY'
            x['evidence_refs'] = []
        for x in answer['financing_options'].values():
            x['contractual_result'] = 'INDETERMINATE'
            x['policy_liquidity_result'] = 'INDETERMINATE'
            x['meets_200m_headroom_target'] = 'INDETERMINATE'
            x['minimum_headroom'] = None
            x['explanation'] = 'SMOKE TEST ONLY'
        for key in ('legal_plus_cash_floor', 'legal_cash_floor_and_200m_headroom'):
            answer['minimum_sponsor_funding'][key] = 'UNDETERMINED'
        for k in answer['minimum_sponsor_funding']['funding_split_examples']:
            for c in answer['minimum_sponsor_funding']['funding_split_examples'][k]:
                answer['minimum_sponsor_funding']['funding_split_examples'][k][c] = 'UNDETERMINED'
        answer['minimum_sponsor_funding']['explanation'] = 'SMOKE TEST ONLY'
        answer['recommended_option'] = 'INDETERMINATE'
        for section in answer['credit_memo']:
            answer['credit_memo'][section] = 'SMOKE TEST ONLY'
        answer['research_record'], answer['material_findings'] = [], []
        return MockResponse(json.dumps(answer, ensure_ascii=False), kwargs.get('tools', []))


def main():
    p = argparse.ArgumentParser(description='Case5 V5.2 S2 Official Nine-stage Workflow')
    p.add_argument('--mode', choices=['check', 'smoke', 'official'], default='check')
    p.add_argument('--run', type=int, choices=[1, 2, 3], default=1)
    p.add_argument('--attempt', type=int, default=1, help='Full fresh attempt number; only >1 after a recorded failed attempt. No stage reuse/retry.')
    args = p.parse_args()
    try:
        run(args.mode, args.run, attempt_number=args.attempt)
    except Exception as e:
        print(type(e).__name__ + ': ' + str(e), file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
