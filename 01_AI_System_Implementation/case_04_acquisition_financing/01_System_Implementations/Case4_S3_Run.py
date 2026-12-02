#!/usr/bin/env python3
"""Case 4 — S3: EXACT S2 first-pass pipeline + independent review + ONE correction.

Dependency: Case4_S2_Run.py (the unchanged S2 recovery script), frozen S2
stage file & benchmark, plus S3 stage instructions and reviewer field map.

    python Case4_S3_Run.py --mode check
    python Case4_S3_Run.py --mode pilot --run 1
    python Case4_S3_Run.py --mode official --run 1
    python Case4_S3_Run.py --mode official --run 1 --resume-from 'outputs S3/...technical_failure....json'

No golden answers, score files, prior completed experiments or evaluation workbooks
are consulted by this experiment script. An S3 run is an INDEPENDENT new first pass
plus independent verification and exactly one correction; NOT an S2 replay.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import Case4_S2_Run as s2

BASE_DIR = Path(__file__).resolve().parent
S3_STAGES_FILE = BASE_DIR / 'Case4_S3_Stage_Instructions_v1.json'
REVIEW_MAP_FILE = BASE_DIR / 'Case4_S3_Reviewer_Field_Map_v1.json'
OUTPUT_DIR = BASE_DIR / 'Case4_S3_Outputs'

EXPECTED_S3_SHA256 = '7a8555266a69e6d3b5231fda3e02d4a784b5830d24bec1d372832bf1dddcf34f'
EXPECTED_MAP_SHA256 = '11a4b3a4b78a60bd54350ab1e7fec6f3902cc0d973a78539d39d1ae1d0a4f19f'

# Case-2 S3 v1 reviewer/correction tool budgets retained.
REVIEW_MAX_TOOL_CALLS = 28
CORRECTION_MAX_TOOL_CALLS = 14

# Case 4 has 157 numeric fields plus 9 decisions and five narrative checks;
# Case 3 had 220 review rows. Equal output headroom, no extra review.
REVIEW_MAX_OUTPUT_TOKENS = 28000
CORRECTION_MAX_OUTPUT_TOKENS = 28000
S3_FINAL_OUTPUT_TOKENS = s2.MAX_OUTPUT_TOKENS_FINAL  # exactly as S2, 16000

WEB_TOOL = s2.WEB_TOOL
CODE_TOOL = s2.CODE_TOOL


def sha_text(value: str) -> str:
    return s2.sha256(value.encode('utf-8'))


def load_assets() -> tuple[str, dict, str, str, dict, dict, str, str]:
    prompt, s2_cfg, task_hash, s2_hash = s2.load_frozen()
    if not S3_STAGES_FILE.is_file() or not REVIEW_MAP_FILE.is_file():
        raise FileNotFoundError('S3 stage instructions and reviewer map required')
    s3_bytes, map_bytes = S3_STAGES_FILE.read_bytes(), REVIEW_MAP_FILE.read_bytes()
    s3_hash, map_hash = s2.sha256(s3_bytes), s2.sha256(map_bytes)
    if s3_hash != EXPECTED_S3_SHA256 or map_hash != EXPECTED_MAP_SHA256:
        raise RuntimeError('S3 frozen stage/map hash mismatch: ' + f'actual={s3_hash}, {map_hash}')
    s3_cfg, fmap = json.loads(s3_bytes), json.loads(map_bytes)
    if set(s3_cfg['stages']) != {'verify', 'correct', 'finalize'}:
        raise RuntimeError('Exactly three S3 stages required')
    from Case4_S0_Validate import (PART_A_IDS, PART_B_IDS, PART_B_ALT_IDS,
                                   DECISION_IDS)
    expected_ids=(PART_A_IDS+PART_B_IDS+PART_B_ALT_IDS+DECISION_IDS
                  +[f'N{i:02d}' for i in range(1,6)])
    field_ids=[f['id'] for f in fmap['fields']]
    if (len(fmap['fields'])!=171 or fmap['numeric_count']!=157
            or fmap['categorical_count']!=9 or fmap['narrative_check_count']!=5
            or field_ids!=expected_ids or len(set(field_ids))!=171):
        raise RuntimeError('Reviewer map must include exactly 157 numeric + 9 decisions + 5 narrative checks, in frozen ID order')
    if s3_cfg['workflow_version']!='1.0-case4-based-on-case3-s3v1':
        raise RuntimeError('Unexpected S3 design version')
    return prompt, s2_cfg, task_hash, s2_hash, s3_cfg, fmap, s3_hash, map_hash


def frozen_block(prompt: str) -> str:
    return s2.frozen_task_block(prompt)


def map_block(fmap: dict) -> str:
    return ('\n=== CASE 4 S3 INDEPENDENT REVIEWER FIELD MAP (171 ROWS) ===\n'
            + json.dumps(fmap, ensure_ascii=False, separators=(',', ':'))
            + '\n=== END REVIEWER MAP ===\n')


def build_review_input(prompt: str, fmap: dict, topics: list, results: dict) -> str:
    chunks = [frozen_block(prompt), map_block(fmap),
              '\n=== FIRST-PASS S2 ANALYST OUTPUT (NOT VERIFIED) ===\n'+results['finalize']]
    for topic in topics:
        chunks.append(f'\n=== FIRST-PASS EVIDENCE PACK: {topic["name"]} ===\n'
                      + results['company_research'][topic['key']])
    chunks.append('\n=== FIRST-PASS NORMALIZED DATA ===\n'+results['extract'])
    chunks.append('\n=== FIRST-PASS CALCULATION PACK ===\n'+results['calculate'])
    return '\n'.join(chunks)


def build_correction_input(prompt: str, fmap: dict, topics: list, results: dict) -> str:
    chunks=[frozen_block(prompt),map_block(fmap),
            '\n=== FIRST-PASS S2 ANALYST OUTPUT ===\n'+results['finalize'],
            '\n=== THE ONE INDEPENDENT REVIEW REPORT ===\n'+results['independent_review']]
    for topic in topics:
        chunks.append(f'\n=== FIRST-PASS EVIDENCE PACK: {topic["name"]} ===\n'
                      + results['company_research'][topic['key']])
    chunks.extend(['\n=== FIRST-PASS NORMALIZED DATA ===\n'+results['extract'],
                   '\n=== FIRST-PASS CALCULATION PACK ===\n'+results['calculate']])
    return '\n'.join(chunks)


def build_final_input(prompt: str, results: dict) -> str:
    return (frozen_block(prompt)
            + '\n=== ORIGINAL S2 FIRST-PASS ANSWER ===\n' + results['finalize']
            + '\n=== SINGLE REVIEW REPORT ===\n' + results['independent_review']
            + '\n=== ONE CORRECTION PACK ===\n' + results['single_correction'])


def execute_s3_call(client: Any, *, stage: str, instructions: str, input_text: str,
                    tools: list | None = None, max_calls: int | None = None,
                    max_output_tokens: int = 28000) -> dict:
    print(f'\n=== Case 4 S3 STAGE {stage} ===', flush=True)
    kwargs = {'model': s2.MODEL,
              'reasoning': {'effort': s2.REASONING_EFFORT},
              'text': {'verbosity': s2.TEXT_VERBOSITY},
              'instructions': instructions, 'input': input_text,
              'max_output_tokens': max_output_tokens, 'store': False}
    if tools:
        kwargs['tools'] = tools
        kwargs['max_tool_calls'] = max_calls
        kwargs['include'] = ['web_search_call.action.sources',
                             'code_interpreter_call.outputs']
    started=time.perf_counter()
    response = client.responses.create(**kwargs)
    duration=time.perf_counter()-started
    info = s2.summarize_response(response, duration, stage, topic=None,
                                 input_hash=sha_text(input_text))
    print(f'  Status={info["status"]}, duration={duration:.2f}s, '
          f'tokens={info["total_tokens"]}, tools={info["tool_calls"]}', flush=True)
    if info['status'] != 'completed':
        raise RuntimeError(f'{stage}: response status={info["status"]} / {info["incomplete_reason"]}')
    if not info['output_text'].strip():
        raise RuntimeError(f'{stage}: completed but answer is empty')
    return info


def reviewer_diagnostics(text: str, fmap: dict) -> dict:
    # Parse only unambiguous markdown table lines beginning with field IDs;
    # never treat prose mentions of field IDs as a completed review judgment.
    ids={f['id'] for f in fmap['fields']}
    decisions={}
    duplicates=[]
    for line in text.splitlines():
        if not line.lstrip().startswith('|'):
            continue
        parts=[x.strip() for x in line.strip().strip('|').split('|')]
        if len(parts)<2 or parts[0] not in ids:
            continue
        fid=parts[0]
        decision=next((x.upper() for x in parts[1:3] if x.upper() in ('ACCEPT','REJECT')),None)
        if fid in decisions:duplicates.append(fid)
        decisions[fid]=decision
    missing=[f['id'] for f in fmap['fields'] if f['id'] not in decisions]
    undecided=[fid for fid,decision in decisions.items() if decision is None]
    return {'expected_review_rows':len(ids),'reviewed_unique_rows':len(decisions),
            'accept_rows':sum(v=='ACCEPT' for v in decisions.values()),
            'reject_rows':sum(v=='REJECT' for v in decisions.values()),
            'missing_field_ids':missing,'undecided_field_ids':undecided,
            'duplicate_field_ids':duplicates,
            'note':'Review coverage is observational, never a rerun/correction gate.'}


def compare_first_final_fields(first_pass: str, final: str) -> dict:
    """Descriptive delta only; no gold and no automatic quality/control action."""
    from Case4_S0_Validate import extract_rows, EXPECTED_IDS
    a=dict(extract_rows(first_pass)[0]); b=dict(extract_rows(final)[0])
    changed=[fid for fid in EXPECTED_IDS if fid in a and fid in b and a[fid]!=b[fid]]
    return {'changed_field_ids':changed,'changed_field_count':len(changed),
            'missing_in_first_pass':[fid for fid in EXPECTED_IDS if fid not in a],
            'missing_in_final':[fid for fid in EXPECTED_IDS if fid not in b],
            'note':'Text-value comparison, including presentation-only precision differences; NOT automatically scored.'}


def get_expected_stages(topics:list) -> list[tuple[str,dict|None]]:
    return ([('plan',None)] + [('company_research',topic) for topic in topics]
            + [(s,None) for s in ('extract','calculate','finalize',
                                  'independent_review','single_correction',
                                  'final_assembly')])


def get_input(stage: str, topic:dict|None, prompt:str, s2_cfg:dict,
              fmap:dict, results:dict) -> str:
    topics=s2_cfg['research_topics']
    if stage=='plan':return frozen_block(prompt)
    if stage=='company_research':return s2.build_research_input(prompt,results['plan'],topic)
    if stage=='extract':return s2.build_extract_input(prompt,topics,results['company_research'])
    if stage=='calculate':return s2.build_calculate_input(prompt,results['extract'])
    if stage=='finalize':
        return s2.build_finalize_input(prompt,topics,results['company_research'],
                                      results['extract'],results['calculate'])
    if stage=='independent_review':return build_review_input(prompt,fmap,topics,results)
    if stage=='single_correction':return build_correction_input(prompt,fmap,topics,results)
    if stage=='final_assembly':return build_final_input(prompt,results)
    raise ValueError(f'Unknown stage {stage}')


def validate_checkpoint(path:Path, *,mode:str,run_number:int,task_sha:str,
                        s2_sha:str,s3_sha:str,map_sha:str,prompt:str,
                        s2_cfg:dict,fmap:dict) -> tuple[list,dict]:
    saved=json.loads(path.read_text(encoding='utf-8'))
    checks={'system':'S3','case':4,'run':run_number,'mode':mode,
            'task_prompt_sha256':task_sha,'s2_stage_prompts_sha256':s2_sha,
            's3_stage_prompts_sha256':s3_sha,'reviewer_field_map_sha256':map_sha}
    for k,v in checks.items():
        if saved.get(k)!=v:raise RuntimeError(f'Checkpoint mismatch: {k}')
    if saved.get('status') not in ('technical_failure','in_progress') or saved.get('eligible_for_evaluation'):
        raise RuntimeError('A completed evaluatable S3 run cannot be resumed')
    logs=saved.get('stage_logs',[])
    results=saved.get('stage_outputs',{})
    expected=get_expected_stages(s2_cfg['research_topics'])
    if not isinstance(logs,list) or not isinstance(results,dict) or not 1<=len(logs)<12:
        raise RuntimeError('Checkpoint needs 1-11 completed stages')
    for idx,log in enumerate(logs):
        stage,topic=expected[idx]
        if (log.get('stage')!=stage or
            log.get('topic')!=(topic['name'] if topic else None) or
            log.get('status')!='completed' or not log.get('output_text')):
            raise RuntimeError(f'Invalid completed stage at index {idx}')
        input_text=get_input(stage,topic,prompt,s2_cfg,fmap,results)
        if log.get('input_sha256')!=sha_text(input_text):
            raise RuntimeError(f'Checkpoint input hash mismatch for {stage}')
        key=topic['key'] if topic else stage
        actual_output=(results['company_research'].get(key) if topic else results.get(stage))
        if actual_output!=log['output_text']:
            raise RuntimeError(f'Checkpoint output mismatch for {stage}')
    return logs,results


def run_s3(run_number:int,mode:str,*,client:Any=None,output_dir:Path|None=None,
           resume_from:Path|None=None) -> dict|None:
    prompt,s2_cfg,task_sha,s2_sha,s3_cfg,fmap,s3_sha,map_sha=load_assets()
    print(f'Case 4 S3 | mode={mode} | run={run_number}', flush=True)
    print(f'Task SHA256: {task_sha}\nS2 Stage SHA256: {s2_sha}\n'
          f'S3 Stage SHA256: {s3_sha}\nReviewer map SHA256: {map_sha}',flush=True)
    print('Design:',s3_cfg['design'],flush=True)
    if mode=='check':
        print('CHECK OK: S2 frozen, S3 stages/171 fields verified; 12 calls; '
              'NO API/gold/evaluation/prior-run access.',flush=True)
        return None
    out=output_dir if output_dir is not None else OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    official_path=out/f'run_{run_number}.json'
    if mode=='official' and official_path.exists():
        raise FileExistsError(f'Official S3 run already exists: {official_path}')
    if client is None:
        if not os.environ.get('OPENAI_API_KEY'):
            raise RuntimeError('OPENAI_API_KEY missing. Use existing .venv/.env configuration.')
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError('Install SDK: python -m pip install --upgrade openai') from exc
        client=OpenAI()
    started=time.perf_counter()
    s2_stages=s2_cfg['stages']
    s3_stages=s3_cfg['stages']
    topics=s2_cfg['research_topics']
    evidence={}
    results={'plan':None,'company_research':evidence,'extract':None,
             'calculate':None,'finalize':None,'independent_review':None,
             'single_correction':None,'final_assembly':None}
    logs=[]
    recovery=None
    if resume_from is not None:
        checkpoint=Path(resume_from).expanduser()
        if not checkpoint.is_absolute():checkpoint=BASE_DIR/checkpoint
        if not checkpoint.is_file():raise FileNotFoundError(f'No checkpoint at {checkpoint}')
        logs,results=validate_checkpoint(checkpoint,mode=mode,run_number=run_number,
                                task_sha=task_sha,s2_sha=s2_sha,s3_sha=s3_sha,map_sha=map_sha,
                                prompt=prompt,s2_cfg=s2_cfg,fmap=fmap)
        evidence=results['company_research']
        recovery={'resumed_from':str(checkpoint),'reused_completed_stages':len(logs),
                  'note':'Technical recovery only; no re-research of completed stages, no use of scores, no new reviewer/correction loop. Failed invocation resources excluded from completed-stage totals.'}
        print(f'RESUME: reused {len(logs)} completed frozen stages',flush=True)

    def save_progress():
        path=out/f'{mode}_run_{run_number}_progress.json'
        tmp=out/f'.s3_{mode}_{run_number}_{s2.file_timestamp()}.tmp'
        with tmp.open('w',encoding='utf-8') as fh:
            json.dump({'system':'S3','case':4,'run':run_number,'mode':mode,
                       'status':'in_progress','eligible_for_evaluation':False,
                       'task_prompt_sha256':task_sha,'s2_stage_prompts_sha256':s2_sha,
                       's3_stage_prompts_sha256':s3_sha,'reviewer_field_map_sha256':map_sha,
                       'stage_logs':logs,'stage_outputs':results},fh,
                      ensure_ascii=False,indent=2,default=str)
        tmp.replace(path)

    try:
        schedule=get_expected_stages(topics)
        for idx in range(len(logs),len(schedule)):
            stage,topic=schedule[idx]
            input_text=get_input(stage,topic,prompt,s2_cfg,fmap,results)
            if stage in s2_stages:
                # EXACT same model, tools, budgets and stage instructions as S2.
                if stage=='company_research':
                    info=s2.execute_call(client,stage=stage,topic=topic['name'],
                            instructions=s2_stages[stage],input_text=input_text,
                            tools=[WEB_TOOL],max_calls=s2.RESEARCH_MAX_TOOL_CALLS,
                            max_output_tokens=s2.MAX_OUTPUT_TOKENS_STAGE)
                elif stage=='calculate':
                    info=s2.execute_call(client,stage=stage,
                            instructions=s2_stages[stage],input_text=input_text,
                            tools=[CODE_TOOL],max_calls=s2.CALCULATE_MAX_TOOL_CALLS,
                            max_output_tokens=s2.MAX_OUTPUT_TOKENS_CALCULATE)
                else:
                    size={'extract':s2.MAX_OUTPUT_TOKENS_EXTRACT,
                          'finalize':s2.MAX_OUTPUT_TOKENS_FINAL}.get(stage,s2.MAX_OUTPUT_TOKENS_STAGE)
                    info=s2.execute_call(client,stage=stage,
                            instructions=s2_stages[stage],input_text=input_text,
                            max_output_tokens=size)
            else:
                key={'independent_review':'verify','single_correction':'correct',
                     'final_assembly':'finalize'}[stage]
                if stage=='independent_review':
                    info=execute_s3_call(client,stage=stage,
                            instructions=s3_stages[key],input_text=input_text,
                            tools=[WEB_TOOL,CODE_TOOL],max_calls=REVIEW_MAX_TOOL_CALLS,
                            max_output_tokens=REVIEW_MAX_OUTPUT_TOKENS)
                elif stage=='single_correction':
                    info=execute_s3_call(client,stage=stage,
                            instructions=s3_stages[key],input_text=input_text,
                            tools=[WEB_TOOL,CODE_TOOL],max_calls=CORRECTION_MAX_TOOL_CALLS,
                            max_output_tokens=CORRECTION_MAX_OUTPUT_TOKENS)
                else:
                    info=execute_s3_call(client,stage=stage,
                            instructions=s3_stages[key],input_text=input_text,
                            max_output_tokens=S3_FINAL_OUTPUT_TOKENS)
            logs.append(info)
            if topic:results['company_research'][topic['key']]=info['output_text']
            else:results[stage]=info['output_text']
            save_progress()
            if stage=='independent_review':
                diag=reviewer_diagnostics(results['independent_review'],fmap)
                print(f'Reviewer coverage: {diag["reviewed_unique_rows"]}/171; '
                      f'REJECT: {diag["reject_rows"]}; missing: {len(diag["missing_field_ids"])}',flush=True)
                if diag['missing_field_ids']:
                    print('WARNING: reviewer omissions are recorded, not retried.',flush=True)
    except Exception as exc:
        failure={'system':'S3','case':4,'run':run_number,'mode':mode,
                 'official':False,'eligible_for_evaluation':False,
                 'status':'technical_failure','error':repr(exc),'timestamp':s2.utc_now(),
                 'task_prompt_sha256':task_sha,'s2_stage_prompts_sha256':s2_sha,
                 's3_stage_prompts_sha256':s3_sha,'reviewer_field_map_sha256':map_sha,
                 'workflow':s3_cfg['design'],
                 'duration_seconds':time.perf_counter()-started,
                 **s2.total_stats(logs),'stage_outputs':results,'stage_logs':logs,
                 'technical_recovery':recovery}
        failure_path=out/f'{mode}_run_{run_number}_technical_failure_{s2.file_timestamp()}.json'
        s2.save_exclusive(failure_path,failure)
        print(f'Technical failure saved: {failure_path}',flush=True)
        raise

    totals=s2.total_stats(logs)
    reviewer_diag=reviewer_diagnostics(results['independent_review'],fmap)
    result={'system':'S3','case':4,'run':run_number,'mode':mode,
            'official':mode=='official','eligible_for_evaluation':mode=='official',
            'status':'completed','timestamp':s2.utc_now(),'incomplete_reason':None,
            'benchmark_version':'v2',
            'prompt_field_counts':{'part_a':96,'part_b_recommended':37,'part_b_alternative':24,'decisions':9},
            'model':s2.MODEL,'workflow_version':s3_cfg['workflow_version'],
            'workflow':s3_cfg['design'],
            'prompt_file':s2.PROMPT_FILE.name,'prompt_sha256':task_sha,
            'task_prompt_sha256':task_sha,
            's2_stage_prompts_file':s2.STAGE_FILE.name,'s2_stage_prompts_sha256':s2_sha,
            's3_stage_prompts_file':S3_STAGES_FILE.name,'s3_stage_prompts_sha256':s3_sha,
            'reviewer_field_map_file':REVIEW_MAP_FILE.name,'reviewer_field_map_sha256':map_sha,
            'configuration':{'reasoning_effort':s2.REASONING_EFFORT,
              'text_verbosity':s2.TEXT_VERBOSITY,
              's2_analyst_pipeline_frozen':True,'s2_analyst_model_calls':9,
              's2_research_worker_count':len(topics),'s2_research_max_tool_calls_each':s2.RESEARCH_MAX_TOOL_CALLS,
              's2_calculate_max_tool_calls':s2.CALCULATE_MAX_TOOL_CALLS,
              'max_output_tokens_stage':s2.MAX_OUTPUT_TOKENS_STAGE,
              'max_output_tokens_extract':s2.MAX_OUTPUT_TOKENS_EXTRACT,
              'max_output_tokens_calculate':s2.MAX_OUTPUT_TOKENS_CALCULATE,
              'max_output_tokens_first_pass_final':s2.MAX_OUTPUT_TOKENS_FINAL,
              'reviewer_max_tool_calls':REVIEW_MAX_TOOL_CALLS,
              'reviewer_has_web_search':True,'reviewer_has_code_interpreter':True,
              'reviewer_fields_numeric':157,'reviewer_fields_categorical':9,'reviewer_fields_narrative':5,
              'reviewer_max_output_tokens':REVIEW_MAX_OUTPUT_TOKENS,
              'correction_max_tool_calls':CORRECTION_MAX_TOOL_CALLS,
              'correction_max_output_tokens':CORRECTION_MAX_OUTPUT_TOKENS,
              'single_correction_pass':True,'final_output_tokens':S3_FINAL_OUTPUT_TOKENS,
              'reviewer_gold_access':False,'second_review_after_correction':False,
              'correction_loop':False,'store':False,'previous_response_id':None,
              'allowed_domains':None,'source_cutoff':'2026-08-14','benchmark_version':'v2'},
            'duration_seconds':(sum(x['duration_seconds'] for x in logs)
                                if recovery else time.perf_counter()-started),
            'current_invocation_duration_seconds':time.perf_counter()-started,
            'technical_recovery':recovery,**totals,
            'reviewer_diagnostics':reviewer_diag,
            'structure_diagnostics':s2.basic_structure(results['final_assembly']),
            'first_pass_structure_diagnostics':s2.basic_structure(results['finalize']),
            'field_change_diagnostics':compare_first_final_fields(results['finalize'],results['final_assembly']),
            'stage_outputs':results,
            'analyst_output':results['finalize'],
            'reviewer_report':results['independent_review'],
            'correction_pack':results['single_correction'],
            'answer':results['final_assembly'],'stage_logs':logs}
    path=official_path if mode=='official' else out/f'pilot_run_{run_number}_{s2.file_timestamp()}.json'
    s2.save_exclusive(path,result)
    (out/f'{mode}_run_{run_number}_progress.json').unlink(missing_ok=True)
    print('\n========== S3 FINAL ANSWER ==========\n'+results['final_assembly'],flush=True)
    print('\n========== S3 RUN INFORMATION ==========',flush=True)
    print(f'Status: completed | Official: {result["official"]} | '
          f'Eligible: {result["eligible_for_evaluation"]}')
    print(f'LLM calls: {totals["model_invocations"]}; '
          f'input tokens: {totals["input_tokens"]}; '
          f'output tokens: {totals["output_tokens"]}')
    print(f'Web tool calls: {totals["web_search_calls"]}; '
          f'code interpreter calls: {totals["code_interpreter_calls"]}')
    print('Saved:',path,flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description='Case 4 S3: S2 + independent reviewer + one correction')
    parser.add_argument('--mode',choices=['check','pilot','official'],required=True)
    parser.add_argument('--run',type=int,choices=[1,2,3],default=1)
    parser.add_argument('--resume-from',type=Path,default=None,
                        help='Technical-failure/progress JSON from the SAME S3 run')
    args=parser.parse_args()
    if args.mode=='check' and args.resume_from:
        parser.error('--resume-from only applies to pilot/official')
    run_s3(args.run,args.mode,resume_from=args.resume_from)


if __name__=='__main__':
    main()
