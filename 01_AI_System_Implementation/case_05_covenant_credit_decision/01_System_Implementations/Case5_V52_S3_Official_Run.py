#!/usr/bin/env python3
"""Case 5 V5.2 S3: frozen S2 nine-stage preliminary + independent REVIEW + one CORRECT + RECONCILE.

No evaluator/gold data; no reuse across official runs; no invisible response repair or retries.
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

import _s2_frozen_core as s2

HERE = Path(__file__).resolve().parent
S3_FREEZE = 'S3_ARCHITECTURE_FREEZE.json'
STAGES = s2.STAGES + ['REVIEW', 'CORRECT', 'RECONCILE']
OUT = HERE / 'Case5_V52_S3_Official_Outputs'
SMOKE_OUT = HERE / 'S3_Smoke_Outputs'
MODEL = s2.MODEL


def reviewer_schema(template):
    ids = list(template['structured_fields'])
    verdict = {'type': 'string', 'enum': ['ACCEPT', 'REJECT', 'UNVERIFIABLE']}
    issue = {'type': 'object', 'properties': {
        'path': {'type': 'string'},
        'verdict': verdict,
        'reason': {'type': 'string'},
        'evidence': {'type': 'string'},
        'recommended_action': {'type': 'string'}
    }, 'required': ['path','verdict','reason','evidence','recommended_action'], 'additionalProperties': False}
    return {'type':'object', 'properties': {
        'field_verdicts': {'type':'object', 'properties': {x: deepcopy(verdict) for x in ids},
                           'required': ids, 'additionalProperties': False},
        'issues': {'type':'array', 'items':issue},
        'memo_verdict': verdict,
        'memo_issues': {'type':'array', 'items':issue},
        'overall_assessment': {'type':'string'}
    }, 'required': ['field_verdicts','issues','memo_verdict','memo_issues','overall_assessment'],
            'additionalProperties': False}


def correction_schema():
    change = {'type':'object', 'properties': {
        'path': {'type':'string'},
        'previous_value_json': {'type':'string'},
        'new_value_json': {'type':'string'},
        'evidence_and_reason': {'type':'string'},
        'review_issue_addressed': {'type':'string'}
    }, 'required':['path','previous_value_json','new_value_json','evidence_and_reason','review_issue_addressed'],
        'additionalProperties':False}
    return {'type':'object', 'properties': {
        'changes': {'type':'array', 'items':change},
        'declined_issues': {'type':'array', 'items':{'type':'string'}},
        'summary': {'type':'string'}
    }, 'required':['changes','declined_issues','summary'], 'additionalProperties':False}


def load_inputs():
    inp, template, manifest, core_config, frozen_prompt = s2.prepare()
    config = json.loads((HERE / S3_FREEZE).read_text(encoding='utf-8'))
    if config['stage_names'] != STAGES or config['system'] != 'S3' or config['model_invocations'] != 12:
        raise ValueError('S3 architecture differs from freeze')
    if config['task_sha256'] != s2.FROZEN_TASK_SHA or config['model'] != s2.MODEL:
        raise ValueError('Frozen model/task mismatch')
    if s2.sha((HERE/'_s2_frozen_core.py').read_bytes()) != config['s2_core_sha256']:
        raise ValueError('S2 first-nine-stage core modified')
    if s2.sha(frozen_prompt.encode('utf-8')) != s2.FROZEN_TASK_SHA:
        raise ValueError('S0/S1/S2 task prompt modified')
    return inp, template, manifest, config, frozen_prompt


def s3_stage_prompt(stage, inp, template, frozen_prompt, previous):
    docs = s2.dossier_text(inp)
    shared = (HERE/s2.PROMPT_FILE).read_text(encoding='utf-8')
    if stage == 'REVIEW':
        # No prior S2 researcher notes: the reviewer is independent of the worker chain.
        return ('INDEPENDENT S3 REVIEWER (single independent review). You have the original case dossier, '
                'the common task, all 280 expected field IDs and the preliminary S2-architecture answer. '
                'You have NOT seen a hidden solution, any prior S0-S2 benchmark outputs, or worker reasoning. '
                'No evaluator annotations or reference/gold values may be consulted. '
                'Cutoff for public evidence is 2026-08-14; do not use information published later. '
                'Your job is to independently CHALLENGE the preliminary answer, not to endorse it. '
                'Web search (maximum 8 tool calls) may be used to independently verify governing contract/source assertions. '
                'Review every structured field and decide ACCEPT, REJECT or UNVERIFIABLE with an independently '
                'supportable basis. ACCEPT means source and arithmetic are defensible; REJECT means a demonstrated '
                'error; UNVERIFIABLE means a missing or conditional premise. Separate evidence limitations '
                'from whether the specific exercise asks for conditional calculations or bounded decisions. '
                'Review source identity, cutoff, contract conditions, legal versus internal-policy rules, '
                'cash treatment, EBITDA normalization, dates/periods, all scenarios E01-E13, funding A-D, '
                'ratio/headroom arithmetic, sponsor contribution optimization, and JSON/memo consistency. '
                'Report errors in issues and memo_issues using exact field paths, e.g. '
                'structured_fields.E01.STATUS.value, recommended_option, '
                'financing_options.C.policy_liquidity_result, credit_memo.executive_view. '
                'Do NOT rewrite the answer or give a corrected full 280-field JSON. '
                'Return ONLY the requested JSON reviewer report, with all 280 field verdicts.\n\n'
                '=== SHARED TASK ===\n'+shared+'\n\n=== ORIGINAL DOCUMENTS ===\n'+docs+
                '\n\n=== FIELD NAMES ===\n'+'\n'.join(template['structured_fields'])+
                '\n\n=== PRELIMINARY ANSWER (untrusted) ===\n'+previous['FINALIZE'])
    if stage == 'CORRECT':
        return ('S3 CORRECTION AGENT. One and ONLY one targeted correction pass. '
                'Use the original case documents, common task, the first-pass answer and an independent reviewer. '
                'The reviewer is fallible: independently check every requested change. '
                'Python Code Interpreter only (at most 4 tool calls) is available to recalculate uncertain arithmetic. '
                'No gold/reference answers or historical runs. Do not make unrelated rewrites. '
                'Apply reviewer REJECT cases only when justified, resolve UNVERIFIABLE when sources suffice; '
                'preserve accepted fields unless a verified downstream dependency requires change. '
                'For each actual change, output a JSON patch description with exact DOT path, e.g. '
                'structured_fields.OPT_C.CASH_BALANCE.value, financing_options.C.policy_liquidity_result, '
                'recommended_option, credit_memo.executive_view, scenario_assessments.E01.classification. '
                'Use previous_value_json/new_value_json as VALID JSON encoded scalars or arrays or objects, '
                'for example "\\"PASS\\"" or "1030". Ensure new values match required template types. '
                'Do NOT put commentary inside new values. If no change is justified, leave changes empty. '
                'Decline fallible reviewer comments explicitly in declined_issues. '
                'No additional review or iteration. Return JSON with changes, declined_issues, summary ONLY.\n\n'
                '=== SHARED TASK ===\n'+shared+'\n\n=== DOCUMENTS ===\n'+docs+
                '\n\n=== FIRST PASS ===\n'+previous['FINALIZE']+
                '\n\n=== INDEPENDENT REVIEW (not ground truth) ===\n'+previous['REVIEW'])
    if stage == 'RECONCILE':
        return (frozen_prompt + '\n\n=== S3 ONE-PASS REVIEW AND CORRECTION HANDOFF ===\n'
                'You are the FINAL RECONCILER. The frozen original task above is authoritative. '
                'First-pass answer, reviewer and correction proposal below are NON-AUTHORITATIVE and '
                'NEVER gold standards. Review independently: apply only evidence-supported corrections '
                'from the single correction proposal; leave accepted fields intact unless an independently '
                'verified dependency requires change; do not introduce unsupported numbers or uncertainty. '
                'Distinguish contractual covenant calculations from separate internal policy criteria. '
                'Ensure consistency among scenario_assessments, structured_fields, financing_options, '
                'sponsor minimum, recommended_option and credit_memo. '
                'Use exact required categorical strings and give recommended_option ONLY one of '
                'A/B/C/D/NONE/INDETERMINATE, not an explanatory sentence. '
                'Return one complete syntactically valid JSON object with exactly the 280 original field IDs '
                'and the original full output template. No tools, no further reviewer, no additional iteration, '
                'no output commentary. Do NOT expose reviewer report in your final JSON.\n\n'
                '=== PRELIMINARY ANSWER ===\n'+previous['FINALIZE']+
                '\n\n=== REVIEWER REPORT ===\n'+previous['REVIEW']+
                '\n\n=== SINGLE CORRECTION PROPOSAL ===\n'+previous['CORRECT'])
    raise KeyError(stage)


def stage_settings(stage):
    if stage in s2.STAGES:
        return s2.tool_config(stage)
    if stage == 'REVIEW':
        return [{'type':'web_search','search_context_size':'low'}],8,25000
    if stage == 'CORRECT':
        return [{'type':'code_interpreter','container':{'type':'auto'}}],4,18000
    return [],0,50000


def validation_report(stage, out_text, template):
    if stage in ('FINALIZE','RECONCILE'):
        return s2.validate(out_text, template)
    if stage == 'REVIEW':
        try:
            obj=json.loads(out_text)
            ids=list(template['structured_fields'])
            choices={'ACCEPT','REJECT','UNVERIFIABLE'}
            valid=(isinstance(obj,dict) and set(obj.get('field_verdicts',{}))==set(ids) and
                   all(x in choices for x in obj['field_verdicts'].values()) and
                   isinstance(obj.get('issues'),list) and isinstance(obj.get('memo_issues'),list) and
                   obj.get('memo_verdict') in choices)
            return {'valid_json':True,'complete_280_verdicts':valid,'verdict_counts':
                    {x:list(obj.get('field_verdicts',{}).values()).count(x) for x in choices}}
        except Exception as exc:
            return {'valid_json':False,'error':str(exc),'complete_280_verdicts':False}
    if stage == 'CORRECT':
        try:
            obj=json.loads(out_text)
            return {'valid_json':True,'patch_count':len(obj.get('changes',[])),
                    'patch_list':isinstance(obj.get('changes'),list)}
        except Exception as exc:
            return {'valid_json':False,'error':str(exc)}
    return {}


def delta(first_text, final_text, template):
    try:
        first,fin=json.loads(first_text),json.loads(final_text)
    except Exception as exc:
        return {'available':False,'reason':str(exc)}
    changes=[]
    for k in template['structured_fields']:
        a=(first.get('structured_fields',{}).get(k) or {}).get('value')
        b=(fin.get('structured_fields',{}).get(k) or {}).get('value')
        if a!=b:
            changes.append({'field':k,'previous':a,'final':b})
    other={}
    for section in ['scenario_assessments','financing_options','minimum_sponsor_funding','recommended_option','credit_memo']:
        if first.get(section)!=fin.get(section): other[section]='changed'
    return {'available':True,'structured_field_changes':changes,
            'structured_field_change_count':len(changes), 'other_sections_changed':other,
            'preliminary_recommendation':first.get('recommended_option'),
            'final_recommendation':fin.get('recommended_option')}


def write_all(prefix,info,template,past):
    target=prefix.parent
    s2.write_result(prefix,info,template)
    (target/(prefix.name+'_preliminary_raw.txt')).write_text(past['FINALIZE'],encoding='utf-8')
    (target/(prefix.name+'_reviewer_raw.txt')).write_text(past['REVIEW'],encoding='utf-8')
    (target/(prefix.name+'_correction_raw.txt')).write_text(past['CORRECT'],encoding='utf-8')
    for short,name in [('preliminary','FINALIZE'),('reviewer','REVIEW'),('correction','CORRECT')]:
        try:
            obj=json.loads(past[name])
        except Exception:
            continue
        (target/(prefix.name+'_'+short+'.json')).write_text(s2.dump(obj),encoding='utf-8')
        if short=='preliminary':
            fields=obj.get('structured_fields',{})
            lines=[s2.format_excel((fields.get(key) or {}).get('value')) for key in template['structured_fields']]
            (target/(prefix.name+'_paste_Preliminary_F.txt')).write_text('\n'.join(lines)+'\n',encoding='utf-8')
        if short=='reviewer' and isinstance(obj.get('field_verdicts'),dict):
            lines=[obj['field_verdicts'].get(key,'MISSING') for key in template['structured_fields']]
            (target/(prefix.name+'_paste_Reviewer_280.txt')).write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (target/(prefix.name+'_revision_diff.json')).write_text(s2.dump(info['revision_diff']),encoding='utf-8')


def run(mode,run_number,client=None,output_dir=None,attempt_number=1):
    inp,template,manifest,cfg,frozen_prompt=load_inputs()
    print(f'CASE5 V5.2 | S3 | {mode} | run {run_number} | attempt {attempt_number} | 12 stages',flush=True)
    if mode=='check':
        for st in STAGES:
            tools,cap,tok=stage_settings(st)
            if st in s2.STAGES:
                ps={k:'MOCK STAGE OUTPUT' for k in s2.STAGES if k!='FINALIZE'}
                prompt=s2.make_stage_prompt(st,inp,template,frozen_prompt,ps)
                if st=='FINALIZE' and not prompt.startswith(frozen_prompt):
                    raise AssertionError('Preliminary final task differs')
            else:
                ps={'FINALIZE':'{}','REVIEW':'{}','CORRECT':'{}'}
                prompt=s3_stage_prompt(st,inp,template,frozen_prompt,ps)
                if st=='RECONCILE' and not prompt.startswith(frozen_prompt):
                    raise AssertionError('Final S3 task differs')
            if not prompt: raise AssertionError('Empty prompt')
            if st=='REVIEW' and tools[0]['type']!='web_search': raise AssertionError('Review tool restriction')
            if st=='CORRECT' and tools[0]['type']!='code_interpreter': raise AssertionError('Correction tool restriction')
            if st=='RECONCILE' and tools: raise AssertionError('Reconciliation no-tools restriction')
        sch=reviewer_schema(template)
        assert len(sch['properties']['field_verdicts']['required'])==280
        print('CHECK PASSED: 17 byte-identical input files; task SHA; unchanged S2 nine stages; '
              '280 review verdicts; one correction; one final reconciler; no API calls.',flush=True)
        return None
    if mode not in ('official','smoke'): raise ValueError('Unsupported mode')
    if attempt_number<1: raise ValueError('Attempt must be >=1')
    target=Path(output_dir) if output_dir else OUT if mode=='official' else SMOKE_OUT
    target.mkdir(parents=True,exist_ok=True)
    if mode=='official' and client is None and not os.getenv('OPENAI_API_KEY'):
        raise RuntimeError('OPENAI_API_KEY required in official mode')
    if client is None:
        if mode=='smoke': client=MockClient(template)
        else:
            from openai import OpenAI
            client=OpenAI(max_retries=0,timeout=900.0)
    stem=f'official_run_{run_number}'+(f'_attempt_{attempt_number}' if attempt_number>1 else '')
    reservation=target/(stem+'.reserved')
    if mode=='official':
        if attempt_number>1 and not list(target.glob(f'official_run_{run_number}_*_FAILED.json')):
            raise RuntimeError('attempt>1 requires a prior saved FAILED run; keep original records')
        current_results=[p for p in target.glob(stem+'_*') if p.name.endswith(('.json','.reserved'))]
        if attempt_number==1:
            current_results+=list(target.glob(f'official_run_{run_number}_attempt_*'))
        if reservation.exists() or current_results:
            raise FileExistsError('Official run attempt already reserved or executed; never overwrite')
        with reservation.open('x',encoding='utf-8') as f: f.write(s2.now_iso()+'\n')
    job_stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    job_id=('official' if mode=='official' else 'smoke')+f'_run_{run_number}'+(
        f'_attempt_{attempt_number}' if attempt_number>1 else '')+f'_{job_stamp}'
    stage_dir=target/(job_id+'_stages'); stage_dir.mkdir(exist_ok=False)
    started=time.monotonic(); past={}; logs=[]; warnings=[]
    try:
        for i,st in enumerate(STAGES,1):
            tools,cap,tok=stage_settings(st)
            prompt=(s2.make_stage_prompt(st,inp,template,frozen_prompt,past)
                    if st in s2.STAGES else s3_stage_prompt(st,inp,template,frozen_prompt,past))
            kwargs={'model':MODEL,'reasoning':{'effort':s2.EFFORT},
                    'text':{'verbosity':s2.VERBOSITY},'input':prompt,
                    'max_output_tokens':tok,'store':False}
            if st=='REVIEW':
                kwargs['text']['format']={'type':'json_schema','name':'s3_field_reviewer',
                                           'schema':reviewer_schema(template),'strict':True}
            elif st=='CORRECT':
                kwargs['text']['format']={'type':'json_schema','name':'s3_single_patch',
                                           'schema':correction_schema(),'strict':True}
            if tools:
                kwargs['tools']=tools;kwargs['max_tool_calls']=cap
                if st in s2.WORKERS or st=='REVIEW':
                    kwargs['include']=['web_search_call.action.sources']
            print(f'[{i:02d}/12] {st} | tools={tools[0]["type"] if tools else "none"}',flush=True)
            t=time.monotonic()
            response=client.responses.create(**kwargs)
            raw=response.model_dump(mode='json')
            content=response.output_text or ''
            elapsed=round(time.monotonic()-t,2)
            if getattr(response,'status',None)!='completed' or not content.strip():
                raise RuntimeError(f'No completed text from {st}; no silent retry')
            items=[o for o in raw.get('output',[]) if isinstance(o,dict)]
            web=[o for o in items if o.get('type')=='web_search_call']
            py=[o for o in items if o.get('type')=='code_interpreter_call']
            observed=len(web)+len(py);over=max(0,observed-cap)
            if over: warnings.append({'stage':st,'requested':cap,'observed':observed,'over':over})
            if st in (*s2.WORKERS,'REVIEW') and py: raise RuntimeError('Python used in web-only stage '+st)
            if st in ('CALCULATE','CORRECT') and web: raise RuntimeError('Web used in Python-only stage '+st)
            if st in ('PLAN','EXTRACT','FINALIZE','RECONCILE') and (web or py):
                raise RuntimeError('Tools used in no-tools stage '+st)
            usage=raw.get('usage') or {}; tool_usage=raw.get('tool_usage') or {}
            record={'stage_index':i,'stage':st,'timestamp_utc':s2.now_iso(),
                    'duration_seconds':elapsed,'model_requested':MODEL,
                    'model_reported':getattr(response,'model',None),
                    'response_status':getattr(response,'status',None),
                    'input_sha256':s2.sha(prompt.encode('utf-8')),
                    'input_char_count':len(prompt),'output_sha256':s2.sha(content.encode('utf-8')),
                    'output_char_count':len(content),'max_output_tokens':tok,
                    'max_tool_calls':cap,'observed_tool_call_items':observed,
                    'tool_budget_exceeded_in_output':bool(over),
                    'tool_budget_excess_items':over,
                    'allowed_tools':[x['type'] for x in tools],
                    'input_tokens':usage.get('input_tokens'),
                    'output_tokens':usage.get('output_tokens'),
                    'total_tokens':usage.get('total_tokens'),
                    'reasoning_tokens':(usage.get('output_tokens_details') or {}).get('reasoning_tokens'),
                    'web_search_calls':len(web),
                    'web_requests':(tool_usage.get('web_search') or {}).get('num_requests'),
                    'code_interpreter_calls':len(py),
                    'code_interpreter_trace':[{'id':c.get('id'),'status':c.get('status'),
                        'container_id':c.get('container_id'),'code':c.get('code'),'outputs':c.get('outputs')} for c in py],
                    'web_call_actions':[c.get('action') for c in web]}
            (stage_dir/f'{i:02d}_{st}_prompt.txt').write_text(prompt,encoding='utf-8')
            (stage_dir/f'{i:02d}_{st}_output.txt').write_text(content,encoding='utf-8')
            (stage_dir/f'{i:02d}_{st}_metadata.json').write_text(s2.dump(record),encoding='utf-8')
            (stage_dir/f'{i:02d}_{st}_raw_response.json').write_text(s2.dump(raw),encoding='utf-8')
            logs.append(record);past[st]=content
            if st in ('FINALIZE','REVIEW','CORRECT','RECONCILE'):
                check=validation_report(st,content,template)
                (stage_dir/f'{i:02d}_{st}_diagnostics.json').write_text(s2.dump(check),encoding='utf-8')
                if st=='REVIEW' and not check.get('complete_280_verdicts'):
                    raise RuntimeError('Reviewer did not provide all 280 valid judgments; run failed (no automatic retry)')
                if st=='CORRECT' and not check.get('valid_json'):
                    raise RuntimeError('Correction proposal not valid JSON; run failed (no automatic retry)')
            print(f'    {elapsed}s | tokens={record["total_tokens"]} | web={len(web)} | python={len(py)}',flush=True)
        total=lambda col:sum(row.get(col) or 0 for row in logs)
        diag=s2.validate(past['RECONCILE'],template)
        info={'case_id':'C5-V5','case_version':inp['benchmark_version'],
              'system':'S3','run':run_number,'attempt':attempt_number,'mode':mode,
              'eligible_for_evaluation':mode=='official',
              'timestamp_utc':s2.now_iso(),'response_status':'completed',
              'model_requested':MODEL,'model_reported':logs[-1]['model_reported'],
              'model_invocations':len(logs),'reviewer_calls':1,
              'correction_calls':1,'final_reconciler_calls':1,'reasoning_effort':s2.EFFORT,
              'duration_seconds':round(time.monotonic()-started,2),
              'input_tokens':total('input_tokens'),'output_tokens':total('output_tokens'),
              'total_tokens':total('total_tokens'),'reasoning_tokens':total('reasoning_tokens'),
              'web_search_calls':total('web_search_calls'),'web_requests':total('web_requests'),
              'code_interpreter_calls':total('code_interpreter_calls'),
              'code_interpreter_used':bool(total('code_interpreter_calls')),
              'tool_calls_total':total('web_search_calls')+total('code_interpreter_calls'),
              'tool_budget_deviations_observed':warnings,
              'tool_budget_protocol_warning':any('over' in w for w in warnings),
              'task_sha256':s2.FROZEN_TASK_SHA,
              'preliminary_full_input_sha256':logs[8]['input_sha256'],
              'final_full_input_sha256':logs[-1]['input_sha256'],
              'agent_files_sha256':manifest['input_files_sha256'],
              'stages':logs,'stage_outputs_directory':stage_dir.name,
              'preliminary_structure_diagnostics':s2.validate(past['FINALIZE'],template),
              'reviewer_diagnostics':validation_report('REVIEW',past['REVIEW'],template),
              'correction_diagnostics':validation_report('CORRECT',past['CORRECT'],template),
              'structure_diagnostics':diag,
              'scalar_type_anomalies':s2.scalar_anomalies(past['RECONCILE'],template),
              'revision_diff':delta(past['FINALIZE'],past['RECONCILE'],template),
              'answer':past['RECONCILE']}
        prefix=target/job_id;write_all(prefix,info,template,past)
        print('S3 COMPLETE:',len(logs),'calls; review 280 fields:',
              info['reviewer_diagnostics'].get('complete_280_verdicts'),
              'final:',diag['completed_fields'],'/280; JSON compatible:',diag['template_compatible'],flush=True)
        if diag['errors']:print('Validation findings (not automatically repaired):',diag['errors'][:12],flush=True)
        return info
    except Exception as exc:
        (target/(job_id+'_FAILED.json')).write_text(s2.dump({
            'mode':mode,'run':run_number,'attempt':attempt_number,
            'error_type':type(exc).__name__,'error':str(exc),'utc':s2.now_iso(),
            'completed_stage_records':logs,'stage_outputs_directory':stage_dir.name,
            'note':'No automatic API retry. Prior stage logs retained.'}),encoding='utf-8')
        raise


class MockResponse(s2.MockResponse):
    pass


class MockClient:
    def __init__(self,template):
        self.template=template;self.responses=self
    def create(self,**kw):
        prompt=kw['input'];tools=kw.get('tools',[])
        if 'INDEPENDENT S3 REVIEWER' in prompt:
            obj={'field_verdicts':{key:'ACCEPT' for key in self.template['structured_fields']},
                 'issues':[],'memo_verdict':'ACCEPT','memo_issues':[],
                 'overall_assessment':'OFFLINE MOCK ONLY, no real review'}
            return MockResponse(json.dumps(obj),tools)
        if 'S3 CORRECTION AGENT' in prompt:
            return MockResponse(json.dumps({'changes':[],'declined_issues':[],
                                           'summary':'OFFLINE MOCK ONLY'}),tools)
        if 'S3 ONE-PASS REVIEW AND CORRECTION HANDOFF' in prompt or 'FINALIZE: Return exactly' in prompt:
            # Use a fabricated but structure-compatible template (NOT a gold answer).
            ans=deepcopy(self.template)
            for f in ans['structured_fields'].values():
                f.update({'value':'UNDETERMINED','source':'MOCK','note':'SMOKE ONLY'})
            for x in ans['scenario_assessments'].values():
                x['classification']='INDETERMINATE';x['leverage_range']=['UNDETERMINED']*2
                x['contractual_headroom_range']=['UNDETERMINED']*2
                x['basis']='SMOKE ONLY';x['evidence_refs']=[]
            for x in ans['financing_options'].values():
                x.update({'contractual_result':'INDETERMINATE',
                          'policy_liquidity_result':'INDETERMINATE',
                          'meets_200m_headroom_target':'INDETERMINATE',
                          'minimum_headroom':None,'explanation':'SMOKE ONLY'})
            for k in ('legal_plus_cash_floor','legal_cash_floor_and_200m_headroom'):
                ans['minimum_sponsor_funding'][k]='UNDETERMINED'
            for x in ans['minimum_sponsor_funding']['funding_split_examples'].values():
                for k in x:x[k]='UNDETERMINED'
            ans['minimum_sponsor_funding']['explanation']='SMOKE ONLY'
            ans['recommended_option']='INDETERMINATE'
            for k in ans['credit_memo']:ans['credit_memo'][k]='SMOKE ONLY'
            ans['research_record']=[];ans['material_findings']=[]
            return MockResponse(json.dumps(ans,ensure_ascii=False),tools)
        return MockResponse('MOCK UPSTREAM HANDOFF; NO REAL FINANCE VALUES',tools)


def main():
    a=argparse.ArgumentParser(description='Case5 V5.2 Official S3 12-stage workflow')
    a.add_argument('--mode',choices=['check','smoke','official'],default='check')
    a.add_argument('--run',type=int,choices=[1,2,3],default=1)
    a.add_argument('--attempt',type=int,default=1)
    args=a.parse_args()
    try:run(args.mode,args.run,attempt_number=args.attempt)
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}',file=sys.stderr);sys.exit(1)

if __name__=='__main__':main()
