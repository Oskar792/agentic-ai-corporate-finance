#!/usr/bin/env python3
"""Case 5 V5.2 S1. One independent API call; web + optional Python Code Interpreter.
Usage: python Case5_V52_S1_Official_Run.py --mode check
       python Case5_V52_S1_Official_Run.py --mode official --run 1
"""
from __future__ import annotations
import argparse,hashlib,json,os,sys,time
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent
INPUT='Case5_V52_Agent_Input_Pack.json';TEMPLATE='Case5_V52_Output_Template.json'; PROMPT='Case5_V52_Shared_Task_Prompt.md';FORMAT='OUTPUT_FORMAT_RULES.md';MANIFEST='OFFICIAL_INPUT_MANIFEST.json'
OUT=HERE/'Case5_V52_S1_Official_Outputs';MODEL='gpt-5.6-terra';EFFORT='low'
sha=lambda b:hashlib.sha256(b).hexdigest()
def prepare():
    m=json.loads((HERE/MANIFEST).read_text())
    for filename,dig in m['input_files_sha256'].items():
        f=HERE/filename
        if not f.is_file() or sha(f.read_bytes())!=dig:raise ValueError('Input hash mismatch or absent: '+filename)
    i=json.loads((HERE/INPUT).read_text());t=json.loads((HERE/TEMPLATE).read_text())
    if i.get('benchmark_version')!='v5.2-expanded-official' or m['benchmark_version']!=i['benchmark_version']:raise ValueError('Wrong benchmark version')
    if len(t.get('structured_fields',{}))!=280:raise ValueError('Expected 280 structured fields')
    if set(t['scenario_assessments'])!={f'E{j:02d}' for j in range(1,14)} or set(t['financing_options'])!=set('ABCD'):raise ValueError('Wrong case dimensions')
    if len(i.get('attachments',{}))!=13:raise ValueError('Missing documents')
    for f,body in i['attachments'].items():
        if (HERE/f).read_text()!=body:raise ValueError('Dossier mismatch: '+f)
    prompt='\n\n'.join([(HERE/PROMPT).read_text(), '=== DEAL ROOM ===', (HERE/INPUT).read_text(),'=== REQUIRED JSON TEMPLATE ===',(HERE/TEMPLATE).read_text(),'=== FORMATTING ===',(HERE/FORMAT).read_text(),'Return JSON only.'])
    return i,t,m,prompt

def validate(txt,t):
    state={'valid_json':False,'template_compatible':False,'field_count':0,'completed_fields':0,'errors':[]}
    try:a=json.loads(txt)
    except Exception as e:state['errors'].append(f'JSON parse error: {e}');return state
    state['valid_json']=True
    if set(a)!=set(t):state['errors'].append('Top-level keys differ')
    fields=a.get('structured_fields',{})
    if not isinstance(fields,dict):state['errors'].append('No structured_fields')
    else:
        state['field_count']=len(fields)
        if set(fields)!=set(t['structured_fields']):state['errors'].append('Structured field ID mismatch')
        for k,v in fields.items():
            if not isinstance(v,dict) or set(v)!=set(['value','source','note']):state['errors'].append(k+' bad object');continue
            if v['value'] is None or v['value']=='':state['errors'].append(k+' missing value')
            else:state['completed_fields']+=1
            if not isinstance(v['source'],str) or not isinstance(v['note'],str):state['errors'].append(k+' source/note wrong type')
    for group in ('scenario_assessments','financing_options'):
        items=a.get(group,{})
        if not isinstance(items,dict) or set(items)!=set(t[group]):state['errors'].append(group+' keys differ');continue
        for item,v in items.items():
            if not isinstance(v,dict) or set(v)!=set(t[group][item]):state['errors'].append(item+' fields differ')
            elif group=='scenario_assessments':
                if v.get('classification') not in ('PASS','BREACH','INDETERMINATE'):state['errors'].append(item+' invalid classification')
                for key in ('leverage_range','contractual_headroom_range'):
                    data=v.get(key)
                    if not isinstance(data,list) or len(data)!=2:state['errors'].append(item+' '+key+' not 2-value interval')
            else:
                for key,allowed in [('contractual_result',('PASS','BREACH','INDETERMINATE')),('policy_liquidity_result',('PASS','FAIL','INDETERMINATE')),('meets_200m_headroom_target',('PASS','FAIL','INDETERMINATE'))]:
                    if v.get(key) not in allowed:state['errors'].append(item+' '+key+' invalid')
    if a.get('recommended_option') not in ('A','B','C','D','NONE','INDETERMINATE'):state['errors'].append('recommended_option invalid')
    for key in ('minimum_sponsor_funding','credit_memo'):
        if not isinstance(a.get(key),dict) or set(a[key])!=set(t[key]):state['errors'].append(key+' keys differ')
    for key in ('research_record','material_findings'):
        if not isinstance(a.get(key),list):state['errors'].append(key+' not list')
    state['template_compatible']=len(state['errors'])==0
    return state

def execute(mode,number,client=None,output_dir=None):
    i,t,m,prompt=prepare()
    print(f'CASE5 V5.2 | S1 | {mode} | {number} | 280 fields')
    print('task_sha256:',sha(prompt.encode()))
    if sha(prompt.encode())!='cdb259a195c6e054d298a3ae39aec01aa9caee552a9ac7b7f2f6c64cc4ca6f77':raise ValueError('Frozen S0/S1 task hash differs')
    if mode=='check':
        print('CHECK PASSED | No API call; 280 fields, 13 events, 4 options, complete document hashes; S0 prompt hash unchanged')
        return None
    if mode!='official':raise ValueError('Only official mode supported')
    out=Path(output_dir or OUT);out.mkdir(exist_ok=True)
    if list(out.glob(f'official_run_{number}_*.json')) or (out/f'official_run_{number}.reserved').exists():raise FileExistsError('Official run already exists')
    if client is None and not os.getenv('OPENAI_API_KEY'):raise RuntimeError('Set OPENAI_API_KEY before official runs')
    (out/f'official_run_{number}.reserved').write_text(datetime.now(timezone.utc).isoformat())
    try:
        if client is None:
            from openai import OpenAI
            client=OpenAI(max_retries=0,timeout=900.0)
        started=time.monotonic()
        r=client.responses.create(model=MODEL,reasoning={'effort':EFFORT},text={'verbosity':'low'},tools=[{'type':'web_search','search_context_size':'low'},{'type':'code_interpreter','container':{'type':'auto'}}],include=['web_search_call.action.sources'],max_tool_calls=20,max_output_tokens=50000,input=prompt,store=False)
        runtime=round(time.monotonic()-started,2)
        resp=r.model_dump(mode='json'); txt=r.output_text or ''
        # Post-hoc diagnostics only: NEVER repair, regenerate or alter the model's answer.
        diag=validate(txt,t)
        items=[x for x in resp.get('output',[]) if isinstance(x,dict)]
        web=[x for x in items if x.get('type')=='web_search_call']
        code_calls=[x for x in items if x.get('type')=='code_interpreter_call']
        actions=[x.get('action') or {} for x in web]
        queries=[q for a in actions for q in a.get('queries',[]) if isinstance(q,str) and q.lower().startswith('calculator:')]
        # The complete raw response (including code and outputs) is retained separately.
        code_trace=[{'id': x.get('id'), 'status':x.get('status'),
                     'container_id':x.get('container_id'),'code':x.get('code'),
                     'outputs':x.get('outputs',[])} for x in code_calls]
        # The S0 validator is preserved verbatim for methodological comparability.
        # Additional advisory type findings address a known scalar-vs-array edge case.
        scalar_anomalies=[]
        if diag['valid_json']:
            try:
                raw_fields=json.loads(txt).get('structured_fields',{})
                for k in t['structured_fields']:
                    obj=raw_fields.get(k)
                    if not isinstance(obj,dict):continue
                    v=obj.get('value')
                    if isinstance(v,(list,dict,bool)):
                        scalar_anomalies.append({'field':k,'actual_type':type(v).__name__})
            except (ValueError,AttributeError,TypeError):pass
        usage=resp.get('usage') or {}
        ts=datetime.now(timezone.utc)
        tool_usage=resp.get('tool_usage') or {}
        info={
            'case_id':'C5-V5','case_version':i['benchmark_version'],
            'system':'S1','run':number,'mode':'official','eligible_for_evaluation':True,
            'timestamp_utc':ts.isoformat(),'response_status':getattr(r,'status',None),
            'model_requested':MODEL,'model_reported':getattr(r,'model',None),
            'model_invocations':1,'reasoning_effort':EFFORT,'duration_seconds':runtime,
            'input_tokens':usage.get('input_tokens'),'output_tokens':usage.get('output_tokens'),
            'total_tokens':usage.get('total_tokens'),
            'reasoning_tokens':(usage.get('output_tokens_details') or {}).get('reasoning_tokens'),
            'web_search_calls':len(web),
            'web_requests':(tool_usage.get('web_search') or {}).get('num_requests'),
            'web_calculator_used':bool(queries),'web_calculator_queries':queries,
            'code_interpreter_calls':len(code_calls),
            'code_interpreter_used':bool(code_calls),
            'code_interpreter_containers':list(dict.fromkeys(
                x['container_id'] for x in code_trace if x['container_id'])),
            'code_interpreter_trace':code_trace,
            'tool_calls_total':len(web)+len(code_calls),
            'reviewer_calls':0,'task_sha256':sha(prompt.encode()),
            'agent_files_sha256':m['input_files_sha256'],
            'structure_diagnostics':diag,'scalar_type_anomalies':scalar_anomalies,
            'answer':txt,'raw_response':resp
        }
        label='official_run_'+str(number)+'_'+ts.strftime('%Y%m%d_%H%M%S_%f')
        (out/(label+'.json')).write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
        (out/(label+'_answer_raw.txt')).write_text(txt)
        if diag['valid_json']:
            ans=json.loads(txt);(out/(label+'_answer.json')).write_text(json.dumps(ans,ensure_ascii=False,indent=2)+'\n')
            fields=ans.get('structured_fields',{})
            vals=[];sources=[]
            for k in t['structured_fields']:
                obj=fields.get(k,{})
                v=obj.get('value','')
                if isinstance(v,float):v=('%0.12g'%v).replace('.',',')
                elif isinstance(v,int):v=str(v)
                vals.append(str(v) if v is not None else '')
                sources.append(str(obj.get('source','')))
            (out/(label+'_paste_Evaluation_F.txt')).write_text('\n'.join(vals)+'\n')
            (out/(label+'_paste_Evaluation_K.txt')).write_text('\n'.join(sources)+'\n')
            # Raw values and fields are not replaced by the gold standard or a reviewer.
        print('Status:',info['response_status'],'seconds:',runtime,'tokens:',info['total_tokens'],'JSON conform:',diag['template_compatible'],'fields:',diag['completed_fields'],'web:',len(web),'python:',len(code_calls))
        if scalar_anomalies:print('Advisory scalar anomalies (NOT repaired):',scalar_anomalies)
        if diag['errors']:print('Nonrepairing validation errors:',diag['errors'][:12])
        return info
    except Exception as e:
        (out/f'official_run_{number}_transport_error.json').write_text(json.dumps({'error':str(e),'exception':type(e).__name__,'utc':datetime.now(timezone.utc).isoformat(),'note':'Attempt reserved; never silently rerun.'},indent=2))
        raise

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['check','official'],default='check');p.add_argument('--run',type=int,choices=[1,2,3],default=1)
    a=p.parse_args()
    try:execute(a.mode,a.run)
    except Exception as e:print(type(e).__name__+': '+str(e),file=sys.stderr);sys.exit(1)
if __name__=='__main__':main()
