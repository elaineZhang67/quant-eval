"""Concurrent, resumable S1-S5 evaluation through a local vLLM Chat API.

No labels loaded. Defaults to Qwen3.8-27B served on the same AWS host.
Other providers must be explicitly configured; no fallback or auto model change.
"""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request
from run_failure_judges import (ROOT, DATA, SCHEMAS, COMMON, METHODS, OUTPUT_SCHEMA,
                                SYSTEMS, read_jsonl, helper, payload, validate_output, write_csv)


def infer(item, url, key):
    body=item['body']
    headers={'Content-Type':'application/json'}
    if key: headers['Authorization']='Bearer '+key
    start=time.monotonic()
    req=urllib.request.Request(url,data=json.dumps(body).encode(),headers=headers)
    try:
        with urllib.request.urlopen(req,timeout=900) as f: response=json.load(f)
        latency=time.monotonic()-start
        event={'custom_id':item['custom_id'],'latency_seconds':latency,'response':response}
        try:
            choice=response['choices'][0]
            if choice.get('finish_reason')!='stop':
                raise ValueError('Incomplete response: '+str(choice.get('finish_reason')))
            result=json.loads(choice['message']['content'])
            validate_output(result)
        except (KeyError,TypeError,ValueError) as exc:
            event['validation_error']=str(exc)
            return event,None
        return event,result
    except urllib.error.HTTPError as exc:
        return {'custom_id':item['custom_id'],'latency_seconds':time.monotonic()-start,
                'http_status':exc.code},None
    except (urllib.error.URLError,TimeoutError,ValueError) as exc:
        return {'custom_id':item['custom_id'],'latency_seconds':time.monotonic()-start,
                'error_type':type(exc).__name__},None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',choices=['development','test'],default='development')
    parser.add_argument('--examples',type=int,default=10)
    parser.add_argument('--model',default='qwen38-27b')
    parser.add_argument('--base-url',default='http://127.0.0.1:8000/v1')
    parser.add_argument('--api-key-env',default='QUANT_JUDGE_API_KEY')
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--concurrency',type=int,default=4)
    parser.add_argument('--max-output-tokens',type=int,default=32768)
    parser.add_argument('--effort',choices=['low','medium','xhigh'],default='xhigh')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--generic-provider',action='store_true',help='Omit Qwen-specific template/sampling fields')
    args=parser.parse_args()
    if args.concurrency<1: parser.error('concurrency must be positive')
    parts=urllib.parse.urlsplit(args.base_url)
    if parts.username or parts.password or parts.query or parts.fragment:
        parser.error('base URL must not contain credentials, query strings or fragments')
    if parts.scheme!='https' and parts.hostname not in ['localhost','127.0.0.1','::1']:
        parser.error('Remote endpoints must use HTTPS')
    examples=read_jsonl(DATA/(args.split+'_inputs.jsonl'))
    if args.split=='development':
        groups={}
        for ex in examples:
            groups.setdefault((ex['domain'],ex.get('source_model',ex.get('source_agent',''))),[]).append(ex)
        examples=[v[i] for i in range(max(map(len,groups.values()))) for _,v in sorted(groups.items()) if i<len(v)]
    if args.examples: examples=examples[:args.examples]
    schemas=json.loads(SCHEMAS.read_text())
    helpers=helper()
    requests=[]
    for ex in examples:
        for system in SYSTEMS:
            body={'model':args.model,'messages':[
                {'role':'system','content':COMMON+'\nMETHOD:\n'+METHODS[system]},
                {'role':'user','content':json.dumps(payload(ex,schemas[ex['domain']],system,helpers),ensure_ascii=False)}],
                'max_tokens':args.max_output_tokens, 'reasoning_effort':args.effort,
                'response_format':{'type':'json_schema','json_schema':{'name':'failure_judgment',
                                    'strict':True,'schema':OUTPUT_SCHEMA}}}
            if not args.generic_provider:
                body.update(temperature=1.0,top_p=.95,top_k=20,min_p=0.0,
                            presence_penalty=0.0,repetition_penalty=1.0,seed=42,
                            chat_template_kwargs={'enable_thinking':True})
            requests.append({'custom_id':ex['example_id']+'__'+system,'body':body})
    digest=hashlib.sha256(json.dumps(requests,sort_keys=True).encode()).hexdigest()
    config={'model':args.model,'base_url':args.base_url,'split':args.split,
            'examples':len(examples),'systems':SYSTEMS,'requests_sha256':digest,
            'schemas_sha256':hashlib.sha256(SCHEMAS.read_bytes()).hexdigest(),
            'checkpoint_manifest':json.loads((ROOT/'aws/qwen38_model.json').read_text()) if not args.generic_provider else None,
            'reasoning_effort':args.effort,
            'sampling':'Qwen official thinking defaults, '+args.effort+' effort, seed 42' if not args.generic_provider else 'provider defaults',
            'max_output_tokens':args.max_output_tokens,'concurrency':args.concurrency}
    out=args.run_dir;out.mkdir(parents=True,exist_ok=True)
    mf=out/'config.json'
    if mf.exists() and json.loads(mf.read_text())!=config:
        raise SystemExit('Configuration changed: use a fresh run directory.')
    mf.write_text(json.dumps(config,indent=2))
    (out/'prompts.json').write_text(json.dumps({'common':COMMON,'methods':METHODS,'schema':OUTPUT_SCHEMA},indent=2))
    if args.prepare_only:
        (out/'status.json').write_text(json.dumps({'status':'prepared; not run','requests':len(requests)},indent=2))
        print('Prepared configuration for',len(requests),'requests; no network calls.')
        return
    sf=out/'scores.csv'
    rows=list(csv.DictReader(sf.open())) if sf.exists() else []
    done={r['example_id']+'__'+r['system'] for r in rows}
    pending=[r for r in requests if r['custom_id'] not in done]
    key=os.environ.get(args.api_key_env,'')
    counts={}
    rawpath=out/'raw_responses.jsonl'
    if rawpath.exists():
        for event in read_jsonl(rawpath):
            cid=event['custom_id'];counts[cid]=counts.get(cid,0)+1
    start=time.time();errors=0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        # One bounded wave at a time: stop on bad configuration before flooding requests.
        for offset in range(0,len(pending),args.concurrency):
            wave=pending[offset:offset+args.concurrency]
            futures={pool.submit(infer,r,args.base_url.rstrip('/')+'/chat/completions',key):r for r in wave}
            fatal=False
            for future in concurrent.futures.as_completed(futures):
                request=futures[future];cid=request['custom_id']
                event,result=future.result()
                counts[cid]=counts.get(cid,0)+1
                event['attempt']=counts[cid]
                with rawpath.open('a') as f:f.write(json.dumps(event)+'\n')
                if result is None:
                    errors+=1;fatal=True
                    print('FAILED',cid,'http',event.get('http_status'),'type',event.get('error_type',event.get('validation_error','')),flush=True)
                    continue
                eid,system=cid.rsplit('__',1)
                usage=event['response'].get('usage',{})
                rows.append({'example_id':eid,'system':system,'failure_probability':result['failure_probability'],
                             'latency_seconds':event['latency_seconds'],'input_tokens':usage.get('prompt_tokens',''),
                             'output_tokens':usage.get('completion_tokens',''),
                             'cached_input_tokens':usage.get('prompt_tokens_details',{}).get('cached_tokens',''),
                             'retries':counts[cid]-1,'estimated_cost_usd':''})
                write_csv(sf,rows)
                with (out/'evidence.jsonl').open('a') as f:f.write(json.dumps({'example_id':eid,'system':system,**result})+'\n')
                done.add(cid)
                print(f'{len(done)}/{len(requests)} complete',flush=True)
            (out/'status.json').write_text(json.dumps({'status':'stopped_on_error' if fatal else 'running',
                    'completed':len(done),'expected':len(requests),'errors_this_invocation':errors,
                    'wall_seconds_this_invocation':time.time()-start},indent=2))
            if fatal: raise SystemExit('Stopped after this wave. Valid rows are saved; inspect errors before resuming.')
    (out/'status.json').write_text(json.dumps({'status':'complete','completed':len(done),
                'expected':len(requests),'wall_seconds_this_invocation':time.time()-start},indent=2))

if __name__=='__main__': main()
