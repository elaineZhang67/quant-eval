"""Finish the authorized report only after inference reports complete."""
from pathlib import Path
import subprocess,time,json
root=Path(__file__).resolve().parents[1]
run=root/'judge_v2'
py='/Users/chengzi/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3'
for _ in range(360):
    log=(run/'run.log').read_text() if (run/'run.log').exists() else ''
    if 'COMPLETE 160' in log:
        subprocess.run(['node','/Users/chengzi/.codex/plugins/cache/openai-primary-runtime/pdf/26.1112.11011/skills/pdf/container_tools/mark_artifact_operation_started.mjs','--operation-kind','edit','--expected-output-count','2','--output-format','pdf'],check=True)
        subprocess.run([py,str(root/'finalize_project_v2.py')],cwd=root.parent,check=True)
        subprocess.run([py,str(root/'verify_hw4.py')],cwd=root.parent,check=True)
        for name in ['hw4_solution.tex','hw4_project_v2.tex']:
            for _ in range(2):
                subprocess.run(['/Library/TeX/texbin/pdflatex','-interaction=nonstopmode','-halt-on-error',name],cwd=root,check=True,stdout=subprocess.DEVNULL)
        (run/'REPORT_COMPILED.json').write_text(json.dumps({'status':'compiled; pending visual inspection','rows':160}))
        print('REPORT COMPILED; visual inspection remains',flush=True)
        break
    if 'Traceback (most recent call last)' in log:
        raise RuntimeError('Inference stopped with an error; inspect run.log')
    time.sleep(30)
else:raise TimeoutError('Inference did not finish within three hours')
