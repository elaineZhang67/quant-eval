"""Download the exact BF16 checkpoint on an adequately provisioned AWS disk."""
import argparse
import json
from pathlib import Path
import shutil

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination',type=Path,default=Path('/opt/models/Qwen3.8-27B'))
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    config=json.loads(Path(__file__).with_name('qwen38_model.json').read_text())
    parent=args.destination
    while not parent.exists(): parent=parent.parent
    free=shutil.disk_usage(parent).free/2**30
    print(json.dumps({'model':config['repo_id'],'revision':config['revision'],
                      'free_gib':round(free,2),'minimum_free_gib':config['minimum_free_disk_gib']},indent=2))
    if free<config['minimum_free_disk_gib']:
        raise SystemExit('Insufficient disk space. No download started; use the AWS data volume.')
    if args.check_only: return
    from huggingface_hub import snapshot_download
    args.destination.mkdir(parents=True,exist_ok=True)
    snapshot_download(repo_id=config['repo_id'],revision=config['revision'],
                      local_dir=str(args.destination),max_workers=4)
    (args.destination/'download_manifest.json').write_text(json.dumps(config,indent=2))
    print('Download complete. No inference server started.')

if __name__=='__main__': main()
