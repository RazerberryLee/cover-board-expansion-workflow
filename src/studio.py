"""Run only the local composition stage of the included Nano Banana 3 example."""
import argparse, json, re, shutil, sys
from pathlib import Path
from direction import pipeline as p

ROOT = Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['render'])
    ap.add_argument('--job',default='example')
    a=ap.parse_args()
    if not re.fullmatch('[a-z0-9][a-z0-9_-]{0,50}',a.job):ap.error('无效任务名')
    folder=ROOT/'build'/a.job
    if folder.exists():ap.error('目录已存在，请用 --job 指定新名称')
    source=ROOT/'showcase'/'yunchuling'
    # Keep the four published example videos out of the rendering directory.
    shutil.copytree(source,folder,ignore=shutil.ignore_patterns('*x*.mp4','comparison.mp4','preview.jpg'))
    job=p.read(folder/'job.json')
    p.finish(folder,job,ROOT/'prompts')
    return {'report':str(folder.relative_to(ROOT)/'report.json')}

if __name__=='__main__':
    try:
        result=main()
        if result:print(json.dumps(result,indent=2,ensure_ascii=False))
    except Exception as e:sys.exit('未完成 · '+str(e))
