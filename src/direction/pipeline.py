"""Validate saved model replies, align the original subtitle track, render each size."""
import hashlib, json, re
from concurrent.futures import ThreadPoolExecutor
from . import composite, restore

def load(p):
    return p.read_text(encoding='utf8')


def read(p):
    return json.loads(load(p))


def save(p,data):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2))
    tmp.replace(p)


def digest(p):
    with p.open('rb') as stream:
        sha=hashlib.sha256()
        for block in iter(lambda:stream.read(1048576),b''):sha.update(block)
    return sha.hexdigest()


def valid_box(box,W,H):
    return (isinstance(box,list) and len(box)==4 and all(type(x) is int for x in box)
            and min(box)>=0 and min(box[2:])>=2 and box[0]+box[2]<=W and box[1]+box[3]<=H)



def parse(raw,job,step):
    if not isinstance(raw,str) or len(raw)>60000:raise ValueError('请提交 Gemini 返回的 JSON')
    raw=re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$','',raw,flags=re.I)
    def unique(pairs):
        if len(dict(pairs))!=len(pairs):raise ValueError('重复字段或画幅')
        return dict(pairs)
    try:reply=json.loads(raw,object_pairs_hook=unique)
    except json.JSONDecodeError as e:raise ValueError(f'JSON 第 {e.lineno} 行无法解析，请原样粘贴完整结果')
    if not isinstance(reply,dict) or reply.keys()!=job['targets'].keys():raise ValueError('请一次返回全部目标比例 '+', '.join(job['targets']))
    for ratio,s in job['targets'].items():
        item=reply[ratio]
        if not isinstance(item,dict) or not isinstance(item.get('brief'),str) or not item['brief'].strip():raise ValueError(ratio+' 缺少 brief')
        line=item.get('prompt')
        if not isinstance(line,str) or not line.strip():raise ValueError(ratio+' 未提交生图，'+item['brief'][:180])
        if len(line)>12000 or '://' in line or 'data:image' in line:raise ValueError('提示词含外部地址或过长')
        if step=='guide':
            for t in job['text']:
                if t not in line:raise ValueError(f'{ratio} 未完整包含原文「{t}」，已在生图前拦截')
        else:
            p=item.get('placements')
            if not isinstance(p,dict) or set(p)!=set(s['assets']):raise ValueError(ratio+' 回贴项不匹配')
            for key,r in p.items():
                if not isinstance(r,dict) or not valid_box(r.get('box'),1000,1000):raise ValueError(ratio+' '+key+' 位置越界')
                if r.get('flow','block') not in (['block','row'] if job['assets'][key].get('lines') else ['block']):
                    raise ValueError('仅已拆分的原字可合行')
    return reply


def finish(folder,job,prompts):
    guide=parse(load(prompts/'P2-guide.json'),job,'guide')
    reply=parse(load(prompts/'P4-layer.json'),job,'layer')
    spec=read(folder/'registration.json')
    times=composite.timeline(folder/'input.mp4')
    stamps=composite.timeline(folder/'track.mov')
    if len(times)!=len(stamps) or any(abs(u-v)>.001 for u,v in zip(times,stamps)):
        raise ValueError('字幕与正片时间轴不匹配')
    restore.run(folder/'input.mp4',folder/'track.mov',folder/'repair.mov',job['info'],spec,times)

    def encode(pair):
        ratio,size=pair
        row=composite.render(folder,job,job['targets'][ratio],size,reply[ratio])
        row['brief']=guide[ratio]['brief']
        row['ratio']=ratio
        row['sha256']=digest(folder/row['file'])
        return row
    with ThreadPoolExecutor(3) as pool:
        outputs=list(pool.map(encode,[(r,size) for r,s in job['targets'].items() for size in s['sizes']]))
    report=dict(mode='offline',source=job['info'],outputs=outputs,caption_track=job['caption_track'])
    save(folder/'report.json',report)
