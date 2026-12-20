import json,subprocess

def run(*args):
    p=subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y','-protocol_whitelist','file,pipe',*map(str,args)],capture_output=True)
    if p.returncode:raise ValueError(p.stderr.decode(errors='replace')[-550:])

def even(n):return int(n//2)*2
def fit(sw,sh,box):
    x,y,w,h=box
    k=min(w/sw,h/sh)
    a,b=even(sw*k),even(sh*k)
    return [even(x+(w-a)/2),even(y+(h-b)/2),a,b]

def crop(r):
    x,y,w,h=r
    return f'crop={w}:{h}:{x}:{y}'

def probe(f):
    s=json.loads(subprocess.check_output(['ffprobe','-v','error','-protocol_whitelist','file,pipe','-show_streams','-show_format','-of','json',str(f)]))
    v=next((t for t in s['streams'] if t['codec_type']=='video' and not t['disposition']['attached_pic']),None)
    if not v or s['format']['format_name'].split(',')[0]!='mov': raise ValueError('需要本地 MP4 或 MOV 视频')
    return dict(duration=round(float(v.get('duration') or s['format']['duration']),3),audio=any(t['codec_type']=='audio' for t in s['streams']),soft=any(t['codec_type']=='subtitle' for t in s['streams']),codec=v['codec_name'],width=v['width'],height=v['height'])
