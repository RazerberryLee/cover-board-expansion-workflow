"""Assemble the static plate, original artwork, movie and timed captions with FFmpeg."""
import math, os, subprocess
import cv2 as cv
from workflow import crop, fit, run, probe
from . import framing, captions
from .measure import opening


def pixels(box, W, H):
    return [round(n*s/2000)*2 for n,s in zip(box,[W,H,W,H])]


def overlap(a, b):
    return all(max(a[i], b[i]) < min(a[i]+a[i+2], b[i]+b[i+2]) for i in [0,1])


def timeline(path):
    raw=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','packet=pts_time','-of','csv=p=0',str(path)])
    return sorted(float(t.split(b',')[0]) for t in raw.splitlines() if t)


def aperture(guide, plate, W, H, overlay):
    if overlay:
        for f in [guide, plate]:
            im=cv.imread(str(f), -1)
            h,w=im.shape[:2]
            if im.shape[-1]!=4 or (im[:,:,3]<20).mean()<.5:
                raise ValueError('透明叠层遮挡过多或缺少透明通道')
        return [0,0,W,H]
    def window(f):
        x,y,w,h=opening(f)
        ih,iw=cv.imread(str(f)).shape[:2]
        return [round(n*size/s/2)*2 for n,s,size in zip([x,y,w,h],[iw,ih,iw,ih],[W,H,W,H])]
    a,b=window(guide),window(plate)
    if max(abs(x-y) for x,y in zip(a,b))>max(W,H)*.025:
        raise ValueError('底图与指导图的正片窗口偏移超过 2.5%，需复核')
    x,y,w,h=b
    # Cover antialiased pixels of the keyed window, leaving no black seams.
    l,t=max(0,x-2),max(0,y-2)
    return [l,t,min(W,x+w+2)-l,min(H,y+h+2)-t]


def fit_film(slot, rect, W, H):
    """Expand a short matte over the clean backdrop, never stretch the movie."""
    x,y,w,h=slot
    native=round(W*rect[3]/rect[2]/2)*2
    if x==0 and w==W and h<native<H:
        # Preserve the relative weight of the two poster bands.
        slot=[0,round(y*(H-native)/(H-h)/2)*2,W,native]
    if slot[2]*slot[3]<.38*W*H:
        raise ValueError('有效正片区不足，请复核构图')
    return slot


def follow_band(box, slot, video, H):
    """Map guide coordinates into the remaining upper or lower poster strip."""
    if slot==video:return box
    x,y,w,h=box
    top=slot[1]
    end=top+slot[3]
    if y+h/2<top:
        a,b,c,d=0,top,0,video[1]
    elif y+h/2>end:
        a,b,c,d=end,H,video[1]+video[3],H
    else:raise ValueError('指导图定位落在正片区，需复核')
    def project(t):return round((c+(max(a,min(b,t))-a)*(d-c)/(b-a))/2)*2
    return [x,project(y),w,project(y+h)-project(y)]


def clear_protected(box, protected, W, H):
    """Keep artwork size and anchor. Only allow small translations within the same corner."""
    if not any(overlap(box,p) for p in protected):return box
    l,t,w,h=box
    options=[]
    for x,y,a,b in protected:
        for left,top in [(x-w-4,t),(x+a+4,t),(l,y-h-4),(l,y+b+4)]:
            u,v=round(left/2)*2,round(top/2)*2
            if u<0 or v<0 or u+w>W or v+h>H:continue
            shift=math.hypot((u-l)/W,(v-t)/H)
            trial=[u,v,w,h]
            if shift<=.08 and not any(overlap(trial,p) for p in protected):
                options.append((shift,trial))
    if not options:raise ValueError('原件与原片保护区冲突，需要复核排版')
    return min(options)[1]


def render(folder, job, spec, size, decision):
    d=folder/spec['dir']
    W,H=map(int,size.split('x'))
    overlay=spec['mode']=='overlay'
    src=folder/'input.mp4'
    info=job['info']
    slot=aperture(d/'guide.png',d/'layer.png',W,H,overlay)
    video=fit_film(slot,info['rect'],W,H)
    x,y,w,h=video
    camera=framing.plan(src,info['rect'],[w,h],job['protected'])
    f=['[0:v]'+camera['filter']+'[movie]',f'[1:v]scale={W}:{H},setsar=1[bg]']
    if overlay:
        f.append('[movie][bg]overlay=0:0[v0]')
    else:
        # The live video always supplies the timestamps, including after a shot cut.
        if x or w!=W or min(y,H-y-h)<2:raise ValueError('需要上下通栏的海报区域')
        f.extend([f'[movie]pad={W}:{H}:0:{y}[full]','[bg]split[upper][lower]',
                  f'[upper]crop=iw:{y}:0:0[header]',f'[lower]crop=iw:{H-y-h}:0:{y+h}[footer]',
                  '[full][header]overlay=0:0[topped]',f'[topped][footer]overlay=0:{y+h}[v0]'])
    inputs=['-i',src,'-i',d/'layer.png']
    def asset(path):
        idx=len(inputs)//2
        inputs.extend(['-i',path])
        return f'[{idx}:v]'
    i=0
    def place(layer,left,top,enable=''):
        nonlocal i
        f.extend([layer+f'[s{i}]',f'[v{i}][s{i}]overlay={left}:{top}{enable}[v{i+1}]'])
        i+=1
    placements={}
    notes=list(camera['notes'])
    if video!=slot:notes.append(f'指导图的正片窗偏矮。按原片比例扩为 {w} × {h}，上下海报区同步调整。')
    protected=set()
    for shot in camera['shots']:
        sx,sy,sw,sh=shot['crop']
        for px,py,pw,ph in job['protected']:
            protected.add((x+(px-sx)*w/sw,y+(py-sy)*h/sh,pw*w/sw,ph*h/sh))
    for key in spec['assets']:
        geom=decision['placements'][key]
        a=job['assets'][key]
        label=asset(folder/a['file'])
        box=follow_band(pixels(geom['box'],W,H),slot,video,H)
        if geom.get('flow')=='row':
            cuts=a['lines']
            pad=max(c[3] for c in cuts)+20
            f.append(label+f'format=rgba,split=2[l{i}][r{i}]')
            for name,c in zip('lr',cuts):
                f.append(f'[{name}{i}]'+crop(c)+f',pad=iw+32:{pad}:16:(oh-ih)/2:color=black@0[{name}x{i}]')
            expr=f'[lx{i}][rx{i}]hstack'
            sw,sh=sum(c[2]+32 for c in cuts),pad
        else:
            region=a['region']
            sw,sh=region[2:]
            expr=label+'format=rgba,'+crop(region)
        l,t,dw,dh=fit(sw,sh,box)
        if min(dw,dh)<14:raise ValueError(f'{key} 在成片里过小，请复核指导图')
        if overlay and not a.get('lines'):
            # A decoration cut by the canvas edge must stay flush with that edge.
            pixels_rgba=cv.imread(str(folder/a['file']),-1)
            if pixels_rgba.ndim==3 and pixels_rgba.shape[2]==4:
                alpha=pixels_rgba[:,:,3]
                if box[0]==0 and (alpha[:,0]>128).mean()>.05:l=0
                if box[1]<=H*.06 and (alpha[0]>128).mean()>.05:t=0
        proposed=[l,t,dw,dh]
        if not overlay and overlap(proposed,video):
            raise ValueError(f'{key} 与正片窗口重叠，请按指导图复核位置')
        safe=clear_protected(proposed,protected,W,H)
        if safe!=proposed:
            notes.append(a['label'].split('，')[0]+'已微调位置，避开片内保护区')
            proposed=safe
            l,t=proposed[:2]
        if any(overlap(proposed,p) for p in placements.values()):
            notes.append(f'{key} 和其他图层的外接框相交，检查可见边缘')
        placements[key]=proposed
        if a.get('feather'):
            # Fade only exposed seams. An edge that meets the film or canvas stays solid.
            seams=['min(X,W-X)/(W*0.22)']
            if t not in (0,y+h):seams.append('Y/(H*0.12)')
            if t+dh not in (H,y):seams.append('(H-Y)/(H*0.12)')
            fade='*'.join('clip('+s+',0,1)' for s in seams)
            expr+=f",geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='alpha(X,Y)*{fade}'"
        expr+=f',scale={dw}:{dh}:flags=lanczos,format=rgba'
        if a.get('lines'):
            f.append(expr+f',split[base{i}][shadow{i}]')
            place(f'[shadow{i}]lutrgb=r=0:g=0:b=0,gblur=sigma=2,lut=a=val*4',l,t+2)
            expr=f'[base{i-1}]null'
        place(expr,l,t)
    cap=None
    track=job.get('caption_track')
    if track:
        if track.get('repair'):
            bx,by=track['repair'][:2]
            patch=asset(folder/'repair.mov')
            f[0]=f'[0:v]{patch}overlay={bx}:{by},'+camera['filter']+'[movie]'
        cap=captions.position(video,[*placements.values(),*protected],track['shape'])
        left,top,cw,ch=cap
        place(asset(folder/'track.mov')+f'format=rgba,scale={cw}:{ch}:flags=lanczos,format=rgba',left,top)
        notes.insert(0,'原始透明歌词轨按原时间重新叠加，保留红白字形和逐字动效。')
        if track.get('repair'):
            notes.insert(1,'原视频已烧录歌词。旧字下方的画面由同镜头邻帧估算，注意复核衣袖和人物轮廓。')
    else:notes.append('画内硬字幕随原片保留，不能独立移动')
    f.append(f'[v{i}]format=yuv420p,setsar=1[out]')
    tmp=d/(size+'.tmp.mp4')
    run(*inputs,'-filter_complex_threads',3,'-filter_complex',';'.join(f),'-map','[out]','-map','0:a:0?','-fps_mode','passthrough','-c:v','libx264','-threads',3,'-preset','veryfast','-crf',17,'-c:a','aac','-movflags','+faststart',tmp)
    actual=probe(tmp)
    if (actual['width'],actual['height'],actual['audio'])!=(W,H,info['audio']) or abs(actual['duration']-info['duration'])>.12:
        raise ValueError('成片的尺寸、时长或音轨异常')
    before,after=timeline(src),timeline(tmp)
    if not before or len(before)!=len(after) or any(abs((a-after[0])-(b-before[0]))>.001 for a,b in zip(after,before)):
        raise ValueError('编码后帧数或时间轴与原片不符')
    actual['frames']=len(after)
    run('-xerror','-i',tmp,'-f','null','-')
    os.replace(tmp,folder/(size+'.mp4'))
    return dict(size=[W,H],file=size+'.mp4',video=video,caption=cap,shots=camera['shots'],check=actual,
                placements=placements,notes=notes,guide=spec['dir']+'/guide.png',brief=decision['brief'],status='技术检查通过 · 视觉待复核')
