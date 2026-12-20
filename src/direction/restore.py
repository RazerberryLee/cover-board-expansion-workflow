"""Local, approximate restoration for a registered burn-in. Never infer a mask from actor colours."""
import subprocess as sp
import cv2 as cv
import numpy as np


def registered_frames(movie, track, info, spec, count):
    bx,by,bw,bh=spec['repair_region']
    tx,ty,tw,th=spec['source_region']
    vx,vy,vw,vh=info['rect']
    cuts=spec['cuts']
    if not cuts or cuts[0][0]!=0 or [r[0] for r in cuts]!=sorted(set(r[0] for r in cuts)) or cuts[-1][0]>=count:
        raise ValueError('镜头表不完整')
    if not (vx<=bx<bx+bw<=vx+vw and vy<=by<by+bh<=vy+vh) or any(i%2 for i in [bx,by,bw,bh]):
        raise ValueError('修补范围超出正片或未按偶数像素对齐')
    cap=cv.VideoCapture(str(movie))
    cmd=['ffmpeg','-v','error','-i',str(track),'-pix_fmt','bgra','-f','rawvideo','-']
    with sp.Popen(cmd,stdout=sp.PIPE) as reader:
        try:
            for (begin,sx,sy,sw,sh),end in zip(cuts,[r[0] for r in cuts[1:]]+[count]):
                k,l=vw/sw,vh/sh
                dx=vx-bx+(tx-sx)*k+(k-1)*.5
                dy=vy-by+(ty-sy)*l+(l-1)*.5
                if min(dx,dy,bw-dx-k*tw,bh-dy-l*th)<3:
                    raise ValueError('修补范围未完整覆盖原字轨')
                matrix=np.array([[k,0,dx],[0,l,dy]])
                for i in range(begin,end):
                    ok,frame=cap.read()
                    raw=reader.stdout.read(tw*th*4)
                    if not ok or len(raw)!=tw*th*4:raise ValueError('原字轨与正片长度不匹配')
                    crop=frame[by:by+bh,bx:bx+bw].copy()
                    layer=cv.warpAffine(np.frombuffer(raw,np.uint8).reshape(th,tw,4),matrix,(bw,bh))
                    a=layer[:,:,3].copy()
                    solid=a>241
                    if solid.sum()>120:
                        err=cv.absdiff(layer[:,:,:3],crop)[solid].mean()
                        if err>42:raise ValueError(f'第 {i} 帧原字与画面不匹配，取消修补')
                    yield crop,a,i+1==end
            if reader.wait():raise RuntimeError('透明字轨解码失败')
        finally:
            cap.release()
            if reader.poll() is None:reader.terminate()


def repair_shot(frames):
    """Propagate the least obscured frame in both directions. Never borrow across a cut."""
    start=min(range(len(frames)),key=lambda i:frames[i][1].sum())
    h,w=frames[0][0].shape[:2]
    grid=np.dstack(np.meshgrid(np.arange(w,dtype='float32'),np.arange(h,dtype='float32')))
    flow=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    def small(im):return cv.resize(im,(w//2,h//2),interpolation=cv.INTER_AREA)
    def guide(im):return cv.GaussianBlur(cv.cvtColor(im,cv.COLOR_BGR2GRAY),(7,7),1.5)
    def blur(x):
        low=cv.resize(x,(w//4,h//4),interpolation=cv.INTER_AREA)
        return cv.resize(cv.GaussianBlur(low,(31,31),5),(w,h))
    def repair(frame,a,anchor):
        if a.max()<12:return frame
        mask=cv.dilate((a>7).astype('uint8')*255,cv.getStructuringElement(cv.MORPH_ELLIPSE,(7,7)))
        rough=cv.inpaint(small(frame),small(mask),4,cv.INPAINT_NS)
        if anchor is None:
            recovered=cv.resize(rough,(w,h),interpolation=cv.INTER_CUBIC)
        else:
            uv=flow.calc(guide(rough),guide(anchor),None)
            offset=cv.resize(cv.GaussianBlur(uv,(49,49),9),(w,h))
            warped=cv.remap(anchor,(grid-.5)*.5+offset,None,cv.INTER_CUBIC,borderMode=cv.BORDER_REPLICATE)
            valid=(mask==0).astype('float32')
            residual=blur((frame.astype('float32')-warped)*valid[:,:,None])
            recovered=warped+residual/np.maximum(blur(valid),.06)[:,:,None]
        edge=cv.dilate(mask,np.ones((5,5),np.uint8))
        mix=cv.GaussianBlur(edge,(15,15),2.2)[:,:,None]/np.float32(255)
        return np.clip(frame+mix*(recovered.astype('float32')-frame),0,255).astype('uint8')
    frames[start]=repair(*frames[start],None)
    for step,end in [(1,len(frames)),(-1,-1)]:
        anchor=small(frames[start])
        for i in range(start+step,end,step):
            frames[i]=repair(*frames[i],anchor)
            if abs(i-start)%5==0:anchor=small(frames[i])
    return frames


def run(movie, track, output, info, spec, times):
    x,y,w,h=spec['repair_region']
    # Use the clip's mean interval to avoid rounding a 30fps timebase to 30.0003.
    fps=(len(times)-1)/(times[-1]-times[0])
    if any(abs(t-times[0]-i/fps)>.0001 for i,t in enumerate(times)):
        raise ValueError('烧录修补需要固定帧率')
    cmd=['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgra','-s',f'{w}x{h}','-r',f'{fps:.6f}',
         '-i','-','-c:v','qtrle','-pix_fmt','argb',str(output)]
    shot=[]
    with sp.Popen(cmd,stdin=sp.PIPE) as encoder:
        for frame,alpha,cut in registered_frames(movie,track,info,spec,len(times)):
            shot.append((frame,alpha))
            if len(shot)>=120 or cut:
                # Composite only the moving glyphs. A rectangular RGB round-trip creates a visible colour seam.
                masks=[alpha for _,alpha in shot]
                for clean,alpha in zip(repair_shot(shot),masks):
                    matte=np.zeros_like(alpha)
                    if alpha.max()>=12:
                        spread=cv.dilate((alpha>7).astype('uint8')*255,np.ones((13,13),np.uint8))
                        matte=cv.GaussianBlur(spread,(13,13),2)
                    clean[matte==0]=0
                    encoder.stdin.write(np.dstack((clean,matte)).tobytes())
                shot=[]
        encoder.stdin.close()
        if encoder.wait():raise RuntimeError('修补片段写入失败')
