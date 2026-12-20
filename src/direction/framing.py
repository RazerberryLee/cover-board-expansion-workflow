"""Reframe the real movie aperture, never the surrounding artwork."""
from functools import lru_cache
from pathlib import Path
from threading import Lock
import math

import cv2 as cv
import numpy as np

# Parallel renditions of the same input share one decode and face pass.
_scan_lock = Lock()


@lru_cache(maxsize=8)
def _scan(path, revision, rect, fps):
    x, y, w, h = rect
    cap = cv.VideoCapture(str(path))
    models = [cv.CascadeClassifier(cv.data.haarcascades + 'haarcascade_' + n + '.xml')
              for n in ('frontalface_default', 'profileface')]
    shots, prev, noise = [], None, 4.
    try:
        rate = float(fps or cap.get(cv.CAP_PROP_FPS))
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError('无法确认视频帧率')
        k = min(1., 480 / max(w, h))
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            film = frame[y:y+h, x:x+w]
            if film.shape[:2] != (h, w):
                raise ValueError('正片范围超出输入视频')
            thumb = cv.resize(film, (80, 48))
            delta = 0 if prev is None else cv.absdiff(thumb, prev).mean()
            if not shots or delta > max(20, noise * 3.5):
                shots.append((i, []))
            else:
                noise = noise * .9 + delta * .1
            prev = thumb
            start, samples = shots[-1]
            if (i - start) % max(1, round(rate / 2)) == 0:
                gray = cv.equalizeHist(cv.cvtColor(cv.resize(film, None, fx=k, fy=k), cv.COLOR_BGR2GRAY))
                faces = []
                for detector, flip in ((models[0], False), (models[1], False), (models[1], True)):
                    image = cv.flip(gray, 1) if flip else gray
                    for l, t, a, b in detector.detectMultiScale(image, 1.13, 4, minSize=(28, 28)):
                        left = gray.shape[1] - l - a if flip else l
                        box = (x+left/k, y+t/k, a/k, b/k)
                        if not any(abs(box[0]-u) + abs(box[1]-v) < .45*box[2] for u, v, *_ in faces):
                            faces.append(box)
                samples.append(faces)
            i += 1
        if not shots:
            raise ValueError('正片读取失败')
        return rate, shots
    finally:
        cap.release()


def _limits(rect, regions, axis, take):
    low = max([rect[axis]] + [b[axis]+b[axis+2]-take for b in regions])
    high = min([rect[axis]+rect[axis+2]-take] + [b[axis] for b in regions])
    low, high = math.ceil(low/2)*2, math.floor(high/2)*2
    if low > high:
        raise ValueError('当前画幅裁切会损失保护区，请调整正片窗口')
    return low, high


def _offset(bounds, take, faces, axis):
    lo, hi = bounds
    if lo == hi or not faces:
        return round((lo+hi)/4)*2
    # A single stable offset per shot. Keep the complete span of tracked
    # faces when possible; otherwise favor the most visible face area.
    starts = np.array([b[axis] for b in faces])
    ends = starts + np.array([b[axis+2] for b in faces])
    offsets = np.arange(lo, hi+1, 2)
    cost = np.zeros(len(offsets))
    for left, right in zip(starts, ends):
        cost += (right-left) * (np.maximum(offsets-left, 0) + np.maximum(right-take-offsets, 0))
    ideal = (starts.min()+ends.max()-take)/2
    return int(offsets[(cost + abs(offsets-ideal)*.01).argmin()])


def plan(path, rect, target, protected=(), fps=None):
    """Return an FFmpeg chain and source-space crops. Times are in seconds."""
    path = Path(path).resolve()
    x, y, w, h = rect
    W, H = target
    if min(x, y) < 0 or min(w, h, W, H) < 2 or W%2 or H%2:
        raise ValueError('正片或目标尺寸无效，输出宽高须为偶数')
    regions = list(protected or ())
    for a, b, c, d in regions:
        if min(c, d) <= 0 or a < x or b < y or a+c > x+w or b+d > y+h:
            raise ValueError('保护区必须完整落在正片内')
    scale = min((w-x%2)//2*2 / W, (h-y%2)//2*2 / H)
    take = [round(p*scale/2)*2 for p in (W, H)]
    if min(take) < 2:
        raise ValueError('正片过窄，无法裁切')
    bounds = [_limits(rect, regions, a, take[a]) for a in (0, 1)]
    stat = path.stat()
    with _scan_lock:
        rate, scan = _scan(path, (stat.st_size, stat.st_mtime_ns), tuple(rect), fps)
    shots, expressions, risks, misses = [], ['', ''], [], 0
    for frame, samples in scan:
        faces = [face for group in samples for face in group]
        pos = [_offset(bounds[a], take[a], faces, a) for a in (0, 1)]
        for a in (0, 1):
            if not shots:
                expressions[a] = str(pos[a])
            else:
                diff = pos[a] - shots[-1]['crop'][a]
                if diff:
                    expressions[a] += f'+({diff})*gte(n,{frame})'
        start = round(frame/rate, 4)
        if any(b[a] < pos[a] or b[a]+b[a+2] > pos[a]+take[a]+1 for b in faces for a in (0, 1)):
            risks.append(start)
        if not faces:
            misses += 1
        shots.append(dict(start=start, crop=pos+take, faces=max(map(len, samples))))
    notes = [f'{len(shots)} 个镜头按抽样人脸稳定取景，仍需核对动作与字幕']
    if misses:
        notes.append(f'{misses} 个镜头未检出人脸，按可用范围居中')
    if risks:
        notes.append(f'人脸可能被裁，请复核镜头起点 {risks[:8]} 秒')
    chain = f"crop={take[0]}:{take[1]}:'{expressions[0]}':'{expressions[1]}',scale={W}:{H}:flags=lanczos,setsar=1"
    return dict(filter=chain, shots=shots, notes=notes)
