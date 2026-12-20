"""Read a keyed movie slot from a design proof. Reject gaps and unregistered layouts."""
from pathlib import Path
import sys, cv2 as cv,numpy as np
def spans(mask):
 edges=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
 return [(int(l),int(h)) for l,h in edges.reshape(-1,2)]
def longest(mask):
 runs=spans(mask)
 if not runs:raise ValueError('未定位黑色正片区')
 return max(runs,key=lambda p:p[1]-p[0])
def opening(path):
 image=cv.imread(str(path),cv.IMREAD_COLOR)
 h,w=image.shape[:2]; black=image.max(2)<13
 t,b=longest(black.mean(1)>.84)
 l,r=longest(black[t:b].mean(0)>.98)
 # Detect the matte only. Enforce usable film area in output coordinates.
 if (r-l)<.98*w or not t<h/2<b or black[t:b,l:r].mean()<.987:raise ValueError('需要核对窗口边缘')
 return [l,t,r-l,b-t]
if __name__=='__main__':
 for p in sys.argv[1:]:
  a=cv.imread(p,-1);print(p,a.shape,opening(p))
