"""Attach an original transparent subtitle layer without a new design or image request."""

def position(video, blocked, shape):
    """Lock one rectangle for the whole animation, in lower free space of the film."""
    x,y,w,h=video
    tw,th=shape
    even=lambda n:round(n/2)*2
    gap=even(.035*min(w,h))
    bottom=y+h-gap
    # Try the entire text at reading size first. Leave room around other typography.
    upper=even(min(.54*w,.26*h*tw/th))
    for cw in range(upper,even(.36*w)-1,-2):
        ch=even(cw*th/tw)
        for left in (x+even((w-cw)/2),x+gap,x+w-cw-gap):
            if all(left+cw+gap<=l or left>=l+dw+gap or bottom+gap<=t or bottom-ch>=t+dh+gap
                   for l,t,dw,dh in blocked):
                return [left,bottom-ch,cw,ch]
    raise ValueError('原字轨与现有图层冲突，需调整包板位置')
