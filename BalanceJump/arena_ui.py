"""Plan view for display only. No controller reads this image."""
from math import sin, cos, pi
from PIL import Image, ImageDraw
import numpy as np
from arena import RADIUS

def point(size,x,y):
    k=(size-1)/(2*RADIUS)
    return (round((x+RADIUS)*k),round((RADIUS-y)*k))

def relief(c,size=480):
    z=c.grid[::-1]
    dy,dx=np.gradient(z,.05)
    slope=np.clip(-1.3*dy-.82*dx,-.55,.55)
    value=.5+(z-z.mean())/max(.04,float(np.ptp(z)))
    q=np.clip(value*.67+slope*.44+.15,0.,1.)[:,:,None]
    pixels=np.array([202,227,218])*q+np.array([37,77,95])*(1-q)
    im=Image.fromarray(pixels.astype(np.uint8)).resize((size,size),Image.Resampling.BILINEAR)
    d=ImageDraw.Draw(im,'RGBA')
    for i in range(-4,5):
        d.line([point(size,i,-4.5),point(size,i,4.5)],(255,255,255,50))
        d.line([point(size,-4.5,i),point(size,4.5,i)],(255,255,255,50))
    for x,y,sx,sy,a,b,h in c.blocks:
        pts=[point(size,x+i*sx*cos(a)-j*sy*sin(a),y+i*sx*sin(a)+j*sy*cos(a))
             for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]]
        d.polygon(pts,fill=(218,163,90+int(1100*h)),outline=(96,70,49))
    return im

def minimap(app, size):
    c=app.robot.course
    if getattr(c,'map_size',0)!=size:
        c.thumbnail=relief(c,size)
        c.map_size=size
    im=c.thumbnail.copy()
    d=ImageDraw.Draw(im)
    trial=app.trial or app.finished
    if trial:
        op=trial.pilot
        for j,g in enumerate(op.goals[op.index:op.index+3]):
            x,y=point(size,*g)
            a=5 if not j else 3
            d.ellipse((x-a,y-a,x+a,y+a),fill='#ffcb57' if not j else '#e0e9ee',outline='#213944',width=1)
    for trace,color in [(app.first_trace,'#ffae8b'),(trial.trail if trial else app.manual_trace,'#5cffe4')]:
        if len(trace)>1:d.line([point(size,*p) for p in trace],fill=color,width=2)
    x,y=point(size,*app.d.qpos[:2])
    a=app.robot.yaw
    d.polygon([(x+r*cos(a+t),y-r*sin(a+t)) for r,t in [(10,0),(8,2.4),(3,pi),(8,-2.4)]],
              fill='white',outline='#10283a')
    d.rectangle((0,0,size-1,size-1),outline='#ecf3f4',width=2)
    return im