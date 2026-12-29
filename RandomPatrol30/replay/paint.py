from timing import *
from PIL import ImageDraw, ImageFont
from functools import lru_cache
ink='#162f3c';sub='#455f6f';line='#d1dce0';c1='#ad481b';c2='#007568';soft=['#FCF0E9','#e5f5f1'];colors=[c1,c2];white='white'
names=['Legacy  LQR','RL  PPO + PD']
@lru_cache(maxsize=None)
def font(sz,b=False):
    return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',sz)
def txt(d,x,y,msg,size,col=ink,b=False,anc='lm'):
    d.text((x,y),msg,font=font(size,b),fill=col,anchor=anc)
def sign(t):
    return '0.00' if abs(t)<.0001 else f'{t:+.2f}'.replace('-','−')
def rate(a):
    k=round(.05/a[0,0]);v=a[:,7:9].min(axis=1)
    return np.median(np.lib.stride_tricks.sliding_window_view(np.pad(v,(k-1,0),mode='edge'),k),axis=-1)
def plot(s,video=False):
    W,H=(1840,304) if video else (2380,724)
    sc=2 if video else 1
    im=Image.new('RGB',(W*sc,H*sc),white)
    d=ImageDraw.Draw(im)
    def text(x,y,v,size,color=sub,bold=False,anc='lm'):txt(d,x*sc,y*sc,v,size*sc,color,bold,anc)
    def path(points,color,width):d.line([(sc*x,sc*y) for x,y in points],fill=color,width=width*sc,joint='curve')
    def dot(x,y,r,c):
        d.ellipse(((x-r)*sc,(y-r)*sc,(x+r)*sc,(y+r)*sc),fill=c,outline=white,width=2*sc)
    left,right=(280,1790) if video else (394,2295)
    top1,bot1,top2,bot2=(16,112,148,244) if video else (95,305,380,590)
    times=s['marks'];st=s['start'] if video else times[0];en=s['end']
    def X(t):return left+(right-left)*(t-st)/(en-st)
    maxi=25 if s['n']==6 else 65
    def Y(q,k):
        if k==0:return bot1-q/maxi*(bot1-top1)
        return bot2-q/24*(bot2-top2)
    lanes=[(top1,bot1,'Body Tilt','°',[0,10,20] if maxi<30 else [0,30,60]),(top2,bot2,'Min Wheel Load','N',[0,10,20])]
    if s['n']==6:
        d.rectangle((X(en-.3)*sc,top1*sc,right*sc,bot2*sc),fill='#f0f3f4')
    for k,(top,bot,title,unit,ticks) in enumerate(lanes):
        text(2 if video else 12,(top+bot)/2-(0 if k==0 else 14 if video else 25),title+' ('+unit+')',28 if video else 42,ink,True)
        if k==1:text(2 if video else 12,(top+bot)/2+(22 if video else 38),'50 ms median',23 if video else 36,sub)
        for v in ticks:
            y=Y(v,k);path([(left,y),(right,y)],'#d6e0e4' if v else '#acbac0',1 if video else 3)
            text(left-(14 if video else 25),y,str(v),22 if video else 36,sub,False,'rm')
        if k==0:
            y=Y(10 if s['n']==6 else 60,0)
            for x in range(left,right,17 if video else 28):path([(x,y),(min(x+(9 if video else 16),right),y)],'#988477',2 if video else 4)
    for r,t in enumerate(times):
        x=X(t); col=ink if r==1 else sub
        path([(x,top1),(x,bot2)],'#98aab1' if r==1 else '#d9e2e6',2 if video else (5 if r==1 else 3))
        if not video:
            text(x,35,chr(65+r),46,col,True,'mm')
        text(x,bot2+(35 if video else 62),sign(t),24 if video else 41,col,r==1,'mm')
    text(2 if video else 12,bot2+(35 if video else 62),'Relative Time (s)',24 if video else 38,sub)
    allvals=[]
    for c,(a,b) in enumerate(zip(s['ys'],s['z'])):
        first,last=at(a,b+st),at(a,b+en)
        timed=a[first:last+1,0]-b
        data=[a[:,1],rate(a)]
        allvals.append(data)
        for k,f in enumerate(data):
            pts=[(X(t),Y(q,k)) for t,q in zip(np.clip(timed,st,en),f[first:last+1])]
            path(pts,colors[c],4 if video else 9)
            if not video:
                for t in times:
                    q=f[at(a,b+t)]
                    dot(X(t),Y(q,k),15 if c==0 else 13,colors[c])
    if video:im=im.resize((W,H),Image.Resampling.LANCZOS)
    return im,X,Y,allvals
def plate(s):
    n=s['n'];w=2380
    im=Image.new('RGB',(w,1920),white);d=ImageDraw.Draw(im)
    wid=464;px=479
    for r,(t,title) in enumerate(zip(s['marks'],s['labels'])):
        x=r*px+wid/2
        txt(d,x,37,f'{chr(65+r)}   {title}',45,ink,True,'mm')
        txt(d,x,101,sign(t)+' s',44,sub,False,'mm')
    for c,(a,b) in enumerate(zip(s['ys'],s['z'])):
        y=151+516*c
        d.rectangle((0,y,w,y+79),fill=soft[c])
        d.rectangle((0,y,13,y+79),fill=colors[c])
        txt(d,35,y+37,names[c],45,colors[c],True)
        title='Passed' if c else 'Stop Unstable' if n==6 else 'Fall Triggered'
        txt(d,w-18,y+38,f'Goals {int(a[-1,2])} / 4   {a[-1,0]:.2f} s   {title}',40,colors[c],True,'rm')
        for r,t in enumerate(s['marks']):
            x=px*r;k=at(a,t+b);v=a[k]
            pic=Image.open(frame(n,c,k)).crop((114,0,790,504)).resize((wid,346),Image.Resampling.LANCZOS)
            im.paste(pic,(x,y+86))
            txt(d,x+10,y+466,f'{v[0]:.2f} s',41,sub)
            txt(d,x+wid-12,y+465,f'{v[1]:.1f}°',46,colors[c],True,'rm')
    d.line((0,1195,w,1195),fill=line,width=3)
    chart=plot(s)[0].crop((0,0,2380,704))
    im.paste(chart,(0,1213))
    im.save(out/f'seq{n}.png')
    im.resize((1000,807),Image.Resampling.LANCZOS).save(out/f'sm{n}.png')
if __name__=='__main__':
    aux=[]
    for n in range(1,7):
        s=spec(n);plate(s)
        h={k:v for k,v in s.items() if k!='ys'}
        h['total']=[v[-1,0] for v in s['ys']]
        aux.append(h)
    (out/'meta.json').write_text(json.dumps(aux,ensure_ascii=False,indent=2),encoding='utf8')
