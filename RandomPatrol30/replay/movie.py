from paint import *
import imageio_ffmpeg,subprocess
movie=root/'patrol_compare_six_cases_slowmo.mp4'
def still(s):
    n=s['n']
    background=Image.new('RGB',(1920,1080),white)
    d=ImageDraw.Draw(background)
    txt(d,40,49,f"{n:02d} / 06",33,sub,True)
    txt(d,224,48,s['name']+'　'+s['title'],39,ink,True)
    txt(d,1880,47,f"Map {s['i']:02d}  ·  Route {s['j']:02d}     0.25× Slow-Mo",29,sub,False,'rm')
    for c,x in enumerate([40,976]):
        d.rectangle((x,93,x+903,160),fill=soft[c])
        d.rectangle((x,93,x+9,160),fill=colors[c])
        txt(d,x+24,125,names[c],33,colors[c],True)
    chart,X,Y,vals=plot(s,True)
    background.paste(chart,(40,766))
    return background,X,Y,vals
def video_frame(s,t,assets,hold=False):
    bg,X,Y,vals=assets
    im=bg.copy()
    d=ImageDraw.Draw(im)
    n=s['n'];cursor=40+int(X(t))
    d.line((cursor,773,cursor,1018),fill=ink,width=3)
    for c,(a,b,x) in enumerate(zip(s['ys'],s['z'],[40,976])):
        k=at(a,b+t);v=a[k];col=colors[c]
        im.paste(Image.open(frame(n,c,k)),(x,161))
        txt(d,x+530,125,f'{v[0]:.2f} s',30,sub,False,'rm')
        txt(d,x+877,124,f'Tilt  {v[1]:.1f}°',36,col,True,'rm')
        for j in [0,1]:
            y=766+int(Y(vals[c][j][k],j))
            r=10 if c==0 else 8
            d.ellipse((cursor-r,y-r,cursor+r,y+r),fill=col,outline=white,width=2)
        d.rectangle((x,665,x+903,710),fill='#f1f5f6')
        txt(d,x+22,686,f'L Wheel  {v[7]:.1f} N',25,ink)
        txt(d,x+256,686,f'R Wheel  {v[8]:.1f} N',25,ink)
        txt(d,x+488,686,f'Roll  {v[6]:+.1f}°',25,ink)
        txt(d,x+879,686,f'Pitch  {v[5]:+.1f}°',25,ink,False,'rm')
    if hold:
        txt(d,40,736,'LQR  '+('Unstable at stop' if n==6 else 'Hit 60° fall limit'),28,c1,True)
        txt(d,976,736,f"PPO + PD  Elapsed {s['ys'][1][-1,0]:.2f} s, 4-point patrol passed",28,c2,True)
    else:
        txt(d,40,736,'Zero: '+s['zero'],27,sub)
        txt(d,945,736,f'Rel Time   {sign(t)} s',29,ink,True,'rm')
        msg=['Watch wheel load and body pose after left-wheel contact.','Watch whether both wheels regain load after brief recovery.','Watch roll, sway, and second instability during the turn.','Watch when yaw direction reverses during the turn.','Watch leg extension/retraction and body pitch.','Watch wheel load asymmetry and body roll after stopping.'][n-1]
        txt(d,1880,736,msg,27,sub,False,'rm')
    return im
def main():
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','25','-i','-','-an','-c:v','libx264','-threads','6','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(movie)]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    count=0;chapters=[]
    for n in range(1,7):
        s=spec(n);assets=still(s);times=grid(s)
        print('scene',n,count/25,len(times),flush=True)
        chapters.append([n,count/25,len(times),s['start'],s['end']])
        for j,t in enumerate(times):
            im=video_frame(s,t,assets)
            raw=im.tobytes()
            for _ in range(19 if j==0 else 1):
                p.stdin.write(raw);count+=1
        raw=video_frame(s,t,assets,True).tobytes()
        for _ in range(47):
            p.stdin.write(raw);count+=1
    p.stdin.close();assert p.wait()==0
    print('Total',count,round(count/25,2))
    (out/'video.json').write_text(json.dumps(dict(chapters=chapters,frames=count)),encoding='utf8')
if __name__=='__main__':main()
