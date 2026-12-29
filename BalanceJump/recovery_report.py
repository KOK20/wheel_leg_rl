"""Generate the English manuscript from the validated study archive (ReportLab, Windows)."""
from pathlib import Path
import json,os
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics as metrics
from reportlab.pdfbase.ttfonts import TTFont
DATA=Path(__file__).resolve().parent/'recovery_study'
MODES=('lqr','previous','ppo_pd')

H=A4[1]
W=A4[0]
L=44
R=W-L
width=R-L
D=json.loads((DATA/'summary.json').read_text(encoding='utf8'))
assert [D['all'][m]['ok'] for m in MODES]==[733,688,942]
fontdir=Path(os.environ.get("WINDIR","C:/Windows"))/'Fonts'
for name,file in [('s','calibri'),('b','calibrib'),('h','georgia'),('i','georgiai'),('m','consola')]:
    metrics.registerFont(TTFont(name,str(fontdir/(file+'.ttf'))))
ink='#122E40';muted='#476478';teal='#006F68';amber='#AC511C';purple='#715497'
light='#EDF5F4';mist='#F2F5F7';hair='#C9D7DA';white='#FFFFFF'
title='Reinforcement Learning Control of a Serial Wheel-Legged Robot for Balance, Locomotion, Jumping, and Obstacle Negotiation'
c=Canvas(str(DATA/'Recovery.pdf'),pagesize=A4,invariant=1)
c.setTitle('Impact recovery and landing stability | '+title);c.setAuthor('Serial wheel-legged robot project')
def box(x,t,w,h,color):
    c.setFillColor(HexColor(color));c.rect(x,H-t-h,w,h,stroke=0,fill=1)
def line(x,t,u,v,col=hair,lw=.7):
    c.setStrokeColor(HexColor(col));c.setLineWidth(lw);c.line(x,H-t,u,H-v)
def txt(x,t,s,sz=11,f='s',col=ink,align='l'):
    c.setFont(f,sz);c.setFillColor(HexColor(col))
    {'l':c.drawString,'r':c.drawRightString,'c':c.drawCentredString}[align](x,H-t,str(s))
def para(t,s,x=L,w=width,size=11.5,lead=15.3,col=ink,f='s'):
    for q in simpleSplit(s,f,size,w):
        txt(x,t,q,size,f,col)
        t+=lead
    return t
def sub(y,s):txt(L,y,s,15,'b',teal)
def note(y,s):return para(y,s,size=9.8,lead=12.6,col=muted)
def page(n,section,name=None):
    if n!=1:c.showPage()
    c.bookmarkPage(str(n));c.addOutlineEntry(section,str(n))
    txt(L,34,'SERIAL WHEEL-LEGGED ROBOT     /     SIMULATION STUDY',9,'b',teal)
    txt(R,34,section.upper(),9,'b',muted,'r')
    line(L,46,R,46)
    if name:txt(L,85,name,24,'h')
    line(L,798,R,798)
    txt(L,815,'18 DEC 2026      /      MUJOCO 4.1.0      /      SIMULATION ONLY',8.5,'b',muted)
    txt(R,815,f'{n:02}    /    05',9,'b',ink,'r')
def panel(y,h,label,body,size=11.5):
    box(L,y,width,h,light);box(L,y,3,h,teal)
    txt(L+14,y+21,label,10,'b',teal)
    end=para(y+41,body,L+14,width-28,size,14.2)
    assert end-12<y+h,(label,end,y+h)
def table(y,cols,header,rows,hh=25,sz=10.7,hcolor=ink,highlight=()):
    edges=[L]
    for w in cols:edges.append(edges[-1]+w)
    assert abs(edges[-1]-R)<1.
    for i,row in enumerate([header]+rows):
        assert len(row)==len(cols)
        bg=hcolor if not i else light if i in highlight else mist if i%2 else white
        box(L,y,width,hh,bg)
        for j,s in enumerate(row):
            f='b' if i==0 or i in highlight or j==0 else 's'
            clr=white if not i else teal if i in highlight else ink
            fs=sz if i else sz-.35
            if metrics.stringWidth(str(s),f,fs)>cols[j]-10:print('wide',s,cols[j])
            txt(edges[j]+7 if not j else edges[j+1]-7,y+hh/2+fs*.32,s,fs,f,clr,'l' if not j else 'r')
        y+=hh
    line(L,y,R,y)
    return y


page(1,'Experimental supplement')
txt(L,89,'Impact recovery and landing stability',26,'h')
txt(L,118,'A three-batch MuJoCo evaluation of a serial wheel-legged robot',14,'i',muted)
para(155,'We continued PPO training for asymmetric wheel impacts and the transition from jumping to driving. We then held the controllers fixed across 30 new map seeds. Each system attempted 1,440 matched tasks. The new system completed 942, the previous PPO completed 688 and the existing LQR + VMC system completed 733.')
for x,n,s in [(L,'65.4%','New PPO + PD'),(222,'47.8%','Previous PPO + PD'),(396,'50.9%','LQR + VMC')]:
    txt(x,253,n,25,'h',teal);txt(x,273,s,10,'b',muted)
sub(316,'Successful completions by task')
rows=[]
tasks=['route','wind','track','square','push','jump','single','angle','all']
labels=['Three-point patrol','Pushed patrol','Fixed motion trace','Full-map patrol','Standing push','Jump and settle','Single-wheel impact','Oblique crossing','All tasks']
for k,n in zip(tasks,labels):
    a=D[k]
    rows.append([n,a['lqr']['n'],*[a[m]['ok'] for m in MODES],f"{a['vs_lqr']['ok']['pp']:+.1f}"])
table(332,[145,49,64,73,80,96],['Task','Trials','LQR','Previous','New PPO','vs LQR (pp)'],rows,25,10.8,highlight=[9])
note(603,'Table 1. Each controller attempted the same number of trials. The last column gives the percentage-point difference between the new PPO and LQR. Trial counts define the weight of each task in the pooled score.')
panel(656,112,'MAIN FINDING','The largest gain was recovery after a narrow obstacle hit one wheel. The new controller also landed more jumps successfully in the pooled sample. LQR still completed more oblique crossings and fell less often on all three targeted tasks. The aggregate advantage does not extend to every operating condition.',11.4)

page(2,'Controller and training','A learned response to unequal contacts')
para(118,'All runs used the same 3.442 kg plant, tire shape, springs, joint limits and six actuators. The 180 Hz policy supplies four relative leg angles and two wheel-rate references. A PD servo updates at 1800 Hz with hip and knee torque limits of 2 N·m and wheel limits of 0.6 N·m. The alternative controller is the existing 300 Hz LQR system with virtual model control, yaw regulation, jump phases and obstacle logic.')
sub(218,'When one wheel slows first')
para(242,'An onset test compares changes in the mean and difference of wheel speeds with longitudinal acceleration and changes in roll rate. A categorical PPO policy maps 13 sign-invariant sensor features to four choices. Two learned policies continue rolling. Two use the existing learned support, wheel retraction and rise networks with new differential and common corrections. A short recovery phase preserves inertial heading and bounds wheel acceleration during steering.')
para(342,'A 30-input steering network uses two frames of signed features plus yaw error and speed terms. A separate 45-input network refines common motion. During jumping, the takeoff and landing networks remain fixed while a new differential actor balances left and right motion through 121 jump ticks and 114 recovery ticks. The selected roll input multiplier was 1.45.')
sub(440,'How the deployed weights were chosen')
table(455,[152,92,263],['Training branch','Updates','Retained checkpoints'],[
    ('Landing differential','400','Update 350'),
    ('Initial split impact','650','Update 150'),
    ('Short platform','500','Update 100'),
    ('Support and rise','500','Updates 250 and 350'),
    ('Discrete selector','160','Update 80 using 384 paired onsets')],24,10.6)
note(619,'The first four runs used 150 parallel environments × 36 policy samples per update, totaling 11.07 million samples. Three experimental alternatives added 5.94 million samples and were excluded from the final policy. Each option was scored on the same set of 384 training onsets, giving 1,536 rollouts for selector training.')
panel(685,92,'SENSOR AND TRAINING BOUNDARY','Execution receives IMU, motor feedback and commands. There is no map, height, contact flag, LQR action or simulator pose at the PPO input. Training rewards use simulated motion, heading, work, progress and falls. Old evaluation layouts were reused for development only.',10.8)

page(3,'Contact tests','Which heights still cause failures?')
para(117,'Each seed defined eight oblique and eight single-wheel trials on separate level strips. Oblique platforms spanned the lane at 12–43° in either direction. Narrow platforms were 118 mm wide, centered under one wheel. Both types were 386 mm long. Approach commands ranged from 0.60 to 1.00 m/s. No obstacle information was sent to the controller.')
def condition(t,i,m):
    return next(q['passed'] for q in D['conditions'] if q['task']==t and q['mode']==m and q['condition']==i)
for j,(title,t) in enumerate([('Oblique crossing','angle'),('Single-wheel impact','single')]):
    x=L+j*262
    txt(x,218,title,14,'b',teal)
    for i,h in enumerate(['14-21','22-29','30-39','40-60']):
        y=251+39*i
        txt(x,y,h+' mm',10.3,'b')
        for k,m in enumerate(MODES):
            n=condition(t,h,m)
            box(x+56,y-11+6*k,122,4.5,mist)
            box(x+56,y-11+6*k,n*122/60,4.5,[amber,purple,teal][k])
        txt(x+245,y,' / '.join(str(condition(t,h,m)) for m in MODES),10,'b',ink,'r')
for x,col,n in [(L,amber,'LQR'),(111,purple,'Previous PPO'),(229,teal,'New PPO + PD')]:
    box(x,396,9,8,col);txt(x+15,404,n,9.7,'b',muted)
note(430,'Figure 1. Counts follow the legend order. There were 60 attempts per controller in each height band for each obstacle type. A width or height describes the test fixture only.')
sub(484,'Passing requires continued travel')
para(508,'At least one wheel must contact the obstacle. Both wheels must pass a line 1.10 m beyond the front edge center and stay loaded above 1 N for 0.30 s with trunk tilt below 10°. The transverse limit is ±0.50 m. Crossing trials end at 7 s or earlier for a 60° tilt, a lane exit, a halt or excessive travel past the line without settling.')
para(607,'The new controller completed 95 of 240 oblique trials. It left the lane 80 times, failed to settle 52 times, fell 12 times and timed out once. At 30–60 mm it completed 9 of 120 oblique trials compared with 37 for LQR. Narrow-platform performance improved to 42 of 120 in those same bands, compared with zero for LQR.')
panel(694,82,'WHY FALL RATE MUST BE REPORTED SEPARATELY','The new PPO fell 33 times across 480 crossing trials. LQR fell 17 times. A halt, a lane exit and a fall are different failure modes. The legacy controller can halt early and thereby end its exposure to an impending fall.',10.7)

page(4,'Balance and motion','What changed after touchdown?')
para(117,'All 120 new PPO jumps met the 60 mm peak clearance and 55 ms flight thresholds. Of these, 98 finished stable, 16 did not settle and six fell. The previous policy had 50 stable landings and 17 falls. LQR had 90 stable landings and one fall. A successful landing requires a stable final interval, but does not establish structural impact safety.')
table(207,[142,54,76,104,131],['Jump command','n','LQR','Previous PPO','New PPO + PD'],[
   [v+' m/s',30,*[condition('jump',v,m) for m in MODES]] for v in ['0','+0.55','-0.55','+0.80']],24)
note(346,'Table 2. Successful landings by pre-jump command. The stationary case reached the maximum count for both LQR and new PPO. Mean peak wheel clearance over all jump trials was 101.0 mm for LQR and 123.5 mm for the new PPO.')
sub(417,'Motion and actuator effort')
table(435,[225,90,92,100],['Metric','LQR','Previous','New PPO'],[
   [n,*[f"{D[k][m][f]:.3f}" for m in MODES]]
   for k,n,f in [('all','Mean RMS tilt across all trials (°)','rms_tilt_deg'),('all','Mean speed RMSE (m/s)','speed_rmse'),
   ('all','Mean yaw-rate RMSE (rad/s)','yaw_rmse'),('push','Standing push recovery (s)','recovery_s'),('jump','Mean jump RMS tilt (°)','rms_tilt_deg')]],23.5,10.4)
para(603,'On the 268 mobility trials completed by both LQR and the new PPO, mean cost of transport fell from 0.0899 to 0.0694. The medians were 0.0661 and 0.0676. On 76 shared jump successes, mean positive work increased from 7.04 to 10.01 J. There is no uniform energy advantage.')
panel(681,94,'INTERPRETATION','Work integrates positive motor power at every physics step. Cost of transport divides work by weight and actual XY path length above 0.25 m. This excludes electrical losses and regeneration. Free wheel spin can distort failed trials. The model lacks a calibrated electrical speed–torque envelope.',10.7)

page(5,'Reproducibility','Three matched batches')
para(117,'We locked the control stack before generating the first ten layouts. Two further random batches checked whether the initial outcome repeated. All three batches are reported. Each used two layouts per family across scree, ridges, paving, platforms and mixed slopes. Each seed also specified 16 isolated obstacle tests on separate strips.')
table(198,[123,90,92,100,102],['Batch seed','Trials','LQR','Previous','New PPO'],[
    [seed,480,*[D['all']['batches'][j][m]['ok'] for m in MODES]] for j,seed in enumerate(D['seeds'])],26)
note(323,'Table 3. Successful trials out of 480 per controller per batch. The first ten maps gave 31 versus 34 stable jump landings for new PPO and LQR. The next two batches gave 32 versus 27 and 35 versus 29.')
sub(384,'Paired uncertainty')
para(408,'For each of 30 seed bundles we computed a paired rate difference. Percentile intervals use 50,000 resamples of whole bundles with replacement, seed 91181. These descriptive intervals reflect map variation for a single training run. Tasks within each bundle share initial conditions. The results are exploratory and have no multiplicity correction.')
table(482,[166,97,105,139],['New PPO minus LQR','Gap (pp)','Lower 95%','Upper 95%'],[
    [name,f"{a['pp']:+.2f}",*[f"{v:+.2f}" for v in a['ci']]] for name,a in [
       ('Overall completion',D['all']['vs_lqr']['ok']),('Overall fall rate',D['all']['vs_lqr']['falls']),
       ('Single-wheel completion',D['single']['vs_lqr']['ok']),('Oblique completion',D['angle']['vs_lqr']['ok']),
       ('Jump completion',D['jump']['vs_lqr']['ok'])]],22.5,10.4)
para(648,'The new PPO had 198 falls, versus 243 for the previous policy and 209 for LQR. The overall fall-rate difference from LQR is small and its interval includes zero. The largest open problem is recovery on oblique steps of 30 mm or more.')
note(728,'Archive guide    /    The controller hashes and original schedule are in manifest.json. See all_runs.csv for every attempt, paired.csv for per-seed counts and Replay.html for trajectories. The base study describes the shared operator, task thresholds and prior literature. This supplement reports a separate simulation-only evaluation.')
c.save()
