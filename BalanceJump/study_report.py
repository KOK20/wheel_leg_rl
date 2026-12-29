"""Generate the English manuscript from the validated study archive (ReportLab, Windows)."""
from pathlib import Path
import json,os
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics as metrics
from reportlab.pdfbase.ttfonts import TTFont
from study_analysis import DATA,analyze,read,MODES

H=A4[1]
W=A4[0]
L=44
R=W-L
width=R-L
D,sites=analyze()
assert [D['mobile']['total'][m]['passed'] for m in MODES]==[81,90,103]
assert D['curbs']==dict(lqr=60,ppo_pd=60)
spec=json.loads((DATA/'split.json').read_text(encoding='utf8'))
cases=[s for s in spec['sites'] if s['split']=='test']
tracks=json.loads((DATA/'results.json').read_text(encoding='utf8'))
fontdir=Path(os.environ.get("WINDIR","C:/Windows"))/'Fonts'
for name,file in [('s','calibri'),('b','calibrib'),('h','georgia'),('i','georgiai'),('m','consola')]:
    metrics.registerFont(TTFont(name,str(fontdir/(file+'.ttf'))))
ink='#122E40';muted='#476478';teal='#006F68';amber='#AC511C';purple='#715497'
light='#EDF5F4';mist='#F2F5F7';hair='#C9D7DA';white='#FFFFFF'
title='Reinforcement Learning Control of a Serial Wheel-Legged Robot for Balance, Locomotion, Jumping, and Obstacle Negotiation'
c=Canvas(str(DATA/'Study.pdf'),pagesize=A4,invariant=1)
c.setTitle(title);c.setAuthor('Serial wheel-legged robot project')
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
    txt(R,815,f'{n:02}    /    10',9,'b',ink,'r')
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

names=['Scree and channels','Crossed ridges','Offset paving','Staggered platforms','Mixed hills']
def picture(i,x,y,s,rep=None):
    c.drawImage(str(DATA/f'map_{i:02}.png'),x,H-y-s,s,s)
    if rep is None:return
    a=cases[i-1]
    for m,color,stroke in [('lqr','#FF973F',3.3),('ppo_pd','#2DFFCE',1.55)]:
        tr=tracks[f"{a['kind']}_{a['seed']}_route_{rep}_{m}"]
        path=c.beginPath();path.moveTo(x+s/2,H-y-s/2)
        for u,v in tr['points']:path.lineTo(x+s*(.5+u/9),H-y-s*(.5-v/9))
        c.setLineWidth(stroke+1.2);c.setStrokeColor(HexColor(ink));c.drawPath(path)
        c.setLineWidth(stroke);c.setStrokeColor(HexColor(color));c.drawPath(path)
    for j,(u,v) in enumerate(tr['goals']):
        px,py=x+s*(.5+u/9),y+s*(.5-v/9)
        c.setFillColor(HexColor(white));c.circle(px,H-py,5.7,fill=1,stroke=0)
        txt(px,py+2.5,j+1,7.7,'b',ink,'c')
def metric(x,y,a,b):
    txt(x,y,a,25,'h',teal);txt(x,y+18,b,10,'b',muted)
def link(y,ref,url):
    txt(L,y,ref,10,'s',teal)
    c.linkURL(url,(L,H-y-3,L+metrics.stringWidth(ref,'s',10),H-y+11),relative=0,thickness=0)

page(1,'Research report')
for j,l in enumerate(['Reinforcement Learning Control of a','Serial Wheel-Legged Robot for','Balance, Locomotion, Jumping, and','Obstacle Negotiation']):
    txt(L,92+34*j,l,25.5,'h')
txt(L,230,'A paired evaluation of PPO + PD and an LQR-based controller in MuJoCo',13.5,'i',muted)
line(L,250,R,250)
metric(L,291,'103 / 160','PPO + PD   /   mobility')
metric(221,291,'81 / 160','LQR + VMC   /   mobility')
metric(399,291,'10','unseen maps')
sub(352,'Abstract')
para(376,'We evaluated two controllers on the same 3.442 kg serial wheel-legged robot. A learned policy generated joint and wheel targets for a fast PD servo. The comparison system combined a linear quadratic regulator with virtual model control and maneuver logic. We continued training only the learned differential steering branch, using five two-dimensional terrains, then generated ten new layouts. A shared operator used wheel feedback and inertial heading to request motion.')
para(474,'The learned controller completed 103 of 160 mobility trials, compared with 81 for the classical controller and 90 for the previous policy. On 79 trials both systems completed, the learned controller reduced mean RMS body tilt from 3.24° to 1.09°. It also fell more often across all mobility trials. Both controllers recovered from all 60 standing pushes. The classical system completed 32 of 40 jumps with a stable landing, versus 13 for PPO + PD.')
picture(2,L,585,181,1)
txt(247,605,'WHAT THE EXPERIMENT SUPPORTS',10,'b',teal)
para(632,'The clearest gain was steering over crossed ridges. Stable landing and oblique platform impacts remain open problems. Across all primary tasks, the difference was three successes out of 260 attempts per controller.',247,295,11.7,15.2)
para(730,'Left   /   Ridge map 02, route 2. Orange shows LQR, mint shows PPO + PD. Both reached the targets. Only PPO + PD met the final stability criterion.',247,295,9.8,12.5,muted)

page(2,'System design','What the policy controls')
para(117,'A two-wheel platform must balance while generating forward force and yaw. On an oblique step, the wheels can experience different impacts at different times. We tested whether learning a differential action improved this coupled task without a terrain sensor.')
sub(184,'Shared plant and baseline')
para(207,'The MuJoCo model has a free trunk, two serial hip–knee chains and two driven wheels. The links are 100.2 mm long, the wheel radius is 35.55 mm and the track is 184 mm. Knee springs have stiffness 0.9334 N·m/rad. Hip and knee torques saturate at ±2 N·m and wheel torques at ±0.6 N·m. The physics step is 1/1800 s with the implicitfast integrator.')
para(294,'The 300 Hz baseline uses state feedback near balance, yaw regulation, leg-length and roll control, virtual model control (VMC), and separate jumping and obstacle routines. It can use simulated contact loads for jump gating and simulated speed in aerial recovery. Results characterize this complete implementation. A bare linear feedback law was never tested.')
sub(386,'Signal flow at deployment')
for j,(name,desc) in enumerate([
    ('IMU + six motors','10 inertial channels and 18 motor position, velocity and force channels'),
    ('Operator','Speed, yaw-rate and jump requests. Odometry stays outside the policy.'),
    ('PPO at 180 Hz','Common motion plus left/right differential action and maneuver selection'),
    ('Servo at 1800 Hz','Four leg angle and two wheel-rate targets held over ten physics steps'),
    ('MuJoCo','Six limited motor torques. Simulated sensors close the feedback loop.')]):
    y=401+34*j
    box(L,y,128,29,ink if j!=2 else teal);box(L+128,y,width-128,29,mist)
    txt(L+9,y+18,name,10.6,'b',white);txt(L+139,y+18,desc,10.2)
para(598,'During normal steering, left and right actions are the clipped sum and difference of three common and three differential components. Local joint signs mirror across sides. Each normalized leg action adds up to 0.205 rad to its measured angle. A wheel action changes the rate target by up to 75 rad/s. The PD loop uses gains (10, 0.03) for the legs and (0.015, 0.008) for the wheels. Jumping and fast rolling use their own learned corrections.')
panel(692,84,'INFORMATION BOUNDARY','PPO reads the sensor stream and requests. It receives no height map, obstacle position, contact flags, global XY position or LQR output. The simulator supplies ground truth for training costs, reset placement, visualization and independent scoring.',10.9)

page(3,'Learning method','Training the steering branch')
para(115,'The frozen drive network maps two frames of 14 common features to three actions. The steering actor uses 13 signed features at two successive frames and four terms for yaw error and speed–yaw coupling. A bias-free 30–32–32–3 tanh network preserves left–right antisymmetry. The critic maps the combined 58 features through two 80-unit layers to one value.')
sub(202,'Reward per 180 Hz step')
txt(L,227,'r = 0.16 (3.5 − C − 35 I_fall)',13,'m',teal)
note(249,'Let Q(x,b) = min(x²,b). e is yaw-rate error, p and l are pitch and roll proxies from the trunk rotation matrix, gx is roll rate, v is longitudinal speed and h is the sum of the two mirrored hip readings.')
table(280,[125,382],['Contribution to C','Implementation in arena_env.cpp'],[
 ('Yaw tracking','1.10 [1 − exp(−(e/0.27)²)] + 0.60 min(6, |e|)'),
 ('Posture','0.62 Q(l/0.042, 7) + 0.18 Q(gx/1.9, 4) + 0.28 Q(p/0.10, 7)'),
 ('Speed and hips','0.34 Q((v − v_cmd)/0.42, 6) + 0.27 Q(h/0.16, 6)'),
 ('Action and work','0.12 ||u||² + 0.29 ||u − u_prev||² + min(3.5 W_abs, 1.5)'),
 ('Straight recovery','0.70 min(3, |e|) when the requested yaw rate is zero')],24,10.4)
note(443,'u is the tanh differential action before channel gains. W_abs integrates absolute actuator power in joules. A trunk vertical component below 0.70, |l| above 0.53 or invalid speed ends training as a fall.')
sub(498,'Curriculum and checkpoint selection')
para(521,'We initialized steering from the previous PPO and updated the actor and critic using clipped PPO [3]. Each update used 150 environments × 36 steps, three epochs and four minibatches per epoch. We used a 0.20 clip, discount 0.975, GAE factor 0.93 and Adam with an adaptive actor learning rate starting at 0.00048. Seed 41237 generated the training stream.')
para(606,'Terrain amplitude rose from 40% to 70% and 100% after 23% and 52% of the 550 updates. Resets varied position, heading, yaw, reversals and speed magnitude (0.38–1.08 m/s). About 55% of episodes included a 12-tick horizontal push up to 5, 7 or 9 N. Friction varied by map.')
scores=D['development']
for j,a in enumerate(['turn']+['actor_'+str(i) for i in range(50,551,50)]):
    x=L+j*42.55
    box(x,683,38,34,teal if j==6 else mist)
    txt(x+19,696,'prior' if j==0 else j*50,9,'b',white if j==6 else muted,'c')
    txt(x+19,711,scores[a],11,'b',white if j==6 else ink,'c')
note(737,'Top row gives the update, lower row gives completions out of 60 development trials on the five training maps. The selected update 300 used 1.62 million samples. The full run used 2.97 million. No test-map score entered selection.')

page(4,'Test environments','Five families, ten unseen layouts')
para(116,'Each training arena is a 9 × 9 m height field with 181 × 181 samples. The center has a level launch disk of radius 0.43 m. Direction, surface texture, platform layout and friction depend on the seed. After selection, master seed 20261218 generated two fresh layouts per family. Training used seed 61807 with a separate stream per family.')
for j,(label,body) in enumerate(zip(names,[
    'Fine roughness, oblique shallow channels and periodic undulations excite both wheels at different times.',
    'Two nonparallel sinusoidal ridges combine uphill, downhill and traversing motions in a single crossing.',
    'Staggered tiles of random elevation sit on a low ripple. The height field interpolates between samples.',
    'Rotated rigid boxes rise 18–47 mm above local pads. A single wheel can contact an edge first.',
    'Low platforms of 13–35 mm interrupt undulating slopes. Each box sits on a locally leveled patch.'])):
    y=188+j*106
    line(L,y,R,y)
    for idx,x in [(j+1,L),(j+6,L+103)]:
        picture(idx,x,y+8,82)
        txt(x,y+101,f"{idx:02}   /   {cases[idx-1]['seed']}",8.4,'m',muted)
    txt(252,y+25,label,13,'b',teal)
    para(y+44,body,252,292,10.9,13.7)
    txt(252,y+91,'Sliding friction     %.3f     /     %.3f'%(cases[j]['friction'],cases[j+5]['friction']),9.4,'b',muted)
line(L,721,R,721)
note(742,'Figure 1. Each image spans the complete map. Grid spacing is 1 m and north is +Y. Relief shading is normalized separately. Tan polygons are solid obstacles. The archived MJCF files preserve geometry and contact settings. These are held-out layouts of known terrain families.')

page(5,'Evaluation protocol','What counts as success')
para(117,'We compared the existing LQR + VMC system, PPO + PD before fine-tuning and PPO + PD after fine-tuning. Each controller attempted the same 26 main tasks per map. Six extra four-point routes per map tested wider coverage. A trial started at the center with a seeded heading. The operator never planned a path using obstacle locations.')
table(180,[106,48,353],['Task','n','Command or disturbance per controller'],[
 ('Patrol','60','Three targets at radii 2.10–3.55 m. Time limit 25 s.'),
 ('Pushed patrol','60','Same targets. Opposite 9 N lateral forces at 2.1 and 5.1 s for 0.1 s.'),
 ('Tracking','40','Fixed 12.2 s trace. Arcs, reversal, braking and pivoting.'),
 ('Standing push','60','6, 12 or 18 N at 1.5 s, fore or lateral, for 0.1 s. End at 4.5 s.'),
 ('Jump','40','Request at 2.25 s. Speeds 0, +0.55, −0.55 or +0.80 m/s.'),
 ('Extra full map','60','Four XY goals sampled within ±3.85 m, spaced over 1.6 m. Limit 40 s.')],27,10.5)
sub(402,'Navigation and stopping')
para(425,'The operator integrates the mean rim speed, clipped to ±1.55 m/s, along IMU yaw. It changes target within 0.35 m by odometry. Heading error sets yaw rate up to 1.85 rad/s. Forward speed scales with distance and alignment up to 0.85 m/s. As trajectories diverge, closed-loop commands may differ. The tracking task uses identical timed requests.')
para(514,'An independent judge requires the true trunk XY position to enter each 0.55 m target disk in order. The operator stops after its last estimate. Scoring ends 1.65 s later or at timeout. A tilt of 60°, a coordinate reaching ±4.36 m, a controller halt or a numerical warning ends a trial early. There were no simulation warnings in the 960 records.')
sub(604,'Final stability and task-specific requirements')
para(629,'The last 0.30 s must have tilt below 10°, absolute longitudinal speed below 0.20 m/s, absolute yaw rate below 0.35 rad/s and load above 1 N at each wheel. Tracking also requires speed and yaw RMSE at most 0.50 m/s and 1.0 rad/s. Jumping requires an accepted request, peak minimum wheel clearance of 60 mm or more, and at least 55 ms continuously above 5 mm with total wheel load below 1 N. Landing is judged at 5.25 s.')
note(742,'Tilt is the angle between the trunk’s vertical axis and world vertical. The jump detector samples through 3.40 s. Stable landing is a terminal kinematic and load criterion. It does not certify impact safety or structural margins.')

page(6,'Primary results','Completion by task and terrain')
keys=['route','wind','track','push','jump','mobile','all','square']
labels=['Patrol','Pushed patrol','Tracking','Standing push','Jump and settle','Mobility subtotal','All primary tasks','Extra full map']
rows=[]
for label,k in zip(labels,keys):
    d=D[k];a=d['vs']['lqr']
    rows.append((label,d['total']['lqr']['n'],*[d['total'][m]['passed'] for m in MODES],f"{a['pp']:+.1f}",f"{a['lower']:+.1f} to {a['upper']:+.1f}"))
table(108,[107,36,53,47,66,65,133],['Completions','n','LQR','Prior','PPO + PD','Gap (pp)','95% map interval'],rows,25,10.6,highlight=[6,7])
note(353,'Table 1. The gap is tuned PPO minus LQR in percentage points. Mobility pools patrol, pushed patrol and tracking. The last row is supplementary. Prior means the same PPO + PD stack with the previous steering weights.')
sub(414,'Where the mobility gains came from')
mobile=[r for r in sites if r['task']=='mobile']
for j,n in enumerate(names):
    a,b=mobile[j],mobile[j+5]
    y=456+j*36
    txt(L,y,n,10.8,'b')
    for k,m in enumerate(MODES):
        num=a[m]+b[m]
        box(192,y-10+5*k,277,3.9,mist)
        box(192,y-10+5*k,num/32*277,3.9,[amber,purple,teal][k])
    txt(R,y,' / '.join(str(a[m]+b[m]) for m in MODES),10,'b',ink,'r')
for x,col,label in [(192,amber,'LQR'),(253,purple,'Prior PPO'),(339,teal,'Tuned PPO + PD')]:
    box(x,425,9,7,col);txt(x+14,432,label,9,'b',muted)
note(633,'Figure 2. Successes out of 32 per family. PPO gained 17 trials on the two ridge maps. The two systems completed a combined total of just 7 of 64 platform attempts across their separate runs.')
panel(679,99,'UNCERTAINTY AND PAIRING','We resampled 10 whole maps with replacement 50,000 times (seed 13714) for percentile intervals. A two-sided exact sign flip over 1,024 map relabelings gave p = 0.250 for patrol, 0.047 for pooled mobility and 0.859 for the complete primary suite. These exploratory comparisons have no multiplicity adjustment. With two maps per family, uncertainty remains substantial.',10.5)

page(7,'Stability and effort','Stability depends on which runs count')
para(117,'For energy and tracking, we compared the same 79 mobility trials completed by both systems. This controls for routes that end early. Conditioning on completion favors easier runs. We therefore also report failure counts and all-attempt errors.')
sub(185,'Paired successes')
rows=[]
for k,label in [('rms_tilt_deg','RMS tilt (°)'),('peak_tilt_deg','Peak tilt (°)'),('speed_rmse','Speed RMSE (m/s)'),('yaw_rmse','Yaw RMSE (rad/s)'),('elapsed_s','Duration (s)'),('work_j','Positive work (J)'),('cot','Cost of transport')]:
    prec=4 if k=='cot' else 3 if 'rmse' in k else 2
    rows.append([label]+[f"{D[t]['both'][m][k]['mean']:.{prec}f}" for t in ['mobile','patrol','track'] for m in ['lqr','ppo_pd']])
table(203,[125,65,59,70,59,70,59],['Trial mean','All LQR','PPO','Route LQR','PPO','Trace LQR','PPO'],rows,24,10.1,highlight=[1,7])
note(414,'Table 2. All denotes 79 common mobility successes. Route pools the 59 common successes on both patrol tasks. Trace covers 20 matched fixed-command completions. Each PPO column refers to the tuned controller.')
para(471,'We integrated max(0, motor torque × motor speed) per actuator at 1800 Hz. Cost of transport divides this work by robot weight times the actual horizontal path length. We excluded paths of 0.25 m or less from this ratio. The metric excludes regeneration, electrical losses and electronics. Mechanical cost was lower during patrol and higher during the fixed trace.')
sub(564,'Failures change the interpretation')
para(589,'Across all 160 mobility trials, PPO fell 46 times versus 35 for LQR. The latter also recorded 17 controller halts and 23 unsettled finishes, versus zero halts and one unsettled finish for PPO. The all-attempt average RMS tilt was 7.23° for PPO and 6.45° for LQR. Average speed RMSE was 0.325 versus 0.291 m/s. Early termination makes these averages sensitive to trial duration.')
panel(690,88,'MOTOR MODEL LIMIT','In a 49.1 kJ LQR timeout (map 05, patrol 4), a wheel exceeded 500 rad/s under less than 1 N load for about 14 s. The model lacks a calibrated electrical speed–torque envelope. Raw records retain these values. The paired success table cannot establish battery range.',10.8)

page(8,'Disturbances and jumping','Recovery and landing')
sub(123,'Both controllers recovered from 60 of 60 standing pushes')
para(149,'Each force level had ten fore–aft and ten lateral tests. The recovery timer starts at the nominal end of the 100 ms pulse. It includes the 0.30 s stability window. A control tick overlapping the boundary can shorten the recorded interval by one tick.')
table(211,[83,106,103,109,106],['Impulse','LQR time','PPO time','LQR peak tilt','PPO peak tilt'],[
    ('0.6 N·s','0.297 s','0.294 s','1.88°','1.59°'),
    ('1.2 N·s','0.460 s','0.403 s','5.13°','3.18°'),
    ('1.8 N·s','0.682 s','0.456 s','5.97°','5.06°')],25,10.8)
note(332,'Table 3. Means over both directions. Push tests begin on the level center patch. The map count overstates terrain diversity for these tests. Mean recovery was 0.480 s for LQR and 0.384 s for either PPO version.')
sub(396,'Higher clearance did not ensure a stable finish')
para(422,'The tuned controller met the airborne and height thresholds on all 40 requests. Twenty-one trials ended without the required stable interval and six reached the fall threshold. The jump network was frozen. Its outcome counts were identical for both PPO versions.')
rows=[]
for j,v in enumerate(['Stationary','+0.55 m/s','−0.55 m/s','+0.80 m/s']):
    rows.append([v,10,D['jump_detail']['lqr']['by_speed'][j],D['jump_detail']['ppo_pd']['by_speed'][j]])
table(481,[176,73,116,142],['Requested speed','Trials','LQR stable','PPO + PD stable'],rows,24)
note(620,'Table 4. Of 40 LQR requests, 38 were accepted and 37 met the flight thresholds. Mean peak clearance over all attempts was 100.2 mm for LQR and 123.1 mm for PPO. Peak clearance measures the lower wheel gap to terrain, which can change with the surface below it.')
panel(690,89,'LANDING REMAINS THE LARGEST GAP','The stable landing gap was −47.5 percentage points for PPO (map sign-flip p = 0.0078). Training the steering branch left the jump module unchanged. A follow-up should train post-touchdown recovery with varying roll, wheel slip and asymmetric landing elevations.',10.7)

page(9,'Obstacle negotiation','Straight curbs and oblique encounters')
para(117,'The original corridor test isolates straight obstacle negotiation. We sampled 30 up/down profiles at 0.6 and 1.0 m/s. Both systems completed all 60 trials. The generator allows 25–60 mm and these draws spanned 25–57 mm. A separate PPO regression included 60 mm steps. The corridor test requires continued travel across the finish with both wheels loaded and less than or equal to 10° absolute roll and pitch for 0.30 s.')
sub(228,'Trajectories on held-out maps')
for j,(idx,rep,label,status) in enumerate([(2,1,'02   Crossed ridges','LQR unsettled / PPO pass'),(4,1,'04   Platforms','Both fell'),(5,2,'05   Mixed hills','LQR pass / PPO fell')]):
    x=L+j*173
    picture(idx,x,248,160,rep)
    txt(x,426,label,10.8,'b')
    txt(x,442,status,9.4,'s',muted)
note(468,'Figure 3. Selected three-point examples, routes 2, 2 and 3 respectively. Orange shows LQR and mint shows PPO. Numbers mark ordered goals. Lines can overlap. The offline viewer includes every trial, including failures.')
para(524,'Only 3 of 58 PPO mobility attempts with at least one recorded box contact finished successfully, compared with 6 of 61 for LQR. Contact is observed after each controller step. These subsets can differ because the paths and sampling rates differ. They are diagnostic counts, not a randomized obstacle comparison.')
para(608,'The supplemental full-map task used four targets distributed across the square, including near corners. PPO completed 30 of 60, prior PPO 27, and LQR 21. The paired difference from LQR was 15.0 percentage points (exact map p = 0.133). Neither PPO version completed a four-point route on the two platform maps.')
panel(694,83,'WHAT CHANGED BETWEEN TASKS','Steering on a smooth height field rewards coordinated wheel motion. A rigid angled edge can stop one wheel while the other keeps moving. That contact pattern deserves a separate training curriculum and a new blind evaluation.',10.7)

page(10,'Discussion and references','Conclusions and reproducibility')
para(119,'The main evidence supports a mobility gain on the sampled terrain mix. Tuned PPO completed 22 more mobility trials than LQR and 13 more than the previous policy. It won on seven maps, tied on two and lost on one against LQR. Most of the difference came from crossed ridges. The sample gives no basis for a general claim of safer landings, lower energy use or superiority across all tasks.')
sub(221,'Relation to prior work')
para(246,'Lee et al. [1] studied autonomous navigation and locomotion on a wheeled quadruped. Here the two-wheel platform uses a shared waypoint operator and no exteroceptive map at policy input. Feng et al. [2] combined LQR and active disturbance rejection control on a different wheel-legged platform. Our reference implementation uses VMC and its own supervisory logic. The clipped policy update follows Schulman et al. [3].')
sub(348,'Reproduction record')
para(372,'We used Python 3.12.3, NumPy 2.5.5, PyTorch 2.15.0+cpu, MuJoCo 4.1.0 and g++ 13.3 on Linux. The release contains all 11 snapshots, the prior policy, the 15 scene files and the trial records. The deployed stack retains the original turning branch for rapid keyboard commands. Repeating the 780 main runs with this guard produced byte-identical CSV output.')
for i,s in enumerate(['bash train.sh arena','python arena_benchmark.py --jobs 8 --csv rerun.csv','python arena_benchmark.py --tasks square --jobs 8 --csv extra.csv','python study_analysis.py']):
    txt(L,458+16*i,s,10.3,'m',teal)
note(532,'The analysis reads the published archive. Compare rerun.csv and extra.csv against results.csv and square.csv. Training is stochastic across platforms. One optimization seed and two maps per family limit inference. No hardware testing was performed.')
sub(606,'References')
para(628,'[1] J. Lee, M. Bjelonic, A. Reske, L. Wellhausen, T. Miki and M. Hutter. Learning robust autonomous navigation and locomotion for wheeled-legged robots. Science Robotics 9, eadi9641 (2024).',size=10.4,lead=13)
link(656,'doi.org/10.1126/scirobotics.adi9641','https://doi.org/10.1126/scirobotics.adi9641')
para(683,'[2] X. Feng, S. Liu, Q. Yuan, J. Xiao and D. Zhao. Research on wheel-legged robot based on LQR and ADRC. Scientific Reports 13, 15122 (2023).',size=10.4,lead=13)
link(711,'doi.org/10.1038/s41598-023-41462-1','https://doi.org/10.1038/s41598-023-41462-1')
para(738,'[3] J. Schulman, F. Wolski, P. Dhariwal, A. Radford and O. Klimov. Proximal Policy Optimization Algorithms. arXiv preprint (2017).',size=10.4,lead=13)
link(766,'arxiv.org/abs/1707.06347','https://arxiv.org/abs/1707.06347')
c.save()
