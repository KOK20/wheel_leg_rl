from timing import *
import base64,io,zipfile,subprocess,imageio_ffmpeg
movie=root/'patrol_compare_six_cases_slowmo.mp4'
html=root/'frame_replay.html'
pack=root/'patrol_compare_frames_and_data.zip'
def render(p):
    buf=io.BytesIO()
    Image.open(p).resize((640,357),Image.Resampling.LANCZOS).save(buf,format='JPEG',quality=89)
    return base64.b64encode(buf.getvalue()).decode('ascii')
note=[
'After left-wheel contact, compare left-leg length. At frame C both wheels under LQR read zero while the body carries ~57 N. RL retracts the left leg to ~64 mm with both wheels loaded.',
'Compare frames C and D. Both are nearly level at C. After 0.10 s, RL regains load on both wheels while LQR remains unloaded with tilt rising to 24.5°.',
'From C to D, LQR tilt briefly drops, yet both wheels remain unloaded at D. Watch subsequent right-wheel load and roll angle.',
'From C to D, both hold a +1.85 rad/s yaw command. LQR actual yaw rate flips from +3.3 to -5.5 rad/s while RL stays positive.',
'Both have similar tilt at C. By D, RL shortens its left leg from ~139 mm to 69 mm and drops tilt to 1.1°, while LQR stays at 21.5°.',
'Stop pass requires tilt < 10° throughout the final 0.30 s. Both keep wheels loaded; LQR stays above 20° while RL holds 3.3°–3.4°.' ]
allcases=[];table=[]
for n,(i,j) in enumerate(cases,1):
    s=spec(n)
    tv=np.round(grid(s),7)
    idx=[int(np.argmin(abs(tv-v))) for v in s['marks']]
    extra=[np.array([r[20:] for r in list(csv.reader(getpath(i,j,mode).with_suffix('.csv').open(encoding='utf-8-sig')))[1:]],float) for mode in modes]
    frames=[]
    for ix,v in enumerate(tv):
        nums=[];pics=[]
        for c,(a,b) in enumerate(zip(s['ys'],s['z'])):
            k=at(a,b+v)
            if ix in idx:
                l=idx.index(ix);assert k==at(a,b+s['marks'][l]),(k,l)
                table.append([n,i,j,chr(65+l),s['labels'][l],modes[c],s['zero'],b,v,a[k,0],*a[k,[1,5,6,7,8,9,11]],*extra[c][k]])
            nums.append(np.r_[a[k,:12],extra[c][k,:2]].round(7).tolist())
            pics.append(render(frame(n,c,k)))
        frames.append([v,*nums,*pics])
    outcome='Stop Unstable' if n==6 else 'Fall'
    allcases.append(dict(nav=f"{i:02} · {s['name']}",summary=f"Route {j:02}  Zero: {s['zero']}  |  LQR: {outcome}, PPO + PD passed 4-point patrol. Markers follow LQR events.",idx=idx,labels=s['labels'],note=note[n-1],frames=frames))
html.write_text((out/'template.html').read_text(encoding='utf8').replace('__DATA__',json.dumps(allcases,ensure_ascii=False,separators=(',',':'))),encoding='utf8')
print('html',html.stat().st_size,flush=True)
with (out/'key.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f)
    w.writerow('case map route frame lqr_event controller align_event event_time_s rel_time_s sample_time_s tilt_deg pitch_deg roll_deg left_N right_N trunk_N yaw_radps left_leg_mm right_leg_mm L_hip_Nm L_knee_Nm L_wheel_Nm R_hip_Nm R_knee_Nm R_wheel_Nm'.split())
    w.writerows(table)
with zipfile.ZipFile(pack,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    z.write(out/'key.csv','six_cases_keyframes.csv')
    for n,(i,j) in enumerate(cases,1):
        z.write(out/f'seq{n}.png',f'motion_frames/{n:02}_map{i:02}_route{j:02}.png')
        for mode in modes:
            f=getpath(i,j,mode).with_suffix('.csv')
            z.write(f,'control_cycle_logs/'+f.name)
    z.writestr('data_notes.txt',"""Series Wheel-Leg Robot Random Terrain Patrol Replay Data
Six routes selected from the 90 routes passed only by RL. Each route is replayed from start to termination.
File names specify map id, route id, and controller (lqr = legacy LQR, summit = PPO + PD). Logs run at each controller's rate (300 Hz / 180 Hz).
Each keyframe row takes the closest sample to the relative event time. Column spacing in figures is non-uniform.
time_s: end of control cycle; tilt_deg: body tilt; goals: waypoints reached; obstacle_count: unique blocks contacted.
yaw/pitch/roll: attitude angles; left_N/right_N: vertical wheel contact forces; trunk_N: upward body support force.
speed_mps/yaw_radps: longitudinal and yaw rates; v_cmd/yaw_cmd: commands; target_index: 0-based (4 = stop requested).
x/y/z: body position; phase: controller state; contacts: block geom IDs & parts (L/R wheels); leg_mm: equivalent leg length.
Final six columns: left/right hip, knee, and wheel motor torques in local joint coordinates.
""".encode('utf-8-sig'))
with zipfile.ZipFile(pack) as z:assert not z.testzip()
print('zip',pack.stat().st_size,flush=True)
cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-xerror','-i',str(movie),'-progress','pipe:1','-f','null','-']
msg=subprocess.check_output(cmd).decode()
print(msg[-260:])
assert 'frame=1216' in msg
