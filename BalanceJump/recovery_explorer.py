"""Portable replay of the recovery study. Ground truth is display-only."""
import base64,json,csv
from recovery_stats import SEEDS, STORE, sites,load
from arena import ARENAS,Arena
from arena_ui import relief

def build():
    rows=load()
    maps=[];trails={}
    for j,seed in enumerate(SEEDS):
        folder=STORE/(f'repeat{j}' if j else '')
        traces=json.loads((folder/'trails.json').read_text(encoding='utf8'))
        for k,n in sites(seed):
            a=Arena(k,n)
            path=STORE/f'map_{len(maps)+1:02}.png'
            relief(a,380).save(path)
            maps.append(dict(id=f'{k}_{n}',name=f'{len(maps)+1:02}  {ARENAS[k]} · {n}',
                        image=base64.b64encode(path.read_bytes()).decode()))
        for row in rows:
            if row['batch']!=j+1:continue
            key='_'.join(row[k] for k in ['family','seed','task','rep','controller'])
            trace=traces[key]
            trace['targets']=trace.pop('goals')
            trace.update(row)
            trails[key]=trace
    raw=json.dumps([maps,trails],ensure_ascii=False,separators=(',',':'))
    (STORE/'Replay.html').write_text(HTML.replace('/*RAW*/',raw),encoding='utf8')

HTML="""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SeriesLegRobot · Trajectory Comparison</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eef3f5;color:#132d40;font:15px/1.55 "Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:1180px;margin:0 auto;padding:28px 30px}h1{font-size:29px;margin:4px 0 6px;letter-spacing:-.7px}h2{font-size:18px;margin:0 0 10px}
p{margin:6px 0 14px;color:#476070}.eyebrow{letter-spacing:2.4px;font-size:12px;color:#006c64;font-weight:bold}
section{display:grid;grid-template-columns:minmax(330px,1fr) minmax(430px,1.18fr);gap:22px}
article,aside,nav{background:white;border:1px solid #d6e0e5;border-radius:12px;padding:20px}
nav,.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap}nav{margin:18px 0;padding:11px 17px}
select,button{font:inherit;background:#edf3f6;color:#153b50;border:1px solid #ccdae1;padding:7px 11px;border-radius:7px;cursor:pointer}
button{background:#006c64;color:#fff;border-color:#006c64}canvas{width:100%;display:block;border-radius:5px}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;font-size:14px}
th,td{padding:9px 4px;text-align:right;border-bottom:1px solid #e2eaee;white-space:nowrap}th:first-child,td:first-child{text-align:left}
td:first-child{color:#476070}input[type=range]{flex:1;min-width:50px;accent-color:#006c64}
input{accent-color:#006c64}label{font-weight:600}output{font-variant-numeric:tabular-nums;min-width:68px}
small{display:block;color:#506978;font-size:13px;line-height:1.7;margin-top:12px}
.hi{color:#006b60;font-weight:bold}.lo{color:#994730}.key{border-left:4px solid;padding-left:6px}#metrics{overflow-x:auto}
@media(max-width:900px){main{padding:15px}section{display:block}article{margin-bottom:14px}aside{padding:14px}}
</style>
<main><div class="eyebrow">MUJOCO &nbsp; / &nbsp; 30 Held-Out Maps &nbsp; / &nbsp; 4,320 Runs</div>
<h1>SeriesLegRobot · Impact Recovery &amp; Landing Validation</h1>
<p>Select a map and task to compare both controllers and the previous PPO policy under identical initial conditions.</p>
<nav><select aria-label="Map" id="map"></select><select aria-label="Task" id="task">
<option value="single">Single-Wheel Curb</option><option value="angle">Angled Curb</option><option value="square">4-Point Arena</option><option value="route">3-Point Patrol</option><option value="wind">Disturbed Patrol</option>
<option value="track">Tracking</option><option value="jump">Jump &amp; Land</option><option value="push">Push Recovery</option>
</select><select aria-label="Trial" id="rep"></select><button id="next">Next →</button>
<label><input id="old" type="checkbox">Overlay Previous PPO</label></nav>
<section><article><canvas width="900" height="900" id="plot" aria-label="Simulation Trajectory Replay"></canvas>
<div class="row" style="margin-top:14px"><button id="play">Play</button><input id="time" type="range" step=".01" min="0" aria-label="Progress"><output id="now"></output></div>
<small>Up is +Y, right is +X. White grid spacing is 1 m; numbers indicate waypoint order; dots mark body position. Shading shows elevation and brown blocks are plateaus. Trajectories are sampled at 10 Hz; terminated robots stay at their final position.</small>
</article><aside><h2 id="title"></h2><p id="prompt"></p><div id="metrics"></div>
<small>Table shows full trial records. Tilt is the angle between body vertical and world vertical. Energy is positive mechanical work; cost of transport (CoT) is positive work divided by weight × distance (omitted for paths ≤ 0.25 m). Falls, wheelspin, and early termination skew these metrics.</small>
<h2 style="margin-top:24px">Passes for This Task on This Map</h2><div id="counts"></div>
<small>All three share identical goals and disturbances. Patrol navigation uses wheel speed and IMU heading for odometry, so commands adapt to each trajectory. Map coordinates are used only for rendering and scoring. Single-wheel and angled curb tests use dedicated flat narrow-block rigs; the other six use 2D arenas.</small>
</aside></section></main>
<script>
const [maps,db]=/*RAW*/;
const $=id=>document.getElementById(id), map=$('map'),task=$('task'),rep=$('rep'),time=$('time');
maps.forEach((m,i)=>map.add(new Option(m.name,i)));
const modes=['lqr','previous','ppo_pd'], labels=['LQR','Prev PPO','New PPO'], colors=['#f59541','#ca9aff','#21ebc1'], inks=['#a14c11','#8058a5','#00695f'];
let rows,bg,token=0,playing=false;
function stop(){playing=false;token++;$('play').textContent='Play'}
function load(){
 stop();
 const s=maps[+map.value], key=s.id+'_'+task.value+'_', j=+rep.value;
 const get=(a,b)=>db[key+a+'_'+b];
 rows=modes.map(m=>get(j,m));
 $('title').textContent=s.name.split(' · ')[0]+' / '+task.selectedOptions[0].text+' '+(j+1);
 const obstacle=['angle','single'].includes(task.value);
 const desc={single:(Number(rows[0].side)>0?'Left':'Right')+'-wheel curb, height '+rows[0].height_mm+' mm',angle:'Angled curb '+rows[0].angle_deg+'°, height '+rows[0].height_mm+' mm',square:'4 random arena waypoints, 40 s limit',wind:'3-point patrol with two opposite 9 N lateral pushes',route:'3 sequential waypoints, 25 s limit',
 track:'Fixed command sequence with turns, reverse, and pivot',push:rows[0].force_n+' N '+(j%2?'lateral':'longitudinal')+' push for 0.1 s',
 jump:'Drive command before jump: '+[0,.55,-.55,.8][j]+' m/s'};
 $('prompt').textContent=desc[task.value]+(obstacle?', speed '+rows[0].speed+' m/s':'');
 const fields=[['status','Outcome'],['elapsed_s','Time (s)',2],['path_m','Path (m)',2]];
 if(['route','wind','square'].includes(task.value))fields.push(['goals','Goals Reached',0]);
 if(obstacle)fields.push(['lateral_peak_m','Peak Lateral Dev (m)',3],['first_left_s','First L Contact (s)',3],['first_right_s','First R Contact (s)',3]);
 if(task.value==='jump')fields.push(['jump_mm','Peak Clearance (mm)',1],['flight_s','Flight Time (s)',3]);
 if(task.value==='push')fields.push(['recovery_s','Recovery Time (s)',3]);
 fields.push(['rms_tilt_deg','RMS Tilt (°)',2],['peak_tilt_deg','Peak Tilt (°)',2],['speed_rmse','Speed RMSE (m/s)',3],['yaw_rmse','Yaw RMSE (rad/s)',3],['work_j','Pos Work (J)',2],['cot','CoT',4]);
 $('metrics').innerHTML='<table><tr><th>Metric</th>'+labels.map((l,i)=>'<th style="color:'+inks[i]+'"><span class="key" style="border-color:'+colors[i]+'">'+l+'</span></th>').join('')+'</tr>'+
 fields.map(([k,l,d])=>'<tr><td>'+l+'</td>'+rows.map(r=>k==='status'?'<td class="'+(+r.passed?'hi':'lo')+'">'+r.status+'</td>':'<td>'+(r[k]===''?'—':Number(r[k]).toFixed(d))+'</td>').join('')+'</tr>').join('')+'</table>';
 $('counts').innerHTML=labels.map((l,i)=>'<b style="color:'+inks[i]+'">'+l+'　'+Array.from(rep.options).reduce((n,o)=>n+Number(get(o.value,modes[i]).passed),0)+'/'+rep.length+'</b>').join('　　 ');
 time.max=Math.max(...rows.map(r=>+r.elapsed_s));time.value=time.max;
 bg=new Image();bg.onload=paint;bg.src='data:image/png;base64,'+s.image;
}
function paint(){
 const c=$('plot').getContext('2d'),t=+time.value;
 $('now').textContent=t.toFixed(2)+' s';
 if(!bg.complete)return;
 const obs=['angle','single'].includes(task.value),scale=obs?260:100;
 const x=a=>(obs?115:450)+scale*a,y=b=>450-scale*b;
 if(obs){
   const r=rows[0],a=+r.angle_deg*Math.PI/180,half=(Number(r.side) ? .059 : 2.1);
   c.fillStyle='#5a7986';c.fillRect(0,0,900,900);c.lineWidth=1;c.strokeStyle='#9db6bb';
   for(let i=-3;i<=4;i++){c.beginPath();c.moveTo(x(i),0);c.lineTo(x(i),900);c.moveTo(0,y(i));c.lineTo(900,y(i));c.stroke()}
   c.save();c.translate(x(+r.distance),y(+r.side*.092));c.rotate(-a);c.fillStyle='#d89c56';c.fillRect(0,-half*scale,.386*scale,2*half*scale);c.restore();
   c.strokeStyle='#fafafc';c.lineWidth=2;c.setLineDash([10,8]);c.beginPath();
   for(let i of [-.5,.5]){c.moveTo(0,y(i));c.lineTo(900,y(i))}
   c.moveTo(x(+r.distance+1.1),0);c.lineTo(x(+r.distance+1.1),900);c.stroke();c.setLineDash([]);
   c.fillStyle='white';c.font='22px sans-serif';c.textAlign='left';c.fillText('Dashed lines mark lane boundaries & finish line',32,56)
 }else c.drawImage(bg,0,0,900,900);
 for(let i of [1,0,2]){
  if(i===1&&!$('old').checked)continue;
  const r=rows[i],pts=r.points.slice(0,Math.floor(t*10+.0001));
  if(t>=Number(r.elapsed_s)-.006)pts.push([+r.end_x,+r.end_y]);
  const [a,b]=pts.at(-1)||[0,0];
  c.lineJoin='round';c.beginPath();c.moveTo(x(0),y(0));
  pts.forEach(([a,b])=>c.lineTo(x(a),y(b)));
  c.setLineDash(i===1?[10,9]:[]);c.strokeStyle='#132d40';c.lineWidth=i===0?13:8;c.stroke();
  c.strokeStyle=colors[i];c.lineWidth=i===0?10:5;c.stroke();c.setLineDash([]);
  c.fillStyle=colors[i];c.beginPath();c.arc(x(a),y(b),11,0,Math.PI*2);c.fill();c.strokeStyle='#142d40';c.lineWidth=3;c.stroke();
 }
 if(['square','route','wind'].includes(task.value))rows[0].targets.forEach(([a,b],i)=>{
  c.beginPath();c.arc(x(a),y(b),20,0,Math.PI*2);c.fillStyle='#fff';c.fill();c.fillStyle='#123047';c.textAlign='center';c.font='bold 25px sans-serif';c.fillText(i+1,x(a),y(b)+9);
 });
}
function setup(){rep.replaceChildren();for(let j=0;j<(['jump','track'].includes(task.value)?4:['angle','single'].includes(task.value)?8:6);j++)rep.add(new Option('Trial '+(j+1),j));load()}
map.onchange=rep.onchange=load;task.onchange=setup;$('old').onchange=paint;time.oninput=()=>{stop();paint()};
$('next').onclick=()=>{rep.selectedIndex=(rep.selectedIndex+1)%rep.length;if(!rep.selectedIndex)map.selectedIndex=(map.selectedIndex+1)%maps.length;load()};
$('play').onclick=()=>{if(playing){stop();return}playing=true;$('play').textContent='Pause';if(+time.value>=Number(time.max)-.01)time.value=0;
 const id=++token,start=performance.now()-(+time.value)*1000;
 function frame(now){if(id!==token)return;time.value=(now-start)/1000;paint();if(now-start>=1000*time.max)stop();else requestAnimationFrame(frame)}
 requestAnimationFrame(frame)};
setup();
</script></html>"""

if __name__=='__main__':build()

