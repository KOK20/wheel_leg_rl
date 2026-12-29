"""Produce a self-contained comparison of all matched trials, with no web dependencies."""
import csv,json
from stable_policy import STUDY

def build():
    with (STUDY/'all_runs.csv').open(encoding='utf-8-sig') as f:
        data=list(csv.DictReader(f))
    with (STUDY/'all_jumps.csv').open(encoding='utf-8-sig') as f:
        extended=list(csv.DictReader(f))
    original={a['seed'] for a in data}
    data.extend(a for a in extended if a['seed'] not in original)
    rows=[]
    for i in range(0,len(data),3):
        group=data[i:i+3]
        assert [r['controller'] for r in group]==['lqr','reward','stable']
        a=group[0]
        rows.append([a['task'] if a['seed'] in original else 'extra',a['family'],a['seed'],int(a['rep']),int(a['height_mm']or 0),
                     float(a['angle_deg']or 0),float(a['speed']or 0),
                     *[[int(r['passed']),int(r['reason']=='fall'),float(r['rms_tilt_deg']),r['status']] for r in group]])
    assert len(rows)==2160
    html="""<!doctype html>
<html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SeriesLegRobot · PPO Landing &amp; Stability</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f6;color:#142b3f;font:15px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1140px;margin:auto;padding:36px 20px}h1{font-size:clamp(22px,4vw,34px);line-height:1.25;margin:12px 0}h2{font-size:19px;margin:0 0 12px}
p{color:#486175;margin:8px 0}small{color:#0a7169;letter-spacing:1.5px;font-weight:700}
section,header{padding:22px 26px;background:#fff;margin:15px 0;border:1px solid #dfe8eb;border-radius:13px;overflow:auto}
header{border-top:4px solid #08796d}button,select{font:inherit;border-radius:6px;border:1px solid #bbccd3;padding:6px 11px;color:inherit;background:white;cursor:pointer}
#tabs{display:flex;gap:7px;flex-wrap:wrap;margin:20px 0 16px}button[aria-pressed=true]{background:#075f5d;border-color:#075f5d;color:#fff}
table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap}th,td{border-bottom:1px solid #e6edef;padding:11px 10px}th{font-size:13px;color:#486175;background:#f8fafb}td:first-child,th:first-child{text-align:left}tr:last-child td{border:0}.meters{min-width:165px;width:33%}.rail{width:100%;height:8px;border-radius:5px;background:#edf2f4;overflow:hidden}.rail i{display:block;height:100%}.pos{color:#076c5b}.bad{color:#aa4632}.muted{color:#667b8b}
#data{max-height:420px;overflow:auto}#data thead{position:sticky;top:0}#data td{padding:6px 10px;font-size:13px}
a{color:#096a64}.notes{border-left:3px solid #d6973c;padding:3px 14px;background:#fffaf2}summary{cursor:pointer}
@media(max-width:600px){main{padding:12px 8px}section,header{padding:16px}}
</style>
<main>
<small>MUJOCO / SeriesLegRobot / Independent Validation</small>
<h1>Jump Landing &amp; Curb Stability Comparison</h1>
<p>40 full-suite terrains and 60 jump-only terrains (6,480 runs total). Overall metrics use the 40 full-suite maps; all jumps are summarized separately.</p>
<header><h2>By Task</h2><div id="tabs"></div>
<label>Terrain <select id="family"><option value="">All Terrains</option></select></label>
<p id="count"></p><div style="overflow:auto"><table><thead><tr><th>Controller</th><th>Passed</th><th class="meters">Pass Rate</th><th>Falls</th><th>Mean RMS Tilt</th></tr></thead><tbody id="results"></tbody></table></div>
<p id="change" class="notes"></p></header>
<section><h2>Trial-by-Trial</h2>
<label>Filter <select id="mode"><option value="all">All</option><option value="gain">New Gains</option><option value="loss">Regressions</option><option value="fall">New Falls</option><option value="fail">New Failures</option></select></label>
<p id="nshown"></p>
<div id="data"><table><thead><tr><th>Task</th><th>Seed</th><th>Trial</th><th>H / mm</th><th>Angle</th><th>Speed / m/s</th><th>LQR</th><th>Prev PPO</th><th>New PPO</th></tr></thead><tbody id="rows"></tbody></table></div></section>
<section><h2>Notes</h2>
<p>Specialized tests run on dedicated short rigs; terrain group only matches random seeds. Angled curbs span 12°–43°; single-wheel tests block one side only. The robot must contact the curb, cross the finish line 1.10 m past the leading edge on both wheels, and hold tilt < 10° for at least 0.30 s. Tilt ≥ 60° counts as a fall.</p>
<p>Jump requires ≥ 55 ms continuous flight, ≥ 60 mm peak clearance, and 0.30 s final stabilization. Push recovery and disturbed patrol evaluate stationary and moving pushes respectively. Body tilt RMS is computed per run and averaged across selected trials. Gains and regressions are relative to the previous PPO.</p>
<p><a href="all_runs.csv">Full Tasks CSV</a> &nbsp; <a href="all_jumps.csv">All Jumps CSV</a> &nbsp; <a href="summary.json">Paired Stats JSON</a> &nbsp; <a href="selection.json">Selection Log</a></p></section>
</main>
<script>
const db=__ROWS__,names={route:'3-Point Patrol',wind:'Disturbed Patrol',track:'Tracking',push:'Push Recovery',square:'4-Point Arena',angle:'Angled Curb',single:'Single-Wheel Curb',jump:'Jump & Land',extra:'Extra Jump'};
const $=id=>document.getElementById(id),families={scree:'Gravel Trench',ridge:'Cross Ridges',paving:'Split Paving',islands:'Staggered Plateaus',basin:'Composite Hills'};
const tasks={all:'Overall',alljump:'All Jumps (400)',angle:names.angle,ah:'Angled 30–60 mm',a35:'Angled 35–60 mm',single:names.single,sh:'Single 30–60 mm',jump:names.jump,...names};
let current='all';
for(const [k,v] of Object.entries(families))$('family').add(new Option(v,k));
for(const [k,v] of Object.entries(tasks)){let b=document.createElement('button');b.textContent=v;b.dataset.key=k;b.onclick=()=>{current=k;render()};$('tabs').appendChild(b)}
function match(r){if($('family').value&&$('family').value!==r[1])return false;
return (current==='all'&&r[0]!=='extra')||(current==='alljump'&&['jump','extra'].includes(r[0]))||r[0]===current||((current==='ah'||current==='a35')&&r[0]==='angle'&&r[4]>=(current==='ah'?30:35))||current==='sh'&&r[0]==='single'&&r[4]>=30}
function render(){
 for(const b of $('tabs').children)b.setAttribute('aria-pressed',String(b.dataset.key===current));
 const data=db.filter(match),N=data.length;
 $('count').textContent=N+' tests per controller';
 const sum=(i,j)=>data.reduce((v,r)=>v+r[i][j],0);
 $('results').innerHTML=['Legacy LQR','Prev PPO + PD','New PPO + PD'].map((n,j)=>{
 const i=j+7,rate=100*sum(i,0)/N,c=['#60758d','#c48437','#087e72'][j];
 return '<tr><td><b style="color:'+c+'">'+n+'</b></td><td>'+sum(i,0)+' / '+N+'</td><td>'+rate.toFixed(2)+'%<div class="rail"><i style="width:'+rate+'%;background:'+c+'"></i></div></td><td>'+sum(i,1)+'</td><td>'+(sum(i,2)/N).toFixed(2)+'°</td></tr>'}).join('');
 const diff=(x,d)=>x>0?'+'+x.toFixed(d):x<0?'-'+(-x).toFixed(d):'0';
 let a=(sum(9,0)-sum(8,0))*100/N,b=sum(9,1)-sum(8,1);
 $('change').textContent='vs prev: pass rate '+diff(a,2)+' pp, falls '+diff(b,0)+'.';
 const filtered=data.filter(r=>({all:true,gain:r[9][0]>r[8][0],loss:r[9][0]<r[8][0],fall:r[9][1],fail:!r[9][0]})[$('mode').value]);
 $('nshown').textContent=filtered.length+' paired records';
 const cell=x=>'<td class="'+(x[0]?'pos':x[1]?'bad':'muted')+'">'+x[3]+'</td>';
 $('rows').innerHTML=filtered.map(r=>'<tr><td>'+names[r[0]]+'</td><td>'+r[2]+'</td><td>'+(r[3]+1)+'</td><td>'+(r[4]||'–')+'</td><td>'+(r[5]?r[5].toFixed(1)+'°':'–')+'</td><td>'+(r[6]?r[6].toFixed(2):'–')+'</td>'+r.slice(7).map(cell).join('')+'</tr>').join('');
 $('data').scrollTop=0;
}
$('mode').onchange=$('family').onchange=render;render();
</script></html>"""
    stats=json.loads((STUDY/'summary.json').read_text(encoding='utf8'))
    a,b=stats['jump100']['reward'],stats['jump100']['stable']
    w=stats['paired_landing']
    block=f"""<section><h2>Landing Observations · 100 Maps</h2>
    <p>Stabilization is counted when both wheels carry load, tilt < 10°, and yaw rate < 1.25 rad/s continuously for 0.20 s after first touchdown. Landing RMS uses the {w['n']} pairs with full windows in both versions.</p>
    <table><tr><th>Metric</th><th>Prev PPO + PD</th><th>New PPO + PD</th></tr>
    <tr><td>Passed</td><td>{a['passed']} / 400</td><td>{b['passed']} / 400</td></tr>
    <tr><td>Falls</td><td>{a['falls']}</td><td>{b['falls']}</td></tr>
    <tr><td>Tilt RMS within 0.6 s post-landing</td><td>{w['land_rms_reward']:.2f}°</td><td>{w['land_rms_stable']:.2f}°</td></tr>
    <tr><td>Stabilized within 0.5 s</td><td>{a['within_0_5']}</td><td>{b['within_0_5']}</td></tr>
    <tr><td>Rebound ≥ 20 ms</td><td>{a['rebound_n']}</td><td>{b['rebound_n']}</td></tr></table></section>"""
    html=html.replace('<section><h2>Trial-by-Trial',block+'<section><h2>Trial-by-Trial')
    (STUDY/'Comparison.html').write_text(html.replace('__ROWS__',json.dumps(rows,ensure_ascii=False,separators=(',',':'))),encoding='utf8')

if __name__=='__main__':build()

