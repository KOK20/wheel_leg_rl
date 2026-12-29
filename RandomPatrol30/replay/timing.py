from rec import *
def data(n):
    i,j=cases[n-1]
    traces=[np.load(getpath(i,j,m),allow_pickle=True) for m in modes]
    assert np.array_equal(traces[0]['keys'],traces[1]['keys']) and traces[0]['start']==traces[1]['start']
    ys=[v['log'] for v in traces]
    def zero(v):
        if n in (1,2,5):return json.loads(v['hits'].item())['8' if n==5 else '14']
        if n in (3,4):return v['log'][v['log'][:,14]>0,0][0]
        return float(v['stop'])
    z=[zero(v) for v in traces]
    return ys,z

# Elapsed time is referenced to the event in each run.
plans=[
('Body hits block after left wheel contact','Left wheel first contacts block',[-.2,0,.30,.60],['Approach','L-Wheel Hit','Body Hit','Brief Sway','Pitch Loss'],(164,-20,.807)),
('Rapid roll growth after brief recovery','Right wheel first contacts block',[-.18,0,.30,.40],['Approach','R-Wheel Hit','Brief Level','Diverge','Roll Loss'],(-15,-17,.774)),
('Sway back then tip over during turn','Nav switches to waypoint 2',[-.20,0,.40,.85],['Pre-Switch','Goal Switch','Body Roll','Brief Sway','Second Roll'],(265,-17,.735)),
('Actual yaw direction reverses in turn','Nav switches to waypoint 2',[-.23,0,.21,.51],['Pre-Switch','Goal Switch','Heavy Roll','Yaw Reversal','Roll Loss'],(142,-16,.738)),
('Pitch oscillation grows near waypoint 3','Right wheel first contacts block',[-.17,0,.20,.60],['Approach','R-Wheel Hit','Body Hit','Near Goal','Pitch Loss'],(222,-16,.799)),
('Body rolls while both wheels stay loaded','Nav issues stop command',[-.25,0,.45,.85],['Near End','Stop Cmd','Tilt Grows','Sustained Roll','Stop Check'],(186,-16,.659))]
def spec(n):
    i,j=cases[n-1]
    y,z=data(n)
    title,zero,marks,labels,view=plans[n-1]
    end=round(y[0][-1,0]-z[0],8)
    start=marks[0]-.14
    times=marks+[end]
    return dict(n=n,i=i,j=j,name=sites[i-1]['name'],title=title,zero=zero,z=z,ys=y,start=start,end=end,marks=times,labels=labels,view=view)
def at(x,t):
    return int(np.abs(x[:,0]-t).argmin())
def grid(s):
    return np.r_[np.arange(round(s['start'],4),s['end']-.000001,.01),s['end']]
def frame(n,h,k):
    return out/'render'/f'{n}_{h}_{k:05d}.jpg'
