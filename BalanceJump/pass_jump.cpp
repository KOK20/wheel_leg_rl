// Vectorized training only. The controller boundary is encode(sensors, commands).
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <omp.h>
using namespace std;
static vector<mjModel*> worlds;
static int stage;
static int repeat,n,workers;

constexpr double dt=1./180,rad=.03555;
inline double sq(double x){return x*x;}
inline double clip(double x,double k=4){return clamp(x,-k,k);}
constexpr double neutral=-.044268;

void encode(const double* s,double v,double yaw,double jump,float* a){
    double w=s[6],x=s[7],y=s[8],z=s[9];
    a[0]=v; a[1]=jump; a[2]=6*(w*y-x*z); a[3]=s[4]/6;
    a[4]=clip(s[0]/65); a[5]=clip((s[2]-9.80665)/65);
    a[14]=yaw*.5; a[15]=6*(w*x+y*z); a[16]=s[3]/6; a[17]=s[5]/3;
    a[18]=clip(s[1]/65);
    constexpr int idx[]={10,11,16,17,18,22,23,24};
    constexpr double sc[]={3,2,.1,.1,-.03555,.5,.5,-1/.6};
    for(int j=0;j<8;j++){
        double l=sc[j]*s[idx[j]],r=-sc[j]*s[idx[j]+3];
        a[6+j]=clip((l+r)*.5); a[19+j]=clip((l-r)*.5);
    }
}




static int variant;
struct Env {
    mjModel *model;
    mjData *d,*cache[3]={};
    mt19937 rng;
    int B,wl,wr,k,end,map,pulse,start,steady,flight,stop_at,airtime,touch;
    double last_center,last_forward,highest,initial_cmd;
    double fx,fy,origin,angle,v,smoothed,old[6],edge,base_z,peak;
    float last[27],projected[14];
    double uniform(double lo,double hi){return uniform_real_distribution<double>(lo,hi)(rng);}
    void observe(float* o){
        if(k>=stop_at)v=neutral;
        smoothed+=.041*(v-smoothed);
        const double offset=.067+.13*smoothed+.025*sq(min(0.,smoothed));
        const auto s=d->sensordata;
        float a[27],f[14];
        encode(s,v,0,0,a);
        copy_n(a,14,f);
        f[2]=3*sin(asin(clip(a[2]/3.,1.))+offset);
        f[6]-=3*offset;
        f[4]=clip((s[0]*cos(offset)-s[2]*sin(offset))/65);
        f[5]=clip((s[0]*sin(offset)+s[2]*cos(offset)-9.80665)/65);
        const auto b=k==start?a:last;
        bool jump=k>=0 && k<121;
        bool raw=jump;
        copy_n(raw?a:f,14,o);copy_n(raw?b:(k==start?f:projected),14,o+14);
        constexpr double gain[]={.038,4,2,.055,10,2,4,1,1,1,2,2,1};
        for(int j=0;j<13;j++){
            o[28+j]=a[14+j]*gain[j];
            o[41+j]=b[14+j]*gain[j];
        }
        o[54]=clip(-s[5]*.8,2.);
        o[55]=a[10]*s[5]*.5;
        o[56]=smoothed*s[5]*.5;
        double heading=atan2(2*(s[6]*s[9]+s[7]*s[8]),1.-2*(sq(s[8])+sq(s[9])));
        if(k==0)origin=heading;
        o[57]=clip(6.*remainder(heading-origin,2*M_PI),2.);
        o[58]=k;
        copy_n(a,27,last);copy_n(f,14,projected);
    }

    void reset(float *o){
        model=worlds[stage*5+map];
        B=mj_name2id(model,mjOBJ_BODY,"trunk");
        wl=mj_name2id(model,mjOBJ_GEOM,"left_tire_collision");
        wr=mj_name2id(model,mjOBJ_GEOM,"right_tire_collision");
        if(!cache[stage])cache[stage]=mj_makeData(model);
        d=cache[stage];mj_resetData(model,d);
        fill_n(old,6,0.);
        peak=0; steady=flight=airtime=0;touch=-1;highest=0;last_center=last_forward=0.;
        v=uniform(0.,1.)<.36?-uniform(.45,.73):uniform(.53,.94);
        if(uniform(0,1)<.12)v=neutral;
        initial_cmd=v;
        stop_at=uniform(0.,1.)<.85?int(uniform(175,221)):400;
        start=k=-int(uniform(50,105));
        end=285;
        pulse=int(uniform(52,101));
        fy=uniform(-3.6,3.6)*(uniform(0,1)<.32);
        angle=uniform(-3.14,3.14);
        double x=0,y=0;
        if(uniform(0,1)>.23){
            x=uniform(-1.75,1.75);y=uniform(-1.75,1.75);
        }
        smoothed=v;
        origin=angle;
        d->qpos[3]=cos(.5*angle); d->qpos[6]=sin(.5*angle);
        d->qpos[0]=x;d->qpos[1]=y;
        mj_forward(model,d);
        mjtByte groups[6]={1,0,0,0,0,0};
        double height=-1.;
        for(int sign:{1,-1}){
            double origin[3]={x-.092*sign*sin(angle),y+.092*sign*cos(angle),1.};
            double down[3]={0,0,-1};
            int id;
            height=max(height,1.-mj_ray(model,d,origin,down,groups,1,-1,&id,nullptr));
        }
        d->qpos[2]+=(height+.0008);
        d->qvel[0]=smoothed*cos(angle);d->qvel[1]=smoothed*sin(angle);
        d->qvel[8]=-smoothed/rad;d->qvel[11]=smoothed/rad;

        d->qvel[5]=uniform(-.05,.05);
        base_z=d->qpos[2];
        mj_forward(model,d);observe(o);
    }
    void step(const float* act,float* o,float* rew,float* done,float* logs){
        double energy=0,slew=0,work=0;
        const double gain[]={.338,.33,.38};
        d->xfrc_applied[6*B+1]=(k>=pulse && k<pulse+9)?fy:0.;
        const auto s=d->sensordata;
        double q[6],dq[6]={};
        bool jump=k>=0 && k<121;
        for(int j=0;j<3;j++){
            double u=tanh(act[j]),base=act[3+j];
            double adapt=k>=0?act[6+j]:0.;
            for(int side : {1,-1}){
                int i=j+(side==1?0:3);
                double a=side*(clip(base+side*gain[j]*u,1.)+adapt);
                if(j==2){
                    q[i]=s[10+i];
                    double vel=s[16+i],dv=clip(-75.*a,115.);
                    if(jump && vel*dv>0.)dv*=clamp((6.-abs(vel)*rad)*.5,0.,1.);
                    dq[i]=clip(vel+dv,480.);
                }else{
                    const auto range=model->jnt_range+2*model->actuator_trnid[2*i];
                    q[i]=clamp(s[10+i]+clip((jump?.163:.205)*a,.32),range[0],range[1]);
                }
            }
            energy+=sq(u)+sq(adapt);slew+=sq(u-old[j])+sq(adapt-old[j+3]);old[j]=u;old[j+3]=adapt;
        }
        for(int t=0;t<repeat;t++){
            for(int i=0;i<6;i++){
                bool wheel=i%3==2;
                double error=q[i]+dq[i]*t*model->opt.timestep-s[10+i];
                double effort=(wheel?.015:jump?18.:10.)*error+(wheel||jump?.008:.03)*(dq[i]-s[16+i]);
                const auto limit=model->actuator_ctrlrange+2*i;
                d->ctrl[i]=clamp(effort,limit[0],limit[1]);
            }
            mj_step(model,d);
            for(int i=0;i<6;i++)work+=max(0.,d->actuator_velocity[i]*d->actuator_force[i])*model->opt.timestep;
        }
        k++;
        auto m=d->xmat+9*B;
        double pitch=-m[6],roll=m[7],wx=s[3],rate=s[5];
        double err=remainder(atan2(m[3],m[0])-origin,2*M_PI);
        double vx=d->qvel[0]*m[0]+d->qvel[1]*m[3];
        bool fell=m[8]<.65 || abs(roll)>.64 || !isfinite(vx);
        // Reward-only contact loads. Neither these forces nor the world coordinates
        // enter encode(), the actor, or the deployed policy.
        double load[2]={};
        for(int t=0;t<d->ncon;t++){
            const auto &ct=d->contact[t];
            int j=ct.geom[0]==wl||ct.geom[1]==wl?0:ct.geom[0]==wr||ct.geom[1]==wr?1:-1;
            if(j<0 || ct.efc_address<0)continue;
            double wrench[6]={};mj_contactForce(model,d,t,wrench);
            load[j]+=abs(ct.frame[2])*max(0.,wrench[0]);
        }
        const double both=clamp(min(load[0],load[1])/6.,0.,1.);
        const double side=abs(load[0]-load[1])/(load[0]+load[1]+12.);
        const double pitchrate=s[4],vy=d->qvel[1];
        const double leg=(s[10]-s[13])*.5+(s[11]-s[14])*.25;
        const double asym=abs((s[10]+s[13])*.5+(s[11]+s[14])*.25);
        const double diff=abs(vx-v);
        const double slip=(abs(-s[18]*rad-vx)+abs(s[21]*rad-vx))*.5;
        const double level=exp(-sq(roll/.126)-sq(pitch/.16));
        const double upright=level*exp(-sq(leg/.36)-sq(asym/.36));
        const double tracking=exp(-sq(diff/.63)-sq(rate/1.55));
        const bool balanced=both>1./6 && m[8]>.98481 &&
            (k>=stop_at ? abs(rate)<.35 && abs(vx)<.20 : abs(rate)<1.25 && diff<.55);
        steady=balanced?min(54,steady+1):0;
        double R=.25-.035*energy-.09*slew-.20*min(1.,work);
        if(k>=0){
            if(load[0]+load[1]<1.)flight++;else flight=0;
            airtime=max(airtime,flight);
            if(airtime>=10 && touch<0 && flight==0 && k>=55)touch=k;
            peak=max(peak,d->qpos[2]-base_z);
            // Keep the onset of the jump fixed. Shape the touchdown and the
            // subsequent braking transient, including instability after first contact.
            const double tilt=1.-clamp(m[8],-1.,1.);
            highest=max(highest,tilt);
            const double anticipation=sq((roll+.052*wx)/.095)+sq((pitch+.052*pitchrate)/.134);
            const double angular=sq(wx/2.)+sq(pitchrate/2.3)+.35*sq(rate/1.8);
            const double settle=exp(-anticipation-.22*angular);
            const double w=clamp((k-60.)/45.,0.,1.);
            const double after=touch>=0?clamp((k-touch)/18.,0.,1.):0.;
            const double elapsed=touch>=0?k-touch:0.;
            const bool late=k>stop_at+35;
            const double goal=late?0.:v;
            const double speedfit=exp(-sq((vx-goal)/(late?.24:.52))-.58*sq(rate/(late?.45:1.55)));
            R+=.72*level+.42*tracking-.29*min(5.,abs(err)/.25);
            if(k<78)R+=.43*clamp(peak/.105,0.,1.)+.20*clamp(airtime/20.,0.,1.);
            if(k>60){
                R+=1.6*settle-.42*min(6.,anticipation)-.35*min(5.,angular);
                R+=w*(1.6*speedfit+1.35*level+1.65*both*upright+.86*steady/54.
                   -.60*side-.34*min(4.,slip)-.27*min(6.,sq(tilt/.025)));
                if(touch>=0){
                    R+=after*(1.3*settle+.95*both-.9*min(4.,abs(d->qvel[2])/.4));
                    if(elapsed<35)R-=.5*min(4.,sq(max(0.,load[0]+load[1]-90.)/105.));
                    if(elapsed>=10 && flight>=4)R-=1.1;
                }
                // Reward continuous braking and a sustained two-wheel stop after landing.
                if(k>=stop_at){
                    const double rec=clamp((k-stop_at)/42.,0.,1.);
                    const double motion=sq(vx/.205)+sq(rate/.39);
                    R+=rec*(3.4*exp(-motion)*both+2.1*speedfit+2.*steady/54.
                      -.55*min(5.,motion)-.62*min(4.,sq(d->qvel[2]/.24)));
                }
                if(late)R+=1.4*speedfit+.95*both*settle;
                if(elapsed>25 && flight>3)R-=1.8;
                if(elapsed>10)R+=1.4*both*settle*level-.7*min(5.,sq((roll+.08*wx)/.14));
                if(variant==1)R+=.8*settle-.35*min(5.,sq(wx/1.8));
                if(variant==2)R+=.85*speedfit-.45*min(5.,sq(pitchrate/1.6))-.5*min(4.,sq(pitch/.118));
                if(variant==3)R+=.78*both*level-.46*min(6.,sq(tilt/.022))-.55*min(5.,sq((vx-goal)/.50));
            }
            if(k>=end){
                bool ok=airtime>=10 && peak>.06 && touch>=0 && steady>=48 && (!late || (abs(vx)<.23 && abs(rate)<.42));
                R+=(ok?113.:-56.)-min(36.,highest*147.);
            }
        }
        *done=fell||k>=end||max(abs(d->qpos[0]),abs(d->qpos[1]))>4.24;
        *rew=.085*(R-(fell?320.:0.));
        logs[0]=abs(err);logs[1]=fell;logs[2]=abs(roll);logs[3]=steady;logs[4]=abs(pitch);logs[5]=both;
        if(*done)reset(o);else observe(o);
    }
};
static vector<Env> pool;
extern "C" void curriculum(int i){stage=i;}
extern "C" int init(const char* path,int size,int seed,int threads,float* o,int task){
    variant=task;
    n=size;workers=threads;repeat=10;stage=0;
    for(int j=0;j<15;j++){
        char err[1024],file[2048];
        snprintf(file,sizeof(file),"%s/%d.xml",path,j);
        auto model=mj_loadXML(file,nullptr,err,sizeof(err));
        if(!model){fprintf(stderr,"%s\n",err);return 1;}
        if(model->nsensordata!=28||model->nu!=6||abs(model->opt.timestep*10-dt)>1e-12)return 2;
        if(mj_name2id(model,mjOBJ_BODY,"trunk")<0)return 3;
        for(const char *name:{"left_tire_collision","right_tire_collision"}){
            int id=mj_name2id(model,mjOBJ_GEOM,name);
            if(id<0 || !model->geom_contype[id])return 4;
        }
        worlds.push_back(model);
    }
    pool.resize(n);
    #pragma omp parallel for num_threads(workers) schedule(static)
    for(int i=0;i<n;i++){
        pool[i].map=i%5;pool[i].rng.seed(seed+i);pool[i].reset(o+59*i);
    }
    return 0;
}
extern "C" void advance(float* act,float* obs,float* rew,float* done,float* log){
    #pragma omp parallel for num_threads(workers) schedule(static)
    for(int i=0;i<n;i++)pool[i].step(act+9*i,obs+59*i,rew+i,done+i,log+6*i);
}
extern "C" void close_env(){
    for(auto &e:pool)for(auto d:e.cache)if(d)mj_deleteData(d);
    pool.clear();for(auto m:worlds)mj_deleteModel(m);
    worlds.clear();
}
