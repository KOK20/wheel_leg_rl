// Vectorized training only. The controller boundary is encode(sensors, commands).
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <omp.h>
using namespace std;
static mjModel* model;
static int L,R,B,KL,KR,repeat,n,workers;
static int focus;
static bool recycle,ledge;
constexpr double dt=1./180,rad=.03555;
inline double sq(double x){return x*x;}
inline double clip(double x,double k=4){return clamp(x,-k,k);}
constexpr double gear[]={2,2,-.6,-2,-2,.6};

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

extern "C" void encode_one(const double* sensors,double v,double yaw,double jump,float* result){
    encode(sensors,v,yaw,jump,result);
}

struct Env{
    // Retain short approaches sampled by this PPO policy. Only for training resets.
    struct Snapshot {
        double q[13],dq[12],tau[6],speed;
    } starts[8];
    int count=0;
    bool stored=false;
    mt19937 rng;
    mjData* d;
    int k,timeout,jtime,kind,switch_at;
    double v,yaw,h,edge,startz,peak,cleared;
    float last[27];
    double u(double lo=0,double hi=1){return uniform_real_distribution<double>(lo,hi)(rng);}
    void obs(float* a,bool first){
        encode(d->sensordata,v,yaw,k>=jtime && k<jtime+18,a);
        copy_n(first?a:last,27,a+27);
        copy_n(a,27,last);
    }
    void reset(float* a,double stage){
        mj_resetData(model,d);
        stored=false;
        k=0; h=0; edge=10; kind=0; peak=0; cleared=0;
        jtime=10000;startz=.13555;
        timeout=int(u(380,570));
        switch_at=int(u(155,300));
        v=u(-1,1)*min(1.5,.12+stage*1.38);
        if(u()<.18)v=0;
        yaw=stage>.45 && u()<.3?u(-1,1)*min(2.,(stage-.45)*3.5):0;
        double r=u();
        if(focus==8){
            if(r<.66){
                kind=2; h=u(.025,min(.06,stage*.04));v=u(.65,1.53);yaw=0;
                edge=u(.15,.58);d->mocap_pos[0]=edge+2; d->mocap_pos[2]=h-.04;
                timeout=int(u(310,440));
            }else if(r<.81){
                kind=1; jtime=int(u(80,150)); yaw=0;timeout=jtime+165;
            }else{
                timeout=int(u(210,420));
                if(u()<.35)v=yaw=0;
            }
        }else if(focus==7){
            kind=3; v=u()<.32?0:u(-1.55,1.55);yaw=0;
            timeout=int(u(190,340));
        }else if(focus==5){
            kind=3; v=u()<.5 ? 0 : u(-.95,.95);
            yaw=u(-1.,1.)*min(5.,1.8+stage*2.);
            timeout=int(u(175,315));
        }else if(focus==1){
            kind=1; jtime=int(u(32,125)); yaw=0; timeout=jtime+int(u(105,140));
            v=u()<.36?0:u(-1.25,1.25);
        }else if(focus==3){
            double hi=clamp(stage*.04,.020,.061);
            kind=2; h=u(max(.015,hi*(recycle?.85:.72)),hi);v=u(.7,1.55);yaw=0;
            if(ledge && u()<.22)h=u(.023,.031);
            edge=u(.08,.23);
            if(recycle && count>0 && u()<.83){
                auto& rec=starts[int(u(0,min(count,8)))];
                copy_n(rec.q,13,d->qpos);copy_n(rec.dq,12,d->qvel);copy_n(rec.tau,6,d->ctrl);
                v=rec.speed;
                d->qpos[0]=0;d->qpos[1]=0;
                edge=u(.077,.135);
                stored=true;
            }else if(!recycle && u()<.76){
                double speed=v*u(.82,1.06);
                d->qvel[0]=speed;d->qvel[8]=-speed/rad;d->qvel[11]=speed/rad;
            }else edge=u(.15,.61);
            timeout=stored?int(u(110,173)):int(u(170,290));
            if(ledge)timeout+=55;
            d->mocap_pos[0]=edge+2;d->mocap_pos[2]=h-.04;
        }else if(focus==2 && r<.64){
            double hi=clamp(stage*.04,.016,.061);
            kind=2; h=u(max(.012,hi*.52),hi);edge=u(.15,.62);v=u(.65,1.52); yaw=0;
            if(u()<.16){
                edge=u(.09,.31);
                double speed=v*u(.72,1.1);
                d->qvel[0]=speed;d->qvel[8]=-speed/rad;d->qvel[11]=speed/rad;
            }
            timeout=int(u(270,395));
            d->mocap_pos[0]=edge+2; d->mocap_pos[2]=h-.04;
        }else if(stage>.62 && r<.25 && focus!=2){
            kind=1; jtime=int(u(40,115)); yaw=0;
            timeout=jtime+int(u(140,255));
            if(u()<.45)v=0;
        }else if(stage>.75 && r<.70 && focus!=2){
            kind=2; h=u(.009,min(.06,.014+.05*(stage-.75)));
            edge=u(.12,.68); v=u(.55,1.45); yaw=0;
            d->mocap_pos[0]=edge+2; d->mocap_pos[2]=h-.04;
        }
        double p=u(-.014,.014);
        if(!stored){
            d->qpos[3]=cos(p/2);d->qpos[5]=sin(p/2);
            d->qvel[4]=u(-.12,.12);
        }
        mj_forward(model,d); obs(a,true);
    }
    void step(const float* act,float* a,float* rew,float* done,float* log,double stage){
        double effort=0,delta=0;
        for(int j=0;j<6;j++){
            double raw=act[j%3]+(j<3?1:-1)*act[3+j%3], t=tanh(raw);
            delta+=sq(t-d->ctrl[j]/gear[j]); effort+=sq(t);d->ctrl[j]=gear[j]*t;
        }
        for(int j=0;j<repeat;j++) mj_step(model,d);
        k++;
        auto m=d->xmat+9*B;
        auto l=d->xpos+3*L, r=d->xpos+3*R;
        double wx=(l[0]+r[0])*.5, bottom=min(l[2],r[2])-rad;
        double z=d->qpos[2], pitch=-m[6],roll=m[7],vx=m[0]*d->qvel[0]+m[3]*d->qvel[1];
        double wz=d->qvel[5],vZ=d->qvel[2],ang=d->qvel[4];
        double progress=clamp((wx-edge+.04)/.09,0.,1.);
        if(recycle && !stored && kind==2 && edge-wx<.092 && edge-wx>.065 && vx>.41 && abs(pitch)<.32){
            auto& rec=starts[count++%8];
            copy_n(d->qpos,13,rec.q);copy_n(d->qvel,12,rec.dq);copy_n(d->ctrl,6,rec.tau);
            rec.speed=v;stored=true;
        }
        double elev=z-h*progress;
        bool failed=m[8]<.56 || (ledge ? (z<.069 || elev<.036) : elev<.069) || !isfinite(z);
        bool jump=k>jtime && k<=jtime+85;
        double ev=vx-v, ew=wz-yaw;
        double t=sq(pitch)+2*sq(roll);
        double value=.35+.65*exp(-14*t)+1.05*exp(-sq((elev-.132)/.029))
                     +.35*exp(-sq(ang*.24))+.3*exp(-sq(ew*.8))
                     +1.5*exp(-sq(ev/.38))-.40*min(3.,abs(ev))-.08*min(3.,abs(ew))
                     -.05*effort-.18*delta-.09*min(4.,sq(ang/6))-.10*min(5.,sq(vZ));
        if(!jump && kind!=2){
            double knee=min(d->xpos[3*KL+2],d->xpos[3*KR+2]);
            value-=1.5*clamp((.046-knee)/.032,0.,1.)+1.0*clamp((.108-z)/.020,0.,1.);
            if(k>24 && knee<.014) failed=true;
        }
        if(jump){
            if(k==jtime+1)startz=z;
            double height=clamp(min(z-startz,bottom),0.,.13);
            if(k<=jtime+20)value+=5.*clip(vZ,1.5)+2.*clip((z-startz)*22,1);
            if(k<=jtime+55)value+=75*height+32*clamp(z-startz,0.,.10);
            value+=240*max(0.,height-peak);
            peak=max(peak,height);
        }
        if(focus==1){
            value=.1-.45*min(2.,sq(pitch*3))-.15*min(2.,sq(ang*.15));
            if(k>jtime && k<=jtime+21)value+=3*clip(vZ,1.5);
            if(k>jtime && k<=jtime+60){
                value+=34*clamp(z-startz,-.06,.12)+45*clamp(min(z-startz,bottom),0.,.12);
            }
            if(k>jtime+65)value-=.35*min(abs(ev),2.);
        }
        if(focus==7){
            value=1.+2.2*exp(-sq(ev/(v==0?.058:.11)))-.85*min(2.,abs(ev))-.1*sq(wz)-.8*t;
        }else if(focus==5){
            value=1+1.2*exp(-sq(ev/.25))+2.4*exp(-sq(ew/.38))
                  -.45*min(5.,abs(ew))-.12*min(3.,abs(ev))-.65*t-.04*effort-.08*delta;
        }
        if(focus==2){
            value+=1.35*exp(-sq(ev/.22))-.45*min(2.,abs(ev));
            if(!kind)value+=.7*exp(-sq(pitch/.13));
        }
        if(focus==8 && kind!=2){
            value+=2.*exp(-sq(ev/(v==0?.08:.19)))-1.5*min(1.,abs(ev));
        }
        if(kind==2 && (focus==2 || focus==3 || focus==8)){
            double rear=min(l[0],r[0]),dist=rear-edge;
            double balance=exp(-sq((wx-d->qpos[0])/.055)-4*t);
            double above=exp(-sq((bottom-h)/.027));
            bool supported=dist>.025 && abs(bottom-h)<.004 && abs(max(l[2],r[2])-rad-h)<.004;
            if(dist>-.065 && dist<.05){
                value=-.65+1.4*balance+1.7*above+2.0*progress+1.0*clip(vx,1.)-.22*min(abs(ang)*.16,1.);
            }
            if(dist>.015){
                value+=1.4*balance*above-2.*(1-balance);
                if(supported && m[8]>.90 && !cleared){value+=18;cleared=1;}
            }
            if(!ledge && (z<max(l[2],r[2])-.008 || m[8]<.62))failed=true;
            if(recycle && dist>-.070 && dist<.015){
                value+=1.8*clamp(bottom/h,0.,1.)+1.8*exp(-sq((z-bottom-rad)/.07))
                       -1.4*min(2.,sq(pitch/.55))-.4*min(2.,sq(ang/9));
            }
            if(ledge && !cleared && d->qpos[0]>edge-.01){
                // Tolerate temporary chassis support while still scoring only wheel recovery.
                double under=z-(l[2]+r[2])*.5;
                double span=clamp((rear-edge+.105)/.14,0.,1.);
                value=.55+.55*clip(vx,1.)+.95*above+1.3*span+.9*balance
                     -1.6*clamp(-under/.085,0.,1.)-1.2*min(1.,t*3);
                if(rear<edge-.068 && under<.023)value-=.5;
            }
            if(failed)value-=14;
        }else if(kind==2){
            if(wx>edge-.10 && wx<edge+.08) value+=1.6*clip(vx,1.4)+.55*clamp(bottom/h,0.,1.);
            if(min(l[0],r[0])>edge+.06 && bottom>h-.004 && !cleared){value+=12;cleared=1;}
        }
        *rew=float(.1*(value-(failed?7:0)));
        *done=failed || k>=timeout;
        log[0]=abs(ev);log[1]=abs(pitch);log[2]=elev;log[3]=abs(ew);
        log[4]=failed;log[5]=*done?k:0;log[6]=kind;log[7]=peak;log[8]=cleared;
        if(kind==0 && k==switch_at && u()<.7){
            v=u()<.35?0:u(-1,1)*min(1.5,.12+stage*1.38);
        }
        if(*done)reset(a,stage);else obs(a,false);
    }
};
static vector<Env> pool;

extern "C" int init(const char* path,int size,int seed,int threads,int substeps,float* o,double stage,int task){
    char err[1024]; model=mj_loadXML(path,nullptr,err,sizeof(err));
    if(!model){fprintf(stderr,"%s\n",err);return 1;}
    if(model->nsensordata!=28||model->nu!=6 || model->nmocap!=1)return 2;
    n=size; workers=threads; repeat=substeps; focus=task; ledge=task==6; recycle=task==4||ledge;
    if(recycle)focus=3;
    if(task==9||task==10)focus=8;
    if(task==11)focus=1;
    model->opt.timestep=dt/repeat;
    L=mj_name2id(model,mjOBJ_BODY,"left_wheel");R=mj_name2id(model,mjOBJ_BODY,"right_wheel");
    B=mj_name2id(model,mjOBJ_BODY,"trunk");
    KL=mj_name2id(model,mjOBJ_BODY,"left_lower");KR=mj_name2id(model,mjOBJ_BODY,"right_lower");
    if(min({B,L,R,KL,KR})<0)return 3;
    pool.resize(n);
    #pragma omp parallel for num_threads(workers) schedule(static)
    for(int i=0;i<n;i++){
        pool[i].rng.seed(seed+i);pool[i].d=mj_makeData(model);pool[i].reset(o+54*i,stage);
    }
    return 0;
}
extern "C" void advance(float* act,float* obs,float* rew,float* done,float* log,double stage){
    #pragma omp parallel for num_threads(workers) schedule(static)
    for(int i=0;i<n;i++)pool[i].step(act+6*i,obs+54*i,rew+i,done+i,log+9*i,stage);
}
extern "C" void close_env(){
    for(auto &e:pool)mj_deleteData(e.d);
    pool.clear();mj_deleteModel(model);
}
