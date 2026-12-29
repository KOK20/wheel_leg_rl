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


static int countrows,stride,horizon,task;
static double rim;
static double* rows;

struct Env{
    mjData* d;
    mt19937 rng;
    int k;
    double h,edge,cmd;
    float last[14];
    double best;
    void observe(float* o){
        float temp[27];
        encode(d->sensordata,cmd,0,0,temp);
        copy_n(temp,14,o);copy_n(last,14,o+14);copy_n(temp,14,last);
    }
    void reset(float* o){
        auto row=rows+stride*uniform_int_distribution<int>(0,countrows-1)(rng);
        mj_resetData(model,d);
        h=row[0]*.001;edge=row[1];cmd=row[2];k=0;best=0;
        d->mocap_pos[0]=edge+2;d->mocap_pos[2]=h-.04;
        copy_n(row+3,13,d->qpos);copy_n(row+16,12,d->qvel);
        copy_n(row+28,6,d->ctrl);
        mj_forward(model,d);
        copy_n(row+34,12,d->qacc_warmstart);copy_n(row+46,28,d->sensordata);
        copy_n(row+74,14,last);
        if(task==4 && uniform_real_distribution<double>()(rng)<.62){
            double hip=uniform_real_distribution<double>(.16,1.6)(rng);
            d->qpos[7]=hip;d->qpos[10]=-hip;
            d->qpos[8]=-.416;d->qpos[11]=.416;
            d->qpos[3]=1;d->qpos[4]=d->qpos[5]=d->qpos[6]=0;
            fill_n(d->qvel,12,0.);fill_n(d->ctrl,6,0.);
            mj_forward(model,d);
            d->qpos[2]+=h+rad-d->xpos[3*L+2];
            mj_forward(model,d);
            float f[27];encode(d->sensordata,cmd,0,0,f);
            copy_n(f,14,last);
        }
        observe(o);
    }
    void step(const float* act,float* o,float* rew,float* done,float* logs){
        double amp=0;
        for(int j=0;j<6;j++){
            double val=tanh(act[j%3]);d->ctrl[j]=gear[j]*val;
            if(j%3==2){
                double speed=d->sensordata[16+j]*rad;
                if(speed*d->ctrl[j]>0)d->ctrl[j]*=clamp((rim-abs(speed))*.5,0.,1.);
            }
            amp+=sq(val);
        }
        for(int j=0;j<repeat;j++)mj_step(model,d);
        k++;
        auto l=d->xpos+3*L,r=d->xpos+3*R,m=d->xmat+9*B;
        double z=d->qpos[2],vz=d->qvel[2],vx=d->qvel[0],pitch=-m[6],ang=d->qvel[4];
        double dist=min(l[0],r[0])-edge,above=min(l[2],r[2])-rad;
        double leg=z-.5*(l[2]+r[2]),offset=(l[0]+r[0])*.5-d->qpos[0];
        double balance=exp(-sq(pitch/.23)-sq(offset/.061));
        bool fell=m[8]<.59||z<.069||leg<-.032||!isfinite(z);
        double rise=clamp(above/h,0.,1.);
        double lead=clamp((dist+.04)/.07,0.,1.);
        double progress=lead+.86*rise;
        double slide=clip(vx,1.5);
        double value=.2+1.*balance+.85*exp(-sq(pitch/.17))+.55*exp(-sq(ang*.17));
        value+=.45*rise+.6*lead+.42*slide+.50*exp(-sq((vx-cmd)/.38));
        value-=.024*amp+.13*min(4.,sq(ang/7.))+.18*min(2.,sq(vz));
        value+=6*max(0.,progress-best);best=max(best,progress);
        if(dist>0 && abs(above-h)<.004 && m[8]>.9)value+=1.1;
        if(dist>.035){
            value+=1.4*exp(-sq((vx-cmd)/.27))+1.2*exp(-sq(pitch/.112));
            value+=.6*exp(-sq((z-h-.13)/.034));
        }else{
            value-=.8*clamp((k-25.)/35.,0.,1.);
        }
        if(task==1){
            // Stand back up on the two tires after the belly has crossed the lip.
            double tuck=clamp((.50-d->qpos[8])/.85,0.,1.);
            double under=clamp((offset+.145)/.14,0.,1.);
            double height=clamp((z-h-.044)/.082,0.,1.);
            double touch=exp(-sq((above-h)/.016));
            double standing=touch*balance*height;
            value= .4*exp(-sq(pitch/.23))+.45*touch+1.65*under+1.1*height
                +1.2*balance+1.5*standing+1.35*standing*exp(-sq((vx-cmd)/.34))
                +.5*exp(-sq(ang/5))-.2*min(3.,sq(pitch/.32))-.08*min(3.,sq(vz));
            if(k<35)value+=1.4*tuck;
            if(dist<0)value-=1.4;
            if(k>22 && leg<.028)value-=.7;
        }
        if(task==2){
            // Low curbs: continue rolling. Discourage belly support.
            if(leg<.032 || m[8]<.72)fell=true;
            value+=1.7*exp(-sq(pitch/.16))+.85*balance-.5*min(2.,sq(pitch/.36));
            if(leg<.05)value-=1;
        }
        if(task==3 || task==4){
            double elevated=clamp((leg-.009)/.056,0.,1.);
            double wheel=exp(-sq(offset/.045));
            double stable=exp(-sq(pitch/.30)-sq(ang/7));
            double upright=exp(-sq(pitch/.18));
            value=3.3*elevated+2.*wheel+1.3*stable+.8*upright
                 +.75*exp(-sq((z-h-.116)/.036))+1.25*exp(-sq((vx-cmd)/.4))*wheel
                 -1.2*clamp((d->qpos[7]-.28)/1.35,0.,1.)-.12*min(4.,sq(vz))-.025*amp;
            if(k<24)value+=1.9*clip(vz,1);
            if(leg<.034)value-=1.6;
            if(leg<.02 && k>44)fell=true;
        }
        if(task==5){
            double upright=exp(-sq(pitch/.155));
            double standing=clamp((leg-.009)/.05,0.,1.);
            double wheel=exp(-sq(offset/.032));
            double tracking=exp(-sq((vx-cmd)/.36));
            double tilt=clamp((abs(pitch)-.16)/.32,0.,1.);
            double slip=abs(-rad*d->qvel[8]-vx);
            value=1.8*standing+1.6*wheel+1.65*upright+1.0*exp(-sq(ang/4))
                 +.9*wheel*tracking-3.4*tilt-.03*amp-.50*min(slip/11.,2.)
                 -.22*min(3.,sq(vz));
            if(k<26)value+=.80*clip(vz,1.);
            if(k>35 && leg<.027)value-=4.0;
            if(k>55 && leg<.026)fell=true;
        }
        if(task==6){
            if(leg<.034 || m[8]<.74)fell=true;
            double tilt=clamp((abs(pitch)-.125)/.38,0.,1.);
            value+=1.55*exp(-sq(pitch/.135))+1.7*balance-1.8*tilt;
            value+=1.8*clamp((dist+.04)/.07,0.,1.);
            value-=.35*min(abs(-rad*d->qvel[8]-vx)/10.,2.);
            if(leg<.052)value-=1.5;
        }
        if(task==7||task==8){
            // Keep rolling with the wheels close to the hip axis, even at high impact speed.
            double under=exp(-sq(offset/.039));
            double touch=exp(-sq((above-h)/.012));
            double level=exp(-sq(pitch/.19));
            double speed=exp(-sq((vx-cmd)/.46));
            value=2.2*under+1.4*level+1.5*lead+1.7*rise+1.3*touch
                +1.*under*touch+1.4*under*speed+.8*exp(-sq(ang/5.))
                -.020*amp-.25*min(3.,sq(vz))-.55*min(3.,sq(pitch/.28))
                -1.6*clamp((-offset-.036)/.048,0.,1.);
            if(leg<.045)value-=1.5;
            if(task==8){
                value+=2.*exp(-sq(pitch/.165))+1.0*exp(-sq(ang/4.));
                value-=3.7*clamp((abs(pitch)-.17)/.42,0.,1.);
            }
            if(leg<.027||m[8]<.75)fell=true;
        }
        if(fell)value-=20;
        *done=fell||k>=horizon;
        *rew=.10*value;
        logs[0]=(*done && !fell && dist>.064 && m[8]>.91 && abs(above-h)<.004 && leg>.05 && abs(offset)<.05);
        logs[1]=fell;logs[2]=abs(pitch);logs[3]=dist;logs[4]=*done?k:0;
        if(*done)reset(o);else observe(o);
    }
};
static vector<Env> pool;
extern "C" int init(const char* path,int size,int seed,int threads,int substeps,float* o,
                    double* data,int nc,int st,int length,int mode,double rim_limit){
    char err[1024];model=mj_loadXML(path,nullptr,err,sizeof(err));
    if(!model){fprintf(stderr,"%s\n",err);return 1;}
    if(model->nsensordata!=28||model->nu!=6||model->nmocap!=1||nc==0||st<101)return 2;
    n=size;workers=threads;repeat=substeps;rows=data;countrows=nc;stride=st;horizon=length;task=mode;rim=rim_limit;
    model->opt.timestep=dt/repeat;
    L=mj_name2id(model,mjOBJ_BODY,"left_wheel");R=mj_name2id(model,mjOBJ_BODY,"right_wheel");
    B=mj_name2id(model,mjOBJ_BODY,"trunk");
    if(min({B,L,R})<0)return 3;
    pool.resize(n);
    #pragma omp parallel for num_threads(workers) schedule(static)
    for(int i=0;i<n;i++){
        pool[i].rng.seed(seed+i);pool[i].d=mj_makeData(model);pool[i].reset(o+28*i);
    }
    return 0;
}
extern "C" void advance(float* act,float* obs,float* rew,float* done,float* log){
    #pragma omp parallel for num_threads(workers) schedule(static)
    for(int i=0;i<n;i++)pool[i].step(act+3*i,obs+28*i,rew+i,done+i,log+5*i);
}
extern "C" void close_env(){
    for(auto &e:pool)mj_deleteData(e.d);
    pool.clear();mj_deleteModel(model);
}
