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
static int B,repeat,n,workers;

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



struct Env {
    mjModel *model=nullptr;
    mjData *d=nullptr;
    mjData *cache[3]={};
    mt19937 rng;
    int k, change, stop, end, pulse, map;
    double v, cmd, rate, second, smoothed, old[3], fx, fy;
    float last[27];
    double uniform(double lo,double hi){return uniform_real_distribution<double>(lo,hi)(rng);}
    void observe(float* o){
        cmd=k<change ? rate : k<stop ? second : 0.;
        smoothed+=.041*(v-smoothed);
        const double offset=.067+.13*smoothed+.025*sq(min(0.,smoothed));
        const auto s=d->sensordata;
        float a[27];
        encode(s,v,cmd,0,a);
        a[2]=3*sin(asin(clip(a[2]/3.,1.))+offset);
        a[6]-=3*offset;
        a[4]=clip((s[0]*cos(offset)-s[2]*sin(offset))/65);
        a[5]=clip((s[0]*sin(offset)+s[2]*cos(offset)-9.80665)/65);
        const auto b=k==0?a:last;
        copy_n(a,14,o); copy_n(b,14,o+14);
        constexpr double gain[]={.38,4,2,.55,10,2,4,1,1,1,2,2,1};
        for(int j=0;j<13;j++){
            o[28+j]=a[14+j]*gain[j];
            o[41+j]=b[14+j]*gain[j];
            if(j==0||j==3){o[28+j]*=.1;o[41+j]*=.1;}
        }
        o[54]=clip((cmd-s[5])*.8,2.);
        o[55]=a[10]*s[5]*.5;
        o[56]=smoothed*s[5]*.5;
        o[57]=v*cmd*.5;
        copy_n(a,27,last);
    }


    void reset(float* o){
        model=worlds[stage*5+map];
        if(!cache[stage])cache[stage]=mj_makeData(model);
        d=cache[stage];mj_resetData(model,d);
        k=0;
        v=uniform(.38,1.08)*(uniform(0,1)<.18?-1:1);
        smoothed=uniform(0,1)<.36?0:v;
        fill_n(old,3,0.);
        double scope=min(2.20,1.76/abs(v));
        rate=uniform(-scope,scope);
        second=uniform(-scope,scope);
        change=int(uniform(54,161));stop=change+int(uniform(55,182));
        end=stop+int(uniform(48,115));
        pulse=int(uniform(45,stop));
        double wind=uniform(0,1)<.55?uniform(1.,5.+stage*2.):0.;
        double tilt=uniform(-3.14,3.14);
        fx=cos(tilt)*wind;fy=sin(tilt)*wind;
        double angle=uniform(-3.14,3.14);
        double x=0,y=0;
        if(uniform(0,1)>.31){
            x=uniform(-2.4,2.4);y=uniform(-2.4,2.4);
        }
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
        d->qvel[5]=uniform(-.14,.14);
        mj_forward(model,d);
        observe(o);
    }

    void step(const float* act,float* o,float* rew,float* done,float* logs){
        double energy=0,slew=0,work=0;
        const double gain[]={.338,.33,.38};
        bool push=k>=pulse && k<pulse+12;
        d->xfrc_applied[6*B]=push?fx:0.;
        d->xfrc_applied[6*B+1]=push?fy:0.;
        const auto enc=d->sensordata;
        double q[6],dq[6]={};
        for(int j=0;j<3;j++){
            double u=tanh(act[j]),base=tanh(act[j+3]);
            for(int side : {1,-1}){
                int i=j+(side==1?0:3);
                double a=side*clip(base+side*gain[j]*u,1.);
                if(j==2){
                    q[i]=enc[10+i];
                    dq[i]=clip(enc[16+i]-75.*a,480.);
                }else{
                    const auto range=model->jnt_range+2*model->actuator_trnid[2*i];
                    q[i]=clamp(enc[10+i]+.205*a,range[0],range[1]);
                }
            }
            energy+=sq(u);slew+=sq(u-old[j]);old[j]=u;
        }
        for(int t=0;t<repeat;t++){
            for(int i=0;i<6;i++){
                bool wheel=i%3==2;
                double error=q[i]+dq[i]*t*model->opt.timestep-enc[10+i];
                double effort=(wheel?.015:10.)*error+(wheel?.008:.03)*(dq[i]-enc[16+i]);
                const auto limit=model->actuator_ctrlrange+2*i;
                d->ctrl[i]=clamp(effort,limit[0],limit[1]);
            }
            mj_step(model,d);
            for(int i=0;i<6;i++)work+=abs(d->actuator_velocity[i]*d->actuator_force[i])*model->opt.timestep;
        }
        k++;
        auto m=d->xmat+9*B;
        auto s=d->sensordata;
        double pitch=-m[6],roll=m[7],wx=s[3],yaw=s[5];
        double vx=d->qvel[0]*m[0]+d->qvel[1]*m[3];

        const double err=yaw-cmd;
        bool fell=m[8]<.70 || abs(roll)>.53 || !isfinite(vx);
        double cost=1.1*(1.-exp(-sq(err/.27)))+.60*min(6.,abs(err));
        cost+=.62*min(7.,sq(roll/.042))+.18*min(4.,sq(wx/1.9));
        cost+=.28*min(7.,sq(pitch/.10))+.34*min(6.,sq((vx-v)/.42));
        // Penalize angular momentum toward overturn before tilt gets large.
        cost+=.45*min(6.,sq((roll+.055*wx)/.079))+.42*min(6.,sq((pitch+.065*s[4])/.136));
        cost+=.24*min(7.,sq(s[4]/2.))+.33*min(7.,sq((1.-m[8])/.033));
        cost+=.27*min(6.,sq((s[10]+s[13])/.16))+.12*energy+.29*slew+min(work*3.5,1.5);
        // Reward tracking both commands simultaneously without tipping on a ridge.
        const double heading=exp(-sq(err/.48)-sq((vx-v)/.34));
        const double safe=exp(-sq((roll+.065*wx)/.092)-sq((pitch+.08*s[4])/.165));
        cost+=.67*min(6.,sq((vx-v)/.45))+.29*min(5.,sq((yaw-cmd)/.8));
        cost+=.25*min(4.,sq(d->qvel[2]/.36));
        cost-=2.5*heading*safe+.75*safe;
        if(cmd==0)cost+=min(3.,abs(err))*.93;
        *done=fell||k>=end||max(abs(d->qpos[0]),abs(d->qpos[1]))>4.26;
        *rew=.16*(4.8-cost-(fell?206.:0.));
        logs[0]=abs(err);logs[1]=fell;logs[2]=abs(roll);logs[3]=work;logs[4]=abs(pitch);
        if(*done)reset(o);else observe(o);
    }
};

static vector<Env> pool;
extern "C" void curriculum(int i){stage=i;}
extern "C" int init(const char* path,int size,int seed,int threads,float* o){
    n=size;workers=threads;repeat=10;stage=0;
    for(int j=0;j<15;j++){
        char err[1024],file[2048];
        snprintf(file,sizeof(file),"%s/%d.xml",path,j);
        auto model=mj_loadXML(file,nullptr,err,sizeof(err));
        if(!model){fprintf(stderr,"%s\n",err);return 1;}
        if(model->nsensordata!=28||model->nu!=6||abs(model->opt.timestep*10-dt)>1e-12)return 2;
        B=mj_name2id(model,mjOBJ_BODY,"trunk");
        if(B<0)return 3;
        worlds.push_back(model);
    }
    pool.resize(n);
    #pragma omp parallel for num_threads(workers) schedule(static)
    for(int i=0;i<n;i++){
        pool[i].map=i%5;pool[i].rng.seed(seed+i);pool[i].reset(o+58*i);
    }
    return 0;
}
extern "C" void advance(float* act,float* obs,float* rew,float* done,float* log){
    #pragma omp parallel for num_threads(workers) schedule(static)
    for(int i=0;i<n;i++)pool[i].step(act+6*i,obs+58*i,rew+i,done+i,log+5*i);
}
extern "C" void close_env(){
    for(auto &e:pool)for(auto d:e.cache)if(d)mj_deleteData(d);
    pool.clear();for(auto m:worlds)mj_deleteModel(m);
    worlds.clear();
}
