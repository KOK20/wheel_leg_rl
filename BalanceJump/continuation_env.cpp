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




static int edge_task,advanced;
static bool hard,finish;
struct Env {
    mjModel *model;
    mjData *d,*cache[3]={};
    mt19937 rng;
    int k,end,map,pulse,start;
    double fx,fy,origin,angle,v,smoothed,old[6],edge,base_z,peak;
    float last[27],projected[14];
    double uniform(double lo,double hi){return uniform_real_distribution<double>(lo,hi)(rng);}
    void observe(float* o){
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
        if(edge_task && k<0){
            double split=abs(a[23]-b[23]);
            bool strike=((a[4]<-.11 || b[10]-a[10]>.115) &&
                         (split>.005 || abs(a[16]-b[16])>.008)) || split>.18;
            if(strike)k=0;
        }
        bool jump=!edge_task && k>=0 && k<121;
        bool raw=jump || (edge_task==3 && k>=0 && k<(finish?166:158));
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
        if(!edge_task && k==0)origin=heading;
        o[57]=clip(6.*remainder(heading-origin,2*M_PI),2.);
        o[58]=k;
        copy_n(a,27,last);copy_n(f,14,projected);
    }

    void reset(float *o){
        model=worlds[stage*5+map];
        if(!cache[stage])cache[stage]=mj_makeData(model);
        d=cache[stage];mj_resetData(model,d);
        fill_n(old,6,0.);
        peak=0;
        v=uniform(.30,1.05)*(uniform(0,1)<.32?-1:1);
        if(uniform(0,1)<.23)v=neutral;
        start=k=-int(uniform(50,105));
        end=int(uniform(175,234));
        pulse=int(uniform(52,101));
        fy=uniform(-4.2,4.2)*(uniform(0,1)<.48);
        angle=uniform(-3.14,3.14);
        double x=0,y=0;
        if(uniform(0,1)>.23){
            x=uniform(-1.75,1.75);y=uniform(-1.75,1.75);
        }
        if(edge_task){
            start=k=-320;
            v=uniform(.55,1.04);
            angle=0;
            x=y=fy=0;
            end=140;
            edge=uniform(.23,.42);
            bool single=uniform(0,1)<.42;
            double a=uniform(-1.,1.)*(single?.19:(.38+stage*.19));
            double height=uniform(.009,.021+.011*stage);
            double shift=single?(uniform(0,1)<.5?-1:1)*(1.20+uniform(-.033,.035)):0;
            double length=2.;
            if(edge_task>=2){
                end=edge_task==3?270:212;
                single=map<(hard?4:2);
                height=edge_task==3?uniform(.029,.042+.009*stage):uniform(.012,.024+.005*stage);
                a=single?0.:uniform(-1.,1.)*(.44+stage*.16);
                shift=single?(uniform(0,1)<.5?-1:1)*.092:0.;
                length=.193;
                v=uniform(.58,1.);
                edge=uniform(.26,.52);
                if(hard){
                    v=uniform(.58,1.01);
                    height=uniform(.026,.040+.010*stage);
                    a=single?0.:uniform(-1.,1.)*(.43+stage*.16);
                    end=240;
                    if(finish){
                        shift=0.;
                        height=uniform(.030,.045+.0075*stage);
                        a=(uniform(0,1)<.5?-1:1)*uniform(.19,.42+.17*stage);
                        end=267;
                    }
                }
            }
            d->mocap_pos[0]=edge+length*cos(a)-shift*sin(a);
            d->mocap_pos[1]=length*sin(a)+shift*cos(a);
            d->mocap_pos[2]=height-.04;
            d->mocap_quat[0]=cos(.5*a);d->mocap_quat[3]=sin(.5*a);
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
        bool jump=!edge_task && k>=0 && k<121;
        bool hit=edge_task && k>=0 && k<(edge_task==3?(finish?166:158):edge_task==2?170:100);
        for(int j=0;j<3;j++){
            double u=tanh(act[j]),base=act[3+j];
            double adapt=hit?tanh(act[6+j]):0.;
            for(int side : {1,-1}){
                int i=j+(side==1?0:3);
                double a=side*(clip(base+side*gain[j]*u,1.)+(jump?act[6+j]:(edge_task==3?.39:.64)*adapt));
                if(j==2){
                    q[i]=s[10+i];
                    double vel=s[16+i],dv=clip(-75.*a,115.);
                    if((jump||hit) && vel*dv>0.)dv*=clamp(((jump?6.:5.5)-abs(vel)*rad)*.5,0.,1.);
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
        bool fell=m[8]<.69 || abs(roll)>.54 || !isfinite(vx);
        double cost=.95*min(6.,sq(roll/.045))+.22*min(5.,sq(wx/1.65));
        cost+=.62*min(7.,abs(rate)/.65)+.50*min(6.,abs(err)/.09);
        cost+=.28*min(7.,sq(pitch/.103))+.29*min(6.,sq((vx-v)/.44));
        cost+=.29*min(6.,sq((s[10]+s[13])/.16))+.11*energy+.18*slew+min(work*.96,1.3);
        cost+=.25*min(6.,abs((s[18]+s[21])*rad));
        if(edge_task && k>=0){
            double progress=d->qpos[0]-edge;
            cost+=1.75*min(4.,sq((vx-v)/.65))+.6*min(5.,sq(s[4]/3.5));
            cost+=min(3.,sq((s[21]-s[18])*rad*.5-v)*.32);
            cost-=1.3*clip(vx,1.4)+.85*clamp(progress/.11,0.,1.);
            if(edge_task>=2){
                double dy=abs(d->qpos[1]);
                cost+=.62*min(5.,abs(err)/.068)+.47*min(6.,dy/.07);
                if(edge_task==3 && k<130){
                    cost=.80*min(7.,sq(roll/.094))+.40*min(6.,abs(rate))+.9*min(6.,abs(err)/.15)
                        +.16*energy+.25*slew+.43*min(6.,dy/.06);
                }
                cost-=1.8*clamp(progress/.27,0.,1.)+1.75*clamp((progress-.30)/.15,0.,1.);
                if(k>90 && progress<.08)cost+=2.7;
            }
            if(k>=end)cost+=(progress>.17 && abs(pitch)<.22 && abs(roll)<.15)?-19.:17.;
        }
        if(!edge_task && k>81)cost+=.84*min(5.,sq((vx-v)/.48))+.69*min(6.,sq(pitch/.112));
        if(hard && k>=0){
            const double x=d->qpos[0]-edge;
            const double y=d->qpos[1];
            const double h=d->mocap_pos[2]+.04;
            double prog=clamp((x+.03)/.22,0.,1.);
            cost=1.25*min(5.,abs(err)/.092)+.85*min(5.,abs(rate)/1.5)
                +.92*min(6.,abs(roll)/.105)+.3*min(4.,abs(wx)/2.7)
                +.6*min(5.,abs(y)/.065)+.15*energy+.19*slew+min(.46*work,1.);
            cost-=2.4*prog+1.65*clamp((x-.3)/.17,0.,1.);
            if(k>78)cost+=.62*min(7.,abs(pitch)/.18);
            if(k>112){
                cost+=.61*min(6.,sq((vx-v)/.55));
                cost+=1.6*(1-clamp((d->qpos[2]-h-.04)/.06,0.,1.));
                cost+=x<.05?2.5:0.;
            }
            if(k>=end)cost+=(x>.45 && abs(err)<.28 && abs(roll)<.17)?-45.:25.;
            if(finish && k>83){
                double leg=(s[10]-s[13])*.5+(s[11]-s[14])*.25;
                double fraction=clamp((k-83)/62.,0.,1.);
                cost+=fraction*(.93*min(7.,sq(leg/.41))+.39*min(5.,sq((s[10]+s[13])/.22)));
                if(k>142){
                    cost+=.42*min(6.,abs((s[21]-s[18])*rad*.5-vx))+.77*min(6.,abs(vx-v));
                    cost+=.51*min(5.,sq((y+.45*err)/.22));
                    cost-=1.4*exp(-sq(leg/.33)-sq(roll/.15)-sq(pitch/.15));
                }
                if(k>=end)cost+=abs(leg)<.28 && abs(roll)<.16?-34.:36.;
            }
        }
        // Cost terms use the simulator in training only. No new policy input.
        if(!edge_task && k>60){
            cost+=.72*min(6.,sq((roll+.048*wx)/.055))+.23*min(5.,sq(rate/.74));
            if(k>116)cost+=.56*min(5.,sq(pitch/.12))+.31*min(6.,sq(wx/1.4));
        }
        if(edge_task && k>=0){
            cost+=.58*min(7.,sq((roll+.045*wx)/.12));
            if(k>105){
                const double leg=(s[10]-s[13])*.5+(s[11]-s[14])*.25;
                cost+=.58*min(6.,sq(leg/.42))+.45*min(6.,sq(pitch/.17));
                cost-=1.65*clamp((d->qpos[0]-edge-.24)/.32,0.,1.)*
                       exp(-sq(roll/.13)-sq(pitch/.16)-sq(leg/.38));
            }
        }
        if(advanced && k>=0 && k<132){
            cost+=.95*min(9.,sq(roll/.032))+.55*min(6.,sq(wx/.85));
            if(k>=25 && k<=49)cost+=1.4*min(7.,sq((roll+.14*wx)/.045));
        }
        *done=fell||k>=end||max(abs(d->qpos[0]),abs(d->qpos[1]))>4.24;
        *rew=.145*((edge_task>=2?7.8:4.6)-cost-(fell?(edge_task>=2?145.:95.):0.));
        logs[0]=abs(err);logs[1]=fell;logs[2]=abs(roll);logs[3]=work;logs[4]=abs(pitch);
        if(*done)reset(o);else observe(o);
    }
};
static vector<Env> pool;
extern "C" void curriculum(int i){stage=i;}
extern "C" int init(const char* path,int size,int seed,int threads,float* o,int task){
    advanced=task==4;
    finish=task==6;
    hard=task==5 || finish;
    edge_task=hard?3:advanced?0:task;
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
        pool[i].map=i%5;pool[i].rng.seed(seed+i);pool[i].reset(o+59*i);
    }
    return 0;
}
extern "C" void advance(float* act,float* obs,float* rew,float* done,float* log){
    #pragma omp parallel for num_threads(workers) schedule(static)
    for(int i=0;i<n;i++)pool[i].step(act+9*i,obs+59*i,rew+i,done+i,log+5*i);
}
extern "C" void close_env(){
    for(auto &e:pool)for(auto d:e.cache)if(d)mj_deleteData(d);
    pool.clear();for(auto m:worlds)mj_deleteModel(m);
    worlds.clear();
}


