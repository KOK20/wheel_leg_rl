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


static int task;
static double scale,full;
struct Env {
    mjData* d;
    mt19937 rng;
    int k,start,stop,reverse,end;
    double v,cmd,rate,second,smoothed,after,ramp;
    float last[27];
    double old[3];
    double uniform(double lo,double hi){return uniform_real_distribution<double>(lo,hi)(rng);}

    // The actor receives IMU, motor feedback and operator commands only.
    void observe(float* o){
        cmd=k<start||k>=stop ? 0 : k<reverse ? rate : second;
        if(task==7 && k==reverse)v=after;
        if(task==8 && k>=reverse){
            v+=clip(after-v,ramp/180.);
            double delta=abs((d->sensordata[21]-d->sensordata[18])*rad/2-v);
            cmd=clip(cmd,clamp(3.2-5*delta,.55,2.4));
        }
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
            if(task>=2 && (j==0||j==3)){o[28+j]*=.1;o[41+j]*=.1;}
        }
        o[54]=clip((cmd-s[5])*.8,2.);
        o[55]=a[10]*s[5]*.5;
        o[56]=smoothed*s[5]*.5;
        o[57]=v*cmd*.5;
        copy_n(a,27,last);
    }

    void reset(float* o){
        mj_resetData(model,d);
        k=0;
        smoothed=0;
        fill_n(old,3,0.);
        bool pivot=uniform(0,1)<(task==3?.96:task==4?.09:.53);
        v=pivot?neutral:uniform(.45,1.5)*(uniform(0,1)<.35?-1:1);
        rate=uniform(.45,pivot?full:min(3.2,2.25/abs(v)))*(uniform(0,1)<.5?-1:1);
        start=uniform(0,pivot?45:130);
        reverse=start+int(uniform(55,154));
        second=uniform(0,1)<.33?-rate:rate;
        stop=reverse+int(uniform(52,146));
        end=stop+int(uniform(48,120));
        if(task==4||task==7||task==8){
            if(!pivot){
                v=(uniform(0,1)<.3?1.5:uniform(.38,1.5))*(uniform(0,1)<.5?-1:1);
                rate=uniform(.65,min(2.7,2.15/abs(v)))*(uniform(0,1)<.5?-1:1);
            }else rate=uniform(-3.8,3.8);
            start=int(uniform(0,135));
            reverse=start+int(uniform(72,232));stop=reverse+int(uniform(60,180));
            second=uniform(0,1)<.32?-rate:rate;
            end=stop+int(uniform(45,120));
            if(task==7||task==8){
                after=uniform(0,1)<.50?neutral:uniform(-1.5,1.5);
                if(abs(after)<.27)after=neutral;
                if(uniform(0,1)<.4)second=uniform(1.2,2.4)*(rate>0?1:-1);
                if(uniform(0,1)<.16)after=v;
                second=clip(second,min(2.4,1.9/abs(after)));
                if(uniform(0,1)<.14)second=0;
                if(uniform(0,1)<.12)rate=0;
                if(task==8){
                    ramp=uniform(3.3,6.5);
                    if(uniform(0,1)<.65){
                        v=uniform(-1.5,-.45);
                        after=uniform(.65,1.52);
                        second=uniform(.95,min(2.4,1.8/after))*(rate>0?-1:1);
                    }
                    stop=reverse+int(uniform(106,230));
                    end=stop+int(uniform(50,94));
                }
            }
        }
        if(task==3||task==5){
            rate=(uniform(0,1)<.3?full:uniform(1.,full))*(uniform(0,1)<.5?-1:1);
            start=0; reverse=int(uniform(65,275));stop=reverse+int(uniform(40,155));
            second=uniform(0,1)<.19?-rate:rate;
            end=stop+int(uniform(55,136));
            v=neutral;
            double yaw=uniform(0,1)<.55?rate*uniform(.45,1.12):0.;
            if(task==5){
                reverse=int(uniform(95,350));stop=reverse+int(uniform(60,160));
                end=stop+int(uniform(60,126));
                d->qvel[0]=uniform(-.05,.05);
            }
            d->qvel[5]=yaw;
            d->qvel[8]=d->qvel[11]=yaw*.0922/rad;
        }
        if(task==6){
            v=neutral;start=reverse=stop=0;end=int(uniform(66,112));
            double yaw=uniform(1.,9.4)*(uniform(0,1)<.5?-1:1);
            d->qvel[5]=yaw;
            d->qvel[8]=d->qvel[11]=yaw*.0922/rad;
            d->qvel[0]=uniform(-.03,.09);
        }
        mj_forward(model,d);
        observe(o);
    }

    void step(const float* act,float* o,float* rew,float* done,float* logs){
        double energy=0,slew=0;
        const double gain[]={.13*scale,task==6?.49:.22*min(scale,1.5),task==6?.72:.38};
        // Match TargetPolicy and JointServo for flat driving and turning.
        // Latch the goals once per actor tick, then read encoders every step.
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
        }
        k++;
        auto m=d->xmat+9*B;
        auto s=d->sensordata;
        double pitch=-m[6],roll=m[7],wx=s[3],yaw=s[5];
        double vx=d->qvel[0]*m[0]+d->qvel[1]*m[3];
        double err=yaw-cmd;
        bool fell=abs(pitch)>.58||abs(roll)>.46||d->qpos[2]<.078||m[8]<.65;
        double cost=min(8.,sq(err/1.8))*.70+1.35*(1-exp(-sq(err/.52)));
        cost+=min(5.,sq(roll/.055))*.57+min(4.,sq(wx/1.6))*.18;
        cost+=min(6.,sq(pitch/.13))*.28+energy*.18+slew*.25;
        cost+=min(6.,sq((s[10]+s[13])/.35))*.22;
        if(v==neutral)cost+=min(5.,sq(vx/.16))*.35;
        else cost+=min(5.,sq((vx-v)/.58))*.21;
        if(task==1)cost+=min(5.,sq(roll/.028))*.32+.7*(1-exp(-sq(err/.18)));
        if(task>=2){
            cost=1.22*(1-exp(-sq(err/.33)))+.42*min(10.,abs(err));
            cost+=min(6.,sq(roll/.065))*.4+min(4.,sq(wx/2.))*.12;
            cost+=min(6.,sq(pitch/.13))*.24+energy*.065+slew*.23;
            cost+=min(6.,sq((s[10]+s[13])/.30))*.32;
            if(v==neutral)cost+=min(5.,sq(vx/.18))*.28;
            else cost+=min(5.,sq((vx-v)/.58))*.21;
            if(cmd==0)cost+=min(5.,abs(err))*.8+.7*(1-exp(-sq(err/.1)));
        }
        if(task==4||task==7||task==8){
            cost=1.35*(1-exp(-sq(err/.23)))+.75*min(6.,abs(err));
            cost+=min(7.,sq(roll/.038))*.51+min(4.,sq(wx/1.5))*.14;
            cost+=min(6.,sq(pitch/.09))*.19+energy*.08+slew*.22;
            cost+=min(6.,sq((s[10]+s[13])/.17))*.42;
            cost+=min(4.,sq((vx-v)/.52))*.16;
            if(cmd==0)cost+=min(6.,abs(err))*.8+.6*(1-exp(-sq(err/.1)));
        }
        if(task==3||task==5){
            cost=1.3*(1-exp(-sq(err/.35)))+.55*min(11.,abs(err));
            cost+=min(6.,sq(roll/.037))*.34+min(4.,sq(wx/2.))*.12;
            cost+=min(6.,sq(pitch/.08))*.24+energy*.045+slew*.22;
            cost+=min(7.,sq((s[10]+s[13])/.127))*.5;
            cost+=min(4.,sq(vx/.12))*.23;
            if(cmd==0)cost+=min(6.,abs(err))*.8+.6*(1-exp(-sq(err/.1)));
            if(task==5){
                cost+=min(4.,sq(vx/.045))*.28+min(5.,sq(roll/.018))*.16;
                cost+=min(3.,sq(err/.18))*.21+slew*.42;
                if(cmd==0)cost+=min(7.,abs(err))*.75;
            }
        }
        if(task==6){
            cost=1.05*min(10.,abs(err))+.64*(1-exp(-sq(err/.18)));
            cost+=min(5.,sq(roll/.05))*.28+min(4.,sq(wx/2.))*.07;
            cost+=min(5.,sq(pitch/.09))*.14+energy*.04+slew*.20;
            cost+=min(5.,sq((s[10]+s[13])/.19))*.29;
            cost+=min(4.,sq(vx/.11))*.16;
        }
        *done=fell||k>=end;
        *rew=.16*(3.5-cost-(fell?30.:0.));
        logs[0]=abs(err);logs[1]=fell;logs[2]=abs(roll);logs[3]=abs(yaw);logs[4]=abs(pitch);
        if(*done)reset(o);else observe(o);
    }
};
static vector<Env> pool;
extern "C" int init(const char* path,int size,int seed,int threads,int substeps,float* o,
                    int setting,double amp,double maxrate){
    char err[1024];model=mj_loadXML(path,nullptr,err,sizeof(err));
    if(!model){fprintf(stderr,"%s\n",err);return 1;}
    if(model->nsensordata!=28||model->nu!=6)return 2;
    n=size;workers=threads;repeat=substeps;task=setting;scale=amp;full=maxrate;
    model->opt.timestep=dt/repeat;
    B=mj_name2id(model,mjOBJ_BODY,"trunk");
    if(B<0)return 3;
    pool.resize(n);
    #pragma omp parallel for num_threads(workers) schedule(static)
    for(int i=0;i<n;i++){
        pool[i].rng.seed(seed+i);pool[i].d=mj_makeData(model);pool[i].reset(o+58*i);
    }
    return 0;
}
extern "C" void advance(float* act,float* obs,float* rew,float* done,float* log){
    #pragma omp parallel for num_threads(workers) schedule(static)
    for(int i=0;i<n;i++)pool[i].step(act+6*i,obs+58*i,rew+i,done+i,log+5*i);
}
extern "C" void close_env(){
    for(auto &e:pool)mj_deleteData(e.d);
    pool.clear();mj_deleteModel(model);
}


