// Vectorized training only. The controller boundary is encode(sensors, commands).
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <omp.h>
using namespace std;
static vector<mjModel*> models;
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



// Forward driving: use the deployed actor for common references and learn
// one of two corrections. The physics and reward never enter the actor.
static int task;
static double* states;
static int nstates;
extern "C" void set_impacts(double* data,int count){states=data;nstates=count;}
struct Env {
    mjModel* model;
    mjData* d;
    mt19937 rng;
    int k, end, free_frames, timer;
    double v, smoothed, height, edge;
    float last[27];
    double old[3];
    double uniform(double lo,double hi){return uniform_real_distribution<double>(lo,hi)(rng);}
    void observe(float* o){
        smoothed+=.041*(v-smoothed);
        double offset=.067+.13*smoothed;
        const auto s=d->sensordata;
        float a[27];
        encode(s,v,0,0,a);
        float raw[27];
        copy_n(a,27,raw);
        if(task!=2){
        a[2]=3*sin(asin(clip(a[2]/3.,1.))+offset);
        a[6]-=3*offset;
        a[4]=clip((s[0]*cos(offset)-s[2]*sin(offset))/65);
        a[5]=clip((s[0]*sin(offset)+s[2]*cos(offset)-9.80665)/65);
        }
        float projected[27];
        copy_n(a,27,projected);
        if((task==3 && k<50)||(task==4 && k<158))copy_n(raw,27,a);
        const auto b=(k==0 && task<2)?a:last;
        copy_n(a,14,o); copy_n(b,14,o+14);
        constexpr double gain[]={.038,4,2,.055,10,2,4,1,1,1,2,2,1};
        for(int j=0;j<13;j++){
            o[28+j]=a[14+j]*gain[j];
            o[41+j]=b[14+j]*gain[j];
        }
        const double yaw=atan2(2*(s[6]*s[9]+s[7]*s[8]),1-2*(sq(s[8])+sq(s[9])));
        o[54]=clip(-s[5]*.8,2.);
        o[55]=a[10]*s[5]*.5;
        o[56]=smoothed*s[5]*.5;
        o[57]=clip(yaw*40,2.);
        copy_n((task==3 && k==49)||(task==4 && k==157)?projected:a,27,last);
        if(task==3){
            o[28]=k/50.f;
            o[29]=s[2]/10.;
        }
        if(task==4){o[28]=(k-89)/69.f; o[29]=s[2]/10.; o[30]=k/224.f;}
        if(task==2)o[1]=k<57?0.f:k<89?1.f:2.f;
        if(task==1){
            free_frames=s[2]<2.?free_frames+1:0;
            if(free_frames>=2 && timer<0)timer=0;
            o[28]=timer<0?-1.f:timer/60.f;
            o[29]=s[2]/10.;
        }
    }
    void reset(float* o){
        mj_resetData(model,d);
        k=0; free_frames=0;timer=-1;
        fill_n(old,3,0.);
        if(task>=2){
            const auto row=states+102*uniform_int_distribution<int>(0,nstates-1)(rng);
            height=row[0]*.001; edge=row[1]; v=row[2]; smoothed=row[3]; end=task==2?158:task==4?int(uniform(193,248)):105;
            d->mocap_pos[0]=edge+2.;d->mocap_pos[2]=height-.04;
            copy_n(row+4,13,d->qpos);copy_n(row+17,12,d->qvel);copy_n(row+29,6,d->ctrl);
            mj_forward(model,d);
            copy_n(row+35,12,d->qacc_warmstart);copy_n(row+47,28,d->sensordata);
            copy_n(row+75,27,last);
            // Domain randomization: perturb angular velocity after initial contact.
            if(task==2){
                d->qvel[5]+=uniform(-.20,.20);
                d->qvel[3]+=uniform(-.06,.06);
            }
            observe(o);
            return;
        }
        v=uniform(.5,1.35);
        end=int(uniform(160,320));
        smoothed=v;
        double velocity=v;
        if(task==0){
            double yaw=uniform(-.066,.066);
            d->qpos[3]=cos(.5*yaw);
            d->qpos[6]=sin(.5*yaw);
            d->qpos[0]=uniform(.0,.57);
            if(uniform(0,1)<.28)smoothed=velocity=0;
            d->qvel[5]=uniform(-.4,.4);
        }else{
            double h=uniform(.023,.065);
            const double edge=uniform(.13,.38);
            d->mocap_pos[0]=edge-2.;
            d->mocap_pos[2]=h-.04;
            d->qpos[2]+=h;
            velocity+=uniform(-.07,.24);
            smoothed+=uniform(-.10,.1);
            end=240;
        }
        d->qvel[0]=velocity;
        d->qvel[8]=-velocity/rad;
        d->qvel[11]=velocity/rad;
        mj_forward(model,d);
        observe(o);
    }
    void step(const float* act,float* o,float* rew,float* done,float* logs){
        double energy=0,slew=0;
        const double gain[]={.338,.33,.38};
        const auto enc=d->sensordata;
        double q[6],dq[6]={};
        bool active=task==4?(k>=89&&k<158):task==3?k<50:task!=1||(timer>=0&&timer<60);
        for(int j=0;j<3;j++){
            double u=active?tanh(act[j]):0.,base=tanh(act[j+3]);
            for(int side : {1,-1}){
                int i=j+(side==1?0:3);
                double a=side*clip(base+(task==1?.65:task==3?.48:task==4?.34:side*gain[j]*(task==2?.22:1.))*u,1.);
                if(j==2){
                    q[i]=enc[10+i];
                    double delta=-75.*a;
                    if((task==2 || (task==4&&k<158)) && enc[16+i]*delta>0.)
                        delta*=clamp((5.-abs(enc[16+i])*rad)/2.,0.,1.);
                    if(task==3 && active && enc[16+i]*delta>0.)
                        delta*=clamp(((v<.81?17.:11.)-abs(enc[16+i])*rad)/2.,0.,1.);
                    dq[i]=clip(enc[16+i]+delta,480.);
                }else{
                    const auto range=model->jnt_range+2*model->actuator_trnid[2*i];
                    q[i]=clamp(enc[10+i]+.205*a,range[0],range[1]);
                    if(task==3 && active && v>=.81)
                        dq[i]=clamp(enc[16+i],(range[0]-q[i])*180.,(range[1]-q[i])*180.);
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
        double pitch=-m[6],roll=m[7],wx=s[3],rate=s[5],yaw=atan2(m[3],m[0]);
        double vx=d->qvel[0]*m[0]+d->qvel[1]*m[3];
        bool fell=abs(pitch)>.55||abs(roll)>.43||m[8]<.65;
        double cost=1.5*(1-exp(-sq(yaw/.012)))+.65*min(8.,abs(yaw)/.023);
        cost+=.60*(1-exp(-sq(yaw/.003)))+.25*min(6.,abs(rate)/.42);
        cost+=min(6.,sq(roll/.028))*.35+min(4.,sq(wx/1.3))*.09;
        cost+=min(6.,sq(pitch/.12))*.19+energy*.09+slew*.20;
        cost+=min(6.,sq((s[10]+s[13])/.18))*.33+min(5.,sq((vx-v)/.52))*.16;
        if(task==0 && k%90==0 && uniform(0,1)<.60){
            d->qvel[5]+=uniform(-.6,.6);
            d->qvel[3]+=uniform(-.4,.4);
        }
        if(task==1){
            if(timer>=0)timer++;
            cost=.80*min(7.,sq(pitch/.08))+.36*min(5.,sq(s[4]/2.3));
            cost+=.52*min(6.,sq((vx-v)/.38))+.25*min(5.,sq((s[21]*rad-v)/1.8));
            cost+=.28*energy+.33*slew+.5*(1-exp(-sq(pitch/.03)));
            if(timer>=60)cost+=.4*min(6.,sq((d->qpos[2]-.132)/.016));
        }
        if(task==2){
            double progress=d->qpos[0]-edge, z=d->qpos[2]-height;
            fell=abs(roll)>.52||abs(pitch)>.79||m[8]<.5||abs(yaw)>.82;
            cost=1.3*(1-exp(-sq(yaw/.03)))+.6*min(6.,abs(yaw)/.06);
            cost+=.48*min(5.,sq(roll/.06))+.12*min(6.,abs(wx)/1.8);
            cost+=.33*min(6.,abs(rate)/.7)+.10*energy+.17*slew;
            cost+=.18*min(6.,sq((s[10]+s[13])/.18));
            if(k>95)cost+=.6*min(5.,sq(pitch/.28))+(progress<.04?.8:0.);
            if(k>=end)cost+=(progress>.10 && z>.09 && abs(pitch)<.3)?-8.:12.;
        }
        if(task==3){
            double z=d->qpos[2]-height;
            auto wheel=d->xpos+3*mj_name2id(model,mjOBJ_BODY,"left_wheel");
            double along=wheel[0]-edge, gap=wheel[2]-rad-height;
            double h=clamp((gap+height)/height,0.,1.);
            bool top=along>0 && abs(gap)<.003;
            fell=abs(pitch)>.72||abs(roll)>.30||m[8]<.63||z<.030;
            cost=1.25*(1.-h)+1.15*(1.-clamp((along+.04)/.09,0.,1.));
            cost+=.36*min(6.,sq(pitch/.21))+.22*min(5.,sq(s[4]/6.));
            cost+=.30*min(6.,sq((vx-v)/.52))+.24*energy+.12*slew;
            if(k>22)cost+=.43*min(5.,sq(gap/.012))+.7*(1.-exp(-sq(pitch/.11)));
            if(k>40)cost+=top?-.7:1.0;
            if(k>=end)cost+=top&&abs(pitch)<.18?-12.:22.;
        }
        if(task==4){
            auto wheel=d->xpos+3*mj_name2id(model,mjOBJ_BODY,"left_wheel");
            double along=wheel[0]-edge, gap=wheel[2]-rad-height;
            bool top=along>0 && abs(gap)<.004;
            fell=abs(pitch)>.72||m[8]<.60||d->qpos[2]<.068;
            cost=.52*min(8.,sq(pitch/.16))+.18*min(6.,sq(s[4]/3.3));
            cost+=.24*energy+.20*slew;
            if(k>92){
                cost+=.64*min(8.,sq((vx-v)/.66))+.81*min(8.,sq(max(0.,vx-1.5)/.62));
                cost+=.43*min(5.,sq(gap/.025))+.62*(1.-exp(-sq(pitch/.10)));
                cost+=along>.03?-.55:.75;
                cost+=.43*min(5.,sq((s[21]*rad-v)/1.7));
            }
            if(k>128){
                cost+=top?-.75:1.;
                cost+=.39*min(6.,sq((d->qpos[2]-height-.132)/.033));
                cost+=.23*min(5.,sq((s[21]*rad-v)/1.7));
                cost+=.39*min(6.,sq((vx-v)/.46));
            }
            if(k>=end)cost+=top&&abs(pitch)<.14&&abs(vx-v)<.55?-12.:22.;
        }
        *done=fell||k>=end||(task==1&&timer>=110);
        *rew=.13*(3.2-cost-(fell?35.:0.));
        logs[0]=abs(yaw);logs[1]=fell;logs[2]=abs(roll);logs[3]=active;logs[4]=abs(pitch);
        if(*done)reset(o);else observe(o);
    }
};
static vector<Env> pool;
extern "C" int init(const char* path,int size,int seed,int threads,int substeps,float* o,
                    int setting,int count){
    if(setting>=2 && !nstates)return 5;
    n=size;workers=threads;repeat=substeps;task=setting;
    for(int j=0;j<count;j++){
        char err[1024],file[2048];
        snprintf(file,sizeof(file),"%s/%d.xml",path,j);
        auto model=mj_loadXML(file,nullptr,err,sizeof(err));
        if(!model){fprintf(stderr,"%s\n",err);return 1;}
        if(model->nsensordata!=28||model->nu!=6)return 2;
        if(abs(model->opt.timestep*repeat-dt)>1e-12)return 3;
        B=mj_name2id(model,mjOBJ_BODY,"trunk");
        if(B<0)return 4;
        models.push_back(model);
    }
    pool.resize(n);
    #pragma omp parallel for num_threads(workers) schedule(static)
    for(int i=0;i<n;i++){
        pool[i].model=models[i%count];pool[i].rng.seed(seed+i);
        pool[i].d=mj_makeData(pool[i].model);pool[i].reset(o+58*i);
    }
    return 0;
}
extern "C" void advance(float* act,float* obs,float* rew,float* done,float* log){
    #pragma omp parallel for num_threads(workers) schedule(static)
    for(int i=0;i<n;i++)pool[i].step(act+6*i,obs+58*i,rew+i,done+i,log+5*i);
}
extern "C" void close_env(){
    for(auto &e:pool)mj_deleteData(e.d);
    pool.clear();for(auto model:models)mj_deleteModel(model);
    models.clear();
}