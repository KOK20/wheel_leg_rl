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
    double start_z;
    void observe(float* o){
        float temp[27];
        encode(d->sensordata,cmd,0,0,temp);
        copy_n(temp,14,o); copy_n(last,14,o+14); copy_n(temp,14,last);
        o[44]=k;
        for(int i=0;i<16;i++){
            int slot=k<24?k:k<73?k-10:k-73;
            double phase=(slot-i*6.)/5.;
            o[28+i]=2.*exp(-sq(phase));
        }
    }
    void reset(float* o){
        auto row=rows+stride*uniform_int_distribution<int>(0,countrows-1)(rng);
        mj_resetData(model,d);
        cmd=row[2]; k=0; best=0;
        if(task>=4){
            h=row[0]*.001;edge=row[1];
            d->mocap_pos[0]=edge+2;d->mocap_pos[2]=h-.04;
        }
        copy_n(row+3,13,d->qpos); copy_n(row+16,12,d->qvel);
        copy_n(row+28,6,d->ctrl);
        mj_forward(model,d);
        start_z=d->subtree_com[3*B+2];

        copy_n(row+34,12,d->qacc_warmstart); copy_n(row+46,28,d->sensordata);
        copy_n(row+74,14,last);
        observe(o);
    }

    void step(const float* act,float* o,float* rew,float* done,float* logs){
        // Relative position references (rad) and spin rates (rad/s).
        // The policy cannot supply torque. Only the inner servo writes ctrl.
        const auto s=d->sensordata;
        bool stiff=task==2||task==3;
        double target[6],rate[6]={};
        for(int j=0;j<6;j++){
            int i=j%3;
            double ref=act[i]+(task>=5?1.40:.70)*tanh(act[3+i]);
            double sign=gear[j]>0?1.:-1.;
            if(i!=2){
                int id=model->actuator_trnid[j*2];
                auto range=model->jnt_range+2*id;
                target[j]=clamp(s[10+j]+sign*clip((stiff?.163:.205)*ref,.32),range[0],range[1]);
            }else{
                target[j]=s[10+j];
                double dv=sign*clip(75.*ref,115.);
                double v0=s[16+j];
                if(dv*v0>0)dv*=clamp((rim-abs(v0)*rad)*.5,0.,1.);
                rate[j]=clip(v0+dv,480.);
            }
        }
        for(int t=0;t<repeat;t++){
            for(int j=0;j<6;j++){
                bool wheel=j%3==2;
                double error=target[j]+rate[j]*t*model->opt.timestep-s[10+j];
                bool impact=task>=6 && k<12;
                double kp=wheel?.015:stiff?18.:impact?(j%3?23.:20.):10.;
                double kd=wheel||stiff?.008:impact?(j%3?.02:.008):.03;
                double torque=kp*error+kd*(rate[j]-s[16+j]);
                d->ctrl[j]=clip(torque,abs(gear[j]));
            }
            mj_step(model,d);
        }
        k++;
        auto l=d->xpos+3*L,r=d->xpos+3*R,m=d->xmat+9*B;
        // The following physics variables are used only to score simulated motion.
        double z=d->qpos[2],vz=d->qvel[2],vx=d->qvel[0],pitch=-m[6],ang=d->qvel[4];
        double gap=min(l[2],r[2])-rad, rise=d->subtree_com[3*B+2]-start_z;
        double dx=(l[0]+r[0])*.5-d->qpos[0],leg=z-.5*(l[2]+r[2]);
        double spin=-rad*d->qvel[8];
        bool fell=m[8]<.78||z<.066||!isfinite(z);
        double flat=exp(-sq(pitch/.044)),smooth=exp(-sq(ang/1.8));
        double track=exp(-sq((vx-cmd)/.25)),center=exp(-sq(dx/.024));
        double loaded=exp(-sq(gap/.0012)),roll=exp(-sq((spin-cmd)/1.4));
        double value=.54*flat+.26*smooth+.23*track+.19*center+.15*roll;
        value-=.27*min(6.,sq(pitch/.091))+.05*min(6.,sq(ang/4.));
        value-=.035*(sq(act[3])+sq(act[4])+sq(act[5]));
        if(k<=24){
            value+=.68*loaded-2.3*clamp(gap/.01,0.,1.);
            if(k>=13)value+=.8*exp(-sq((leg-.065)/.008));
        }
        if(k>24 && k<40)value+=.95*clip(vz,1.8);
        if(k>=30 && k<=87){
            double gain=task==0?1.:1.5;
            value+=gain*(2.9*clamp(gap/.125,-.03,1.35)+2.1*clamp(rise/.100,-.40,1.45));
            value+=gain*42*max(0.,gap-best);
            best=max(best,gap);
        }
        if(k>=80){
            value+=.54*flat+.40*track+.32*roll+.35*center;
            if(k>92)value+=.77*loaded+.58*smooth+.73*exp(-sq(vz/.35))
                           +.9*exp(-sq((z-.130)/.021))-.4*min(4.,sq(vz/.56));
        }
        if(k==horizon)value+=6*(flat+track+center+loaded+smooth+roll);
        if(task>=2){
            if(k>=33&&k<=66)value+=(task==3?5.:2.2)*clip((gap-.105)/.025,2.);
            value+=.71*flat+.3*smooth-.32*min(6.,sq(pitch/.055));
        }
        if(task>=4){
            double dist=min(l[0],r[0])-edge;
            double rollup=clamp(gap/h,0.,1.);
            double lead=clamp((dist+.04)/.07,0.,1.);
            double travel=lead+rollup;
            bool top=dist>0&&abs(gap-h)<.004;
            double upright=exp(-sq(pitch/.30));
            double track2=exp(-sq((vx-cmd)/.54));
            fell=m[8]<.59||z<.069||leg<-.032||!isfinite(z);
            value=.6*lead+.64*rollup+.58*clip(vx,1.5)+.52*track2+.75*upright;
            value+=10.*max(0.,travel-best);best=max(best,travel);
            value+=.54*exp(-sq(ang/5.))-.10*min(4.,sq(ang/7.))-.24*min(4.,sq(pitch/.43));
            value-=.025*(sq(act[3])+sq(act[4])+sq(act[5]));
            if(top)value+=1.8+1.4*track2+1.5*upright;
            if(k>21 && dist<0)value-=1.4;
            if(k>=horizon)value+=top?10.+6.*upright+4.*track2:-12.;
            if(task>=5){
                // Handoff to the driving actor with both wheels rolling under
                // the hips and angular velocity close to zero.
                double quiet=exp(-sq(ang/2.8)), level=exp(-sq(pitch/.15));
                double target=exp(-sq((leg-.087)/.023));
                double settled=level+center+target+quiet+roll+track2;
                value+=.65*level+.40*quiet-.65*min(3.,sq(pitch/.38));
                if(k>23)value+=top?1.45*settled:-1.5;
                if(k>=horizon)value+=top?6.*settled:-24.;
                if(!top&&k>16)value-=.5*min(5.,sq((gap-h)/.03));
            }
        }
        if(fell)value-=40;
        *done=fell||k>=horizon;
        *rew=.10*value;
        logs[0]=1000*best;logs[1]=fell;logs[2]=abs(pitch);logs[3]=gap;logs[4]=*done?k:0;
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
        pool[i].rng.seed(seed+i);pool[i].d=mj_makeData(model);pool[i].reset(o+45*i);
    }
    return 0;
}
extern "C" void advance(float* act,float* obs,float* rew,float* done,float* log){
    #pragma omp parallel for num_threads(workers) schedule(static)
    for(int i=0;i<n;i++)pool[i].step(act+6*i,obs+45*i,rew+i,done+i,log+5*i);
}
extern "C" void close_env(){
    for(auto &e:pool)mj_deleteData(e.d);
    pool.clear();mj_deleteModel(model);
}


