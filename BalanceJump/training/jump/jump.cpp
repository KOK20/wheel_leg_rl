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
        for(int i=0;i<16;i++){
            double phase=(k-i*6.)/5.;
            o[28+i]=2.*exp(-sq(phase));
        }
    }
    void reset(float* o){
        auto row=rows+stride*uniform_int_distribution<int>(0,countrows-1)(rng);
        mj_resetData(model,d);
        cmd=row[2]; k=0; best=0;
        copy_n(row+3,13,d->qpos); copy_n(row+16,12,d->qvel);
        copy_n(row+28,6,d->ctrl);
        mj_forward(model,d);
        start_z=d->subtree_com[3*B+2];
        if(task==5||task==6||task==9){k=14;start_z=row[1];}
        copy_n(row+34,12,d->qacc_warmstart); copy_n(row+46,28,d->sensordata);
        copy_n(row+74,14,last);
        observe(o);
    }
    void step(const float* act,float* o,float* rew,float* done,float* logs){
        double oldgap=d->xpos[3*L+2]-rad;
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
        double gap=min(l[2],r[2])-rad, rise=d->subtree_com[3*B+2]-start_z;
        double dx=(l[0]+r[0])*.5-d->qpos[0],leg=z-.5*(l[2]+r[2]);
        double spin=-rad*d->qvel[8];
        bool fell=m[8]<.77||z<.074||!isfinite(z);
        double level=exp(-sq(pitch/.085)),upright=exp(-sq(ang/3.));
        double axis=exp(-sq(dx/.027)),speed=exp(-sq((vx-cmd)/.39));
        double value=.27*level+.22*upright+.20*axis+.13*speed-.012*amp;
        value-=.8*min(2.,sq(pitch/.36))+.11*min(5.,sq(ang/9.))+.015*min(6.,sq((spin-cmd)/3.));
        if(k<=15){
            value+=1.8*clamp((.098-leg)/.036,0.,1.)-.5*clamp(gap/.012,0.,1.);
        }
        if(k>=16 && k<=26){
            value+=1.5*clip(vz,1.5);
        }
        if(k>=20 && k<=73){
            double potential=clamp(gap/.105,-.03,1.35)+.74*clamp(rise/.08,-.35,1.5);
            value+=2.45*potential;
            value+=12*max(0.,potential-best);best=max(best,potential);
            if(gap>.018)value+=.3*level+.12*axis;
        }
        if(k>65){
            double down=exp(-sq(gap/.007)),height=exp(-sq((z-.13)/.022));
            value+=.42*down+.65*height+.4*axis+.55*level+.55*speed+.3*upright;
            value-=.32*min(4.,sq(vz/.55))+.15*min(3.,sq((spin-cmd)/1.7));
        }
        if(task==1){
            value+=.57*level+.45*axis+.16*speed+.32*upright-.045*min(3.,sq(spin-cmd));
        }
        if(task>=2){
            // Optimize a single jump: quiet tire loading, actual clearance and a damped landing.
            double load=exp(-sq(gap/.0012));
            double flat=exp(-sq(pitch/.050));
            double smooth=exp(-sq(ang/1.6));
            double tracking=exp(-sq((vx-cmd)/.27));
            double roll=exp(-sq((spin-cmd)/1.25));
            double center=exp(-sq(dx/.021));
            value=.52*flat+.33*smooth+.18*level+.24*center+.21*tracking+.14*roll
                  -.025*amp-.20*min(sq(pitch/.12),5.)-.075*min(sq(ang/4.),6.);
            if(k<=24){
                value+=1.8*load-2.5*clamp(gap/.01,0.,1.);
                if(k<17)value+=1.25*clamp((.098-leg)/.036,0.,1.);
            }
            if(k>=16&&k<31)value+=.94*clip(vz,1.4);
            if(k>=25&&k<=79){
                value+=2.1*clamp(gap/.11,-.03,1.40)+1.4*clamp(rise/.085,-.40,1.55);
                if(gap>.004)value+=.45;
                if(k>=42&&k<=63)value+=.35*center;
            }
            if(k>=80){
                value+=.6*load+.75*tracking+.45*center+.42*flat+.52*smooth+.38*roll
                    +1.15*exp(-sq((z-.130)/.018))+.67*exp(-sq(vz/.28));
                if(k>=90)value-=.3*min(4.,sq(vz/.40));
            }
            if(task>=3){
                if(k<26)value+=1.8*load-1.1*clamp(gap/.003,0.,1.);
                value+=.64*flat+.55*smooth+.35*roll+.26*tracking+.25*center;
                value-=.16*min(4.,sq(pitch/.083))+.1*min(3.,sq((spin-cmd)/2.2));
            }
            value-=1.75*clamp((-gap-.001)/.003,0.,3.);
        }
        if(task==4){
            // Learn to compress without lifting a tire or bouncing on a joint stop.
            double tuck=clamp((.099-leg)/.035,0.,1.);
            double squat=exp(-sq((leg-.064)/.008));
            double stay=exp(-sq(gap/.00095));
            double contact=clamp(gap/.002,0.,1.);
            value=.85*stay-1.4*contact+.45*tuck+.3*axis+.35*level+.27*speed
                 +.38*exp(-sq(pitch/.045))+.18*exp(-sq(ang/1.8))
                 +.3*exp(-sq((spin-cmd)/1.1))-.017*amp-.07*min(3.,sq(ang/4.));
            value-=1.1*clamp((-gap-.001)/.003,0.,3.);
            if(k>8)value+=1.6*tuck+.8*squat;
            if(k>17)value+=2.5*squat+.87*exp(-sq(vz/.23))+.45*axis+.4*speed;
        }
        if(task==5||task==6){
            // Measure the motion of the tire, particularly the last few mm before touchdown.
            double wheel_v=(gap-oldgap)/dt;
            double track=exp(-sq((vx-cmd)/.23));
            double roll=exp(-sq((spin-cmd)/1.25));
            double flat=exp(-sq(pitch/.033));
            double smooth=exp(-sq(ang/1.3));
            double center=exp(-sq(dx/.021));
            double loaded=exp(-sq(gap/.0013));
            double pos=clamp(gap/.115,-.04,1.2);
            value=.75*flat+.53*smooth+.4*track+.24*roll+.27*center+.15*axis
               -.018*amp-.28*min(5.,sq(pitch/.08))-.115*min(5.,sq(ang/3.2))
               -.06*min(5.,sq((spin-cmd)/2.))-.14*min(4.,sq((vx-cmd)/.5));
            if(k<32)value+=.8*clip(vz,1.25)+.32*loaded;
            if(k>=27&&k<71){
                value+=1.27*clamp(rise/.087,-.25,1.35)+1.25*pos;
                if(k>=46&&k<=62)value+=1.25*pos;
            }
            if(k>=60){
                double approach=clamp((.057-gap)/.045,0.,1.);
                value-=1.9*approach*min(5.,sq(min(0.,wheel_v+.63)/1.25));
                value-=2.7*clamp((-gap-.0008)/.003,0.,4.);
                value-=.14*min(9.,sq(d->qvel[7]/15.));
                if(k>69)value+=.66*loaded;
            }
            if(k>=80){
                value+=.84*loaded+.74*track+.39*center+.37*flat+.42*smooth+.49*roll
                    +1.1*exp(-sq((z-.129)/.017))+.76*exp(-sq(vz/.32));
                value-=.24*min(4.,sq(vz/.47))+.57*clamp(gap/.006,0.,1.);
            }
            if(task==6){
                value+=.53*flat+.30*track+.21*roll;
                if(k>58)value-=.36*min(5.,sq(wheel_v/1.2));
                if(k>28&&k<67)value+=.64*clamp(rise/.1,-.25,1.4);
            }
        }
        if(task==7||task==8){
            double wheel_v=(gap-oldgap)/dt;
            double track=exp(-sq((vx-cmd)/.24));
            double roll=exp(-sq((spin-cmd)/1.15));
            double flat=exp(-sq(pitch/.048));
            double smooth=exp(-sq(ang/2.));
            double center=exp(-sq(dx/.021));
            double loaded=exp(-sq(gap/.0013));
            double deep=clamp((-gap-.001)/.003,0.,4.);
            double down=clamp((.04-gap)/.035,0.,1.)*min(4.,sq(min(0.,wheel_v+.52)/1.1));
            double stretch=clamp((leg-.07)/.071,0.,1.);
            value=.64*flat+.58*smooth+.48*track+.36*roll+.35*center+.26*axis
                -.021*amp-.52*min(4.,sq(pitch/.13))-.12*min(4.,sq(ang/4.))
                -.12*min(4.,sq((vx-cmd)/.6))-.095*min(5.,sq(d->qvel[7]/13.));
            if(k<22)value+=1.14*stretch-.21*min(5.,sq(wheel_v/1.75));
            value-=1.85*down+3.3*deep;
            if(k>20){
                value+=1.1*loaded+.62*track+.37*roll+.55*flat+.35*center
                    +1.22*exp(-sq((z-.13)/.022))+.74*exp(-sq(vz/.34));
                value-=.42*clamp(gap/.006,0.,1.)+.24*min(4.,sq(vz/.45));
            }
            if(k>32)value+=.45*exp(-sq((z-.13)/.011))+.55*exp(-sq(vz/.18));
            if(task>=8){
                value+=.43*flat+.44*center+.28*roll+.3*track;
                if(k<22)value+=.86*stretch;
                value-=2.2*deep+1.6*down;
            }
            best=max(best,deep);
        }
        if(task==9){
            // The launch policy finishes at the apex. Track horizontal speed, axis and pitch.
            double err=vx-cmd;
            double track=exp(-sq(err/.132));
            double roll=exp(-sq((spin-cmd)/1.12));
            double flat=exp(-sq(pitch/.038));
            double smooth=exp(-sq(ang/1.46));
            double center=exp(-sq(dx/.013));
            double loaded=exp(-sq(gap/.0013));
            value=.78*flat+.50*smooth+1.18*track+.34*roll+.72*center
                -.013*amp-.32*min(4.,sq(pitch/.08))-.16*min(4.,sq(ang/3.2))
                -.45*min(4.,sq(err/.29))-.29*min(5.,sq(dx/.026))-.049*min(6.,sq(d->qvel[7]/15.));
            if(k<32)value+=.8*clip(vz,1.25)+.32*loaded;
            if(k>=25)value+=1.45*clamp(rise/.09,-.25,1.25)+.91*clamp(gap/.12,0.,1.2);
            if(k>=48)value+=1.9*clamp(gap/.122,0.,1.15)+.4*track+.42*center+.42*smooth+.34*flat;
            if(k==56)value+=7.2*(track+center+flat+smooth+clamp(gap/.12,0.,1.2));
        }
        if(task==10||task==11){
            // Final approach to the ground, with more weight on matching the commanded speed.
            double wheel_v=(gap-oldgap)/dt;
            double err=vx-cmd;
            double track=exp(-sq(err/.165));
            double roll=exp(-sq((spin-cmd)/1.1));
            double flat=exp(-sq(pitch/.035));
            double smooth=exp(-sq(ang/1.7));
            double center=exp(-sq(dx/.012));
            double loaded=exp(-sq(gap/.0014));
            double deep=clamp((-gap-.001)/.003,0.,4.);
            double down=clamp((.04-gap)/.035,0.,1.)*min(4.,sq(min(0.,wheel_v+.62)/1.1));
            value=.74*flat+.59*smooth+.36*roll+.19*center+.17*axis
                -.016*amp-.52*min(4.,sq(pitch/.103))-.12*min(4.,sq(ang/3.))
                -.073*min(6.,sq(d->qvel[7]/14.));
            if(k<22)value+=.92*clamp((leg-.07)/.071,0.,1.)-.15*min(5.,sq(wheel_v/1.75));
            value-=1.85*down+2.3*deep;
            if(k>18){
                value+=.84*loaded+.3*roll+.32*flat+.6*exp(-sq((z-.13)/.025))+.5*exp(-sq(vz/.34));
                value-=.62*clamp(gap/.006,0.,1.)+.2*min(4.,sq(vz/.55));
                value+=1.75*track-.85*min(6.,sq(err/.31));
                if(k>31)value+=.54*center+.69*track+.5*exp(-sq(vz/.2));
                if(task==11)value+=.44*track+.4*center-.34*min(6.,sq(err/.23));
            }
            if(k==horizon)value+=7*(center+track+flat+exp(-sq(vz/.24)));
        }
        if(fell)value-=20;
        *done=fell||k>=horizon;
        *rew=.12*value;
        logs[0]=best;logs[1]=fell;logs[2]=abs(pitch);logs[3]=gap;logs[4]=*done?k:0;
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
        pool[i].rng.seed(seed+i);pool[i].d=mj_makeData(model);pool[i].reset(o+44*i);
    }
    return 0;
}
extern "C" void advance(float* act,float* obs,float* rew,float* done,float* log){
    #pragma omp parallel for num_threads(workers) schedule(static)
    for(int i=0;i<n;i++)pool[i].step(act+3*i,obs+44*i,rew+i,done+i,log+5*i);
}
extern "C" void close_env(){
    for(auto &e:pool)mj_deleteData(e.d);
    pool.clear();mj_deleteModel(model);
}

