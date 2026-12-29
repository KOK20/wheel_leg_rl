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




static int edge_task,variant;
constexpr bool finish=true;
struct Env {
    mjModel *model;
    mjData *d,*cache[3]={};
    mt19937 rng;
    int B,wl,wr,k,end,map,pulse,start,steady,flight;
    double last_center,last_forward;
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
            if(strike && k>start+12)k=0;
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
        B=mj_name2id(model,mjOBJ_BODY,"trunk");
        wl=mj_name2id(model,mjOBJ_GEOM,"left_tire_collision");
        wr=mj_name2id(model,mjOBJ_GEOM,"right_tire_collision");
        if(!cache[stage])cache[stage]=mj_makeData(model);
        d=cache[stage];mj_resetData(model,d);
        fill_n(old,6,0.);
        peak=0; steady=flight=0;last_center=last_forward=0.;
        v=uniform(.42,.94)*(uniform(0,1)<.30?-1:1);
        if(uniform(0,1)<.18)v=neutral;
        start=k=-int(uniform(50,105));
        end=234;
        pulse=int(uniform(52,101));
        fy=uniform(-3.4,3.4)*(uniform(0,1)<.29);
        angle=uniform(-3.14,3.14);
        double x=0,y=0;
        if(uniform(0,1)>.23){
            x=uniform(-1.75,1.75);y=uniform(-1.75,1.75);
        }
        if(edge_task){
            start=k=-330;
            angle=0; x=y=fy=0;
            v=uniform(.58,1.025);
            edge=uniform(.30,.60);
            const bool single=map<(variant==8?1:2);
            double length=.193;
            double shift=single?(uniform(0.,1.)<.5?-1:1)*.092:0.;
            double height=uniform(.026,.057+.002*stage);
            double a=single?0.:(uniform(0.,1.)<.5?-1:1)*uniform(.185,.625+.075*stage);
            end=259;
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
            double u=k<0?0.:tanh(act[j]),base=act[3+j];
            double adapt=hit?act[6+j]:0.;
            for(int side : {1,-1}){
                int i=j+(side==1?0:3);
                double a=side*(clip(base+side*gain[j]*u,1.)+(jump?act[6+j]:adapt));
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
        const bool balanced=both>1./6 && m[8]>.98481 && abs(rate)<1.25 && diff<.55;
        steady=balanced?min(54,steady+1):0;
        double R=.25-.035*energy-.09*slew-.20*min(1.,work);
        if(edge_task && k>=0){
            const double x=min(d->geom_xpos[3*wl],d->geom_xpos[3*wr])-edge;
            const double y=d->qpos[1];
            // Approximate time to leave the corridor at the current lateral velocity.
            const double e1=y+.24*vy, e2=e1+.28*clamp(vx,.15,1.3)*sin(err+.10*rate);
            const double lane=exp(-sq(e1/.23)-sq((err+.092*rate)/.32));
            const int tuck=variant==8?64:74;
            const double rise=clamp((k-tuck+9.)/55.,0.,1.);
            const double advance=clamp((x+.12)/.62,0.,1.);
            const double center=1.-min(1.,(abs(leg)+.38*asym)/1.64);
            const double supported=both*upright;
            // Forward displacement is measured at the trailing wheel. Credit for
            // sliding on the belly decays as soon as the tuck phase ends.
            R+=.88*lane+.38*level-.28*min(3.,abs(rate)/2.)
              -.39*min(3.,abs(roll+.04*wx)/.145)-.29*min(3.,abs(y+.16*vy)/.21);
            R+=1.65*advance*((1.-rise)+rise*supported)*lane;
            if(k>0)R+=19.*(advance-last_forward)*(1.-.85*rise+rise*supported);
            if(k>=tuck-10){
                // Dense, signed leg recovery, followed by a sustained rolling bonus.
                R+=44.*(center-last_center)+rise*(2.25*center+1.7*upright+2.7*supported+
                    1.45*tracking*lane+1.30*steady/54.-.58*min(3.,slip/1.4)
                    -.65*min(3.,diff/.6)-.33*side-.52*min(3.,abs(pitchrate)/3.));
                if(k>126 && x<.075)R-=1.75;
                if(k>135 && d->qpos[2]<.08)R-=1.55;
            }
            // Reward crossing with the trailing wheel and keeping the recovered heading.
            // Compute these terms only for training, without passing truth to the policy.
            const double future=clamp((k-30.)/92.,0.,1.);
            const double align=exp(-sq(e2/.24)-sq(err/.23)-.4*sq(rate/1.3));
            const double guard=clamp((abs(e2)-.22)/.20,0.,2.);
            R+=1.7*lane+future*(3.4*align+1.8*lane*tracking-3.1*guard
              -1.1*min(3.,abs(err+.1*rate)/.29)-.65*min(3.,abs(vy)/.36));
            if(k>=100)R+=2.4*clamp((x-.28)/.45,0.,1.)*(.25+.75*both)*lane
                          +1.2*min(1.,steady/36.)-.85*min(4.,sq(asym/.23));
            if(k>=end)R+=x>.48 && abs(e2)<.37 && abs(err)<.28 && steady>=27?98.:-45.;
            if(abs(y)>.50)R-=165.;
            last_center=center;last_forward=advance;
        }else if(!edge_task && k>=0){
            if(load[0]+load[1]<1.)flight++;else flight=0;
            peak=max(peak,d->qpos[2]-base_z);
            R+=1.1*exp(-sq((roll+.055*wx)/.085))+.55*level+.46*tracking
                -.38*min(3.,abs(rate)/1.1)-.26*min(3.,abs(err)/.20);
            if(k<74)R+=.65*clamp(peak/.10,0.,1.)+.32*clamp(flight/15.,0.,1.);
            if(k>=72){
                double w=clamp((k-72.)/46.,0.,1.);
                R+=w*(2.1*both*upright+1.1*tracking+1.25*steady/54.-.75*side
                    -.21*min(3.,slip)-.28*min(3.,abs(pitchrate)/2.));
                R-=.39*min(3.,sq(wx/2.))+.32*min(3.,sq((roll+.065*wx)/.16));
            }
            if(k>=end)R+=steady>=45 && peak>.055?32.:-25.;
        }
        *done=fell||abs(d->qpos[1])>.50||k>=end||max(abs(d->qpos[0]),abs(d->qpos[1]))>4.24;
        *rew=.085*(R-(fell?245.:0.));
        logs[0]=abs(err);logs[1]=fell;logs[2]=abs(roll);logs[3]=steady;logs[4]=abs(pitch);logs[5]=both;
        if(*done)reset(o);else observe(o);
    }
};
static vector<Env> pool;
extern "C" void curriculum(int i){stage=i;}
extern "C" int init(const char* path,int size,int seed,int threads,float* o,int task){
    variant=task;edge_task=task?3:0;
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
