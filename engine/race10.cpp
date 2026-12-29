#include "roll.cpp"
inline double sat(double x,double r=1){return std::clamp(x,-r,r);}
extern "C" void stabilize(mjModel*m,mjData*d,const double*p,double force,double age,double*a){
    mj_kinematics(m,d);mj_comPos(m,d);mj_comVel(m,d);mj_subtreeVel(m,d);
    double *q=d->qpos,*v=d->qvel;
    double vy=d->subtree_linvel[4],y=d->subtree_com[4],roll=2*(q[3]*q[4]+q[5]*q[6]);
    double f=sat(force/550),gain=std::clamp((68-age)/18,0.,1.);
    double capture=sat(vy*.70+y*.65+f*.55);
    double tilt=sat(3*roll+.32*v[3]);
    double drive=sat(vy*.77+y*1.5);
    double risk=sat(fabs(capture)+.4*fabs(tilt)+.20*fabs(y));
    a[0]=3.7+gain*std::clamp(p[0]*risk,-1.55,0.);
    a[1]=gain*sat(p[1]*drive+p[2]*tilt,.75);
    a[2]=gain*sat(p[3]*drive+p[4]*tilt+p[5]*f,.75);
    for(int l=0;l<2;l++){
        double *foot=d->xpos+3*(7+6*l);
        double swing=std::clamp((foot[2]-.055)/.115,0.,1.);
        double err=sat((y+.25*vy+.15*f-foot[1]+(l?-.105:.105))*2.5);
        double side=l?-1:1;
        double *u=a+6+l*6;
        u[0]=gain*sat(p[6]*risk+p[7]*capture*side,.33);
        u[1]=gain*sat(swing*(p[8]*err+p[9]*capture)+(1-swing)*p[10]*capture+
                  p[11]*tilt+p[12]*f+p[13]*y,.47);
        u[2]=gain*sat(p[14]*drive+p[15]*tilt,.25);
        u[3]=gain*sat(p[16]*risk+p[17]*side*capture,.32);
        u[4]=gain*sat(p[18]*risk+p[19]*side*capture,.25);
        u[5]=gain*sat(p[20]*capture+p[21]*tilt+p[22]*f,.22);
        a[19+4*l]=gain*sat(p[23]*capture*side+p[24]*risk,.58);
        a[20+4*l]=gain*sat(p[25]*capture+p[26]*tilt+p[27]*f,.58);
    }
    a[18]=gain*sat(p[28]*capture+p[29]*tilt,.28);
}
extern "C" void assess(mjModel* m,mjData** initial,mjData** pool,int threads,int n,int horizon,
                       const Course* t,const double* params,const int* ids,const double* base,
                       const double* scales,const double* residual,float* weights,
                       const float* prev,double* out){
    #pragma omp parallel for num_threads(threads) schedule(dynamic,1)
    for(int i=0;i<n;i++){
        double* info=out+i*12;
        int index=int(info[0]);
        const Course* ctx=t+index;
        mjData* d=pool[omp_get_thread_num()];
        mj_copyData(d,m,initial[index]);
        const double* p=params+int(info[1])*30;
        double force=info[2],duration=info[3],age=info[4],measured=info[5];
        float obs[74],h1[512],h2[256],h3[128],act[21];
        std::copy(prev+index*21,prev+index*21+21,act);
        double *q=d->qpos,*u=d->qvel;
        double s,e,g,lo=10,up=1,peak=0,cost=0;
        ctx->pose(q[0],q[1],s,e,g);
        int status=0,steps=0;
        for(int k=0;k<horizon;k++){
            double a[27]={};
            stabilize(m,d,p,k==0?measured:(k<=duration?force:0.),age+k,a);
            d->xfrc_applied[16*6+1]=k<duration?force:0.;
            double angle=ctx->radius>0?std::clamp((s+.9-ctx->entry)/ctx->radius,0.,M_PI_2):0.;
            double heading=atan2(2*(q[3]*q[6]+q[4]*q[5]),1-2*(q[5]*q[5]+q[6]*q[6]));
            double ff=(angle>0&&angle<M_PI_2)?a[0]/ctx->radius:0;
            double yaw=std::clamp(ff+2.1*remainder(angle-heading,2*M_PI)-.65*e,-.75,.75);
            for(int j=0;j<3;j++)obs[j]=u[3+j];
            obs[3]=2*(-q[6]*q[4]+q[3]*q[5]);
            obs[4]=-2*(q[6]*q[5]+q[3]*q[4]);
            obs[5]=1-2*(q[3]*q[3]+q[6]*q[6]);
            obs[6]=2*a[0];obs[7]=2*a[2];obs[8]=2*std::clamp(yaw+a[1],-.75,.75);
            for(int j=0;j<21;j++){
                obs[9+ids[j]]=q[j+7]-base[j];
                obs[30+ids[j]]=.05*u[j+6];
                obs[51+j]=act[j];
            }
            double phase=2*M_PI*(ctx->phase+d->time/ctx->period);
            obs[72]=sin(phase);obs[73]=cos(phase);
            float* w=dense(obs,h1,weights,74,512,true);
            w=dense(h1,h2,w,512,256,true);
            w=dense(h2,h3,w,256,128,true);
            dense(h3,act,w,128,21,false);
            for(int j=0;j<21;j++){
                double off=0;
                for(int l=0;l<3;l++)off+=residual[3*j+l]*a[l+3];
                d->ctrl[j]=base[j]+scales[j]*act[ids[j]]+off+a[6+j];
            }
            for(int l=0;l<20;l++)mj_step(m,d);
            ctx->pose(q[0],q[1],s,e,g);
            double z=q[2],c=1-2*(q[4]*q[4]+q[5]*q[5]);
            lo=min(lo,z);up=min(up,c);peak=max(peak,fabs(e));
            cost+=.55*fabs(e)+.16*fabs(u[1])+2*max(0.,.88-c)+3*max(0.,.62-z);
            steps++;
            if(!std::isfinite(s+e+z+c)||z<.42||c<.48){status=1;break;}
            if(fabs(e)>1.10){status=2;break;}
        }
        double result[]={s,e,lo,up,peak,double(status),double(steps),u[1],cost,q[2],u[0],d->subtree_linvel[4]};
        std::copy(result,result+12,info);
    }
}
