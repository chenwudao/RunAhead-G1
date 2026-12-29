// Reuse the exact V2 controller and dynamics. Each branch supplies joint residuals
// plus Cartesian landing offsets expressed in the root heading frame.
#include "roll.cpp"
inline int contacts(mjModel *m,mjData *d){
    int bits=0;
    for(int i=0;i<d->ncon;i++){
        auto &c=d->contact[i];
        if(c.efc_address<0)continue;
        int b=m->geom_bodyid[c.geom[0]],e=m->geom_bodyid[c.geom[1]];
        if(b&&e)continue;
        if(b+e==7)bits|=1;
        if(b+e==13)bits|=2;
    }
    return bits;
}
extern "C" void ensemble(mjModel** models,mjData* initial,mjData** pool,int threads,int n,int horizon,
                       const Course* t,const double* plans,const int* ids,const double* base,
                       const double* scales,const double* residual,float* weights,
                       const float* prev,double* out){
    #pragma omp parallel for num_threads(threads) schedule(dynamic,1)
    for(int i=0;i<n;i++){
        const int world=i%3;
        mjModel *m=models[world];
        const Course* ctx=t+world;
        mjData* d=pool[omp_get_thread_num()];
        mj_copyData(d,m,initial);
        d->xfrc_applied[16*6+1]=out[i*40];
        float obs[74],h1[512],h2[256],h3[128],act[21];
        std::copy(prev,prev+21,act);
        double *q=d->qpos,*u=d->qvel;
        double s,e,g,lo=10,up=1,peak=0,cost=0;
        ctx->pose(q[0],q[1],s,e,g);
        int status=0,steps=0,mask=contacts(m,d),events=0;
        double *info=out+i*40;
        std::fill(info,info+40,0.);
        double last[2]={-1,-1};

        for(int k=0;k<horizon;k++){
            if(k==int(ctx->persist))mju_zero(d->xfrc_applied,6*m->nbody);
            const double* a=plans+static_cast<long>(i*horizon+k)*27;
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
            for(int l=0;l<10;l++){
                mj_step(m,d);
                int next=contacts(m,d);
                if(next!=mask){
                    for(int leg=0;leg<2 && events<4;leg++){
                        if((next&(1<<leg)) && !(mask&(1<<leg)) && .02*k+.002*l-last[leg]>.14){
                            last[leg]=.02*k+.002*l;
                            double *ev=info+12+events*7;
                            auto foot=d->xpos+3*(leg==0?7:13);
                            ev[0]=.02*k+.002*(l+1);ev[1]=leg+1;ev[2]=foot[0];ev[3]=foot[1];
                            ev[4]=q[0];ev[5]=q[1];ev[6]=u[1];
                            events++;
                        }
                    }
                    mask=next;
                }
            }
            ctx->pose(q[0],q[1],s,e,g);
            double z=q[2]-g,c=1-2*(q[4]*q[4]+q[5]*q[5]);
            lo=min(lo,z);up=min(up,c);peak=max(peak,fabs(e));
            cost+=std::max(0.,.67-z)+std::max(0.,.87-c);
            steps++;
            if(!std::isfinite(s+e+z+c)||z<.42||c<.48){status=1;break;}
            if(fabs(e)>1.10){status=2;break;}
            if(s>=16){status=3;break;}
        }
        double result[]={s,e,lo,up,peak,double(status),double(steps),u[1],cost,q[2]-g};
        std::copy(result,result+10,info);
        info[10]=u[0];info[11]=events;
    }
}
