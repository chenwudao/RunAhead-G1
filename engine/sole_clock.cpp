// Absolute wall-clock deadlines. No mutex, planner, ROS, or GPU call in this loop.
#include <mujoco/mujoco.h>
#include <time.h>
#include <cerrno>
#include <cmath>
#include <cstdint>
static inline int64_t mono(){
    timespec t; clock_gettime(CLOCK_MONOTONIC,&t);
    return int64_t(t.tv_sec)*1000000000LL+t.tv_nsec;
}
extern "C" void paced(mjModel *m,mjData *d,int64_t t0,int64_t* log,double* sample){
    // Ground reaction from virtual foot load cells, never the applied force field.
    double hist[301]={};int count[301]={}; double grf[3]={},sliding=0,traction=0,maxratio=0;
    for(int i=0;i<20;i++){
        mj_step(m,d);
        for(int j=0;j<d->ncon;j++){
            const auto& c=d->contact[j];
            int a=m->geom_bodyid[c.geom[0]],b=m->geom_bodyid[c.geom[1]];
            if((a && b)||c.efc_address<0)continue;
            int id=a+b;
            if(id!=7 && id!=13)continue;
            double load[6],world[3],twist[6],arm[3],tangent[3];
            mj_contactForce(m,d,j,load);
            mju_mulMatTVec3(world,c.frame,load);
            for(int k=0;k<3;k++)grf[k]+=(a?-1.:1.)*world[k];
            if(load[0]<20)continue;
            mj_objectVelocity(m,d,mjOBJ_BODY,id,twist,0);
            mju_sub3(arm,c.pos,d->xipos+3*id);
            mju_cross(tangent,twist,arm);
            double slip=hypot(tangent[0]+twist[3],tangent[1]+twist[4]);
            double ratio=hypot(load[1],load[2])/load[0];
            if(slip>.30 && ratio>.04 && ratio<.3){
                int bin=int(round(ratio*1000));
                hist[bin]+=load[0];count[bin]++;
            }
            if(slip>.14){
                sliding+=load[0];traction+=ratio*load[0];
                if(ratio>maxratio)maxratio=ratio;
            }
        }
        if(i==19){
            mj_kinematics(m,d);mj_comPos(m,d);mj_comVel(m,d);mj_subtreeVel(m,d);
            for(int k=0;k<3;k++){sample[k]=d->subtree_linvel[3+k];sample[k+3]=grf[k]/20.;}
            sample[6]=sliding/20.;sample[7]=sliding?traction/sliding:0;sample[8]=maxratio;
            // Repeated kinetic plateaux distinguish sticking and mixed dry/wet sole contacts.
            int peak=0;
            for(int z=50;z<300;z++) if(count[z]>=3 && hist[z]>hist[peak])peak=z;
            sample[9]=peak*.001;sample[10]=hist[peak];sample[11]=count[peak];
        }
        if(!log)continue;
        auto due=t0+1000000LL*(i+1);
        auto ifsleep=due-75000;
        if(mono()<ifsleep){
            timespec req{time_t(ifsleep/1000000000),long(ifsleep%1000000000)};
            while(clock_nanosleep(CLOCK_MONOTONIC,TIMER_ABSTIME,&req,nullptr)==EINTR){}
        }
        while(mono()<due){}
        log[i]=mono();
    }
}
