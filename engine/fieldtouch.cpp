// Post-run contact audit only. This module is not linked into either planner.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
extern "C" void integrate(mjModel*m,mjData*d,int ice,double* y){
    for(int i=0;i<20;i++){
        mj_step(m,d);
        double* p=y+i*11;
        std::fill(p,p+11,0.);
        for(int j=0;j<d->ncon;j++){
            const auto &c=d->contact[j];
            if(c.efc_address<0)continue;
            int b1=m->geom_bodyid[c.geom[0]],b2=m->geom_bodyid[c.geom[1]];
            if(b1&&b2)continue;
            int id=b1+b2;
            if(id!=7&&id!=13)continue;
            double f[6];
            mj_contactForce(m,d,j,f);
            p[id==7?0:1]+=f[0];
            if(ice>=0&&((c.geom[0]>=ice&&c.geom[0]<ice+3)||(c.geom[1]>=ice&&c.geom[1]<ice+3)))p[2]+=f[0];
        }
        // Use the same pre-integration kinematic frame for both feet and pelvis.
        auto root=d->xpos+3,mat=d->xmat+9;
        const double norm=std::max(1e-8,hypot(mat[0],mat[3]));
        for(int k=0;k<2;k++){
            const double* foot=d->xpos+(k?39:21);
            p[3+3*k]=foot[0];p[4+3*k]=foot[1];
            p[5+3*k]=((foot[1]-root[1])*mat[0]-(foot[0]-root[0])*mat[3])/norm;
        }
        p[9]=root[0];p[10]=root[1];
    }
}
