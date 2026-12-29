#include "sole_clock.cpp"
#include <omp.h>
#include <algorithm>
extern "C" void fleet(int n,mjModel** m,mjData** ds,const double* u,const double* fy,double* y){
 #pragma omp parallel for schedule(static) num_threads(16)
 for(int i=0;i<n;i++){
   auto d=ds[i];auto p=y+76*i;
   mju_copy(d->ctrl,u+21*i,21);
   d->xfrc_applied[16*6+1]=fy[i];
   paced(m[i],d,0,nullptr,p+55);
   mju_copy(p,d->qpos,28);mju_copy(p+28,d->qvel,27);
   mju_copy(p+67,d->xpos+3*7,3);mju_copy(p+70,d->xpos+3*13,3);
   p[73]=p[74]=0.;
   for(int j=0;j<d->ncon;j++){
     auto& c=d->contact[j];if(c.efc_address<0)continue;
     int a=m[i]->geom_bodyid[c.geom[0]],b=m[i]->geom_bodyid[c.geom[1]];
     if(a&&b)continue;
     if(a+b==7||a+b==13){double f[6];mj_contactForce(m[i],d,j,f);p[a+b==7?73:74]+=f[0];}
   }
   p[75]=d->time;
 }
}
