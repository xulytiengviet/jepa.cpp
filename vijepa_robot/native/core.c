#include "core.h"
#include <math.h>
#include <string.h>
int vr_dense(const vr_layer *l,const float *x,float *y,int relu){
 if(!l||!x||!y||!l->w||!l->scale||!l->bias||!l->in||!l->out||l->in>1048576||l->out>1048576)return 0;
 const size_t stride=(l->in+3)/4;
 if(l->out>SIZE_MAX/stride||l->bytes!=stride*l->out)return 0;
 for(size_t i=0;i<l->in;i++)if(!isfinite(x[i]))return 0;
 for(size_t r=0;r<l->out;r++){
  const uint8_t *w=l->w+r*stride;double acc=0;
  if(!isfinite(l->scale[r])||l->scale[r]<=0||!isfinite(l->bias[r]))return 0;
  if(l->in%4 && (w[stride-1]>>(2*(l->in%4))))return 0;
  for(size_t i=0;i<l->in;i++){
   unsigned q=(w[i/4]>>(2*(i%4)))&3u;
   if(q==3)return 0;
   acc+=(double)x[i]*((int)q-1);
  }
  float v=(float)(acc*l->scale[r]+l->bias[r]);if(!isfinite(v))return 0;
  y[r]=relu&&v<0?0:v;
 }
 return 1;
}
static int shape(const vr_layer *l,size_t in,size_t out){return l->in==in&&l->out==out;}
int vr_encode(const vr_model *m,const float s[8],float z[32],float *tmp,size_t h){
 if(!m||m->e1.out>h||!shape(&m->e1,8,m->e1.out)||!shape(&m->e2,m->e1.out,32))return 0;
 return vr_dense(&m->e1,s,tmp,1)&&vr_dense(&m->e2,tmp,z,0);
}
int vr_predict(const vr_model *m,const float z[32],unsigned a,float out[32],float *tmp,float *tmp2,size_t h){
 if(!m||!z||a>4||m->p1.out>h||m->p2.out>h||!shape(&m->p1,37,m->p1.out)||!shape(&m->p2,m->p1.out,m->p2.out)||!shape(&m->p3,m->p2.out,32))return 0;
 float x[37]={0};memcpy(x,z,32*sizeof(float));x[32+a]=1;
 return vr_dense(&m->p1,x,tmp,1)&&vr_dense(&m->p2,tmp,tmp2,1)&&vr_dense(&m->p3,tmp2,out,0);
}
int vr_goal(const vr_model *m,const float s[8],const float lang[27],float out[32],float *tmp,size_t h){
 if(!m||!s||!lang||m->g1.out>h||!shape(&m->g1,35,m->g1.out)||!shape(&m->g2,m->g1.out,32))return 0;
 float x[35];memcpy(x,s,8*sizeof(float));memcpy(x+8,lang,27*sizeof(float));
 return vr_dense(&m->g1,x,tmp,1)&&vr_dense(&m->g2,tmp,out,0);
}
int vr_decode(const vr_model *m,const float z[32],float out[8]){return m&&shape(&m->d,32,8)&&vr_dense(&m->d,z,out,0);}
unsigned vr_gate(unsigned a,int armed,int estop,int valid,uint32_t age,uint32_t link,float clear,float limit){
 if(a>4||!armed||estop||!valid||age>100||link>250||!isfinite(clear)||!isfinite(limit)||limit<=0||clear<limit)return 0;
 return a;
}
