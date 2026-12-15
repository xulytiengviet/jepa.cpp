#include "core.h"
#include "micro_weights.h"
#include <assert.h>
#include <math.h>
int main(void){
 float s[8]={.5f,.5f,.5f,.5f,.5f,.5f,.25f,.25f}, z[32],p[32],g[32],d[8],lang[27]={0};
 static float a[VR_HIDDEN],b[VR_HIDDEN];
 lang[0]=1;
 assert(vr_encode(&vr_weights,s,z,a,VR_HIDDEN));
 assert(vr_predict(&vr_weights,z,1,p,a,b,VR_HIDDEN));
 assert(vr_goal(&vr_weights,s,lang,g,a,VR_HIDDEN));
 assert(vr_decode(&vr_weights,p,d));
 for(int i=0;i<8;i++)assert(isfinite(d[i]));
 return 0;
}
