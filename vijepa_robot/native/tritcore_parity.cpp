#include "core.h"
#include "tritcore.h"
#include <cassert>
#include <cmath>
int main(){
 const uint8_t w[]={0x24}; const float s[]={2},b[]={1},x[]={5,6,7};
 float y=0; const double xd[]={5,6,7};double yd=0;
 vr_layer l={3,1,w,1,s,b};
 assert(tc_abi_version()==0x00010000);
 assert(vr_dense(&l,x,&y,0));
 assert(tc_dot(TC_TRIT,w,sizeof(w),3,2,xd,&yd)==TC_OK);
 assert(std::abs(y-(yd+1))<1e-6);
}
