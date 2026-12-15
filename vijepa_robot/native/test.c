#include "core.h"
#include <assert.h>
#include <math.h>
int main(void){
 uint8_t w[]={0x24};float scale[]={2},bias[]={1},x[]={5,6,7},y[]={0};
 vr_layer l={3,1,w,1,scale,bias};
 assert(vr_dense(&l,x,y,0)&&y[0]==5);
 w[0]=0x27;assert(!vr_dense(&l,x,y,0));
 assert(vr_gate(1,1,0,1,10,10,300,200)==1);
 assert(!vr_gate(1,1,1,1,10,10,300,200));
 assert(!vr_gate(1,1,0,1,101,10,300,200));
 assert(!vr_gate(1,1,0,1,10,251,300,200));
 assert(!vr_gate(1,1,0,1,10,10,NAN,200));
 assert(!vr_gate(1,1,0,1,10,10,100,200));
 return 0;
}
