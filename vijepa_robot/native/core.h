#ifndef VR_CORE_H
#define VR_CORE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {size_t in,out;const uint8_t *w;size_t bytes;const float *scale,*bias;} vr_layer;
typedef struct {vr_layer e1,e2,p1,p2,p3,g1,g2,d;} vr_model;
/* Caller owns buffers: hidden scratch arrays of at least h floats each.
   Returns 0 on error; never use partially computed output. */
int vr_dense(const vr_layer *l,const float *x,float *y,int relu);
int vr_encode(const vr_model *m,const float s[8],float z[32],float *tmp,size_t h);
int vr_predict(const vr_model *m,const float z[32],unsigned a,float out[32],float *tmp,float *tmp2,size_t h);
int vr_goal(const vr_model *m,const float s[8],const float lang[27],float out[32],float *tmp,size_t h);
int vr_decode(const vr_model *m,const float z[32],float out[8]);
/* Simulation safety gate: all times same monotonic clock, mm clearance.
   Hardware emergency stop must be independent. 0=STOP. */
unsigned vr_gate(unsigned requested,int armed,int estop,int sensors_valid,
                 uint32_t age_ms,uint32_t link_age_ms,float clearance_mm,float min_clearance_mm);
#ifdef __cplusplus
}
#endif
#endif
