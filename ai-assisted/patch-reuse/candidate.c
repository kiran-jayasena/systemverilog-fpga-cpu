/* AI-assisted standalone prototype; HWC, valid 3x3, stride 1. Not target firmware. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
void gather(const int8_t *a,size_t w,size_t c,size_t y,size_t x,int8_t *p){
 for(size_t r=0;r<3;r++) memcpy(p+r*3*c,a+((y+r)*w+x)*c,3*c);
}
void advance(const int8_t *a,size_t w,size_t c,size_t y,size_t x,int8_t *p){
 /* x is new window origin; caller must ensure x>0 and valid bounds. */
 for(size_t r=0;r<3;r++) {int8_t *q=p+r*3*c;memmove(q,q+c,2*c);memcpy(q+2*c,a+((y+r)*w+x+2)*c,c);}
}
/* Little-endian logical lanes; zero-fill tails. No MMIO assumptions. */
uint32_t pack4(const int8_t *p,size_t n){uint32_t v=0;for(size_t i=0;i<n&&i<4;i++)v|=(uint32_t)(uint8_t)p[i]<<(8*i);return v;}
static int32_t lane(uint32_t v,size_t i){uint32_t b=(v>>(8*i))&255u;return b<128?(int32_t)b:(int32_t)b-256;}
uint32_t dot4(uint32_t acc,uint32_t a,uint32_t b){for(size_t i=0;i<4;i++)acc+=(uint32_t)(lane(a,i)*lane(b,i));return acc;}
uint32_t patch_dot(const int8_t *p,const int8_t *k,size_t n,uint32_t acc){for(size_t i=0;i<n;){size_t m=n-i<4?n-i:4;acc=dot4(acc,pack4(p+i,m),pack4(k+i,m));i+=m;}return acc;}
/* Caller provides valid HWC input, 9*c weights per filter, 9*c scratch,
 * and (h-2)*(w-2)*filters output words; dimensions/products must fit size_t.
 * Output layout Y,X,F; bias is represented as unsigned 32-bit bit pattern. */
void conv_reuse(const int8_t *a,size_t h,size_t w,size_t c,const int8_t *k,size_t filters,const uint32_t *bias,int8_t *p,uint32_t *out){
 if(h<3||w<3||!c||!filters)return;
 for(size_t y=0;y<h-2;y++)for(size_t x=0;x<w-2;x++){
 if(x==0)gather(a,w,c,y,x,p);else advance(a,w,c,y,x,p);
 for(size_t f=0;f<filters;f++)*out++=patch_dot(p,k+f*9*c,9*c,bias?bias[f]:0u);
 }}
