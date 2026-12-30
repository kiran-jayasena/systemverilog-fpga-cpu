#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
void gather(const int8_t*,size_t,size_t,size_t,size_t,int8_t*);
uint32_t patch_dot(const int8_t*,const int8_t*,size_t,uint32_t);
void conv_reuse(const int8_t*,size_t,size_t,size_t,const int8_t*,size_t,const uint32_t*,int8_t*,uint32_t*);
enum { H=32,W=32,C=16,F=4,N=(H-2)*(W-2)*F };
static int8_t a[H*W*C],k[F*9*C],p[9*C];
static uint32_t b[N],r[N];
static void baseline(void){size_t i=0;for(size_t y=0;y<H-2;y++)for(size_t x=0;x<W-2;x++){gather(a,W,C,y,x,p);for(size_t f=0;f<F;f++)b[i++]=patch_dot(p,k+f*9*C,9*C,0);}}
static void reuse(void){conv_reuse(a,H,W,C,k,F,NULL,p,r);}
static uint64_t now(void){struct timespec t;if(clock_gettime(CLOCK_MONOTONIC,&t))return 0;return (uint64_t)t.tv_sec*1000000000u+t.tv_nsec;}
static uint64_t measure(void (*fn)(void)){uint64_t s=now();for(int i=0;i<20;i++)fn();return now()-s;}
int main(void){uint32_t seed=123;for(size_t i=0;i<sizeof a;i++){seed=seed*1664525u+1013904223u;a[i]=(int8_t)((int)(seed>>24)-128);}for(size_t i=0;i<sizeof k;i++){seed=seed*1664525u+1013904223u;k[i]=(int8_t)((int)(seed>>24)-128);}baseline();reuse();if(memcmp(b,r,sizeof b))return 1;puts("pair,baseline_ns,reuse_ns");for(int i=0;i<5;i++){uint64_t x,y;if(i%2){y=measure(reuse);x=measure(baseline);}else{x=measure(baseline);y=measure(reuse);}if(memcmp(b,r,sizeof b))return 1;printf("%d,%llu,%llu\n",i+1,(unsigned long long)x,(unsigned long long)y);}return 0;}
