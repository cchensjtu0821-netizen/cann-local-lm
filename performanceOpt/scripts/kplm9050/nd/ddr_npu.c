#define _GNU_SOURCE
#include <sched.h>
#include "nd.h"
enum { REGIONS=8, REGION=64880640, LANE=REGION/4 };
static void verify(Graph *g, unsigned bytes, unsigned count, unsigned interleave, unsigned first) {
  const unsigned last=first?first-1:count-1;
  for(int j=0;j<REGIONS;j++)for(int c=0;c<4;c++){
    unsigned off=(interleave?(last*4+c)*bytes:c*LANE+last*bytes)+bytes-32;
    check(off<=REGION-32);
    const char *p=(const char *)g->in[j+1]+off;
    if(memcmp(p,(const char *)g->out[j]+c*32,32)){
      printf("mismatch region=%d core=%d off=%u\n",j,c,off);exit(4);
    }
  }
}
static void run(Graph *g,int round,int kb,int interleave,int frac,int loops){
   unsigned bytes=kb*1024, count=LANE/bytes/frac;
   check(bytes<=61440 && LANE%bytes==0 && count>0);
   unsigned first=round ? (37u*round+13u*kb+7u*interleave)%count:0;
   uint32_t pars[4]={bytes,count,interleave,first};
   memcpy(g->in[0],pars,sizeof(pars));
   for(int k=0;k<3;k++)execute(g);
   verify(g,bytes,count,interleave,first);
   double a=ms();
   for(int k=0;k<loops;k++)execute(g);
   double b=ms();
   verify(g,bytes,count,interleave,first);
   unsigned payload=4*REGIONS*count*bytes;
   printf("group=%d kb=%d stride=%d frac=%d first=%u bytes=%u loops=%d start=%.6f end=%.6f GBs=%.5f verified=1\n",
          round,kb,interleave,frac,first,payload,loops,a,b,payload/1e6*loops/(b-a));
}
int main(int argc,char **argv){
   setbuf(stdout,NULL);check(argc>=2 && !strncmp(argv[1],"ddrread",7));
   unsigned long mask=0x4000;
   check(sched_setaffinity(0,sizeof mask,(const cpu_set_t*)&mask)==0);
   initnn();Graph *g=loadgraph(0,argv[1]);
   printf("ports=%zu outputs=%zu\n",g->ni,g->no);
   check(g->ni==REGIONS+1 && g->no==REGIONS && g->size[0]==3072);
   for(int i=0;i<REGIONS;i++){
     check(g->size[i+1]==REGION && g->size[g->ni+i]==128);
     uint64_t *out=(uint64_t*)g->in[i+1];
     for(unsigned j=0;j<REGION/8;j++){
        uint64_t v=(1+j+(uint64_t)i*(REGION/8))*UINT64_C(0x9e3779b97f4a7c15);
        v=(v^(v>>30))*UINT64_C(0xbf58476d1ce4e5b9);
        v=(v^(v>>27))*UINT64_C(0x94d049bb133111eb);
        out[j]=v^(v>>31);
     }
   }
   const int kb[]={4,8,16,24,32,48,60};
   const int count=sizeof(kb)/sizeof(*kb);
   if(argc==5){
     int k=atoi(argv[2]),s=atoi(argv[3]),n=atoi(argv[4]);
     check(k>=1 && k<=60 && (s==0||s==1) && n>0 && n<=256);
     for(int r=0;r<5;r++)run(g,r,k,s,1,n);
   }else{
     int quick=getenv("QUICK")!=NULL;
     int n=quick?2:12;
     for(int r=0;r<(quick?1:5);r++){
       for(int j=0;j<count*2;j++){
         int i=((r%2?-j:j)+count*2+3*r)%(count*2);
         run(g,r,kb[i/2],i%2,1,n);
       }
       run(g,r,24,0,2,n);run(g,r,24,0,4,n);
     }
   }
   release(0);puts("PASS");return 0;
}
