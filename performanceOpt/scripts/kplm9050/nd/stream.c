#define _GNU_SOURCE
#include <sched.h>
#include "nd.h"
enum { BANK=15335424, SLAB=24576 };
typedef struct {int mode,tiles,hot;} Spec;
static uint32_t reference(const unsigned char *data, int lane, Spec s){
    uint32_t sum=0;
    for(int layer=0;layer<28;layer++){
        const unsigned char *p=data+layer*BANK+(((s.hot?0:s.tiles-1)*4+lane)*12+11)*SLAB;
        if(!s.mode){
            uint32_t x; memcpy(&x,p,4); sum+=x;
        }else{
            for(int k=0;k<4;k++)for(int i=0;i<16;i++){
                int v=p[k*384*16+i];
                sum+=((v&15)^8)-8+((v>>4)^8)-8;
            }
        }
    }
    return sum;
}
int main(int argc,char**argv){
    setbuf(stdout,NULL);
    check(argc==2 && !strncmp(argv[1],"stream",6));
    unsigned long cpu=0x4000;
    check(sched_setaffinity(0,sizeof cpu,(const cpu_set_t*)&cpu)==0);
    initnn();
    Graph *g=loadgraph(0,argv[1]);
    printf("ports=%zu->%zu sizes",g->ni,g->no);
    for(int i=0;i<g->ni+g->no;i++)printf(" %zu",g->size[i]);
    puts("");
    check(g->ni==30 && g->no==1 && g->size[0]==3072 && g->size[1]==36864 && g->size[30]==3072);
    const unsigned char *data=readmap("nd/banks.bin",(size_t)BANK*28);
    for(int i=0;i<28;i++){check(g->size[2+i]==BANK);memcpy(g->in[2+i],data+i*BANK,BANK);}
    memset(g->in[0],0,3072);
    memset(g->in[1],1,36864);
    const Spec tests[]={{0,13,0},{1,13,0},{2,13,0},{2,7,0},{1,7,0},{0,7,0},{0,1,0},{1,1,0},{2,1,0},{2,13,1},{1,13,1},{0,13,1}};
    unsigned m=sizeof(tests)/sizeof(*tests);
    int n=getenv("QUICK")?2:24, repeats=getenv("QUICK")?1:6;
    for(int r=0;r<repeats;r++)for(unsigned j=0;j<m;j++){
        Spec s=tests[(j*(r%2?m-1:1)+(r*5)%m)%m];
        uint16_t ctrl[3]={s.mode,s.tiles,s.hot};memcpy(g->in[1],ctrl,sizeof ctrl);
        uint32_t expected[4];
        for(int lane=0;lane<4;lane++)expected[lane]=reference(data,lane,s);
        for(int warm=0;warm<5;warm++)execute(g);
        double begin=ms();
        for(int t=0;t<n;t++)execute(g);
        double elapsed=ms()-begin;
        printf("run=%d mode=%d tiles=%d hot=%d n=%d mean_ms=%.7f samples=",r,s.mode,s.tiles,s.hot,n,elapsed/n);
        for(int lane=0;lane<4;lane++){
            uint32_t got;memcpy(&got,(unsigned char*)g->out[0]+lane*768,4);
            printf("%08x/%08x ",got,expected[lane]);
            check(got==expected[lane]);
        }
        puts("");
    }
    release(0);puts("PASS");return 0;
}
