// Memory traffic generators only. No model, no requests or tokens.
// Each CPU thread scans disjoint 512 KiB blocks of a shared 384 MiB payload.
// Count only complete blocks, checking all words. Include worker drain time.
#define _GNU_SOURCE
#define main cpu_standalone
#define check thread_check
#include "ddr_cpu.c"
#undef check
#undef main
#define main npu_standalone
#include "ddr_npu.c"
#undef main
static int run_phase,waiting;
static unsigned ticket;
static cpu_set_t allowed;
struct part {uint64_t completed;int good;};
static void *traffic(void *arg){
    struct part *p=(struct part *)arg;
    p->good=sched_setaffinity(0,sizeof allowed,&allowed)==0;
    __atomic_fetch_add(&waiting,1,__ATOMIC_RELEASE);
    while(!__atomic_load_n(&run_phase,__ATOMIC_ACQUIRE))usleep(50);
    while(__atomic_load_n(&run_phase,__ATOMIC_ACQUIRE)==1){
        unsigned b=__atomic_fetch_add(&ticket,1,__ATOMIC_RELAXED)%blocks;
        if(scan(data+(size_t)b*WORDS,0)!=expected[b]){p->good=0;break;}
        p->completed++;
    }
    return NULL;
}
static void trial(Graph *g,int round,int n,int loops){
    struct part counts[16]={0};
    pthread_t th[16];
    ticket=waiting=run_phase=0;
    for(int j=0;j<n;j++)thread_check(pthread_create(th+j,NULL,traffic,counts+j));
    while(__atomic_load_n(&waiting,__ATOMIC_ACQUIRE)!=n)usleep(50);
    const unsigned width=4096, tiles=LANE/width;
    uint32_t cfg[]={width,tiles,0,(uint32_t)(round*97+n*37)%tiles};
    memcpy(g->in[0],cfg,sizeof cfg);
    for(int j=0;j<5;j++)execute(g);
    verify(g,width,tiles,0,cfg[3]);
    double a=ms();
    __atomic_store_n(&run_phase,1,__ATOMIC_RELEASE);
    for(int j=0;j<loops;j++)execute(g);
    __atomic_store_n(&run_phase,2,__ATOMIC_RELEASE);
    uint64_t completed=0;
    for(int j=0;j<n;j++){
        thread_check(pthread_join(th[j],NULL));
        check(counts[j].good && counts[j].completed>0);
        completed+=counts[j].completed;
    }
    double b=ms();
    verify(g,width,tiles,0,cfg[3]);
    uint64_t cpu_bytes=completed*BLOCK,npu_bytes=(uint64_t)REGIONS*REGION*loops;
    printf("round=%d threads=%d loops=%d begin=%.6f end=%.6f cpu_bytes=%llu npu_bytes=%llu cpu_GBs=%.5f npu_GBs=%.5f total_GBs=%.5f verified=1\n",
      round,n,loops,a,b,(unsigned long long)cpu_bytes,(unsigned long long)npu_bytes,
      cpu_bytes/1e6/(b-a),npu_bytes/1e6/(b-a),(cpu_bytes+npu_bytes)/1e6/(b-a));
}
int main(int argc,char **argv){
    setbuf(stdout,NULL);
    int rounds=argc>1?atoi(argv[1]):3, loops=argc>2?atoi(argv[2]):48;
    check(rounds>0 && rounds<=5 && loops>0 && loops<=128);
    CPU_ZERO(&allowed);
    check(sched_getaffinity(0,sizeof allowed,&allowed)==0);
    CPU_CLR(14,&allowed);
    unsigned long mask=0x4000;
    check(sched_setaffinity(0,sizeof mask,(const cpu_set_t*)&mask)==0);
    blocks=384*MIB/BLOCK;
    thread_check(posix_memalign((void**)&data,128,(size_t)blocks*BLOCK));
    expected=malloc(blocks*sizeof *expected);
    check(expected);
    initialize();
    initnn();
    Graph *g=loadgraph(0,"ddrreada");
    check(g->ni==REGIONS+1 && g->no==REGIONS && g->size[0]==3072);
    for(int i=0;i<REGIONS;i++){
        check(g->size[i+1]==REGION && g->size[g->ni+i]==128);
        uint64_t *out=(uint64_t *)g->in[i+1];
        for(unsigned j=0;j<REGION/8;j++){
            uint64_t v=(1+j+(uint64_t)i*(REGION/8))*UINT64_C(0xd1342543de82ef95);
            v=(v^(v>>30))*UINT64_C(0xbf58476d1ce4e5b9);
            v=(v^(v>>27))*UINT64_C(0x94d049bb133111eb);
            out[j]=v^(v>>31);
        }
    }
    const int base[]={0,1,2,4,8},high[]={8,10,12,14,15};
    const int *threads=getenv("HIGH")?high:base;
    for(int r=0;r<rounds;r++)for(int j=0;j<5;j++)trial(g,r,threads[(r%2?4-j:(j+r)%5)],loops);
    release(0);free(data);free(expected);puts("PASS");return 0;
}
