// Kirin 9050. All visual feature extraction, including patchification, runs on HIAI_F.
#define _GNU_SOURCE
#include <sched.h>
#include "../../nd.h"
enum { INPUT=3*512*512, PATCH=1024*768, OUTPUT=64*1536 };
static H original[14];
// Synchronous encoder layers reuse the same compiled block. Each instance
// retains distinct weight handles and its own output for the next layer.
static Graph *instance(int l,const char *name,int share){
    if(!share || l<2 || l==13)return loadgraph(l,name);
    Graph *g=graphs+l,*base=graphs+1;
    g->ex=base->ex;g->ni=base->ni;g->no=base->no;
    memcpy(g->size,base->size,sizeof g->size);
    for(size_t j=1;j<=g->ni;j++){
        H d=j<g->ni?Executor_CreateInputTensorDesc(g->ex,j):Executor_CreateOutputTensorDesc(g->ex,0);
        check(d);size_t n=0;ok(TensorDesc_GetByteSize(d,&n));check(n==g->size[j]);
        H t=Tensor_Create(device,d);check(t);TensorDesc_Destroy(&d);
        half *b=Tensor_GetDataBuffer(t);check(b);
        if(j<g->ni){g->in[j]=b;g->inputs[j]=t;}else{g->out[0]=b;g->outputs[0]=t;}
    }
    return g;
}
static void dispose(int l,int share){
    Graph *g=graphs+l;
    if(!share || l<2 || l==13){g->inputs[0]=original[l];release(l);return;}
    for(size_t j=1;j<g->ni;j++)Tensor_Destroy(g->inputs+j);
    Tensor_Destroy(g->outputs);memset(g,0,sizeof *g);
}
static const char* labels[14]={"patch","b00","b01","b02","b03","b04","b05","b06","b07","b08","b09","b10","b11","bridge"};
static void params(Graph* g,int i) {
    size_t bytes=0;
    for(int j=1;j<g->ni;j++)bytes+=g->size[j];
    char name[128];snprintf(name,sizeof(name),"assets/%s.bin",labels[i]);
    const char *p=readmap(name,bytes);size_t at=0;
    for(int j=1;j<g->ni;j++){
        memcpy(g->in[j],p+at,g->size[j]);at+=g->size[j];
    }
    check(!munmap((void*)p,bytes));
}
int main(int argc,char**argv){
    setbuf(stdout,NULL);check(argc<=3);
    const char *prefix=argc>1?argv[1]:"vna";
    int rounds=argc>2?atoi(argv[2]):1;
    int audit=getenv("AUDIT")!=NULL;
    check(rounds>=1&&rounds<=50&&strlen(prefix)<20);
    int stop=getenv("STOP")?atoi(getenv("STOP")):13;
    check(stop>=0&&stop<=13);
    const int share=getenv("REPEAT_EXECUTORS")==NULL;
    const double start=ms();initnn();
    if(getenv("PIN")){
        unsigned long mask=strtoul(getenv("PIN"),NULL,0);
        check(!sched_setaffinity(0,sizeof(mask),(cpu_set_t*)&mask));
    }
    for(int l=0;l<=stop;l++){
        char name[40];
        const char *stem=l==0?"patch":l==13?"bridge":"block";
        snprintf(name,sizeof(name),"%s%s",prefix,stem);
        if(l>0&&l<13&&getenv("BLOCK"))snprintf(name,sizeof(name),"%s",getenv("BLOCK"));
        Graph*g=instance(l,name,share);
        if(l<=1||l==13){
            printf("vision graph=%s ni=%zu no=%zu bytes",name,g->ni,g->no);
            for(int p=0;p<g->ni+g->no;p++)printf(" %zu",g->size[p]);puts("");
        }
        check(g->ni==(l==0?4:l==13?7:11)&&g->no==1&&g->size[0]==2*INPUT);
        check(g->size[g->ni]==2*(l==13?OUTPUT:PATCH));
        params(g,l);
        original[l]=g->inputs[0];
        if(l>0)g->inputs[0]=graphs[l-1].outputs[0];
    }
    const double ready=ms();
    printf("loaded_ms=%.6f graphs=%d executors=%d\n",ready-start,stop+1,
            share&&stop>=2?(stop==13?3:2):stop+1);
    for(int it=0;it<rounds;it++){
        double begin=ms(),t[15];
        const float *img=readmap("pixels.f32",INPUT*4);
        for(int i=0;i<INPUT;i++)graphs[0].in[0][i]=(half)img[i];
        check(!munmap((void*)img,INPUT*4));
        t[0]=ms();
        for(int i=0;i<=stop;i++){
            if(audit)printf("execute %s\n",labels[i]);
            execute(graphs+i);t[1+i]=ms();
            if(audit){
                char name[96];snprintf(name,sizeof(name),"dump/%s.bin",labels[i]);
                save(name,graphs[i].out[0],graphs[i].size[graphs[i].ni]);
            }
        }
        Graph*last=graphs+stop;
        for(int i=0;i<last->size[last->ni]/2;i++)check(isfinite((float)last->out[0][i]));
        save("vit_phone.bin",last->out[0],last->size[last->ni]);
        double end=ms();
        printf("round=%d audit=%d complete=%d image_io_ms=%.5f graph_ms=%.5f total_ms=%.5f layers",it,audit,stop==13,t[0]-begin,t[stop+1]-t[0],end-begin);
        for(int i=0;i<=stop;i++)printf(" %.5f",t[i+1]-t[i]);puts("");
    }
    for(int i=stop;i>=0;i--)dispose(i,share);
    puts("PASS");
    return 0;
}
