#define _GNU_SOURCE
#include <sched.h>
#include "../nd.h"
#include <pthread.h>
enum { INPUT=3*512*512, PATCH=1024*768, OUTPUT=64*1536 };
static H original[14];
// Synchronous encoder layers reuse the same compiled block. Each instance
// retains distinct weight handles and its own output for the next layer.
static Graph *instance(int l,const char *name,int share){
    if(!share || l<2 || l==13)return loadgraph(40+l,name);
    Graph *g=(graphs+40)+l,*base=(graphs+40)+1;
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
    Graph *g=(graphs+40)+l;
    if(!share || l<2 || l==13){g->inputs[0]=original[l];release(40+l);return;}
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
static half *features;
static void *encode_image(void *unused) {
    const char *prefix="vna";
    const int rounds=1,stop=13,share=1,audit=0;
    const double start=ms();
    if(getenv("PIN")){
        unsigned long mask=strtoul(getenv("PIN"),NULL,0);
        check(!sched_setaffinity(0,sizeof(mask),(cpu_set_t*)&mask));
    }
    for(int l=0;l<=stop;l++){
        char name[40];
        const char *stem=l==0?"patch":l==13?"bridge":"block";
        snprintf(name,sizeof(name),"%s%s",prefix,stem);

        Graph*g=instance(l,name,share);
        if(l<=1||l==13)printf("vision graph=%s ni=%zu no=%zu\n",name,g->ni,g->no);
        check(g->ni==(l==0?4:l==13?7:11)&&g->no==1&&g->size[0]==2*INPUT);
        check(g->size[g->ni]==2*(l==13?OUTPUT:PATCH));
        params(g,l);
        original[l]=g->inputs[0];
        if(l>0)g->inputs[0]=(graphs+40)[l-1].outputs[0];
    }
    const double ready=ms();
    printf("loaded_ms=%.6f graphs=%d executors=%d\n",ready-start,stop+1,
            share&&stop>=2?(stop==13?3:2):stop+1);
    for(int it=0;it<rounds;it++){
        double begin=ms(),t[15];
        const float *img=readmap("pixels.f32",INPUT*4);
        for(int i=0;i<INPUT;i++)(graphs+40)[0].in[0][i]=(half)img[i];
        check(!munmap((void*)img,INPUT*4));
        t[0]=ms();
        for(int i=0;i<=stop;i++){
            if(audit)printf("execute %s\n",labels[i]);
            execute((graphs+40)+i);t[1+i]=ms();
            if(audit){
                char name[96];snprintf(name,sizeof(name),"dump/%s.bin",labels[i]);
                save(name,(graphs+40)[i].out[0],(graphs+40)[i].size[(graphs+40)[i].ni]);
            }
        }
        Graph*last=(graphs+40)+stop;
        for(int i=0;i<last->size[last->ni]/2;i++)check(isfinite((float)last->out[0][i]));
        check(last->size[last->ni]==OUTPUT*sizeof(half));
        features=last->out[0];
        if(getenv("CAPTURE"))save("joint_features.bin",features,OUTPUT*sizeof(half));
        double end=ms();
        printf("round=0 audit=0 complete=1 image_io_ms=%.5f graph_ms=%.5f total_ms=%.5f\n",t[0]-begin,t[14]-t[0],end-begin);
    }
    return NULL;
}

enum {D=1536,DK=128,KV=256,V=84480};
static half rot[288];
static double kvMs;static double pickMs;
static void rope(int p){
  for(int j=0;j<64;j++){
    double angle=p*pow(1e6,-j/64.0);
    rot[j]=rot[j+64]=cos(angle);rot[128+j]=rot[192+j]=sin(angle);
  }
  uint16_t marker=0x4000+p;
  memcpy(rot+256,&marker,2);
}
// One sequential scan of the mapped logits. Keep the earliest winning block
// per vector lane. The block count fits in 16 bits even with 84,480 logits.
static int choose(const half* logits){
 const float16_t* p=(const float16_t*)logits;
 float16x8_t peak[4];uint16x8_t win[4],flags[4];
 for(int u=0;u<4;u++){peak[u]=vdupq_n_f16(-65504.f);win[u]=vdupq_n_u16(0);flags[u]=vdupq_n_u16(0);}
 for(int j=0;j<V/32;j++){
   float16x8x4_t group=vld1q_f16_x4(p+32*j);
   uint16x8_t block=vdupq_n_u16(j);
   for(int u=0;u<4;u++){
     float16x8_t x=group.val[u];
     uint16x8_t gt=vcgtq_f16(x,peak[u]);
     win[u]=vbslq_u16(gt,block,win[u]);
     peak[u]=vmaxq_f16(peak[u],x);
     flags[u]=vmaxq_u16(flags[u],vreinterpretq_u16_f16(vabsq_f16(x)));
   }
 }
 float best=-65504.f; int token=V;
 for(int u=0;u<4;u++){
   check(vmaxvq_u16(flags[u])<0x7c00);
   for(int lane=0;lane<8;lane++){
     float a=peak[u][lane];int idx=win[u][lane]*32+u*8+lane;
     if(a>best || (a==best&&idx<token)){best=a;token=idx;}
   }
 }
 check(token<V);return token;
}
static void pinThread(void){
 if (!getenv("PIN"))return;
 unsigned long mask=strtoul(getenv("PIN"),NULL,0);
 int rc=sched_setaffinity(0,sizeof mask,(const cpu_set_t*)&mask);
 printf("affinity=%lx rc=%d\n",mask,rc);
 check(!rc);
}
// Only the diagnostic Top-1 model has an additional logits output after the KV ports.
static int dataPorts(const Graph *g){
 if(g->no==30){
   check(g->size[g->ni]==32 && g->size[g->ni+29]==2*V);return 29;
 }
 return g->no;
}
static int npuToken(const half* record){
 float hi=record[1],lo=record[2];
 check(isfinite((float)record[0]) && record[3]==0);
 check(hi>=0 && hi<330 && lo>=0 && lo<256 && (int)hi==hi && (int)lo==lo);
 return (int)hi*256+(int)lo;
}
// Optional two-request timing barrier. No interprocess coordination for normal runs.
static void readyForDecode(void){
 const char *key=getenv("PAIR_KEY"),*side=getenv("SIDE");
 if(!key)return;
 check(side && strlen(side)==1 && (*side=='0'||*side=='1'));
 check(strlen(key)>0 && strlen(key)<48 && strspn(key,"0123456789abcdefghijklmnopqrstuvwxyz_")==strlen(key));
 char here[96],other[96];
 snprintf(here,sizeof here,"nd/%s_%c.ready",key,*side);
 snprintf(other,sizeof other,"nd/%s_%c.ready",key,*side=='0'?'1':'0');
 int fd=open(here,O_WRONLY|O_CREAT|O_EXCL,0600);check(fd>=0);close(fd);
 double deadline=ms()+15000;
 while(access(other,F_OK)!=0){check(ms()<deadline);usleep(250);}
}
static void validate(Graph*g,int start,int rows) {
 printf("ports %zu->%zu bytes",g->ni,g->no);
 for(int i=0;i<g->ni+g->no;i++)printf(" %zu",g->size[i]);
 puts("");
 check(g->size[0]==rows*D*2);
 if(g->ni==1){check(g->no==1 && g->size[1]==V*2);return;}
 int n=dataPorts(g);
 check(g->ni>=3 && n<=g->ni-1 && g->size[1]==rows*576);
 check(g->size[g->ni]==rows*D*2||(rows==1 && (g->size[g->ni]==V*2 || g->size[g->ni]==32)));
 for(int i=2;i<=n;i++)check(g->size[i]==786432 && g->size[g->ni+i-1]==rows*3072);
 if(g->ni>n+1){
   const int stride=7667712;
   const char* banks=readmap("nd/banks.bin",(size_t)28*stride);
   int sharedHead=g->ni==59 && g->size[58]==32440320;
   if(sharedHead){
      const char *h=readmap("nd/head.i2",32440320);
      memcpy(g->in[58],h,32440320);
      munmap((void*)h,32440320);
      puts("shared_head_bytes=32440320");
   }
   for(int i=1+n;i<g->ni-sharedHead;i++){
     int layer=start+i-n-1;
     check(layer<28&&g->size[i]==stride);
     if(!g->borrowed[i])memcpy(g->in[i],banks+(size_t)stride*layer,stride);
   }
   printf("prebound=%zu layers\n",g->ni-n-1-sharedHead);
   munmap((void*)banks,(size_t)28*stride);
 }
}
static void prefillChunk(Graph*g,int rows,int base,int valid,const half*emb,const half*vis,const int*prompt){
 check(valid>0 && valid<=rows && base+rows<=KV);
 for(int r=0;r<rows;r++){
   int pos=base+r;rope(pos);
   // Padding is to the right. Causal attention cannot see it from a real row.
   if(r>=valid)memset(g->in[0]+r*D,0,D*2);
   else{
     const half*x=vis&&pos<64 ? vis+pos*D : emb+prompt[(pos-(vis?64:0))%7]*D;
     memcpy(g->in[0]+r*D,x,D*2);
   }
   memcpy(g->in[1]+r*288,rot,sizeof rot);
 }
 execute(g);
 for(int j=1;j<dataPorts(g);j++){
   half *past=g->in[1+j],*delta=g->out[j];
   for(int k=0;k<12;k++)for(int r=0;r<valid;r++)
      memcpy(past+(k*KV+base+r)*DK,delta+r*D+k*DK,DK*2);
 }
}
static void forward(Graph*g, const half*x,int pos){
 memcpy(g->in[0],x,D*2);
 if(g->ni>1)memcpy(g->in[1],rot,sizeof rot);
 execute(g); double kv0=ms();
 for(int j=1;j<dataPorts(g);j++){
   half *past=g->in[1+j],*delta=g->out[j];
   for(int k=0;k<12;k++)__builtin_memcpy(past+(k*KV+pos)*DK,delta+k*DK,DK*2);
 }
 kvMs+=ms()-kv0;
}
int main(int argc,char**argv){
 setbuf(stdout,NULL);check(argc==3);initnn();
 int mode=!strcmp(argv[1],"image"),partial=getenv("PARTIAL")!=NULL,trace=getenv("TRACE")!=NULL;
 int prompt[]={123,321,1024,765,4335,234,8237};
 int origLen=mode?71:7,len=getenv("LENGTH")?atoi(getenv("LENGTH")):origLen;
 int steps=getenv("STEPS")?atoi(getenv("STEPS")):32;
 int count=argc-2,depth=0;
 check(len>=origLen && steps>=0 && len+steps<=256);
 half*emb=readmap("emb84480.bin",V*D*2);half*vis=NULL;
 pthread_t worker;
 if(mode)check(pthread_create(&worker,NULL,encode_image,NULL)==0);
 double load=ms();
 for(int i=0;i<count;i++){
    printf("loading %s\n",argv[i+2]);
    Graph*g=loadgraph(i,argv[i+2]);validate(g,depth,1);depth+=dataPorts(g)-1;
    if(i<count-1)check(g->size[g->ni]==3072);
 }
 Graph *pf=NULL;
 const char*pfName=getenv("PF");
 if(!pfName)pfName=getenv("PF6");
 int rows=1;
 if(pfName){
    check(count==1&&!partial&&depth==28);
    pf=loadgraphShared(count,pfName,graphs);
    check(pf->no==29&&pf->ni==58);
    rows=pf->size[0]/(D*2);check(rows==6 || rows==14);
    validate(pf,0,rows);
    printf("prefill_graph=%s rows=%d shared_kv=28 shared_banks=%zu\n",pfName,rows,graphs[0].ni==59?28:graphs[0].ni-30);
 }
 printf("load_ms=%.4f layers=%d calls=%d\n",ms()-load,depth,count);
 if(mode){
    check(pthread_join(worker,NULL)==0);
    check(features!=NULL);vis=features;puts("visual_source=bridge_tensor");
 }
 Graph*last=graphs+count-1;
 int compact=last->size[last->ni]==32,debug=last->no==30;
 check(partial || (depth==28&&(last->size[last->ni]==V*2 || compact)));
 check(!compact || (!partial && (!trace || debug)));
 printf("npu_selection=%d diagnostic_logits=%d\n",compact,debug);
 pinThread();int hasHead=last->ni==1;
 double start=ms(),wall=0,elapsed[257],heads[257];
 int tokens[257],next=-1;
 FILE *f=partial?fopen("nd/partial.bin","wb"):NULL;
 if(partial)check(f);
 int pos=0,chunks=0;
 if(pf) while(len-1-pos>=(rows==6?2:3) && pos+rows<=KV){
    int valid=len-1-pos<rows?len-1-pos:rows;
    prefillChunk(pf,rows,pos,valid,emb,vis,prompt);
    pos+=valid;chunks++;
 }
 double chunkWall=ms()-start,chunkSync=device_ms[count];
 int tail=len-pos;
 for(;pos<len+steps;pos++){
    if(pos==len){memset(device_ms,0,sizeof device_ms);kvMs=pickMs=0;readyForDecode();wall=ms();}
    double t=ms();
    rope(pos);
    int id=pos<len||partial?prompt[(pos-(mode&&pos>=64?64:0))%7]:next;
    check(id>=0&&id<V);
    half*x=mode&&pos<64?vis+pos*D:emb+id*D;
    double preHead=0;
    for(int i=0;i<count;i++){
        Graph*g=graphs+i;
        if(i==count-1&&hasHead){
          if(pos<len-1)break;
          preHead=ms();
        }
        forward(g,x,pos);x=g->out[0];
    }
    if(partial){
        check(fwrite(x,2,D,f)==D);
        for(int i=0;i<count;i++)for(int j=1;j<graphs[i].no;j++)
           check(fwrite(graphs[i].out[j],2,D,f)==D);
    }
    if(pos<len-1)continue;
    int j=pos-len+1;
    double pick=ms(); if(!partial)next=compact?npuToken(x):choose(x);
    if(debug){
        check(next==choose(last->out[29]));
        check(x[0]==last->out[29][next]);
    }
    double stop=ms();pickMs+=stop-pick;
    elapsed[j]=stop-(j?t:start);tokens[j]=next;heads[j]=hasHead?stop-preHead:0;
    if(!partial&&trace&&j<3){
       char file[64];snprintf(file,sizeof file,"nd/logits%d.bin",j);save(file,debug?last->out[29]:x,2*V);
    }
 }
 double end=ms();
 if(steps)printf("monotonic_begin_ms=%.6f monotonic_end_ms=%.6f\n",wall,end);
 if(pf)printf("pf%d_calls=%d tail=%d chunk_wall_ms=%.4f chunk_sync_ms=%.4f\n",rows,chunks,tail,chunkWall,chunkSync);
 if(getenv("DUMP_KV")){
   check(count==1 && depth==28);
   FILE *kv=fopen("nd/full_kv.bin","wb");check(kv);
   for(int j=2;j<30;j++)check(fwrite(graphs[0].in[j],1,786432,kv)==786432);
   check(!fclose(kv));
 }
 if(f)check(!fclose(f));
 printf("prompt=%d prefill_ms=%.5f wall%d_ms=%.5f\n",len,elapsed[0],steps,steps?end-wall:0);
 for(int i=0;i<=steps;i++)printf("step=%d token=%d total_ms=%.5f head_ms=%.5f\n",i,tokens[i],elapsed[i],heads[i]);
 if(steps)printf("kv_us=%.2f pick_us=%.2f head_in_graph=%d\n",kvMs*1000/steps,pickMs*1000/steps,!hasHead);
 if(steps)for(int i=0;i<count;i++)printf("graph=%d avg_ms=%.6f\n",i,device_ms[i]/steps);
 if(mode)for(int l=13;l>=0;l--)dispose(l,1);
 if(pf)release(count);
 for(int i=count-1;i>=0;i--)release(i);
 puts("PASS");return 0;
}
