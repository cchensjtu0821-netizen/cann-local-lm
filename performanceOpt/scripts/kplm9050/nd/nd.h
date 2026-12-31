#include <stdlib.h>
#include <stdint.h>
#include <stdio.h>
#include <stdbool.h>
#include <dlfcn.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <arm_neon.h>
typedef _Float16 half;
#define check(x) do{if(!(x)){fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#x);exit(2);}}while(0)
#define ok(x) do{int rc=(x);if(rc){fprintf(stderr,"%s: %d\n",#x,rc);exit(3);}}while(0)
static void *readmap(const char *path,size_t size){
 int fd=open(path,O_RDONLY);struct stat s;check(fd>=0&&fstat(fd,&s)==0&&(size_t)s.st_size==size);
 void *p=mmap(0,size,PROT_READ,MAP_PRIVATE,fd,0);check(p!=MAP_FAILED);close(fd);return p;
}
double ms(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1000.+t.tv_nsec*1e-6;}
typedef void *H;
#define API(F) \
 F(int,Device_GetAllDevicesID,(const size_t**,uint32_t*)) \
 F(int,Device_GetName,(size_t,const char**)) \
 F(H,Compilation_ConstructWithOfflineModelFile,(const char*)) \
 F(int,Compilation_SetDevice,(H,size_t)) \
 F(int,Compilation_Build,(H)) \
 F(void,Compilation_Destroy,(H*)) \
 F(H,Executor_Construct,(H)) \
 F(int,Executor_GetInputCount,(H,size_t*)) \
 F(int,Executor_GetOutputCount,(H,size_t*)) \
 F(H,Executor_CreateInputTensorDesc,(H,size_t)) \
 F(H,Executor_CreateOutputTensorDesc,(H,size_t)) \
 F(int,TensorDesc_GetByteSize,(H,size_t*)) \
 F(H,Tensor_Create,(size_t,H)) \
 F(void*,Tensor_GetDataBuffer,(H)) \
 F(int,Executor_RunSync,(H,H*,size_t,H*,size_t)) \
 F(void,TensorDesc_Destroy,(H*)) \
 F(void,Tensor_Destroy,(H*)) \
 F(void,Executor_Destroy,(H*))
#define DECL(ret,n,sig) static ret (*n)sig;
API(DECL)
static size_t device;
static int (*setOrder)(H,int*,size_t);
static int (*setFallback)(H,int);
static int (*setBand)(H,int);
static int (*setPerf)(H,int);
static double device_ms[58];
static int perf,band,priority;
static int (*setPriority)(H,int);

typedef struct { H ex,inputs[64],outputs[32];half *in[64],*out[32];size_t ni,no,size[96];bool borrowed[64]; } Graph;
static Graph graphs[58];
void initnn(){
 H f=dlopen("libhiai_foundation.so",RTLD_NOW|RTLD_GLOBAL);check(f);
 setOrder=dlsym(f,"HMS_HiAIOptions_SetModelDeviceOrder");
 setFallback=dlsym(f,"HMS_HiAIOptions_SetFallbackMode");
 setBand=dlsym(f,"HMS_HiAIOptions_SetBandMode");
 check(setOrder&&setFallback&&setBand);
 check(dlopen("libneural_network_runtime.so",RTLD_NOW|RTLD_GLOBAL));
 H lib=dlopen("libneural_network_core.so",RTLD_NOW); check(lib);
 #define RESOLVE(ret,n,sig) n=dlsym(lib,"OH_NN"#n);check(n);
 API(RESOLVE)
 setPerf=dlsym(lib,"OH_NNCompilation_SetPerformanceMode");check(setPerf);
 setPriority=dlsym(lib,"OH_NNCompilation_SetPriority");
 priority=getenv("PRIORITY")?atoi(getenv("PRIORITY")):0;
 check(priority>=0&&priority<=3);if(priority){check(setPriority);printf("priority=%d\n",priority);}
 perf=getenv("PERF")?atoi(getenv("PERF")):4;check(perf>=0&&perf<=4);
 band=getenv("BAND")?atoi(getenv("BAND")):0;check(band>=0&&band<=3);
 printf("strict: NPU only, fallback disabled, requested mode=%d band=%d\n",perf,band);
 const size_t *ids=0;uint32_t count=0;ok(Device_GetAllDevicesID(&ids,&count));
 for(unsigned i=0;i<count;i++){const char*s=0;ok(Device_GetName(ids[i],&s));printf("available %s\n",s);if(!strcmp(s,"HIAI_F"))device=ids[i];}
 check(device);puts("selected HIAI_F");
}
Graph *loadgraphShared(int id, const char* name, const Graph *decode){
 Graph *g=graphs+id;if(g->ex)return g;
 char path[512];check(getcwd(path,460));snprintf(path+strlen(path),50,"/nd/%s.omc",name);
 H c=Compilation_ConstructWithOfflineModelFile(path);check(c);
 ok(Compilation_SetDevice(c,device));int npu=0;
 ok(setOrder(c,&npu,1));ok(setFallback(c,1));
 if(perf){ok(setPerf(c,perf));ok(setBand(c,band));}
 if(priority)ok(setPriority(c,priority));
 ok(Compilation_Build(c));g->ex=Executor_Construct(c);check(g->ex);Compilation_Destroy(&c);
 ok(Executor_GetInputCount(g->ex,&g->ni));ok(Executor_GetOutputCount(g->ex,&g->no));

 check(g->ni>=1&&g->ni<=64&&g->no>=1&&g->no<=32);
 for(size_t j=0;j<g->ni+g->no;j++){
   bool in=j<g->ni;int i=in?j:j-g->ni;
   H desc=in?Executor_CreateInputTensorDesc(g->ex,i):Executor_CreateOutputTensorDesc(g->ex,i);
   check(desc);size_t len=0;ok(TensorDesc_GetByteSize(desc,&len));
   check(len>0 && len<=64*1024*1024);g->size[j]=len;
   // PF6 has exactly the same positional KV and optional bank ports as decode.
   // Share each allocation with the decode executor. Only the owner releases it.
   if(decode && in && i>=2 && i<decode->ni) {
      check(g->no==29 && (decode->no==29||decode->no==30) && decode->size[i]==len);
      check((i<30 && len==786432) || (i>=30 && len==15335424));
      TensorDesc_Destroy(&desc);g->borrowed[i]=true;
      g->inputs[i]=decode->inputs[i];g->in[i]=decode->in[i];continue;
   }
   H t=Tensor_Create(device,desc);check(t);TensorDesc_Destroy(&desc);
   half *ptr=Tensor_GetDataBuffer(t);check(ptr);
   if(in){g->inputs[i]=t;g->in[i]=ptr;if(len!=15335424 && len!=64880640)memset(ptr,0,len);}else{g->outputs[i]=t;g->out[i]=ptr;}
 }
 return g;
}
Graph *loadgraph(int id, const char* name){return loadgraphShared(id,name,NULL);}
void release(int id){
 Graph *g=graphs+id;if(!g->ex)return;
 for(int i=0;i<g->ni;i++)if(!g->borrowed[i])Tensor_Destroy(g->inputs+i);
 for(int i=0;i<g->no;i++)Tensor_Destroy(g->outputs+i);
 Executor_Destroy(&g->ex);memset(g,0,sizeof *g);
}
void execute(Graph *g){double t=ms();ok(Executor_RunSync(g->ex,g->inputs,g->ni,g->outputs,g->no));device_ms[g-graphs]+=ms()-t;}
void save(const char*name,void*ptr,size_t bytes){
 FILE *f=fopen(name,"wb");check(f&&fwrite(ptr,1,bytes,f)==bytes);check(!fclose(f));
}
