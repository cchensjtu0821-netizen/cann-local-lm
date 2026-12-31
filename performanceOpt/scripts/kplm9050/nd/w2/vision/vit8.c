// Single-image CPU W8A8 ViT + bridge, using the full/vit.c model order.
// SDOT covers all 51 fixed matrix projections. Q*K^T and P*V are FP32.
#include <arm_neon.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef _Float16 half;
#define check(x) do { if (!(x)) { fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#x); exit(2); } } while (0)
static double ms(void){
    struct timespec t; check(clock_gettime(CLOCK_MONOTONIC,&t)==0);
    return t.tv_sec*1000.0+t.tv_nsec*1e-6;
}
static const void *readmap(const char *name,size_t bytes){
    int fd=open(name,O_RDONLY); struct stat s;
    check(fd>=0 && fstat(fd,&s)==0 && (size_t)s.st_size==bytes);
    void *p=mmap(NULL,bytes,PROT_READ,MAP_PRIVATE,fd,0);
    check(p!=MAP_FAILED); close(fd); return p;
}
enum {N=1024,D=768,B=N*D,FILE_BYTES=110850112};
static float x[B],z[B],a[B],b[B],qkv[3*B],mid[4*B],scores[N*N],kt[64*N],context[B];
static half visual[64*1536];
static int8_t aq[4*B] __attribute__((aligned(64)));
static float ascale[N];
static const uint8_t *ptr,*end;
static int projections;
static double linear_ms;
#ifdef VIT8_AUDIT
static FILE *trace;
static int32_t captured[3][3072];
#endif
static const float *take(int n){
    check((size_t)(end-ptr)>=(size_t)n*4);
    const float *p=(const float*)ptr; ptr+=n*4; return p;
}

// Per-token symmetric quantization with ties-to-even rounding.
static void quant_rows(const float *in,int m,int k){
    for(int i=0;i<m;i++){
        const float *v=in+i*k;
        float32x4_t peak=vdupq_n_f32(0);
        for(int j=0;j<k;j+=4) peak=vmaxq_f32(peak,vabsq_f32(vld1q_f32(v+j)));
        float step=fmaxf(vmaxvq_f32(peak)/127.f,1e-8f);
        check(isfinite(step)); ascale[i]=step;
        float inv=1.f/step;
        for(int j=0;j<k;j+=16){
            #define QUANT4(offset) vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(v+j+(offset)),inv))
            int16x8_t lo=vqmovn_high_s32(vqmovn_s32(QUANT4(0)),QUANT4(4));
            int16x8_t hi=vqmovn_high_s32(vqmovn_s32(QUANT4(8)),QUANT4(12));
            vst1q_s8(aq+i*k+j,vqmovn_high_s16(vqmovn_s16(lo),hi));
            #undef QUANT4
        }
    }
}

// W[j/8][p/4][j%8][p%4]. Each pair of SDOTs updates eight channels
// using a four-element activation lane. Max dot is 12288*127^2 < INT32_MAX.
static void linear(const float *in,float *out,int m,int k,int n){
    double t=ms();
    check(m<=N && m%8==0 && k%16==0 && n%32==0 && m*k<=4*B && k<=12288);
    check(end-ptr>=k*n);
    const int8_t *weights=(const int8_t*)ptr; ptr+=k*n;
    const float *scale=take(n),*bias=take(n);
    quant_rows(in,m,k);
    for(int jj=0;jj<n;jj+=32) for(int ii=0;ii<m;ii+=8) for(int j=jj;j<jj+32;j+=8){
        const int8_t *w=weights+j*k;
        int32x4_t low[8],high[8];
        #pragma unroll
        for(int r=0;r<8;r++) low[r]=high[r]=vdupq_n_s32(0);
        for(int p=0;p<k;p+=16,w+=128){
            int8x16_t av[8];
            #pragma unroll
            for(int r=0;r<8;r++) av[r]=vld1q_s8(aq+(ii+r)*k+p);
            #define DOT4(L) do { \
                int8x16_t left=vld1q_s8(w+32*(L)), right=vld1q_s8(w+32*(L)+16); \
                _Pragma("unroll") \
                for(int r=0;r<8;r++){ \
                    low[r]=vdotq_laneq_s32(low[r],left,av[r],L); \
                    high[r]=vdotq_laneq_s32(high[r],right,av[r],L); \
                } \
            } while(0)
            DOT4(0); DOT4(1); DOT4(2); DOT4(3);
            #undef DOT4
        }
        float32x4_t w0=vld1q_f32(scale+j),w1=vld1q_f32(scale+j+4);
        float32x4_t b0=vld1q_f32(bias+j),b1=vld1q_f32(bias+j+4);
        #pragma unroll
        for(int r=0;r<8;r++){
            float *dst=out+(ii+r)*n+j;
#ifdef VIT8_AUDIT
            int row=ii+r;
            if(row==0 || row==m/2 || row==m-1){
                int idx=row==0?0:row==m/2?1:2;
                vst1q_s32(captured[idx]+j,low[r]);
                vst1q_s32(captured[idx]+j+4,high[r]);
            }
#endif
            float32x4_t v0=vmulq_n_f32(vcvtq_f32_s32(low[r]),ascale[ii+r]);
            float32x4_t v1=vmulq_n_f32(vcvtq_f32_s32(high[r]),ascale[ii+r]);
            vst1q_f32(dst,vfmaq_f32(b0,v0,w0));
            vst1q_f32(dst+4,vfmaq_f32(b1,v1,w1));
        }
    }
#ifdef VIT8_AUDIT
    for(int s=0;s<3;s++){
        int r=s==0?0:(s==1?m/2:m-1);
        check(fwrite(in+r*k,4,k,trace)==(size_t)k);
        check(fwrite(ascale+r,4,1,trace)==1);
        check(fwrite(aq+r*k,1,k,trace)==(size_t)k);
        check(fwrite(captured[s],4,n,trace)==(size_t)n);
        check(fwrite(out+r*n,4,n,trace)==(size_t)n);
    }
#endif
    projections++; linear_ms+=ms()-t;
}

// Attention has no fixed weight matrix. Keep the FP32 path and strides.
static void mm(const float*lhs,const float*rhs,const float*bias,float*out,int m,int k,int n,int lda,int ldb,int ldc){
 for(int jj=0;jj<n;jj+=32)for(int ii=0;ii<m;ii+=8)for(int j=jj;j<jj+32;j+=8){
   float32x4_t v[8][2];
   for(int r=0;r<8;r++)for(int h=0;h<2;h++)v[r][h]=bias?vld1q_f32(bias+j+4*h):vdupq_n_f32(0);
   for(int p=0;p<k;p++){
    const float *w=rhs+p*ldb+j;
    float32x4_t w0=vld1q_f32(w),w1=vld1q_f32(w+4);
    #pragma unroll
    for(int r=0;r<8;r++){
      float s=lhs[(ii+r)*lda+p];v[r][0]=vfmaq_n_f32(v[r][0],w0,s);v[r][1]=vfmaq_n_f32(v[r][1],w1,s);
    }
   }
   for(int r=0;r<8;r++){float*o=out+(ii+r)*ldc+j;vst1q_f32(o,v[r][0]);vst1q_f32(o+4,v[r][1]);}
 }
}
static void ln(float*in,float*out,int m,int n,const float*weight){
 for(int i=0;i<m;i++,in+=n,out+=n){
  double mean=0,var=0;
  for(int j=0;j<n;j++)mean+=in[j];mean/=n;
  for(int j=0;j<n;j++){double t=in[j]-mean;var+=t*t;}
  float inv=1./sqrt(var/n+1e-6);
  for(int j=0;j<n;j++)out[j]=(in[j]-(float)mean)*inv*weight[j]+weight[n+j];
 }
}

int main(int argc,char **argv){
 check(argc<=4);
 setbuf(stdout,NULL);
 const char *input=argc>1?argv[1]:"pixels.f32", *model=argc>2?argv[2]:"vit8.bin";
#ifdef VIT8_AUDIT
 const char *output=argc>3?argv[3]:"vit8_audit_features.bin";
 trace=fopen("vit8_rows.bin","wb");check(trace);
#else
 const char *output=argc>3?argv[3]:"vit8_phone.bin";
#endif
 double start=ms();
 const float *img=readmap(input,3*512*512*4);
 const uint8_t *base=readmap(model,FILE_BYTES);
 const uint32_t *shape=(const uint32_t*)(base+8);
 check(!memcmp(base,"KPVIT8V1",8) && shape[0]==51 && shape[1]==768 && shape[2]==1024 && shape[3]==12);
 ptr=base+64;end=base+FILE_BYTES;
 for(int i=0;i<3*512*512;i++)check(isfinite(img[i]));
 for(int y=0;y<32;y++)for(int u=0;u<32;u++)for(int c=0;c<3;c++)for(int v=0;v<16;v++)
   memcpy(z+(y*32+u)*D+c*256+v*16,img+(c*512+y*16+v)*512+u*16,16*4);
 linear(z,x,N,D,D);
 const float*pos=take(B);for(int i=0;i<B;i++)x[i]+=pos[i];
 for(int l=0;l<12;l++){
  const float*n1=take(2*D),*n2=take(2*D);
  ln(x,z,N,D,n1);linear(z,qkv,N,D,3*D);
  for(int h=0;h<12;h++){
   float*q=qkv+h*64,*k=q+D,*v=q+2*D;
   for(int i=0;i<N;i++)for(int j=0;j<64;j++)kt[j*N+i]=k[i*3*D+j];
   mm(q,kt,0,scores,N,64,N,3*D,N,N);
   for(int i=0;i<N;i++){
     float *row=scores+i*N,high=-INFINITY,sum=0;
     for(int j=0;j<N;j++)high=fmaxf(high,row[j]);
     for(int j=0;j<N;j++){row[j]=expf((row[j]-high)*0.125f);sum+=row[j];}
     for(int j=0;j<N;j++)row[j]/=sum;
   }
   mm(scores,v,0,context+h*64,N,N,64,N,3*D,D);
  }
  linear(context,a,N,D,D);for(int i=0;i<B;i++)x[i]+=a[i];
  ln(x,z,N,D,n2);linear(z,mid,N,D,4*D);
  for(int i=0;i<4*B;i++){float v=mid[i];mid[i]=0.5f*v*(1.f+tanhf(0.79788456f*(v+0.044715f*v*v*v)));}
  linear(mid,b,N,4*D,D);for(int i=0;i<B;i++)x[i]+=b[i];
  printf("ViT layer %d ms_since_start=%.1f\n",l,ms()-start);
 }
 ln(x,z,N,D,take(2*D));
 for(int r=0;r<8;r++)for(int c=0;c<8;c++)for(int a0=0;a0<4;a0++)
   memcpy(a+((r*8+c)*4+a0)*3072,z+((r*4+a0)*8+c)*3072,3072*4);
 ln(a,b,64,12288,take(2*12288));
 linear(b,z,64,12288,1536);
 for(int i=0;i<64*1536;i++)z[i]=0.5f*z[i]*(1+erff(z[i]*0.70710678f));
 linear(z,x,64,1536,1536);
 check(ptr==end && projections==51);
#ifdef VIT8_AUDIT
 check(!fclose(trace));
#endif
 for(int i=0;i<64*1536;i++){visual[i]=x[i];check(isfinite((float)visual[i]));}
 FILE *f=fopen(output,"wb");check(f && fwrite(visual,1,sizeof visual,f)==sizeof visual);check(!fclose(f));
 printf("PASS visual=64x1536 projections=%d W8A8_sdot_ms=%.3f total_ms=%.3f\n",projections,linear_ms,ms()-start);
 return 0;
}
