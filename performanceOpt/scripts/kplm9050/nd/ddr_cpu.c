// AArch64 application-level sequential read bandwidth, in decimal GB/s.
// Build from full/: bash dyn.sh speed90/nd/ddr_cpu
// ./ddr_cpu [MiB=384 [rounds=15 [threads=0 (sweep) [prefetch=0|1 (both)]]]]
// Each worker claims contiguous 512 KiB blocks to balance heterogeneous cores.
// No pinning, writes to the payload, or privileged APIs. Not a DDR counter.
#define _GNU_SOURCE
#include <arm_neon.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum {
    MIB=1<<20, BLOCK=512<<10, WORDS=BLOCK/8, AHEAD=2048,
    MAX_THREADS=64, MAX_ROUNDS=101, WARM=2
};

static uint64_t *data, *expected, *seen;
static unsigned blocks;
static _Alignas(128) unsigned cursor;
static _Alignas(128) pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t launch=PTHREAD_COND_INITIALIZER, finished=PTHREAD_COND_INITIALIZER;
static int epoch, stop, done, nthreads, prefetch;

static void check(int err) {
    if (err) { fprintf(stderr, "pthread/memory error %d\n",err); exit(1); }
}
static double now_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC,&ts)) { perror("clock_gettime"); exit(1); }
    return ts.tv_sec*1000.0 + ts.tv_nsec*1e-6;
}

// Touch all pages with a deterministic mix of nonrepeating words. Keep a
// separate scalar sum modulo 2^64 for every block, outside the timed loop.
static void initialize(void) {
    for (unsigned b=0; b<blocks; ++b) {
        uint64_t sum=0;
        for (unsigned j=0; j<WORDS; ++j) {
            const size_t i=(size_t)b*WORDS+j;
            uint64_t v=(i+1)*UINT64_C(0x9e3779b97f4a7c15);
            v=(v^(v>>30))*UINT64_C(0xbf58476d1ce4e5b9);
            v=(v^(v>>27))*UINT64_C(0x94d049bb133111eb);
            v^=v>>31;
            data[i]=v;
            sum+=v;
        }
        expected[b]=sum;
    }
}

// 16 independent accumulators per 256-byte step. Separate loops keep the
// software-prefetch switch outside the hot path, including for the last 2 KiB.
static uint64_t scan(const uint64_t *p, int pf) {
    uint64x2_t acc[16];
    const uint64_t *end=p+WORDS;
    for (int j=0; j<16; ++j) acc[j]=vdupq_n_u64(0);
    if (pf) {
        for (; p < end-AHEAD/8; p+=32) {
            __builtin_prefetch(p+AHEAD/8,0,3);
            __builtin_prefetch(p+AHEAD/8+8,0,3);
            __builtin_prefetch(p+AHEAD/8+16,0,3);
            __builtin_prefetch(p+AHEAD/8+24,0,3);
#pragma clang loop unroll(full)
            for (int j=0; j<16; ++j) acc[j]=vaddq_u64(acc[j],vld1q_u64(p+2*j));
        }
    }
    for (; p<end; p+=32) {
#pragma clang loop unroll(full)
        for (int j=0; j<16; ++j) acc[j]=vaddq_u64(acc[j],vld1q_u64(p+2*j));
    }
    for (int stride=8; stride; stride/=2)
        for (int j=0; j<stride; ++j) acc[j]=vaddq_u64(acc[j],acc[j+stride]);
    return vaddvq_u64(acc[0]);
}

static void consume(void) {
    const int pf=prefetch;
    for (;;) {
        unsigned b=__atomic_fetch_add(&cursor,1,__ATOMIC_RELAXED);
        if (b>=blocks) return;
        seen[b]=scan(data+(size_t)b*WORDS,pf);
    }
}

static void *worker(void *arg) {
    (void)arg;
    int last=0;
    check(pthread_mutex_lock(&lock));
    for (;;) {
        while (!stop && epoch==last) check(pthread_cond_wait(&launch,&lock));
        if (stop) break;
        last=epoch;
        check(pthread_mutex_unlock(&lock));
        consume();
        check(pthread_mutex_lock(&lock));
        if (++done==nthreads-1) check(pthread_cond_signal(&finished));
    }
    check(pthread_mutex_unlock(&lock));
    return NULL;
}

// One sample includes launch, work sharing, and the join barrier. Validation
// covers every word even in warmups. Stale results cannot pass a skipped block.
static double sample(int pf) {
    for (unsigned b=0; b<blocks; ++b) seen[b]=~expected[b];
    check(pthread_mutex_lock(&lock));
    prefetch=pf;
    done=0;
    cursor=0;
    double begin=now_ms();
    ++epoch;
    if (nthreads>1) check(pthread_cond_broadcast(&launch));
    check(pthread_mutex_unlock(&lock));
    consume();
    check(pthread_mutex_lock(&lock));
    while (done<nthreads-1) check(pthread_cond_wait(&finished,&lock));
    double ms=now_ms()-begin;
    check(pthread_mutex_unlock(&lock));
    for (unsigned b=0; b<blocks; ++b) {
        if (seen[b]!=expected[b]) {
            fprintf(stderr,"FAIL threads=%d pf=%d epoch=%d block=%u got=%016llx expected=%016llx\n",
                nthreads,pf,epoch,b,(unsigned long long)seen[b],(unsigned long long)expected[b]);
            exit(1);
        }
    }
    return ms;
}

static int cmp_time(const void *a, const void *b) {
    double x=*(const double *)a, y=*(const double *)b;
    return (x>y)-(x<y);
}

static void bench(int n, int rounds, int only_pf) {
    pthread_t pool[MAX_THREADS];
    double times[2][MAX_ROUNDS];
    nthreads=n;
    epoch=stop=0;
    for (int i=1; i<n; ++i) check(pthread_create(&pool[i],NULL,worker,NULL));
    // Alternate AB/BA to distribute frequency changes over both modes.
    for (int i=0; i<WARM+rounds; ++i) {
        for (int k=0; k<2; ++k) {
            int pf=(i+k)&1;
            if (only_pf>=0 && only_pf!=pf) continue;
            double ms=sample(pf);
            if (i>=WARM) times[pf][i-WARM]=ms;
        }
    }
    check(pthread_mutex_lock(&lock));
    stop=1;
    check(pthread_cond_broadcast(&launch));
    check(pthread_mutex_unlock(&lock));
    for (int i=1; i<n; ++i) check(pthread_join(pool[i],NULL));

    for (int pf=0; pf<=1; ++pf) {
        if (only_pf>=0 && only_pf!=pf) continue;
        double *t=times[pf], sum=0, mb=blocks*(double)BLOCK/1e6;
        printf("samples threads=%d pf=%d ms=",n,pf);
        for (int i=0; i<rounds; ++i) {
            sum+=t[i];
            printf("%s%.5f",i?",":"",t[i]);
        }
        puts("");
        qsort(t,rounds,sizeof *t,cmp_time);
        double med=(t[rounds/2]+t[(rounds-1)/2])/2;
        printf("result threads=%d pf=%d rounds=%d mean_ms=%.5f median_ms=%.5f best_ms=%.5f "
               "mean_GBs=%.3f median_GBs=%.3f best_GBs=%.3f verified=1\n",
               n,pf,rounds,sum/rounds,med,t[0],mb*rounds/sum,mb/med,mb/t[0]);
    }
}

static int available(void) {
    long online=sysconf(_SC_NPROCESSORS_ONLN);
    int allowed=0;
#ifdef __linux__
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0,sizeof mask,&mask)==0) {
        for (int i=0; i<CPU_SETSIZE; ++i) if (CPU_ISSET(i,&mask)) ++allowed;
    } else perror("sched_getaffinity");
#endif
    int n=allowed ? allowed : (online>0 && online<=MAX_THREADS ? (int)online : 8);
    if (n>MAX_THREADS) n=MAX_THREADS;
    printf("cpu online=%ld affinity_count=%d sweep_max=%d pin=0\n",online,allowed,n);
    return n;
}

static int parse(const char *s, int lo, int hi) {
    char *end;
    long n=strtol(s,&end,10);
    if (!*s || *end || n<lo || n>hi) {
        fprintf(stderr,"Invalid argument %s (expected %d..%d)\n",s,lo,hi); exit(2);
    }
    return (int)n;
}

int main(int argc, char **argv) {
    setbuf(stdout,NULL);
    if (argc>5 || (argc>=2 && !strcmp(argv[1],"--help"))) {
        printf("usage: %s [MiB=384 [rounds=15 [threads=0(sweep) [prefetch=0|1(both)]]]]\n",argv[0]);
        return argc>5 ? 2 : 0;
    }
    int mib=argc>1 ? parse(argv[1],1,1024) : 384;
    int rounds=argc>2 ? parse(argv[2],1,MAX_ROUNDS) : 15;
    int only_n=argc>3 ? parse(argv[3],0,MAX_THREADS) : 0;
    int only_pf=argc>4 ? parse(argv[4],0,1) : -1;
    int all=available();
    size_t bytes=(size_t)mib*MIB;
    blocks=bytes/BLOCK;
    check(posix_memalign((void **)&data,128,bytes));
    expected=malloc(blocks*sizeof *expected);
    seen=malloc(blocks*sizeof *seen);
    if (!expected || !seen) { perror("malloc"); return 1; }
    initialize();
    uint64_t sum=0;
    for (unsigned b=0; b<blocks; ++b) sum+=expected[b];
    printf("read bytes=%zu blocks=%u block_bytes=%d pf_bytes=%d warmups=%d rounds=%d checksum=%016llx\n",
           bytes,blocks,BLOCK,AHEAD,WARM,rounds,(unsigned long long)sum);
    if (only_n) bench(only_n,rounds,only_pf);
    else {
        for (int n=1; n<=8 && n<all; n*=2) bench(n,rounds,only_pf);
        bench(all,rounds,only_pf);
    }
    free(data); free(expected); free(seen);
    puts("PASS");
    return 0;
}
