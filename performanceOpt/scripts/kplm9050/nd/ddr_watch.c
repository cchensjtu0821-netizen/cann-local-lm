// Read-only sampling of the board's published frequency and bandwidth fields.
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <time.h>
#include <string.h>
static double now_ms(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1000.+t.tv_nsec*1e-6;}
static long long value(const char *name){
  char buf[160];
  int fd=open(name,O_RDONLY);
  if(fd<0)return -1;
  int n=read(fd,buf,sizeof(buf)-1);close(fd);
  if(n<=0)return -2;
  buf[n]=0;char *p=strchr(buf,':');
  return atoll(p?p+1:buf);
}
int main(int argc,char**argv){
  if(argc!=2)return 2;
  double deadline=now_ms()+atof(argv[1])*1000.;
  setbuf(stdout,NULL);
  puts("ms,ddr_hz,qos,util,npu_hz,dump_ddr_khz,check_ddr_hz");
  while(now_ms()<deadline) {
    double t=now_ms();
    long long a=value("/sys/class/devfreq/ddrfreq/cur_freq");
    long long b=value("/sys/class/devfreq/ddrfreq/ddr_bandwidth");
    long long u=value("/sys/class/devfreq/ddrfreq/bd_utilization");
    long long n=value("/sys/class/devfreq/npufreq/cur_freq");
    long long d=value("/sys/kernel/debug/freqdump/node_dump/ddr");
    long long c=value("/sys/class/devfreq/ddrfreq/cur_freq");
    printf("%.6f,%lld,%lld,%lld,%lld,%lld,%lld\n",t,a,b,u,n,d,c);usleep(10000);
  }
  return 0;
}
