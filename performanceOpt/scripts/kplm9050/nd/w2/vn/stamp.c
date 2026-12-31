#include <time.h>
#include <stdio.h>
int main(void){
    struct timespec t;
    if(clock_gettime(CLOCK_MONOTONIC,&t))return 1;
    printf("launch_ms=%.6f\n",t.tv_sec*1000.+t.tv_nsec*1e-6);
    return 0;
}
