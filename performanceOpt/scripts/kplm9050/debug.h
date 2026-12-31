#include <cstdio>
#include <exception>
#include <execinfo.h>
#include <cstdlib>
inline void report() {
 void *frames[48]; int n=backtrace(frames,48);
 backtrace_symbols_fd(frames,n,2); std::abort();
}
