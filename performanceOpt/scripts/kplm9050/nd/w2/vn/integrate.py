"""Use the single-request W2 runner verbatim for the decode loop.

Allocate visual graphs in slots 40..53 so the two model loaders never touch
the same graph state. After the join the bridge tensor lives through prefill.
"""
import re
from pathlib import Path
D=Path(__file__).resolve().parent
def sub(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
v=(D/'vision.c').read_text()
v=v[v.index('static H original'):v.index('int main(')]+'''static half *features;
static void *encode_image(void *unused) {
    const char *prefix="vna";
    const int rounds=1,stop=13,share=1,audit=0;
    const double start=ms();
'''+v[v.index('    if(getenv("PIN")'):v.index('    for(int i=stop;i>=0;')]+'''    return NULL;
}
'''
v=sub(v,'loadgraph(l,name)','loadgraph(40+l,name)')
v=sub(v,'release(l);','release(40+l);')
v=re.sub(r'\bgraphs(?=[+\[])','(graphs+40)',v)
v=sub(v,'        save("vit_phone.bin",last->out[0],last->size[last->ni]);',
      '''        check(last->size[last->ni]==OUTPUT*sizeof(half));
        features=last->out[0];
        if(getenv("CAPTURE"))save("joint_features.bin",features,OUTPUT*sizeof(half));''')
v=sub(v,'        if(l>0&&l<13&&getenv("BLOCK"))snprintf(name,sizeof(name),"%s",getenv("BLOCK"));','')
# The two loaders can log concurrently. Keep each status line to one printf.
v=v[:v.index('        if(l<=1||l==13)')]+'''        if(l<=1||l==13)printf("vision graph=%s ni=%zu no=%zu\\n",name,g->ni,g->no);
'''+v[v.index('        check(g->ni=='):]
v=v[:v.index('        printf("round=')]+'''        printf("round=0 audit=0 complete=1 image_io_ms=%.5f graph_ms=%.5f total_ms=%.5f\\n",t[0]-begin,t[14]-t[0],end-begin);
    }
    return NULL;
}
'''
s=(D.parent/'run2.c').read_text()
s=sub(s,'#include "nd.h"','#include "../nd.h"\n#include <pthread.h>\nenum { INPUT=3*512*512, PATCH=1024*768, OUTPUT=64*1536 };\n'+v)
s=sub(s,'check(argc>=3 && argc<=34);initnn();','check(argc==3);initnn();')
s=sub(s,'half*vis=mode?readmap("vit_phone.bin",64*D*2):NULL;', '''half*vis=NULL;
 pthread_t worker;
 if(mode)check(pthread_create(&worker,NULL,encode_image,NULL)==0);''')
s=sub(s,' Graph*last=graphs+count-1;', ''' if(mode){
    check(pthread_join(worker,NULL)==0);
    check(features!=NULL);vis=features;puts("visual_source=bridge_tensor");
 }
 Graph*last=graphs+count-1;''')
s=sub(s,' if(pf)release(count);',' if(mode)for(int l=13;l>=0;l--)dispose(l,1);\n if(pf)release(count);')
assert 'vit_phone.bin' not in s and 'loadgraph(40+l' in s and '(graphs+40)+stop' in s
(D/'joint.c').write_text(s)
