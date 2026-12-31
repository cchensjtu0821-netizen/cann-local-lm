"""Create transport templates using a known placeholder head. export.py replaces all constants."""
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import layout
w4=layout.weights
def placeholder(i,key):
    q,s=w4(i,key)
    if key=='head' and not any(a.startswith(('w2m','w2s')) for a in sys.argv[1:3]):q=q.reshape(-1)[:84480*384].reshape(84480,384)
    return q,s
layout.weights=placeholder
if sys.argv[1] in ('encode','decode'):
    import transfer
    if sys.argv[1]=='encode':
        transfer.encode(sys.argv[2],0,28,int(sys.argv[3]),28)
    else:transfer.decode(sys.argv[2])
else:
    assert sys.argv[2]=='stack' and int(sys.argv[6])==28
    import stack
    src=(root/'stack.py').read_text()
    assert src.count('[1,4992,1536]')==1
    exec(compile(src.replace('[1,4992,1536]','[1,2496,1536]'),'stack_w2.py','exec'),stack.__dict__)
    stack.build(sys.argv[1],*map(int,sys.argv[3:]))
