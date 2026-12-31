"""Create a separate shape and tiling plugin for the fixed 9050 vision graphs."""
import sys,re
from pathlib import Path
s=Path(sys.argv[1]).read_text()
def patch(op,body,shape,k='0',n='0'):
    global s
    name='Kplm'+op
    def replace_block(prefix,stop,b):
        global s
        i=s.index('{',s.index('static ge::graphStatus '+prefix+name+'('))+1
        j=s.index(stop,i)
        s=s[:i]+'\n  '+b+'\n  '+s[j:]
    replace_block('tiling','d.SaveToBuffer(',body+'\n  '+name+'TilingData d; d.set_k('+k+');d.set_n('+n+');ctx->SetBlockDim(4);')
    replace_block('shape','return GRAPH_SUCCESS;',shape)
def out(i,m,n):
    return '{auto z=c->GetOutputShape('+str(i)+'); if(!z)return ge::GRAPH_FAILED;z->SetDimNum(2);z->SetDim(0,'+str(m)+');z->SetDim(1,'+str(n)+');}'
def size(i):return 'ctx->GetInputShape('+str(i)+')->GetStorageShape().GetShapeSize()'
patch('Bank','''
  const auto& x=ctx->GetInputShape(0)->GetStorageShape();
  const auto& w=ctx->GetInputShape(1)->GetStorageShape();
  const auto& aux=ctx->GetInputShape(2)->GetStorageShape();
  if(x.GetDimNum()!=2||w.GetDimNum()!=2||aux.GetDimNum()!=2)return ge::GRAPH_FAILED;
  const auto M=x.GetDim(0),K=x.GetDim(1),N=w.GetDim(0);
  if(w.GetDim(1)*2!=K || aux.GetShapeSize()!=N*2) return ge::GRAPH_FAILED;
  if(!((M==1024 && ((K==768&&(N==768||N==2304||N==3072))||(K==3072&&N==768))) ||
       (M==64&&N==1536&&(K==12288||K==1536))))return ge::GRAPH_FAILED;''',
  out(0,'c->GetInputShape(0)->GetDim(0)','c->GetInputShape(1)->GetDim(0)'),'K','N')
patch('AddNorm','const auto aux='+size(1)+''';
  if(aux!=1536 && aux!=24576 && aux!=786432)return ge::GRAPH_FAILED;
  const auto which=aux==1536?1:(aux==24576?3:2);''',
  'bool bridge=c->GetInputShape(1)->GetShapeSize()==24576;'+out(0,'bridge?64:1024','bridge?12288:768')+out(1,'bridge?64:1024','bridge?12288:768'),'which')
patch('Gqa','if('+size(0)+'!=2359296)return ge::GRAPH_FAILED;',out(0,1024,768)+out(1,1,16))
patch('Swi','const auto width=ctx->GetInputShape(0)->GetStorageShape().GetDim(1); if(width!=1536 && width!=3072)return ge::GRAPH_FAILED;',
      out(0,'c->GetInputShape(0)->GetDim(0)','c->GetInputShape(0)->GetDim(1)'),'width')
patch('PfSwi','if('+size(0)+'!=786432)return ge::GRAPH_FAILED;',out(0,1024,768))
Path(sys.argv[2]).write_text(s)
