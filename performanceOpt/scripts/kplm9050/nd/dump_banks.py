from layout import *
import hashlib
with open('banks.bin','wb') as f:
    for i in range(28):
        for key in ('qkv','out','gu','down'):
            w,s=weights(i,key)
            w.tofile(f)
        assert f.tell()==(i+1)*15335424
with open('banks.bin','rb') as f:
    Path('banks.sha256').write_text(hashlib.file_digest(f,'sha256').hexdigest()+'  banks.bin\n')
head=weights(28,'head')[0].tobytes()
Path('head.i4').write_bytes(head)
Path('head.sha256').write_text(hashlib.sha256(head).hexdigest()+'  head.i4\n')
