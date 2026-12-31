"""Check all SHF_ALLOC sections of the four cross-built AArch64 executables."""
from pathlib import Path
import argparse,struct
from replay import expect,sha
def loaded(p):
    b=p.read_bytes()
    h=struct.unpack_from('<16sHHIQQQIHHHHHH',b)
    expect(h[0].startswith(b'\x7fELF\x02\x01') and h[2]==183 and h[-3]==64,'expected ELF64 little endian AArch64')
    sections=[struct.unpack_from('<IIQQQQIIQQ',b,h[6]+i*h[-3]) for i in range(h[-2])]
    sn=sections[h[-1]];strings=b[sn[4]:sn[4]+sn[5]]
    by_name={}
    for s in sections:
        n=strings[s[0]:].split(b'\0')[0].decode()
        if s[2]&2:
            expect(n not in by_name,n)
            by_name[n]=(s[1],s[2],s[3],s[5],s[8],b[s[4]:s[4]+s[5]] if s[1]!=8 else b'')
    expect('.text' in by_name,'missing .text')
    return h[4],by_name
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phone',type=Path);parser.add_argument('build',type=Path)
    a=parser.parse_args()
    w=a.build/'kplm_random_1b/full/speed90/nd/w2'
    for target,src in [('nd/run2','run2'),('nd/joint','vn/joint'),('nd/stamp','vn/stamp'),('vision','vn/vision')]:
        x=a.phone/target;y=w/src
        expect(loaded(x)==loaded(y),target+' machine code or data differs')
        print('PASS',target,'entry and allocated sections match; full file match:',sha(x)==sha(y))
if __name__=='__main__':main()
