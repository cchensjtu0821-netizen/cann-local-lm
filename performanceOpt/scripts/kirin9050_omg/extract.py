from pathlib import Path
import re,hashlib,tarfile
for path,name in [(next(Path('../../toolkits').glob('CANN-Kit*.run')),'kit'),(Path('../../toolkits/rc005/kirin9050.run'),'platform')]:
 with path.open('rb') as f:
  head=f.read(3500);off=f.seek(-int(re.search(rb'filesizes="(\d+)',head)[1]),2)
  assert hashlib.sha256(f.read()).hexdigest().encode()==re.search(rb'SHA="(\w+)',head)[1]
  f.seek(off)
  with tarfile.open(fileobj=f,mode='r|*') as ar:
   ar.extractall(name,filter="data")
