import os,re
from pathlib import Path
src=Path('/home/admin/performanceOpt/outputs/Ascend/cann/include/register/tilingdata_base.h')
s=src.read_text()
# Use the process-wide registry exported by the CANN Kit compiler. A
# header-only registry lives in this plugin and isn't visible to OMG.
s,count=re.subn(r'static StructSizeInfoBase &GetInstance\(\) \{[^}]*\}', 'static StructSizeInfoBase &GetInstance();',s)
assert count==1
p=Path("build/include/register/tilingdata_base.h")
p.parent.mkdir(exist_ok=True,parents=True); p.write_text(s)
# CANN Kit uses an owning string for its class-to-size registry.
s=s.replace('std::map<const char *, size_t, CharPtrCmp> structSizeInfo;', 'std::map<std::string, size_t> structSizeInfo;')
p.write_text(s)
