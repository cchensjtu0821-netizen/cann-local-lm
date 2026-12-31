"""Bound compiler memory on a small shared build host without changing system settings."""
import os,signal,subprocess,sys,time
from pathlib import Path
def kb(key):
    return int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith(key+':')))
p=subprocess.Popen(['bash','compile.sh',*sys.argv[1:]],start_new_session=True)
low=kb('MemAvailable')
while p.poll() is None:
    free=kb('MemAvailable');low=min(low,free)
    if free<145000:
        print('Stopped this compiler process group before OOM. Available KB',free,flush=True)
        os.killpg(p.pid,signal.SIGTERM)
        try:p.wait(4)
        except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL)
        break
    time.sleep(.1)
print('min available KB',low,'return code',p.wait(),flush=True)
sys.exit(p.returncode)
