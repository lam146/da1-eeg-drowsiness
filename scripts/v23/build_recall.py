from pathlib import Path
import json,hashlib,subprocess
from v23.build_monitor_blink_guard import build,MANIFEST,CArchiveReader
out=Path("output/N16_V23_UuTien")
out.mkdir(exist_ok=True)
orig=next(Path('output').glob('N16_V23_Chop*'))
baseline=Path('output/N16_HaiTocDo_Windows/N16_EEG_Monitor_HaiTocDo.exe')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(baseline)==json.loads((orig/'build_haitocdo.json').read_bytes())['source_sha256']
options=json.loads(Path('scripts/v23/priority_policy.json').read_bytes())
dest=out/'N16_EEG_Monitor_V23.exe'
if not dest.exists():
 build(baseline,dest,options['guard'],options['params'],Path('scripts/v23/monitor_dashboard.py'),blink_policy=orig/'blink_policy.json')
a=CArchiveReader(str(dest))
assert json.loads(a.extract(MANIFEST))['variants']['LowRepeat']['blink_burst_guard']==options['guard']
assert a.extract("PYZ.pyz")==CArchiveReader(str(baseline)).extract('PYZ.pyz')
subprocess.run([str(dest.resolve()),'--check'],check=True,creationflags=subprocess.CREATE_NO_WINDOW,timeout=50)
print(sha(dest),flush=True)
