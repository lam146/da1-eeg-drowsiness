"""Run from da1 with the existing feature caches and build venv.
PowerShell: $env:PYTHONPATH="scripts/v19;scripts;tmp;src"
tmp/n16-build-venv/Scripts/python.exe scripts/v23/train_priority.py
"""
import functools
from train_priority_v3 import order,pack,SOURCES
from sweep_664_s0105 import choose_inputs
from v23 import monitor_blink_guard as guard
import sys
sys.modules['monitor_blink_guard']=guard
from v12_sim import *
import v12_refit as vr,pandas as pd
from PyInstaller.archive.readers import CArchiveReader
base=next(Path('output').glob('N16_V23_Chop*'))
exe=next(base.glob('*HaiTocDo.exe'))
assert json.loads(CArchiveReader(str(exe)).extract('n16_release\\combined.json'))==pack
lib.PACKAGES['V12']=exe
allpaths=[i for src in SOURCES for i in json.loads((src/'inputs.json').read_bytes())]
names=order+[path.stem for path,*_ in choose_inputs()]
xx=np.full((len(s),12),np.nan)
for i,name in enumerate(names):
 if name=="blink":continue
 item,=[f for f in allpaths if Path(f['source']).stem==name]
 ix=np.where(s==i)[0]
 df=pd.read_pickle(item['cache']).set_index('sample_index').reindex(1535+128*np.arange(len(ix)))
 xx[ix]=df[pack['feature_names']].to_numpy()
ok=labels>=0
np.testing.assert_allclose(xx[ok,:11],x[ok])
f=expit((xx-pack['mean'])@(np.array(pack['weights'])/pack['scale'])+pack['bias'])
np.testing.assert_allclose(f[ok],frozen[ok],atol=.000051)
out=Path("output/N16_V23_ToiUu")
out.mkdir(exist_ok=True)
@functools.lru_cache(None)
def fit(held,C):
    t=np.arange(len(s))
    age=t-np.maximum.accumulate(np.where(np.r_[True,s[1:]!=s[:-1]],t,-1))
    use=(~np.isin(ids,held))&(labels>=0)&(age%8==5)
    assert set(ids[use])==set(PEOPLE)-set(held)
    yy=labels[use]
    who=ids[use]
    w=np.ones(len(yy))
    for label in (0,1):
        w[yy==label]=len(w)/(2*(yy==label).sum())
    scaler=StandardScaler().fit(xx[use],sample_weight=w)
    model=LogisticRegression(C=C,max_iter=1000).fit(scaler.transform(xx[use]),yy,sample_weight=w*np.where(yy==1,1.15,1))
    def predict(raw):
        return expit((raw-scaler.mean_)@(model.coef_[0]/scaler.scale_)+model.intercept_[0])
    return predict(xx),None,dict(training_people=sorted(set(who)),rows=len(yy),
        weights=model.coef_[0].tolist(),scale=scaler.scale_.tolist(),mean=scaler.mean_.tolist(),bias=float(model.intercept_[0]))

def alarm(r,policy):
 t,n,h,k,l,m=policy
 def run(a,n):
  v=a.copy()
  for i in range(1,n):v[i:] &= a[:-i]
  v[:n-1]=False
  return v
 a=run(r>=t,n)|run(r>=h,k)
 b=run(r<l,m)|~np.isfinite(r)
 i=np.arange(len(r))
 return np.maximum.accumulate(np.where(a,i,-1))>np.maximum.accumulate(np.where(b,i,-1))
def params(t,n=4,k=3,m=3):
 return [round(t,4),n,round(t+.02,4),k,round(t-.015,4),m]
Cs=[.0001,.001,.01,.05]
def cv(skip,C):
 r=np.full(len(s),np.nan)
 for p in PEOPLE:
  if p in skip:continue
  y,_,meta=fit(tuple(sorted(skip+(p,))),C)
  ix=(ids==p)&valid
  r[ix]=y[ix]
 return r
def nested(C,blend,n,k,m,delta,ts):
 assert blend==0
 z=np.zeros(len(s),bool)
 ps={}
 for p in PEOPLE+[None]:
  skip=(p,) if p else ()
  r=cv(skip,C);u=(labels==1)&np.isfinite(r);v=(labels==0)&np.isfinite(r)
  choices=[]
  for t in ts:
   par=[t,n,round(t+delta,4),k,round(t-.015,4),m]
   a=alarm(r,par)
   rec=a[u].mean();fp=a[v].mean()
   choices.append((abs(rec-.6)+.2*fp,t,par))
  par=min(choices)[-1]
  q=fit(skip,C)[0];q[~valid]=np.nan
  if p:
   z[ids==p]=alarm(q,par)[ids==p]
   ps[p]=par[0]
  else:fixed=alarm(q,par)
 return [round(float(q),4) for q in [z[labels==1].mean(),z[labels==0].mean(),fixed[labels==1].mean(),fixed[labels==0].mean()]],ps,par,stats(z)['episodes']
from v23.build_monitor_blink_guard import build
BASE_EXE=Path("output/N16_HaiTocDo_Windows/N16_EEG_Monitor_HaiTocDo.exe")
ORIGINAL_HASH=json.loads((base/"build_haitocdo.json").read_bytes())["source_sha256"]
import subprocess
def run_exe(path,arg):subprocess.run([str(path.resolve()),arg],check=True,creationflags=subprocess.CREATE_NO_WINDOW,timeout=45)
import hashlib,shutil
assert hashlib.sha256(BASE_EXE.read_bytes()).hexdigest()==ORIGINAL_HASH
C=.01
_,ps,par,_=nested(C,0,24,2,12,.20,[.49,.50,.51,.52,.53])
_,_,meta=fit((),C)
model={**pack,**{k:meta[k] for k in ('scale','weights','bias','mean')},'threshold':par[0]}
model_file=out/'model.json'
dest=out/'N16_EEG_Monitor_V23.exe'
if not dest.exists():
 model_file.write_text(json.dumps(model,indent=2))
 build(BASE_EXE,dest,None,par,Path('scripts/v23/monitor_dashboard.py'),model_file,base/'blink_policy.json')
assert json.loads(CArchiveReader(str(dest)).extract('n16_release\\combined.json'))==model
run_exe(dest,'--check')
a=CArchiveReader(str(dest));old=CArchiveReader(str(exe))
assert a.extract('n16_live_app')==old.extract('n16_live_app')
assert a.extract('PYZ.pyz')==old.extract('PYZ.pyz')
lib.PACKAGES['V12']=dest
def replay(r,ps):
 z=np.zeros(len(s),bool);pred=z.copy()
 for p in PEOPLE:
  d=load_detector('V12')
  t=ps[p];pol=d.policy
  pol.threshold=t;pol.support_threshold=t;pol.fast_threshold=round(t+.2,4);pol.release_threshold=round(t-.015,4)
  for i in np.where(ids==p)[0]:
   if not valid[i] or not i or s[i]!=s[i-1]:pol.reset()
   if valid[i]:
    pred[i]=r[i]>=t
    z[i]=pol.update(float(r[i]))
  b=alarm(r,[t,24,round(t+.2,4),2,round(t-.015,4),12])
  assert np.array_equal(z[ids==p],b[ids==p])
 return dict(before=tables(pred),after=tables(z))
r=cv((),C)
d=load_detector('V12')
f=np.full(len(s),np.nan)
for i in np.flatnonzero(valid):f[i]=d.model.predict_feature_dict(dict(zip(pack['feature_names'],xx[i])))
np.testing.assert_allclose(f[valid],fit((),C)[0][valid],atol=1e-10)
res=dict(loso=replay(r,ps),fixed=replay(f,dict.fromkeys(PEOPLE,par[0])),params=par,folds=ps,sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
(out/'results.json').write_text(json.dumps(res,indent=2))
print(res['loso']['after'],res['fixed']['after']['pooled'])
