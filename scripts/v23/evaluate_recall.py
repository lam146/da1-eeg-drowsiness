"""Run from da1 with the existing feature caches and build venv.
PowerShell: $env:PYTHONPATH="scripts/v19;scripts;tmp;src"
tmp/n16-build-venv/Scripts/python.exe scripts/v23/evaluate_recall.py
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
def refit_base(held):
    # Each subject/class group receives equal weight within its class.
    t=np.arange(len(s))
    age=t-np.maximum.accumulate(np.where(np.r_[True,s[1:]!=s[:-1]],t,-1))
    use=(ids!=held)&(labels>=0)&(age%8==5)
    assert set(ids[use])==set(PEOPLE)-{held}
    yy=labels[use]
    who=ids[use]
    w=np.ones(len(yy))
    for label in (0,1):
        for name in np.unique(who[yy==label]):
            mask=(who==name)&(yy==label)
            w[mask]=1/mask.sum()
        w[yy==label] *= len(w)/(2*w[yy==label].sum())
    scaler=StandardScaler().fit(xx[use],sample_weight=w)
    model=LogisticRegression(C=.05,max_iter=1000).fit(scaler.transform(xx[use]),yy,sample_weight=w)
    def predict(raw):
        return expit((raw-scaler.mean_)@(model.coef_[0]/scaler.scale_)+model.intercept_[0])
    return predict(xx),None,dict(training_people=sorted(set(who)),rows=len(yy),
        weights=model.coef_[0].tolist(),scale=scaler.scale_.tolist(),mean=scaler.mean_.tolist(),bias=float(model.intercept_[0]))


import hashlib
out=Path('output/N16_V23_UuTien')
dest=out/'N16_EEG_Monitor_V23.exe'
lib.PACKAGES["V12"]=dest
model=json.loads(CArchiveReader(str(dest)).extract("n16_release"+chr(92)+"combined.json"))
assert dict(pack,threshold=.43)==model
r=np.full(len(s),np.nan)
folds={}
for p in PEOPLE:
 risk,_,meta=refit_base(p)
 assert p not in meta['training_people'] and len(meta['training_people'])==4
 r[ids==p]=risk[ids==p]
 folds[p]=meta
np.testing.assert_allclose(r[ok],cross()[0][ok],atol=1e-8)
results={}
for name,score in [('loso',r),('fixed',f)]:
 d=load_detector('V12')
 z=np.zeros(len(s),bool)
 if name=='loso':d.model.model.predict_feature_dict=lambda feat:score[i]
 d.model.burst_guard.detects_burst=lambda samples:burst[i]
 for i in range(len(s)):
  if s[i]<0:d.reset()
  elif not valid[i]:
   d.policy.reset()
   d.model.clear_history(poor_signal=True)
  else:
   q=d.model.predict_feature_dict(dict(zip(pack["feature_names"],xx[i])))
   z[i]=d.policy.update(q)
 results[name]=dict(before=tables(score>=.43),after=tables(z))
 print(name,results[name]['after'],flush=True)
results["sha256"]=hashlib.sha256(dest.read_bytes()).hexdigest()
(out/'results.json').write_text(json.dumps(results,indent=2))
(out/'folds.json').write_text(json.dumps(folds,indent=2))
