"""Validation-only object correctness evidence and grouped calibration."""
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from skimage.measure import label
from .building_external import match_instances


def object_examples(ids,truth,probability,valid):
    """Rank predicted connected objects by semantic score; unique IoU matches."""
    if (ids.shape!=truth.shape or ids.shape!=probability.shape or ids.shape!=valid.shape
            or valid.dtype!=np.bool_ or not np.isfinite(probability[valid]).all()
            or np.any((probability[valid]<0)|(probability[valid]>1))):
        raise ValueError("Invalid object risk evidence.")
    pred=label(np.where(valid,ids,0),background=0,connectivity=1).astype(np.int32)
    ref=label(np.where(valid,truth,0),background=0,connectivity=1).astype(np.int32)
    counts=np.bincount(pred.ravel())
    keep=counts>=9;keep[0]=False
    pred=np.where(keep[pred],pred,0).astype(np.int32)
    count=np.bincount(pred.ravel(),minlength=len(counts))
    sums=np.bincount(pred.ravel(),weights=np.where(valid,probability,0).ravel(),minlength=len(counts))
    # Strict >0.5 gives unique matches for disjoint partitions; at exactly
    # 0.5 deterministic matching is used and duplicates cannot count twice.
    matches=match_instances(pred,ref,minimum_iou=.5)
    positive={m["primary"] for m in matches}
    return [{"score":float(sums[i]/count[i]),"correct":int(i in positive)}
            for i in range(1,len(count)) if count[i]>0]


def calibrate(rows):
    """Group-held-out Platt calibration; no promotion and no test-label tuning."""
    if any(r["split"]!="validation" for r in rows):
        raise ValueError("Object calibration is validation only.")
    if not rows:
        return {"evaluated":False,"reason":"No independent validation instance labels."}
    scores=np.asarray([r["score"] for r in rows],float)
    y=np.asarray([r["correct"] for r in rows],float)
    groups=np.asarray([r["group"] for r in rows])
    if (not np.isfinite(scores).all() or np.any((scores<0)|(scores>1))
            or not np.isin(y,[0,1]).all()):
        raise ValueError("Invalid object calibration scores or targets.")
    if len(set(groups))<4 or len(set(y))<2:
        return {"evaluated":False,"reason":"Need four source groups and both correctness classes."}
    p=np.clip(scores,1e-6,1-1e-6);x=np.log(p)-np.log1p(-p)
    def fit(mask):
        if len(set(y[mask]))<2:
            return None
        _,inv,c=np.unique(groups[mask],return_inverse=True,return_counts=True)
        weight=1/c[inv];weight/=weight.sum()
        def loss(b):
            z=b[0]*x[mask]+b[1]
            return float(np.sum(weight*(np.logaddexp(0,z)-y[mask]*z))+
                         .001*((b[0]-1)**2+b[1]**2))
        opt=minimize(loss,[1.,0.],bounds=[(0.,8.),(-8.,8.)],method="L-BFGS-B")
        return opt.x if opt.success and np.isfinite(opt.x).all() else None
    predicted=np.zeros(len(y))
    for group in sorted(set(groups)):
        test=groups==group;b=fit(~test)
        if b is None:
            return {"evaluated":False,"reason":"Insufficient outcomes or failed calibration fold."}
        predicted[test]=expit(b[0]*x[test]+b[1])
    full=fit(np.ones(len(y),bool))
    if full is None:
        return {"evaluated":False,"reason":"Full development calibration failed."}
    def group_brier(a):
        return float(np.mean([np.square(a[groups==g]-y[groups==g]).mean() for g in sorted(set(groups))]))
    return {"evaluated":True,"qualified":False,"groups":len(set(groups)),"objects":len(y),
            "raw_group_macro_brier":group_brier(scores),"crossfit_group_macro_brier":group_brier(predicted),
            "slope":float(full[0]),"intercept":float(full[1]),
            "risk_coverage":[{"threshold":t,"objects":int((predicted>=t).sum()),
                "coverage":float((predicted>=t).mean()),
                "error_rate":float(1-y[predicted>=t].mean()) if (predicted>=t).any() else None}
                for t in (.5,.7,.8,.9)],
            "target":"one-to-one native partition IoU >= .5; not positional accuracy",
            "scope":"Validation-only crossfit; not independent calibrated confidence."}
