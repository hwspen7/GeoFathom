"""Conservative, label-free scene features and grouped validation-only routing."""
import numpy as np

FEATURES=("brightness","contrast","chroma","horizontal_gradient","vertical_gradient")
MIN_GROUPS=4
MARGIN=.02


def image_features(rgb,valid):
    rgb=np.asarray(rgb);valid=np.asarray(valid)
    if (rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8
            or valid.shape!=rgb.shape[:2] or valid.dtype!=np.bool_ or not valid.any()):
        raise ValueError("Router requires observed uint8 RGB pixels.")
    gray=rgb.astype(np.float32).mean(axis=2)/255
    def gradient(axis):
        delta=np.abs(np.diff(gray,axis=axis))
        pair=(valid[:,1:]&valid[:,:-1]) if axis==1 else (valid[1:]&valid[:-1])
        return float(delta[pair].mean()) if pair.any() else 0.
    return [float(gray[valid].mean()),float(gray[valid].std()),
            float(((rgb.max(axis=2)[valid].astype(float)-rgb.min(axis=2)[valid])/255).mean()),
            gradient(1),gradient(0)]


def _fit(x,y,groups):
    # Equal source-group weight; fixed ridge coefficient, no test tuning.
    _,inverse,counts=np.unique(groups,return_inverse=True,return_counts=True)
    weight=1/counts[inverse];weight/=weight.sum()
    mean=np.average(x,axis=0,weights=weight)
    scale=np.maximum(np.sqrt(np.average((x-mean)**2,axis=0,weights=weight)),.01)
    z=np.column_stack((np.ones(len(x)),(x-mean)/scale))
    regularizer=np.diag([0.]+[.1]*x.shape[1])
    beta=np.linalg.solve(z.T@(weight[:,None]*z)+regularizer,z.T@(weight*y))
    return {"mean":mean.tolist(),"scale":scale.tolist(),"beta":beta.tolist(),
            "minimum":x.min(axis=0).tolist(),"maximum":x.max(axis=0).tolist()}


def decide(profile,features):
    x=np.asarray(features,float)
    if x.shape!=(len(FEATURES),) or not np.isfinite(x).all():
        raise ValueError("Invalid router feature vector.")
    low=np.asarray(profile["minimum"]);high=np.asarray(profile["maximum"])
    if np.any(x<low-1e-8) or np.any(x>high+1e-8):
        return {"mode":"precision","reason":"outside_validation_feature_range","estimated_gain":None}
    z=np.r_[1.,(x-np.asarray(profile["mean"]))/np.asarray(profile["scale"])]
    gain=float(z@np.asarray(profile["beta"]))
    return {"mode":"fast" if gain>MARGIN else "precision",
            "reason":"predicted_validation_gain" if gain>MARGIN else "conservative_default",
            "estimated_gain":gain}


def crossfit_router(rows):
    """Fit Fast-minus-Precision balanced score using validation scenes only.

    Leave an entire region out when at least three regions exist; otherwise
    leave a source group out. No holdout access or automatic model deployment.
    """
    if not rows or any(r["split"]!="validation" for r in rows):
        raise ValueError("Router training must use only validation rows.")
    if len({r["sample_id"] for r in rows})!=len(rows):
        raise ValueError("Duplicate router samples.")
    groups=np.array([r["group"] for r in rows])
    regions=np.array([r["region"] for r in rows])
    if any(len(set(regions[groups==g]))!=1 for g in set(groups)):
        raise ValueError("A router source group cannot span regions.")
    x=np.asarray([r["features"] for r in rows],float)
    fast=np.asarray([r["fast_score"] for r in rows],float)
    precision=np.asarray([r["precision_score"] for r in rows],float)
    if (x.shape!=(len(rows),len(FEATURES)) or not np.isfinite(x).all()
            or not np.isfinite(fast).all() or not np.isfinite(precision).all()
            or np.any((fast<0)|(fast>1)|(precision<0)|(precision>1))):
        raise ValueError("Invalid validation router evidence.")
    if len(set(groups))<MIN_GROUPS:
        return {"evaluated":False,"reason":"Need at least four validation source groups.","qualified":False}
    fold_key=regions if len(set(regions))>=3 else groups
    chosen=np.zeros(len(rows),bool);decisions=[]
    for key in sorted(set(fold_key)):
        train=fold_key!=key;test=~train
        if len(set(groups[train]))<2:
            return {"evaluated":False,"reason":"Insufficient training groups in a fold.","qualified":False}
        profile=_fit(x[train],(fast-precision)[train],groups[train])
        for i in np.flatnonzero(test):
            d=decide(profile,x[i]);chosen[i]=d["mode"]=="fast"
            decisions.append({"sample_id":rows[i]["sample_id"],"fold":str(key),**d})
    selected=np.where(chosen,fast,precision)
    def macro(values):
        return float(np.mean([values[groups==g].mean() for g in sorted(set(groups))]))
    return {"evaluated":True,"qualified":False,"features":list(FEATURES),
            "fold_type":"region" if fold_key is regions else "source_group",
            "groups":len(set(groups)),"samples":len(rows),"fast_selected":int(chosen.sum()),
            "group_macro_selected_score":macro(selected),"group_macro_precision_score":macro(precision),
            "group_macro_fast_score":macro(fast),"group_macro_oracle_score":macro(np.maximum(fast,precision)),
            "decisions":decisions,"profile":_fit(x,fast-precision,groups),
            "margin":MARGIN,"scope":"Validation-only experiment, not independently qualified or deployed."}
