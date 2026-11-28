import numpy as np
def multilabel_f1(probabilities, targets, threshold=0.5):
    p=np.asarray(probabilities); y=np.asarray(targets)
    if p.ndim!=2 or p.shape!=y.shape or not len(p): raise ValueError('Expected matching nonempty [N,C] arrays')
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not np.isin(y,[0,1]).all(): raise ValueError('Invalid probabilities or binary labels')
    pred=p>=threshold; truth=y.astype(bool)
    tp=(pred & truth).sum(axis=0); fp=(pred & ~truth).sum(axis=0); fn=(~pred & truth).sum(axis=0)
    denom=2*tp+fp+fn
    per=np.divide(2*tp,denom,out=np.zeros_like(tp,dtype=float),where=denom!=0)
    total=denom.sum()
    return {'macro_f1':float(per.mean()),'micro_f1':float(2*tp.sum()/total) if total else 0.0}
