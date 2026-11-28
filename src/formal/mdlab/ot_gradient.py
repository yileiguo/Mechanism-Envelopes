"""Algebraically equivalent batched OT callback for the author's optimizer.

No change to the native optimizer, probability weights, POT LP, or objective.
"""
import numpy as np

def gradient_factory():
    cache={}
    def gradient(dist_1,dist_2,L,wasserstein_type=2):
        import ot
        key=(id(dist_1),id(dist_2))
        if key not in cache:
            a=dist_1[0];b=dist_2[0];cache[key]=a[:,None,:]-b[None,:,:]
        diff=cache[key];flat=diff.reshape(-1,L.shape[0]);transformed=flat@L;squared=np.sum(transformed**2,axis=1)
        if wasserstein_type==2:cost=squared.reshape(diff.shape[:2])
        elif wasserstein_type==1:cost=np.sqrt(squared).reshape(diff.shape[:2])
        else:raise ValueError('Only W1/W2 supported')
        plan=ot.emd(dist_1[1],dist_2[1],cost);value=float(np.sum(plan*cost));weight=plan.reshape(-1)
        if wasserstein_type==2:
            distance=np.sqrt(value)
            if abs(value)<1e-15:return float(distance),np.zeros_like(L)
            grad=(flat.T@(weight[:,None]*flat))@L/distance
        else:
            norm=np.sqrt(squared);weight=weight/np.where(norm>1e-12,norm,np.inf)
            grad=(flat.T@(weight[:,None]*flat))@L;distance=value
        return float(distance),grad
    return gradient
