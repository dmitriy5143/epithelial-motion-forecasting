"""Frozen functions copied verbatim from the verified November 27 package, modules/forecast/points.py."""
import hashlib
import numpy as np
from scipy.spatial.distance import pdist

MODELS = ("persistence","scalar","three_bin","shrink","direct_ridge")
SEEDS = (194711,194717,194719)

def zvec(arr):
    return arr[...,0]+1j*arr[...,1]

def axis(v,a):
    u=np.where(abs(v)>1e-12,v,a)
    return np.divide(u,abs(u),where=abs(u)>1e-12,out=np.ones_like(u))

def features(v,a,u):
    q=a*u.conj(); s,x,y=abs(v),q.real,q.imag
    return np.stack([s,x,y,s*s,x*x,y*y,s*x,s*y,x*y],axis=-1)

def clip(v,length):
    return v*np.minimum(1.,length/np.maximum(abs(v),1e-12))

def rng_key(name):
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:4],'little')

def external_predictions(v,a,model,control):
    ref=axis(v,a)
    bins=np.digitize(abs(v),model['speed_tertiles'])
    base=v+model['weight']*clip(a,model['clip'])
    shift=zvec(np.array(model['means']))[bins]*ref
    r=control['ridge']
    target=(features(v,a,ref)-r['mean'])/r['scale']
    ridge=zvec(np.einsum('ij,jk->ik',target,r['coefficients'])+r['intercept'])
    predictions=np.column_stack((v,base,base+shift,base+v*control['shrink']['signed_b'],v+ref*ridge))
    return predictions,bins,ref,shift

def fair_dispersion(z):
    # Mean distance over all unordered distinct member pairs, divided by two.
    return np.fromiter((pdist(np.column_stack((a.real,a.imag))).mean()*.5 for a in z),float,len(z))
