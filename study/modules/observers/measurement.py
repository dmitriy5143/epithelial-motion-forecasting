"""Native-image motion and consecutive outline measurements."""
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

def objects(binary):
    labels,n = ndi.label(binary)
    flat=labels.ravel()
    area=np.bincount(flat,minlength=n+1)
    ypos,xpos=np.indices(labels.shape)
    centers=np.column_stack([np.bincount(flat,weights=v.ravel())/area for v in (xpos,ypos)])
    edges=np.unique(np.r_[labels[0],labels[-1],labels[:,0],labels[:,-1],0])
    return labels,area,centers,edges


def match(start,end):
    a,aa,ac,aedge=start; b,ba,bc,bedge=end
    joints=np.bincount((a*len(ba)+b).ravel(),minlength=len(aa)*len(ba)).reshape(len(aa),len(ba))
    joints[0]=0
    joints[:,0]=0
    dest=joints.argmax(1)
    orig=joints.argmax(0)
    ids=np.arange(len(aa))
    shared=joints[ids,dest]
    ratio=ba[dest]/aa
    iou=shared/(aa+ba[dest]-shared)
    ok=(orig[dest]==ids)&(shared>0)&(ratio>=0.7)&(ratio<=1.4)
    ok&=~np.isin(ids,aedge)&~np.isin(dest,bedge)
    ok&=(joints.sum(1)-shared<=.15*aa)&((joints.sum(0)[dest]-shared)<=.15*ba[dest])
    return dest,bc[dest]-ac,iou,ok


def image_displacement(template, search_image):
    h,r=48,37
    tpl=template.astype(float)
    tpl-=tpl.mean()
    search=search_image.astype(float)
    def windows(x):
        sums=np.pad(x,((1,0),(1,0))).cumsum(0).cumsum(1)
        w=h*2+1
        return sums[w:,w:]-sums[w:,:-w]-sums[:-w,w:]+sums[:-w,:-w]
    variance=windows(search*search)-windows(search)**2/tpl.size
    cc=fftconvolve(search,tpl[::-1,::-1],mode='valid')/np.maximum(1e-12,np.sqrt(np.maximum(0,variance)))
    py,px=np.unravel_index(cc.argmax(),cc.shape); vec=np.array([px-r,py-r],float)
    for i,pos,p in ((0,px,cc[py]),(1,py,cc[:,px])):
        if 0<pos<len(p)-1:
            l,c,u=p[pos-1:pos+2];curv=l+u-2*c
            if curv<0:vec[i]+=np.clip(.5*(l-u)/curv,-.5,.5)
    return vec

