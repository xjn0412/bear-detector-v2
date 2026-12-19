"""Single-resample training augmentation for normalized class, cx, cy, w, h."""
import cv2
import numpy as np
import random

def affine(im, labels, side, z, ox, oy, flip=False, vertical=False):
    h,w=im.shape[:2]
    ax,ay=z,z
    if flip: ax,ox=-z,1-ox
    if vertical: ay,oy=-z,1-oy
    sx,sy=side*ax/w,side*ay/h
    M=np.array([[sx,0,side*ox+(sx-1)/2],[0,sy,side*oy+(sy-1)/2]])
    out=cv2.warpAffine(im,M,(side,side),flags=cv2.INTER_LINEAR,borderValue=(114,114,114))
    b=labels.copy()
    if len(b):
        c=b[:,1:3]*[ax,ay]+[ox,oy]
        half=b[:,3:5]*(z/2)
        lo,hi=np.clip(c-half,0,1),np.clip(c+half,0,1)
        b[:,1:3]=(lo+hi)/2
        b[:,3:5]=hi-lo
        keep=((hi-lo)*side>=1).all(axis=1)&((hi-lo).prod(axis=1)>=0.35*(2*half).prod(axis=1))
        b=b[keep]
    return out,b

class Augment:
    def __init__(self,images,labels,small,rotatable,defect,sparse):
        self.ims,self.boxes=images,labels
        self.small,self.rotatable,self.defect=small,rotatable,defect
        self.mosaic=0 if small or sparse else (.12 if defect else .25)

    def tile(self,i,side,r,strong):
        im,b=self.ims[i],self.boxes[i]
        flip=r.random()<.5
        vert=self.rotatable and r.random()<.5
        z=1.
        if strong and r.random()<.85:
            z=r.uniform(1.,2.4) if self.small else r.uniform(.8 if self.defect else .68,1.45 if self.defect else 1.65)
        if z>1 and len(b):
            x,y=r.choice(b)[1:3]
            ox=float(np.clip(r.uniform(.2,.8)-x*z,1-z,0))
            oy=float(np.clip(r.uniform(.2,.8)-y*z,1-z,0))
        else:
            ox,oy=r.random()*(1-z),r.random()*(1-z)
        img,lab=affine(im,b,side,z,ox,oy,flip,vert)
        if len(b) and not len(lab):
            img,lab=affine(im,b,side,1.,0.,0.,flip,vert)
        return img,lab

    def run(self,job):
        i,seed,strong,mix=job
        r=random.Random(seed)
        if strong and mix and r.random()<self.mosaic:
            out=np.empty((640,640,3),dtype=np.uint8)
            labels=[]
            ids=[i]+r.sample(range(len(self.ims)),3)
            r.shuffle(ids)
            for slot,idx in enumerate(ids):
                a,b=self.tile(idx,320,r,True)
                x,y=slot%2,slot//2
                out[y*320:y*320+320,x*320:x*320+320]=a
                b[:,1:]/=2
                b[:,1:3]+=[x*.5,y*.5]
                labels.append(b)
            boxes=np.concatenate(labels)
        else:
            out,boxes=self.tile(i,640,r,strong)
        if strong and r.random()<.8:
            v=.12 if self.defect else .22
            gain=r.uniform(1-v,1+v)
            bias=r.uniform(-v,v)*100
            lut=np.clip(np.arange(256)*gain+bias,0,255).astype('uint8')
            out=cv2.LUT(out,lut)
            if not self.defect and r.random()<.45:
                gray=cv2.cvtColor(cv2.cvtColor(out,cv2.COLOR_RGB2GRAY),cv2.COLOR_GRAY2RGB)
                sat=r.uniform(.55,1.4)
                out=cv2.addWeighted(out,sat,gray,1-sat,0)
        return out,boxes
