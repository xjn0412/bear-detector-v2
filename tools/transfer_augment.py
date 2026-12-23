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
        plan = getattr(self, "plan", None)
        if plan and strong and side==640 and r.random() < plan["iou_crop"]:
            im,b = iou_crop(im,b,r)
        flip=r.random()<.5
        vert=self.rotatable and r.random()<.5
        z=1.
        if strong and r.random()<.85:
            z=r.uniform(*plan["zoom"]) if plan else r.uniform(1.,2.4) if self.small else r.uniform(.8 if self.defect else .68,1.45 if self.defect else 1.65)
        if z>1 and len(b):
            x,y=r.choice(b)[1:3]
            ox=float(np.clip(r.uniform(.2,.8)-x*z,1-z,0))
            oy=float(np.clip(r.uniform(.2,.8)-y*z,1-z,0))
        else:
            ox,oy=r.random()*(1-z),r.random()*(1-z)
        img,lab=affine(im,b,side,z,ox,oy,flip,vert)
        if len(b) and not len(lab):
            img,lab=affine(im,b,side,1.,0.,0.,flip,vert)
        if plan and side==320 and plan['recipe']=='coco':
            return rotate_tile(img,lab,r)
        return img,lab

    def run(self,job):
        i,seed,strong,mix=job
        r=random.Random(seed)
        if strong and mix and r.random()<self.mosaic:
            out=np.empty((640,640,3),dtype=np.uint8)
            labels=[]
            ids=[i]+r.sample(range(len(self.ims)),3)
            if hasattr(self, 'plan'):
                ids=[i]+[(i+j)%len(self.ims) for j in r.sample(range(1,len(self.ims)),3)]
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
        if strong and r.random()<getattr(self,"plan",{}).get("photometric",.8):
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


def iou_crop(image, boxes, rng):
    """Crop around an object only when its overlap with the crop meets the sampled IoU."""
    if not len(boxes):
        return image, boxes
    threshold = rng.choice((.1, .3, .5))
    h, w = image.shape[:2]
    centers, half = boxes[:, 1:3], boxes[:, 3:] / 2
    for _ in range(8):
        side = rng.uniform(.4, 1.)
        x, y = rng.choice(centers)
        start = np.clip(np.array([x, y]) - side * np.array([rng.random(), rng.random()]), 0, 1-side)
        pixels = np.array([w, h])
        a, b = np.rint(start*pixels).astype(int), np.rint((start+side)*pixels).astype(int)
        if min(b-a) < 2:
            continue
        lo, hi = a/pixels, b/pixels
        left, right = np.maximum(centers-half, lo), np.minimum(centers+half, hi)
        area = np.maximum(right-left, 0).prod(axis=1)
        iou = area / ((2*half).prod(axis=1) + (hi-lo).prod() - area)
        keep = ((centers >= lo) & (centers < hi)).all(axis=1) & (area > 0)
        if not (keep & (iou >= threshold)).any():
            continue
        crop = boxes[keep].copy()
        crop[:, 1:3] = ((left[keep]+right[keep])/2-lo)/(hi-lo)
        crop[:, 3:] = (right[keep]-left[keep])/(hi-lo)
        return image[a[1]:b[1], a[0]:b[0]], crop
    return image, boxes


def rotate_tile(image, boxes, rng):
    side = image.shape[0]
    matrix = cv2.getRotationMatrix2D((side/2, side/2), rng.uniform(-10,10), 1)
    if len(boxes):
        corners = boxes[:, None, 1:3] + boxes[:, None, 3:] * np.array(
            [[-.5,-.5],[-.5,.5],[.5,-.5],[.5,.5]])
        pts = (corners @ matrix[:, :2].T + matrix[:, 2]/side).clip(0, 1)
        lo, hi = pts.min(1), pts.max(1)
        keep = ((hi-lo)*side >= 1).all(axis=1)
        if not keep.any():
            return image, boxes
        boxes = boxes[keep].copy()
        boxes[:, 1:3] = ((hi+lo)/2)[keep]
        boxes[:, 3:] = (hi-lo)[keep]
    return cv2.warpAffine(image, matrix, (side, side), borderValue=(114,)*3), boxes


class AdaptiveAugment(Augment):
    def __init__(self, images, labels, plan, objects):
        super().__init__(images, labels, plan['tiny'], plan['flipud'],
                         plan['domain']=='defect', plan['sparse'])
        self.plan, self.objects = plan, objects
        self.mosaic = plan['mosaic']

    def paste(self, out, boxes, rng):
        """Paste a segmented donor only into free space. Never use rectangle cutouts."""
        from pycocotools import mask as masks
        idx = rng.randrange(len(self.ims))
        candidates = [a for a in self.objects[idx] if a.get('segmentation')]
        if not candidates:
            return out, boxes
        a = rng.choice(candidates)
        donor = self.ims[idx]
        h,w = donor.shape[:2]
        seg = a['segmentation']
        # Only COCO polygon masks with valid vertices enter the native rasterizer.
        if not isinstance(seg, list) or not all(isinstance(p,list) and len(p)>=6 and
                len(p)%2==0 and all(type(v) in (int,float) and np.isfinite(v) and
                0<=v<=(w,h)[k%2]+.01 for k,v in enumerate(p)) for p in seg):
            return out, boxes
        mask = masks.decode(masks.merge(masks.frPyObjects(seg,h,w)))
        mask = cv2.resize(mask,(640,640),interpolation=cv2.INTER_NEAREST).astype(bool)
        yy,xx = np.nonzero(mask)
        if len(xx)<16:
            return out, boxes
        lo = np.array([xx.min(),yy.min()])/640
        hi = np.array([xx.max()+1,yy.max()+1])/640
        if len(boxes):
            c,half = boxes[:,1:3], boxes[:,3:]/2
            if np.any(((c+half > lo) & (c-half < hi)).all(1)):
                return out, boxes
        out[mask] = cv2.resize(donor,(640,640))[mask]
        extra = np.array([[a['category_id'], *((hi+lo)/2), *(hi-lo)]], dtype=np.float32)
        return out, np.concatenate([boxes,extra])

    def run(self, job):
        image, boxes = super().run(job)
        i,seed,strong,mix = job
        if strong and mix:
            r = random.Random(seed+1789289)
            if r.random() < self.plan['copy_paste']:
                image, boxes = self.paste(image, boxes, r)
            if r.random() < self.plan['mixup']:
                idx = (i+r.randrange(1,len(self.ims))) % len(self.ims)
                donor, extra = self.tile(idx,640,r,True)
                image = cv2.addWeighted(image,.5,donor,.5,0)
                boxes = np.concatenate([boxes,extra])
        return image,boxes
