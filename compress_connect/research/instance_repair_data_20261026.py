"""Native-scale training crops with explicit ignore support for hard negatives."""
import math
import random
import numpy as np
import torch
from PIL import Image
from scripts.train_joint_system_20261023 import DetectionCrops as Parent,CLASS,collate as parent_collate


class DetectionCrops(Parent):
    def __getitem__(self,key):
        epoch,index=key;r=self.records[index];s=self.size
        rng=random.Random(self.seed*10000019+epoch*100003+index)
        with Image.open(r['source_path']) as im:rgb=np.array(im.convert('RGB'))
        h,w=rgb.shape[:2];anns=self.labels[r['id']]
        if self.force_positive and anns:
            eligible=[a for a in anns if 4<=min(a['bbox'][2:]) and max(a['bbox'][2:])<.8*s]
            bx,by,bw,bh=(eligible or anns)[0]['bbox'];x=int(bx+bw/2-s/2);y=int(by+bh/2-s/2)
        elif rng.random()<.7 and anns:
            small=[a for a in anns if a['area']<1024]
            bx,by,bw,bh=rng.choice(small if small and rng.random()<.7 else anns)['bbox']
            x=int(bx+bw/2-rng.uniform(.25,.75)*s);y=int(by+bh/2-rng.uniform(.25,.75)*s)
        else:x,y=rng.randrange(max(1,w-s+1)),rng.randrange(max(1,h-s+1))
        x,y=max(0,min(x,max(0,w-s))),max(0,min(y,max(0,h-s)))
        crop=rgb[y:y+s,x:x+s].copy();hh,ww=crop.shape[:2]
        crop=np.pad(crop,((0,s-hh),(0,s-ww),(0,0)),mode='edge')
        valid=np.zeros((s,s),dtype=bool);valid[:hh,:ww]=True;kept=[]
        def clipped(box):
            bx,by,bw,bh=box
            return max(0,bx-x),max(0,by-y),min(ww,bx+bw-x),min(hh,by+bh-y)
        def mark(box,value):
            x1,y1,x2,y2=clipped(box)
            if x2>x1 and y2>y1:valid[math.floor(y1):math.ceil(y2),math.floor(x1):math.ceil(x2)]=value
        for box in self.ignored[r['id']]:mark(box,False)
        for ann in anns:
            x1,y1,x2,y2=clipped(ann['bbox']);bw,bh=x2-x1,y2-y1
            if min(bw,bh)<=0:continue
            if bw*bh/ann['area']<.25 or min(bw,bh)<2:mark(ann['bbox'],False);continue
            kept.append((ann,[((x1+x2)/2)/s,((y1+y2)/2)/s,bw/s,bh/s]))
        for ann,_ in kept:mark(ann['bbox'],True)
        crop[~valid]=114
        boxes=np.array([b for _,b in kept],dtype=np.float32).reshape(-1,4)
        classes=np.array([CLASS[a['category_id']] for a,_ in kept],dtype=np.float32).reshape(-1,1)
        if rng.random()<.5:
            crop=crop[:,::-1].copy();valid=valid[:,::-1].copy()
            if len(boxes):boxes[:,0]=1-boxes[:,0]
        return dict(img=torch.from_numpy(crop).permute(2,0,1).float()/255,
            cls=torch.from_numpy(classes),bboxes=torch.from_numpy(boxes),source_id=r['id'],
            valid_mask=torch.from_numpy(valid.astype(np.float32))[None])


def collate(rows):
    batch=parent_collate(rows);batch['valid_mask']=torch.stack([r['valid_mask'] for r in rows]);return batch
