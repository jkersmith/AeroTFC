"""User-specified four-class native-resolution evaluation; no paths to study data."""
from pathlib import Path
import torch
from PIL import Image
from scripts.training import VisDrone
from scripts.aerotfc_static_deployment import StaticProfile,baseline as base
from compress_connect.research.revision_metrics_20261022 import evaluate

@torch.inference_mode()
def run(a,encode,decode):
    data=VisDrone(a.data.resolve())
    p=StaticProfile(a.profile)
    q=p.q if a.q is None else base.canonical_q(a.q)
    sender=base.endpoint(p.manifest,'sender',a.device)
    receiver=base.endpoint(p.manifest,'receiver',a.device)
    a.output.mkdir(exist_ok=False,parents=True)
    gt=dict(images=[],annotations=[],categories=[dict(id=i,name=c) for i,c in
            [(1,'person'),(3,'car'),(4,'motorcycle'),(6,'truck')]])
    predictions=[]
    total=pixels=0
    for r in data.records:
        file=Path(r['source_path'])
        iid=r['id']
        packet,k=encode(p,sender,file,q)
        path=a.output/f'{iid:07d}.seb'
        path.write_bytes(packet)
        restored,y,info,out,_=decode(p,receiver,path.read_bytes(),iid)
        if (restored!=k).any():
            raise RuntimeError('Decoder mismatch')
        predictions.extend(out)
        total+=path.stat().st_size
        pixels+=info['width']*info['height']
        gt['images'].append(dict(id=iid,file_name=file.name,width=info['width'],height=info['height']))
        def add(box,category,ignore):
            gt['annotations'].append(dict(id=len(gt['annotations'])+1,image_id=iid,bbox=list(box),
                                      area=box[2]*box[3],category_id=category,iscrowd=ignore,ignore=ignore))
        for label in data.labels[iid]:
            add(label['bbox'],label['category_id'],0)
        for box in sorted(data.ignored[iid]):
            for c in gt['categories']:
                add(box,c['id'],1)
    result,_=evaluate(gt,predictions)
    result.update(images=len(data),file_bytes=total,source_pixels=pixels,bpp=8*total/pixels,
                  q=q,table_bytes=p.table_path.stat().st_size,fingerprint=data.fingerprint)
    base.write_json(a.output/'index.json',gt['images'])
    base.write_json(a.output/'predictions.json',predictions)
    base.write_json(a.output/'metrics.json',result)
    print(result)
