import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
CLASS={1:0,3:1,4:2,6:3}

class DetectionCrops(torch.utils.data.Dataset):
    def __len__(self):
        return len(self.records)

def collate(rows):
    return dict(img=torch.stack([r['img'] for r in rows]),cls=torch.cat([r['cls'] for r in rows]),
        bboxes=torch.cat([r['bboxes'] for r in rows]),
        batch_idx=torch.cat([torch.full((len(r['cls']),),i,dtype=torch.float32) for i,r in enumerate(rows)]),
        source_ids=[r['source_id'] for r in rows])

def load_detector(path,device,joint):
    detector=YOLO(str(path)).model.float().to(device)
    detector.args=get_cfg(overrides=dict(task='detect',box=7.5,cls=.5,dfl=1.5))
    detector.criterion=None;detector.requires_grad_(joint)
    detector.train(joint)
    # One physical image per microbatch: keep the pretrained BN running state.
    for module in detector.modules():
        if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):module.eval()
    return detector
