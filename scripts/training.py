"""Portable adapter for the paper's training loops. No study-tree dependencies."""
from pathlib import Path
import copy, hashlib, json, math, os, sys
from PIL import Image
import torch
from scripts import base_loop as b, joint_loop
from compress_connect.research.instance_repair_data_20261026 import DetectionCrops
ROOT=Path(__file__).resolve().parents[1]
WEIGHTS=ROOT/'weights/training'
MAPPING={1:1,2:1,4:3,6:6,10:4}

class VisDrone(DetectionCrops):
    """Use a caller-selected, extracted VisDrone training subset."""
    def __init__(self,path):
        self.seed=42
        self.size=512
        self.force_positive=False
        self.labels={}
        self.ignored={}
        self.records=[]
        digest=hashlib.sha256()
        for p in sorted((path/'images').iterdir()):
            if p.suffix.lower() not in {'.jpg','.jpeg','.png','.bmp'}:
                continue
            label=path/'annotations'/(p.stem+'.txt')
            sid=len(self.records)
            source_hash=b.sha(p)
            digest.update(json.dumps([p.name,source_hash,b.sha(label)]).encode())
            self.records.append(dict(id=sid,source_path=str(p),source_sha256=source_hash))
            self.labels[sid]=[]
            self.ignored[sid]=set()
            with Image.open(p) as im:
                w,h=im.size
            for line in label.read_text(encoding='utf-8-sig').splitlines():
                if not line.strip():
                    continue
                x,y,bw,bh,score,cls=[int(float(i)) for i in line.split(',')[:6]]
                xl,yt,xr,yb=max(x,0),max(y,0),min(w,x+bw),min(h,y+bh)
                if xr<=xl or yb<=yt:
                    continue
                box=(xl,yt,xr-xl,yb-yt)
                if score==0 or cls==0:
                    self.ignored[sid].add(box)
                elif cls in MAPPING:
                    self.labels[sid].append(dict(bbox=box,area=box[2]*box[3],category_id=MAPPING[cls]))
        self.fingerprint=digest.hexdigest()
        if not any(self.labels.values()):
            raise ValueError('No valid labeled objects for the four classes. Check images/ and annotations/.')

def add_commands(subs):
    for name in ('check-train','train'):
        c=subs.add_parser(name,help='Read-only training preflight' if name=='check-train' else 'Continue from a full training state')
        c.add_argument('--data',type=Path,required=name=='train',help='Directory containing images/ and annotations/')
        c.add_argument('--init',choices=['E21','E28'],default='E21')
        c.add_argument('--stage',choices=['base','joint'],default='base')
        if name=='train':
            c.add_argument('--output',type=Path,required=True)
            c.add_argument('--resume',action='store_true')
            c.add_argument('--epochs',type=int,default=1,help='Additional epochs, counting any unfinished epoch')
            c.add_argument('--max-updates',type=int,default=0,help='Optional limit on additional updates')
            c.add_argument('--from-joint',type=Path,help='Full joint checkpoint saved at an epoch boundary')

def main(a,load_graph):
    checking=a.action=='check-train'
    if a.stage=='joint' and a.init!='E21':
        raise ValueError('Joint continuation uses E21')
    cfg=b.read(ROOT/'configs/training.json')
    data=VisDrone(a.data.resolve()) if a.data else None
    if data is not None:
        print(len(data),'images, fingerprint:',data.fingerprint)
        b.collate([data[(0,0)]])
    cp=WEIGHTS/(a.init+'.pth')
    if not checking:
        if a.epochs<1 or a.max_updates<0:
            raise ValueError('Invalid epoch/update count')
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required for training')
        folder=a.output.resolve()
        if (folder/'PAUSE').exists():
            raise RuntimeError('Remove PAUSE to continue')
        if a.from_joint and (a.stage!='base' or a.resume or a.init!='E21'):
            raise ValueError('Use --from-joint only to initialize a new base run')
        if a.resume:
            meta=b.read(folder/'STUDY.json')
            if meta['fingerprint']!=data.fingerprint or meta['stage']!=a.stage or meta['config']!=cfg:
                raise ValueError('Cannot resume: data, stage, or training configuration changed')
            cp=folder/'latest.pth'
        else:
            folder.mkdir(parents=True,exist_ok=False)
            b.write(folder/'STUDY.json',dict(stage=a.stage,fingerprint=data.fingerprint,config=cfg,
                initial=a.init,joint_sha256=b.sha(a.from_joint) if a.from_joint else None))
    state=torch.load(cp,map_location='cpu',weights_only=False)
    if not checking and a.resume and state['study_sha256']!=b.sha(folder/'STUDY.json'):
        raise RuntimeError('Wrong resume directory or checkpoint')
    if not checking and a.from_joint:
        parent=torch.load(a.from_joint,map_location='cpu',weights_only=False)
        if parent['scheme']!=state['scheme'] or parent['batch']!=0:
            raise ValueError('Expected joint latest.pth at an epoch boundary')
        for key in ('system_state','optimizer','rng','epoch','lr_state','actual_updates','elapsed_seconds','rate_nominal'):
            state[key]=parent[key]
        state.update(parent_epoch=parent['epoch'],parent_actual_updates=parent['actual_updates'])
        del parent
    if a.stage=='base':
        if state['loss_revision']!=b.REVISION:
            raise ValueError('Incompatible training state')
        cfg['parent_epoch']=state['parent_epoch']
    ref=b.load_detector(WEIGHTS/'reference.pt','cpu',False).eval()
    system=load_graph(state)
    if checking:
        if a.stage=='joint':
            system.requires_grad_(True)
        opt=b.optimizer_for(system,copy.deepcopy(state['optimizer']))
        if b.digest(opt.state_dict())!=b.digest(state['optimizer']):
            raise RuntimeError('AdamW state mismatch')
        if b.digest(system.state_dict())!=b.digest(state['system_state']):
            raise RuntimeError('Graph/state mismatch')
        if state['rng']['torch'] is None or not state['rng']['cuda']:
            raise RuntimeError('Incomplete random state')
        print('OK:',a.init,'step',state['actual_updates'],'optimizer entries',len(opt.state),
              'classes',ref.names,'CUDA',torch.cuda.is_available())
        return
    if a.resume and state['batch']==len(data):
        state['batch']=0
        state['epoch']+=1
        if a.stage=='base':
            state.update(phase_epoch=state['phase_epoch']+1,phase_position=0)
    system=system.cuda().train()
    ref=ref.cuda()
    if a.stage=='joint':
        joint_loop.run(data,folder,state,ref,system,state['epoch']+a.epochs,a)
    else:
        stop=state['recovery_updates']+a.max_updates if a.max_updates else 0
        b.run(data,folder,cfg,state,ref,system,state['phase_epoch']+a.epochs,stop)
