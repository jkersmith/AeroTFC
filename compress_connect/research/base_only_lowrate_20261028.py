"""Independent base-only low-rate launch helpers; inherited CTF5 wire."""
from __future__ import annotations
from datetime import datetime
import hashlib,json,math,os,subprocess
from pathlib import Path
import numpy as np
import psutil
import torch
from compress_connect.research.base_only_task_20261028 import make_system,INACTIVE_MODULES,gradient_norms
from compress_connect.research.budgeted_instance_codec_20261027 import optimizer_groups,stable_measure
from compress_connect.research.budgeted_instance_training_20261027 import digest
from compress_connect.research.instance_repair_codec_20261026 import branch_losses,calibrated_output
from compress_connect.research.fixed_instance_repair_loss_20261027 import make_fixed_support
from compress_connect.research.task_feature_wire_20261025 import qconfig
from compress_connect.research.instance_repair_data_20261026 import DetectionCrops,collate
ROOT=Path(__file__).resolve().parents[2]
REVISION='base-only-lowrate-ctf5-20261028-v2'
TARGETS=(.15,.15,.15,.125,.15,.15,.15,.175,.15,.15,.15,.20)

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix('.tmp');temp.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def capture_rng():
    import random
    return dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),numpy=np.random.get_state(),python=random.getstate())
def restore_rng(r):
    import random
    torch.set_rng_state(r['torch']);torch.cuda.set_rng_state_all(r['cuda']);np.random.set_state(r['numpy']);random.setstate(r['python'])
def gpu_exclusive():
    found=[]
    markers=['train_','evaluate_','probe_','verify_','calibrate_base_only_launch_']
    for p in psutil.process_iter(['pid','name','cmdline']):
        if p.pid==os.getpid() or not (p.info['name'] or '').lower().startswith('python'):continue
        command=' '.join(p.info['cmdline'] or []).replace('\\','/')
        if any('scripts/'+n in command for n in ['train_base_only_lowrate_20261028.py','evaluate_base_only_lowrate_20261028.py','calibrate_base_only_launch_20261028.py']):
            found.append((p.pid,command))
    if found:raise RuntimeError('Other base GPU owner: '+repr(found))
    query=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    foreign=[int(s.strip()) for s in query.stdout.splitlines() if s.strip().isdigit() and int(s.strip())!=os.getpid()]
    if foreign:raise RuntimeError('GPU already owned: '+repr(foreign))

def data_split(frozen):
    frozen=Path(frozen);records=read(frozen/'data/train_full/records.json')
    validation=read(frozen/'unseen_context_20261027/cache_01/RUN.json')
    calibration=read(frozen/'data/calibration/records.json')
    forbidden_groups=set(validation['source_groups'])|{r['source_group'] for r in calibration}
    forbidden_sha=set(validation['source_sha256'])|{r['source_sha256'] for r in calibration}
    train=[i for i,r in enumerate(records) if r['source_group'] not in forbidden_groups and r['source_sha256'] not in forbidden_sha]
    assert len(train)==5251
    return dict(train_indices=train,validation_indices=validation['indices'],train_groups=sorted({records[i]['source_group'] for i in train}),
                validation_groups=validation['source_groups'],calibration_groups=sorted({r['source_group'] for r in calibration}),
                train_sha256=[records[i]['source_sha256'] for i in train],
                validation_sha256=validation['source_sha256'],all_records_sha256=sha(frozen/'data/train_full/records.json'),
                scope='Internal base-phase held-out groups; original joint encoder used train_full')
class PhaseData:
    def __init__(self,indices,size=512,force_positive=False):
        self.original=DetectionCrops(size,force_positive=force_positive);self.indices=indices
    def __len__(self):return len(self.indices)
    def __getitem__(self,key):
        epoch,index=key
        return self.original[(epoch,self.indices[index])]

def from_candidate(system,reference,batch,candidate,q,rate_weight):
    base,payload=system.quantize(system.base_stream(candidate),q,'base')
    features,_=system.task_features(base)
    with torch.autocast(device_type=base.device.type,enabled=False):
        features=[f.float() for f in features]
        detection,background,quality,_=branch_losses(system,reference,batch,features)
        task=detection+.25*background+.25*quality
        pixels=batch['img'].shape[0]*batch['img'].shape[-2]*batch['img'].shape[-1]
        rate=(payload+608)/pixels
        loss=task+float(rate_weight)*rate
    with torch.no_grad():
        output=calibrated_output(system.receiver,[f.detach() for f in features])
        support=make_fixed_support(output,batch)
        measure=stable_measure(system.receiver,output,support)
        error=float(measure['instance_error'].mean()) if len(support.gt_indices) else 0.
        classification=float(measure['classification'].mean()) if len(support.gt_indices) else 0.
        localization=float(measure['localization'].mean()) if len(support.gt_indices) else 0.
    parts=dict(task=task,base_detection=detection,hard_background=background,quality_calibration=quality,base_complete_rate=rate)
    metrics=dict(instance_error=error,classification_error=classification,localization_error=localization,instances=len(batch['bboxes']))
    return loss,parts,metrics,base

@torch.no_grad()
def fit_training_q(system,candidate,pixels,target,iterations=8):
    """GT-free integer-CDF cost search, not an uncharged deployment rate controller."""
    cap=math.floor(float(target)*pixels/8);safe=cap-2.01;trials={}
    def measure(q):
        q=float(qconfig(q).cold_quant_step)
        if q not in trials:
            _,bits=system.quantize(system.base_stream(candidate.detach()),q,'base')
            trials[q]=float(bits)/8+76
        return trials[q]
    lo,hi=8.,64.
    if measure(lo)<=safe:return lo,dict(target_bpp=target,byte_cap=cap,estimated_bytes=measure(lo),trials=len(trials),lower_bound_hit=True)
    while measure(hi)>safe:
        hi*=2
        if hi>1024:raise FloatingPointError('Cannot admit training base under target budget')
    for _ in range(iterations):
        mid=float(qconfig((lo+hi)/2).cold_quant_step)
        if measure(mid)<=safe:hi=mid
        else:lo=mid
        if 0<=safe-measure(hi)<=.005*cap:break
    return hi,dict(target_bpp=target,byte_cap=cap,estimated_bytes=measure(hi),trials=len(trials),lower_bound_hit=False)

def optimizer_for(system,state):
    opt=torch.optim.AdamW(optimizer_groups(system),weight_decay=5e-4)
    opt.load_state_dict(state)
    return opt
def clip_groups(opt):
    return {g['name']:float(torch.nn.utils.clip_grad_norm_(g['params'],10. if g['name']=='receiver_tail' else 5.,error_if_nonfinite=True)) for g in opt.param_groups}
def frozen_names(system):
    inactive=set()
    for name,module in system.named_modules():
        if name in INACTIVE_MODULES:inactive.update(name+'.'+k for k in module.state_dict())
    inactive.add('entropy_model.detail_log_unit')
    return sorted(inactive)
def validate_source(study):
    s=read(Path(study)/'STUDY.json')
    for key in ['code_sha256','assets_sha256']:
        for path,h in s[key].items():
            assert sha(ROOT/Path(path))==h,path
    return s
