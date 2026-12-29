"""Continuous model/Adam/RNG training, with three-epoch external inspections."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse
import collections
import json
import math
from pathlib import Path
import random
import sys
import time
import shutil
import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.train_revision_full_20261022 import EpochBatches
from compress_connect.research.base_only_lowrate_20261028 import read,write,sha,capture_rng,restore_rng,collate,optimizer_for
from compress_connect.research.budgeted_instance_training_20261027 import norms
from compress_connect.research.budgeted_instance_codec_20261027 import objective,SCHEME

def run(dataset,study,state,reference,system,end_epoch,a):
    folder=study
    system.requires_grad_(True)
    optimizer=optimizer_for(system,state["optimizer"])
    epoch=state['epoch']
    a.end_epoch=end_epoch
    start_batch=state['batch']
    step=state['actual_updates']
    elapsed_offset=state['elapsed_seconds']
    lr_state=state['lr_state']
    rate_nominal=state['rate_nominal']
    restore_rng(state['rng'])
    sampler=EpochBatches(len(dataset),42,1)
    loader=DataLoader(dataset,batch_sampler=sampler,num_workers=0,collate_fn=collate,generator=torch.Generator().manual_seed(4242))
    if not (folder/'training.jsonl').exists():(folder/'training.jsonl').touch()
    if a.resume and (folder/'training.jsonl').exists():
        lines=(folder/'training.jsonl').read_text(encoding='utf-8').splitlines();kept=[];uncommitted=[]
        cursor=epoch*len(dataset)+start_batch
        for line in lines:
            r=json.loads(line)
            (kept if (r['epoch']-1)*len(dataset)+r['batch']<=cursor else uncommitted).append(line)
        if uncommitted:
            (folder/f'uncommitted_after_step_{step}_{time.time_ns()}.jsonl').write_text('\n'.join(uncommitted)+'\n',encoding='utf-8')
            (folder/'training.jsonl').write_text('\n'.join(kept)+'\n',encoding='utf-8')
        ledger=folder/'query_labels.jsonl'
        if ledger.exists():
            keep_queries=[];uncommitted=[]
            for line in ledger.read_text(encoding='utf-8').splitlines():
                r=json.loads(line)
                (keep_queries if (r['epoch']-1)*len(dataset)+r['batch']<=cursor else uncommitted).append(line)
            if uncommitted:
                (folder/f'uncommitted_queries_{time.time_ns()}.jsonl').write_text('\n'.join(uncommitted)+'\n',encoding='utf-8')
                ledger.write_text('\n'.join(keep_queries)+'\n',encoding='utf-8')
    began=time.perf_counter();origin_step=step;recent=collections.deque(maxlen=300)
    def save(path,completed_epoch,batch):
        package=dict(scheme=SCHEME,system_state={k:v.detach().cpu() for k,v in system.state_dict().items()},
            optimizer=optimizer.state_dict(),epoch=completed_epoch,batch=batch,actual_updates=step,
            lr_state=lr_state,rate_nominal=rate_nominal,elapsed_seconds=elapsed_offset+time.perf_counter()-began,
            study_sha256=sha(study/'STUDY.json'),rng=capture_rng(),rate_gradient_revision='CTF5-path-aligned-YZ-with-task-allocation')
        temp=path.with_suffix('.tmp');torch.save(package,temp);temp.replace(path)
    optimizer.zero_grad(set_to_none=True);grad={};importance_pending=[];explicit_pending=False;query_pending=False;detail_pending=False
    last_boundary=(epoch,start_batch);boundary_rng=capture_rng();boundary_quality=float(system.receiver.quality_power)
    try:
        with (folder/'training.jsonl').open('a' if a.resume else 'w',encoding='utf-8') as log:
            for e in range(epoch,a.end_epoch):
                sampler.epoch=e;sampler.skip_batches=start_batch if e==epoch else 0
                exposure=None;counter=0
                if e==epoch and start_batch:
                    prefix=read(study/'partial_epoch_prefix.json') if (study/'partial_epoch_prefix.json').exists() else []
                    committed=prefix+[json.loads(line) for line in (folder/'training.jsonl').read_text(encoding='utf-8').splitlines()]
                    committed=[row for row in committed if row['epoch']==e+1 and row['batch']<=start_batch]
                    assert len(committed)==start_batch, 'Partial-epoch exposure ledger is incomplete'
                    exposure=torch.tensor([row['group_mask'] for row in committed]).float().sum(0)
                    counter=len(committed)
                if sampler.skip_batches:
                    previous=(read(study/'partial_epoch_prefix.json') if (study/'partial_epoch_prefix.json').exists() else [])+[json.loads(v) for v in (folder/'training.jsonl').read_text(encoding='utf-8').splitlines()]
                    previous=[v for v in previous if v['epoch']==e+1 and v['batch']<=sampler.skip_batches]
                    if previous:
                        exposure=torch.tensor([v['group_mask'] for v in previous]).sum(0).float();counter=len(previous)
                for bi,batch in enumerate(loader,start=sampler.skip_batches):
                    batch={k:v.to('cuda') if torch.is_tensor(v) else v for k,v in batch.items()}
                    micro=e*len(dataset)+bi
                    q=random.Random(42*1000003+micro).choice([2.,4.5,4.5,8.,12.,18.])
                    query=micro%64==0
                    fraction=e+bi/len(dataset)
                    rate_weight=rate_nominal*max(.02,min(1.,(fraction/9)**2))
                    system.receiver.quality_power.fill_(min(1.,fraction/3))
                    warm=min(1.,(step+1)/200)
                    for group in optimizer.param_groups:group['lr']=group['base_lr']*warm*lr_state['multiplier']
                    with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                        loss,parts,cache=objective(system,reference,batch,q,micro,rate_weight,query_supervision=query)
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite objective')
                    accumulation=min(4,len(dataset)-(bi//4)*4)
                    (loss/accumulation).backward()
                    if cache['importance_pending']:importance_pending.append(cache['importance_pending'])
                    explicit_pending=explicit_pending or cache['expected_hyper_path'];query_pending=query_pending or query
                    detail_pending=detail_pending or bool(cache['fine'][:,128:].count_nonzero())
                    boundary=(bi+1)%4==0 or bi+1==len(dataset)
                    if boundary:
                        grad=norms(system,explicit_pending,query_pending,detail_pending)
                        for group in optimizer.param_groups:
                            torch.nn.utils.clip_grad_norm_(group['params'],10. if group['name']=='receiver_tail' else 5.,error_if_nonfinite=True)
                        optimizer.step();optimizer.zero_grad(set_to_none=True);step+=1
                        system.entropy_model.update_importance(importance_pending)
                        importance_pending=[];explicit_pending=False;query_pending=False;detail_pending=False
                        with torch.no_grad():system.entropy_model.base_log_unit.clamp_(-9.210340371976184,0.);system.entropy_model.project_detail_units_()
                        last_boundary=(e,bi+1);boundary_rng=capture_rng();boundary_quality=float(system.receiver.quality_power)
                    row=dict(epoch=e+1,batch=bi+1,actual_updates=step,q=q,loss=float(loss.detach()),
                        **{k:float(v.detach()) for k,v in parts.items()},rate_weight=rate_weight,rate_nominal=rate_nominal,
                        quality_power=float(system.receiver.quality_power),gradients=grad,query=cache['query'],peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                        q_detail=cache['q_detail'],packet_kind=cache['kind'],sensitivity=cache['sensitivity'],importance_updates=int(system.entropy_model.importance_updates),
                        source_ids=batch['source_ids'],group_mask=cache['groups'].flatten().cpu().int().tolist(),
                        learning_rates={g['name']:g['lr'] for g in optimizer.param_groups},
                        elapsed_seconds=elapsed_offset+time.perf_counter()-began)
                    log.write(json.dumps(row)+'\n');recent.append(row)
                    if exposure is None:exposure=torch.zeros(cache['groups'].numel())
                    exposure+=cache['groups'].flatten().cpu();counter+=1
                    if cache['query']:
                        with (folder/'query_labels.jsonl').open('a',encoding='utf-8') as ledger:
                            ledger.write(json.dumps(dict(epoch=e+1,batch=bi+1,source_ids=batch['source_ids'],**cache['query']))+'\n')
                    if bi%50==0:
                        log.flush();write(folder/'status.json',dict(status='training',end_epoch=a.end_epoch,last_metrics=row))
                        print(json.dumps(dict(epoch=e+1,batch=bi+1,updates=step,loss=row['loss'],p3_alignment=row['p3_alignment'],p4_alignment=row['p4_alignment'],rate_weight=rate_weight)),flush=True)
                    supported=[v for v in recent if v['q']<=4.5 and v['training_instances']>0]
                    fault=None
                    if len(supported)>=100 and all(v['detail_variation']<=1e-8 for v in supported[-100:]):fault='100 supported views have no spatially varying quantized reply'
                    if boundary and (fault or (study/'PAUSE').exists() or (a.max_updates and step-origin_step>=a.max_updates)):
                        log.flush();save(folder/'latest.pth',e,bi+1)
                        write(folder/'status.json',dict(status='paused_fault' if fault else 'paused_saved',epoch=e+1,completed_epochs=e,batch=bi+1,actual_updates=step,reason=fault or 'requested saved boundary'))
                        return
                    if boundary and step%100==0:log.flush();save(folder/'latest.pth',e,bi+1)
                log.flush();save(folder/'latest.pth',e+1,0)
                # Model-only per epoch; the segment endpoint also preserves full Adam/RNG.
                if (e+1)%3==0:
                    torch.save(dict(scheme=SCHEME,system_state={k:v.detach().cpu() for k,v in system.state_dict().items()},
                        epoch=e+1,actual_updates=step),folder/f'epoch_{e+1:02d}.pth')
                if exposure is not None:write(folder/f'epoch_{e+1:02d}_exposure.json',dict(epoch=e+1,counts=exposure.int().tolist(),samples=counter))
                start_batch=0
            save(folder/f'segment_{a.end_epoch:02d}_full.pth',a.end_epoch,0)
    except Exception as error:
        optimizer.zero_grad(set_to_none=True)
        restore_rng(boundary_rng)
        system.receiver.quality_power.fill_(boundary_quality)
        # Retain the last committed checkpoint on failure.
        write(folder/'status.json',dict(status='failed_last_commit_preserved',actual_updates=step,
            epoch=last_boundary[0],batch=last_boundary[1],error=repr(error),
            uncommitted_accumulation_discarded=True))
        raise
    write(folder/'status.json',dict(status='segment_complete_pending_review',epoch=a.end_epoch,actual_updates=step,
        optimizer_preserved=True,rng_preserved=True))
