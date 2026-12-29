"""Healthy-E21 end-to-end base training; external q and table-cost dual loss."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,copy,json,math,shutil,sys,time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from compress_connect.research.base_only_lowrate_20261028 import *
from compress_connect.research.base128_constrained_loss_v2_20261028 import *
from compress_connect.research.base128_lowrate_20261028 import fit_training_q,from_candidate
from compress_connect.research import base128_wire_20261028 as wire
from scripts.train_joint_system_20261023 import load_detector
from scripts.train_revision_full_20261022 import EpochBatches

def run(data,study,cfg,state,ref,system,end_epoch,stop_at):
    folder=study
    opt=optimizer_for(system,copy.deepcopy(state['optimizer']))
    assert digest(opt.state_dict())==digest(state['optimizer'])
    restore_rng(state['rng'])
    pe=state['phase_epoch'];position=state['phase_position'];updates=state['actual_updates'];base=state['base_updates']
    recovery=state['recovery_updates'];views=state['recovery_views'];dual=copy.deepcopy(state['dual_state'])
    inherited={k:v for k,v in state.items() if k not in ['system_state','optimizer','rng']}
    elapsed=state['elapsed_seconds'];phase_elapsed=state.get('phase_elapsed_seconds',0.);lr=state['lr_state']
    boundary=(pe,position);boundary_rng=capture_rng();started=time.perf_counter();del state
    sampler=EpochBatches(len(data),42,1)
    loader=DataLoader(data,batch_sampler=sampler,num_workers=0,collate_fn=collate,generator=torch.Generator().manual_seed(4242))
    by_source={r['id']:r for r in data.records}
    inactive={k:digest(system.state_dict()[k]) for k in frozen_names(system)}
    def save(path):
        package=dict(inherited,system_state={k:v.detach().cpu() for k,v in system.state_dict().items()},
            optimizer=opt.state_dict(),rng=capture_rng(),epoch=cfg['parent_epoch']+boundary[0],batch=boundary[1],
            actual_updates=updates,base_updates=base,phase_epoch=boundary[0],phase_position=boundary[1],
            recovery_updates=recovery,recovery_views=views,dual_state=dual,
            lr_state=lr,elapsed_seconds=elapsed+time.perf_counter()-started,
            phase_elapsed_seconds=phase_elapsed+time.perf_counter()-started,
            study_sha256=sha(study/'STUDY.json'),loss_revision=REVISION)
        temp=path.with_suffix('.tmp');torch.save(package,temp);temp.replace(path)
    opt.zero_grad(set_to_none=True)
    try:
        with (folder/'training.jsonl').open('a',encoding='utf-8') as log:
            for epoch in range(pe,end_epoch):
                sampler.epoch=cfg['parent_epoch']+epoch;sampler.skip_batches=position if epoch==pe else 0
                pending=[];micro_rows=[];rate_active=False
                for bi,batch in enumerate(loader,start=sampler.skip_batches):
                    batch={k:v.cuda() if torch.is_tensor(v) else v for k,v in batch.items()}
                    for sid in batch['source_ids']:assert sha(by_source[sid]['source_path'])==by_source[sid]['source_sha256']
                    target=TARGETS[(epoch*len(data)+bi)%len(TARGETS)]
                    q=max(8.,float(cfg['q_bank'][str(float(target))])*math.exp([-.05,0.,.05][bi%3]))
                    accumulation=min(4,len(data)-(bi//4)*4);parts_rows=[]
                    for sign in [-1,1]:
                        _,y=system.analysis(batch['img']);noise=antithetic_noise(y,420000+epoch*len(data)+bi)
                        loss,parts=objective_half(system,ref,batch,y,q,target,dual[str(float(target))]['value'],cfg['rho'],noise,sign,tau=cfg['tau'])
                        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite constrained loss')
                        rate_active |= dual[str(float(target))]['value']+cfg['rho']*max(0.,float(parts['relative_budget_violation'].detach()))>0
                        (loss/(2*accumulation)).backward()
                        parts_rows.append(dict(loss=float(loss.detach()),**{k:float(v.detach()) for k,v in parts.items()}))
                        del loss,parts,y,noise
                    with torch.no_grad():
                        _,y=system.analysis(batch['img'])
                        external_y,external_z=wire.encode_stream(system,y,q)
                        # The dual observes real rANS lengths, not a corrected
                        # display value or the smooth surrogate's estimate.
                        rate=8*(76+len(external_y)+len(external_z))/(512*512)
                    pending.append((target,rate));micro_rows.append(dict(source_ids=batch['source_ids'],target_bpp=target,
                        external_q=q,actual_external_q_bpp=rate,training_task_is_relaxation=True,antithetic=parts_rows))
                    is_boundary=(bi+1)%4==0 or bi+1==len(data)
                    if not is_boundary:continue
                    grad=gradient_norms(system);unit=system.entropy_model.base_log_unit
                    for key in ['prefix','base_analysis','base_bridge','receiver_tail','receiver_head','quality','entropy_hyper_decoder']:
                        if grad[key]<=0 and (key!='entropy_hyper_decoder' or rate_active):raise FloatingPointError('Missing active path '+key)
                    if unit.grad is None or unit.grad.norm()<=0:raise FloatingPointError('Missing learnable-unit gradient')
                    unit_grad=float(unit.grad.norm());clipping=clip_groups(opt)
                    for group in opt.param_groups:group['lr']=group['base_lr']*lr['multiplier']*cfg['recovery_lr_scale']
                    opt.step();opt.zero_grad(set_to_none=True)
                    with torch.no_grad():unit.clamp_(-9.210340371976184,0.)
                    updates+=1;base+=1;recovery+=1;views+=len(micro_rows);boundary=(epoch,bi+1);boundary_rng=capture_rng()
                    for budget,value in pending:update_dual(dual,budget,value,cfg['dual_eta'])
                    transaction=None;hard_metrics=None
                    if recovery<=4 or recovery%25==0:
                        with torch.no_grad():
                            _,y=system.analysis(batch['img']);hardq,admit=fit_training_q(system,y,512*512,target,iterations=12)
                            _,parts,met,hard=from_candidate(system,ref,batch,y,hardq,0.)
                            identifier=wire.asset_id(system);ys,zs=wire.encode_stream(system,y,hardq)
                            packet=wire.frame(identifier,recovery.to_bytes(16,'little'),512,512,y.shape[-2:],hardq,ys,zs)
                            decoded=wire.decode_stream(system,wire.parse(packet,identifier),'cuda')
                            assert torch.equal(decoded,hard) and len(packet)<=admit['byte_cap']
                            assert abs(len(packet)-(float(parts['base_complete_rate'])*512*512/8))<=2.01
                            path=folder/'wire_audits'/f'recovery_{recovery:07d}.ctb';path.parent.mkdir(exist_ok=True);path.write_bytes(packet)
                            transaction=dict(bytes=len(packet),byte_cap=admit['byte_cap'],q=hardq,
                                bpp=8*len(packet)/(512*512),latent_exact=True,packet_sha256=sha(path))
                            hard_metrics=dict(**{k:float(v) for k,v in parts.items()},**met)
                    row=dict(rate_gradient_expected=rate_active,entropy_zero_gradient_expected=(not rate_active and grad['entropy_hyper_decoder']==0),recovery_updates=recovery,base_updates=base,actual_updates=updates,phase_epoch=epoch+1,
                        position=bi+1,recovery_views=views,micro_views=micro_rows,gradients=grad,unit_gradient_norm=unit_grad,
                        wire_audit=transaction,hard_budget_metrics=hard_metrics,dual=copy.deepcopy(dual),clipping=clipping,
                        learning_rates={g['name']:g['lr'] for g in opt.param_groups},peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                        elapsed_seconds=elapsed+time.perf_counter()-started)
                    log.write(json.dumps(row)+'\n');log.flush();pending=[];micro_rows=[];rate_active=False;rate_active=False
                    save_now=recovery<=4 or recovery%25==0 or (stop_at and recovery>=stop_at) or (study/'PAUSE').exists()
                    if save_now:
                        save(folder/'latest.pth')
                        write(folder/'status.json',dict(status='training',last_metrics=row))
                        print(json.dumps(dict(recovery_updates=recovery,base_updates=base,actual_updates=updates,
                            phase_epoch=epoch+1,position=bi+1,hard_task=hard_metrics)),flush=True)
                    if (stop_at and recovery>=stop_at) or (study/'PAUSE').exists():
                        for key,h in inactive.items():assert digest(system.state_dict()[key])==h
                        save(folder/'latest.pth');write(folder/'status.json',dict(status='boundary_saved',
                            recovery_updates=recovery,base_updates=base,actual_updates=updates,phase_epoch=epoch,position=bi+1,all_updates_preserved=True));return
                position=0;boundary=(epoch+1,0);boundary_rng=capture_rng();save(folder/'latest.pth')
            for key,h in inactive.items():assert digest(system.state_dict()[key])==h
            write(folder/'status.json',dict(status='segment_complete_pending_review',recovery_updates=recovery,
                base_updates=base,actual_updates=updates,phase_epoch=boundary[0],position=boundary[1]))
    except Exception as e:
        opt.zero_grad(set_to_none=True);restore_rng(boundary_rng)
        write(folder/'status.json',dict(status='failed_last_commit_preserved',error=repr(e),recovery_updates=recovery,
            base_updates=base,actual_updates=updates,phase_epoch=boundary[0],position=boundary[1],automatic_restart=False));raise
