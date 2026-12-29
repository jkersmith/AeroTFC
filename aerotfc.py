"""Offline AeroTFC: codec, receiver heads, training and export."""
from pathlib import Path
import argparse, os, secrets, tempfile
ROOT = Path(__file__).resolve().parent
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['YOLO_AUTOINSTALL'] = 'false'
os.environ['YOLO_OFFLINE'] = 'true'
os.environ['MPLBACKEND'] = 'Agg'
for key in ['NUMBA_CACHE_DIR', 'YOLO_CONFIG_DIR', 'MPLCONFIGDIR']:
    path = ROOT/'.cache'/key
    path.mkdir(exist_ok=True, parents=True)
    os.environ[key] = str(path)
import numpy as np
from PIL import Image
import torch
from scripts.aerotfc_static_deployment import StaticProfile, DEFAULT, baseline as base

def prepare(path):
    if path.exists():
        raise FileExistsError(f'Choose a new output: {path}')
    path.parent.mkdir(parents=True,exist_ok=True)
    return path

def encode(profile, sender, source, q):
    y, h, w = base.analyze_image(sender, source)
    k = base.quantize(sender, y, q)
    keep = np.any(k != 0, axis=(1,2))
    keep[0] |= not keep.any()
    packet = profile.tables.encode(sender,k,profile.indexes(sender,q,k.shape[-2:]),
        dict(q=q,height=h,width=w,session=secrets.token_bytes(16)),keep)
    print(f'{w}x{h}, q={q:g}, {len(packet)} bytes, {len(packet)*8/(h*w):.9f} bpp')
    return packet,k

def decode(profile, receiver, packet, iid, preview=None, extra=None):
    k, y, info = profile.receive(receiver, packet)
    preds = base.detect(receiver,y,info,iid)
    if preview:
        from compress_connect.research.visual_preview import VisualPreview,render_preview,recover_phase
        head=VisualPreview()
        head.load_state_dict(torch.load(preview,map_location='cpu',weights_only=True)['model'])
        rgb=render_preview(head.eval(),recover_phase(y),info['height'],info['width'])
        rgb=rgb[0].permute(1,2,0).mul(255).round().clamp(0,255).byte().numpy()
    else:
        rgb=None
    if extra:
        from scripts.extension import detect_extra
        preds+=detect_extra(receiver,y.to(receiver.device),info,iid,extra)
    return k,y,info,preds,rgb

def load_graph(state):
    from compress_connect.research.base_only_task_20261028 import configure_base_only
    g=torch.load(ROOT/'weights/training/graph.pth',weights_only=False,map_location='cpu')
    g.load_state_dict(state['system_state'],strict=True)
    return configure_base_only(g)

@torch.no_grad()
def export(args):
    from compress_connect.research.base128_wire_20261028 import export_endpoints
    from scripts.calibrate import fit_static_tables
    files=images(args.calibration)
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    graph=load_graph(state).eval()
    sender,_=export_endpoints(graph,out/'endpoints')
    sender=sender.eval().to(args.device)
    with tempfile.TemporaryDirectory(dir=out) as cache:
        rows=[]
        for i,file in enumerate(files):
            raw,_,_=base.analyze_image(sender,file)
            target=Path(cache)/f'{i}.npy'
            np.save(target,raw[0,:128].cpu().numpy(),allow_pickle=False)
            rows.append(target)
            print('Calibration',i+1,'/',len(files),flush=True)
        table=out/'static.npz'
        fit_static_tables(rows,sender,table)
    manifest=out/'endpoints/manifest.json'
    base.write_json(out/'endpoints.json',dict(endpoints=dict(directory='endpoints',manifest=dict(sha256=base.sha(manifest)))))
    cfg=base.read_json(DEFAULT)
    cfg.update(frozen_baseline='endpoints.json',profile='custom_static_seb1',checkpoint_sha256=base.sha(args.checkpoint),
               table=dict(path='static.npz',bytes=table.stat().st_size,sha256=base.sha(table)),calibration_images=len(files))
    base.write_json(out/'profile.json',cfg)
    print('Exported',out/'profile.json')

def images(path):
    files=sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.tiff'})
    if not files:
        raise ValueError(f'No images directly under {path}')
    return files

@torch.inference_mode()
def inference(a):
    p=StaticProfile(a.profile)
    if a.action in ('decode','encode'):
        prepare(a.output)
    if a.action=='encode':
        sender=base.endpoint(p.manifest,'sender',a.device)
        packet,_=encode(p,sender,a.source,p.q if a.q is None else base.canonical_q(a.q))
        with a.output.open('xb') as f:
            f.write(packet)
        return
    receiver=base.endpoint(p.manifest,'receiver',a.device)
    if a.action=='decode':
        if a.preview:
            prepare(a.preview)
            if a.preview.resolve()==a.output.resolve() or a.preview.suffix.lower()!='.png':
                raise ValueError('Specify a separate .png file for --preview')
        if (a.preview or a.extra) and a.profile.resolve()!=DEFAULT.resolve():
            raise ValueError('The bundled receiver heads are for the paper weights only.')
        _,_,_,preds,rgb=decode(p,receiver,a.source.read_bytes(),a.image_id,
            a.preview_weights if a.preview else None, a.extra_weights if a.extra else None)
        if a.preview:
            with a.preview.open('xb') as f:
                Image.fromarray(rgb).save(f,format='PNG')
        base.write_json(a.output,preds)
        print(len(preds),'detections:',a.output)
        return
    sender=base.endpoint(p.manifest,'sender',a.device)
    with tempfile.TemporaryDirectory() as d:
        image=Path(d)/'synthetic.png'
        Image.fromarray(np.random.default_rng(42).integers(0,256,(263,391,3),dtype=np.uint8)).save(image)
        for q in (p.q,12.0):
            packet,k=encode(p,sender,image,q)
            default=a.profile.resolve()==DEFAULT.resolve()
            rec,y,info,preds,rgb=decode(p,receiver,packet,0,
                ROOT/'weights/preview.pth' if default else None,ROOT/'weights/head.pt' if default else None)
            expected=base.pad_base(torch.from_numpy(k).float()[None]*sender.entropy_model.cpu_steps()[:,:128]*q)
            if not np.array_equal(k,rec) or not torch.equal(expected,y) or info['q']!=q:
                raise RuntimeError('Mismatch after round trip')
            if default and rgb.shape!=(263,391,3):
                raise RuntimeError('Preview size mismatch')
            try:
                p.receive(receiver,packet[:-1])
            except ValueError:
                pass
            else:
                raise RuntimeError('Truncated packet accepted')
            print('OK: int16, FP32, detection, truncated stream rejection. Predictions:',len(preds))
    print('Self-test passed.',torch.__version__,'CUDA available:',torch.cuda.is_available())

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest='action',required=True)
    for action in ('selftest','encode','decode','export'):
        c=subs.add_parser(action)
        c.add_argument('--device',choices=('cpu','cuda'),default='cpu')
        if action!='export':
            c.add_argument('--profile',type=Path,default=DEFAULT)
        if action in ('encode','decode'):
            c.add_argument('source',type=Path)
            c.add_argument('output',type=Path)
        if action=='encode':
            c.add_argument('--q',type=float)
        if action=='decode':
            c.add_argument('--preview-weights',type=Path,default=ROOT/'weights/preview.pth')
            c.add_argument('--extra-weights',type=Path,default=ROOT/'weights/head.pt')
            c.add_argument('--image-id',type=int,default=0)
            c.add_argument('--preview',type=Path)
            c.add_argument('--extra',action='store_true',help='Include van/bus head')
        if action=='export':
            c.add_argument('checkpoint',type=Path)
            c.add_argument('calibration',type=Path)
            c.add_argument('output',type=Path)
    for action in ('train-preview','train-extra','evaluate'):
        c=subs.add_parser(action)
        c.add_argument('--data',type=Path,required=True)
        c.add_argument('--output',type=Path,required=True)
        if action=='evaluate':
            c.add_argument('--device',choices=['cpu','cuda'],default='cpu')
            c.add_argument('--profile',type=Path,default=DEFAULT)
            c.add_argument('--q',type=float)
        else:
            c.add_argument('--epochs',type=int,default=20 if action=='train-extra' else 8)
            if action=='train-preview':
                c.add_argument('--batch',type=int,default=8)
    from scripts import training
    training.add_commands(subs)
    a=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=torch.backends.cuda.matmul.allow_tf32=False
    if getattr(a,'device',None)=='cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable; use CPU inference or check the NVIDIA driver')
    if a.action in ('train','check-train'):
        training.main(a,load_graph)
    elif a.action=='evaluate':
        from scripts import evaluation
        torch.backends.cudnn.deterministic=True
        evaluation.run(a,encode,decode)
    elif a.action in ('train-preview','train-extra'):
        from scripts import heads
        if a.epochs<1 or getattr(a,'batch',1)<1:
            parser.error('Epochs and batch size must be positive')
        files=images(a.data/'images')
        a.output.mkdir(exist_ok=False,parents=True)
        (heads.preview if a.action=='train-preview' else heads.extra)(a,files)
    elif a.action=='export':
        export(a)
    else:
        torch.backends.cudnn.deterministic=True
        inference(a)

if __name__=='__main__':
    main()
