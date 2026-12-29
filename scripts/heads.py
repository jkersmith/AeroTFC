import hashlib,io,math,random
from concurrent.futures import ThreadPoolExecutor
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from scripts.extension import features, sample, model, F
from scripts.aerotfc_static_deployment import StaticProfile, baseline as base
from compress_connect.research.visual_preview import VisualPreview,quantize_crops,recover_phase
from pytorch_msssim import ssim
Q_REFERENCE = 10.699239730834961
Q_POINTS = (8.0, 8.451988220214844, 9.032238006591797, 9.739397048950195,
            Q_REFERENCE, 11.0966796875)
Q_PROBABILITIES = (.10, .10, .10, .10, .50, .10)
CROP = 512


def load_crop(job):
    record, seed, check_hash = job
    path = Path(record['source_path'])
    content = path.read_bytes()
    if check_hash and hashlib.sha256(content).hexdigest() != record['source_sha256']:
        raise ValueError(f'Training/validation image fingerprint mismatch: {path}')
    rng = random.Random(seed)
    with Image.open(io.BytesIO(content)) as image:
        width, height = image.size
        dx, dy = max(0, width - CROP), max(0, height - CROP)
        x, y = (dx // 2, dy // 2) if seed is None else (rng.randint(0, dx), rng.randint(0, dy))
        rgb = np.array(image.crop((x, y, min(x+CROP, width), min(y+CROP, height))).convert('RGB'))
    hh, ww = rgb.shape[:2]
    rgb = np.pad(rgb, ((0, CROP-hh), (0, CROP-ww), (0, 0)), mode='edge')
    if seed is not None and rng.random() < .5:
        rgb = rgb[:, ::-1]
    return rgb


def batches(pool, jobs, batch_size):
    for start in range(0, len(jobs), batch_size):
        images = np.stack(list(pool.map(load_crop, jobs[start:start+batch_size])))
        yield torch.from_numpy(images).permute(0, 3, 1, 2).float().div_(255)


@torch.no_grad()
def extract_raw(sender, images):
    # A 512px crop fits in one native prefix tile and one projection tile.
    return sender.analysis.base(sender.analysis.prefix(images.to(sender.device))).cpu()


def preview_input(raw, step, q, device):
    _, dequantized = quantize_crops(raw, step, q)
    return recover_phase(dequantized).to(device, memory_format=torch.channels_last)


def update(head, sender, optimizer, images, step, q, device):
    value = preview_input(extract_raw(sender, images), step, q, device)
    target = images.to(device, memory_format=torch.channels_last)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        predicted = head(value)
    predicted = predicted.float()
    l1 = (predicted - target).abs().mean()
    similarity = ssim(predicted, target, data_range=1.)
    loss = l1 + .15 * (1 - similarity)
    loss.backward()
    optimizer.step()
    return [loss.detach().item(), l1.detach().item(), similarity.detach().item()]



def preview(args,files):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Preview training requires a CUDA device with BF16')
    manifest=StaticProfile().manifest
    train=[dict(source_path=str(f),source_sha256=base.sha(f)) for f in files]
    args.device='cuda'
    args.seed=26331
    torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    sender = base.endpoint(manifest, 'sender', args.device).float().eval().requires_grad_(False)
    step = sender.entropy_model.cpu_steps()[:, :128].contiguous()
    head = VisualPreview().to(args.device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, fused=True)
    learning_rate = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs*((len(train)+args.batch-1)//args.batch))

    with ThreadPoolExecutor(max_workers=2) as pool:
        for epoch in range(1, args.epochs+1):
            head.train()
            indices = rng.permutation(len(train))
            seeds = rng.integers(0, 2**32, size=len(train))
            q_values = rng.choice(Q_POINTS, len(train), p=Q_PROBABILITIES).astype(np.float32)
            jobs = [(train[i], int(seed), epoch == 1) for i, seed in zip(indices, seeds)]
            sums = np.zeros(3)
            seen = 0
            for b, images in enumerate(batches(pool, jobs, args.batch), start=1):
                q = torch.from_numpy(q_values[seen:seen+len(images)])
                sums += len(images)*np.array(update(head, sender, optimizer, images, step, q, args.device))
                learning_rate.step()
                seen+=len(images)
            print(epoch,sums/seen,flush=True)
            torch.save(dict(model=head.state_dict(),epoch=epoch),args.output/f'preview_{epoch:02d}.pth')

def extra(args,files):
    seed=20261217
    torch.manual_seed(seed)
    records=[]
    truth={}
    for iid,p in enumerate(files):
        with Image.open(p) as im:
            w,h=im.size
        records.append(dict(id=iid,source_path=str(p),source_sha256=base.sha(p),width=w,height=h))
        boxes=[]
        for line in (args.data/'annotations'/(p.stem+'.txt')).read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():continue
            x,y,bw,bh,s,c=[int(float(u)) for u in line.split(',')[:6]]
            if not s or not c:c=-1
            if c not in (-1,5,9):continue
            x1,y1=max(0,x),max(0,y)
            x2,y2=min(w,x+bw),min(h,y+bh)
            if x2>x1 and y2>y1:boxes.append([x1,y1,x2,y2,c])
        truth[iid]=boxes
    rng=random.Random(seed)
    subset=[];used=set()
    for c,count in [(9,320),(5,448),(0,256)]:
        candidates=[r for r in records if r['id'] not in used and (not c or any(b[4]==c for b in truth[r['id']]))]
        rng.shuffle(candidates)
        for r in candidates[:count]:
            used.add(r['id'])
            w,h=r['width'],r['height']
            if c:
                l,t,x,y,_=rng.choice([b for b in truth[r['id']] if b[4]==c])
                i=int((l+x)/2-rng.uniform(.25,.75)*512)
                j=int((t+y)/2-rng.uniform(.25,.75)*512)
            else:i,j=rng.randrange(max(w-511,1)),rng.randrange(max(h-511,1))
            subset.append([r['id'],max(0,min(i,w-512)),max(0,min(j,h-512))])
    rng.shuffle(subset)

    pairs=[]
    with torch.no_grad():
        profile=StaticProfile()
        s,m=[base.endpoint(profile.manifest,r,'cpu') for r in ('sender','receiver')]
        for iid,l,t in subset:
            r=records[iid];img=base.verify_asset(dict(path=r['source_path'],sha256=r['source_sha256']))
            with Image.open(img) as im:rgb=np.array(im.convert('RGB').crop((l,t,l+512,t+512)),copy=True)
            _,latent=base.analyze_native(s,torch.from_numpy(rgb).permute(2,0,1)[None].float()/255)
            k=base.quantize(s,latent,profile.q);keep=k.any((1,2));keep[0]|=not keep.any()
            blob=profile.tables.encode(s,k,profile.indexes(s,profile.q,k.shape[-2:]),
                dict(height=512,width=512,session=iid.to_bytes(16,'little'),q=profile.q),keep)
            kk,y,info=profile.receive(m,blob);assert np.array_equal(kk,k)
            gt=torch.tensor(truth[iid],dtype=torch.float32).reshape(-1,5)
            gt[:,:4]-=torch.tensor([l,t,l,t])
            gt[:,:4].clamp_(0,512)
            gt=gt[(gt[:,2:4]>gt[:,:2]).all(1)]
            [(boxes,x,sc)]=features(m,y,info)
            a,b=sample(x,boxes,sc,gt,torch.Generator().manual_seed(seed+iid))
            pairs.append((a,b))
    xs,ys=zip(*pairs)
    if not torch.all(torch.cat(ys).bincount(minlength=3)>0):
        raise ValueError('Need background, van and bus matches')
    x=torch.cat(xs).float();y=torch.cat(ys)
    assert x.shape[1]==1159 and torch.isfinite(x).all() and torch.all(y.bincount()>0)
    h=model();opt=torch.optim.AdamW(h.parameters(),lr=.001)
    count=y.bincount(minlength=3);wt=(count.max()/count.float()).sqrt()
    log=[]
    for epoch in range(args.epochs):
        losses=[]
        for idx in torch.randperm(len(y)).split(512):
            loss=F.cross_entropy(h(x[idx]),y[idx],weight=wt)
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();opt.step()
            losses.append(loss.item())
        log.append(float(np.mean(losses)));print(epoch+1,log[-1],flush=True)
    torch.save(h.state_dict(),args.output/'head.pt')
