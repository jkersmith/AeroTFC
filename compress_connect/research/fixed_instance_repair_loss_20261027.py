"""GT-complete, paired class/location supports for an isolated repair candidate.

Support is constructed once from the base prediction and training annotations.
The reply never reassigns GT instances. Geometric support covers even instances
with negligible base confidence. Public inference needs none of these GT data.
"""
from dataclasses import dataclass
import torch
from torch.nn import functional as F
from ultralytics.utils.tal import make_anchors


@dataclass(frozen=True)
class FixedInstanceSupport:
    batch_indices: torch.Tensor
    gt_indices: torch.Tensor
    categories: torch.Tensor
    anchor_indices: torch.Tensor
    anchor_weights: torch.Tensor
    targets_xyxy: torch.Tensor
    background_indices: torch.Tensor
    prediction_shape: tuple
    feature_shapes: tuple


def _xyxy(xywh):
    return torch.cat((xywh[..., :2]-xywh[..., 2:]/2,
                      xywh[..., :2]+xywh[..., 2:]/2), -1)


def _giou(a, b):
    intersection = (torch.minimum(a[..., 2:], b[..., 2:])-
                    torch.maximum(a[..., :2], b[..., :2])).clamp_min(0).prod(-1)
    area_a = (a[..., 2:]-a[..., :2]).clamp_min(0).prod(-1)
    area_b = (b[..., 2:]-b[..., :2]).clamp_min(0).prod(-1)
    union = (area_a+area_b-intersection).clamp_min(1e-8)
    enclosing = (torch.maximum(a[..., 2:], b[..., 2:])-
                 torch.minimum(a[..., :2], b[..., :2])).clamp_min(0).prod(-1).clamp_min(1e-8)
    return intersection/union-(enclosing-union)/enclosing


@torch.no_grad()
def make_fixed_support(base_output, batch, topk=3, strides=(8, 16, 32)):
    """Choose spatial candidates per GT once, without requiring a base detection.

    Rank geometric candidates using detached base class/GIoU quality. Valid GT
    with no nearby valid cell uses its nearest valid cell; an all-invalid batch
    with GT is rejected. All valid cells outside expanded GT boxes are retained
    as background, so newly elevated background scores remain penalized.
    """
    if topk < 1:
        raise ValueError('At least one candidate per instance is required')
    prediction, dense = base_output
    prediction = prediction.detach().float()
    features = dense['feats']
    if len(features) != len(strides):
        raise ValueError('Pyramid stride declaration differs from features')
    anchor, stride = make_anchors(features, torch.tensor(strides, device=prediction.device), .5)
    points = anchor*stride
    if prediction.shape[-1] != len(points):
        raise ValueError('Prediction and pyramid anchor counts differ')
    boxes = _xyxy(prediction[:, :4].permute(0, 2, 1))
    h, w = batch['img'].shape[-2:]
    valid = batch.get('valid_mask', prediction.new_ones(prediction.shape[0],1,h,w))
    valid = torch.cat([F.interpolate(valid.float(), size=f.shape[-2:], mode='nearest').flatten(1)
                       for f in features], -1) > .5
    records = []
    backgrounds = []
    for bi in range(prediction.shape[0]):
        gt_ids = torch.where(batch['batch_idx'].long() == bi)[0]
        negative = valid[bi].clone()
        for gid in gt_ids.tolist():
            xywh = batch['bboxes'][gid].to(prediction)*prediction.new_tensor([w,h,w,h])
            if not torch.isfinite(xywh).all() or (xywh[2:]<=0).any():
                raise ValueError('Invalid training GT geometry')
            category = int(batch['cls'][gid].item())
            if not 0 <= category < prediction.shape[1]-4:
                raise ValueError('Training GT category exceeds detector output')
            target = _xyxy(xywh)
            expanded = ((points[:,0]>=target[0]-8)&(points[:,0]<=target[2]+8)&
                        (points[:,1]>=target[1]-8)&(points[:,1]<=target[3]+8))
            negative &= ~expanded
            near = (((points-xywh[:2]).abs() <= torch.maximum(xywh[2:]/2, 1.5*stride)).all(-1) & valid[bi])
            available = torch.where(near)[0]
            if not len(available):
                available = torch.where(valid[bi])[0]
                if not len(available):
                    raise ValueError('GT instance has no valid detector cells')
                distance = (points[available]-xywh[:2]).square().sum(-1)
                available = available[distance.argmin().reshape(1)]
            distance = ((points[available]-xywh[:2])/stride[available]).square().sum(-1)
            giou = _giou(boxes[bi,available],target)
            rank = prediction[bi,4+category,available]*(giou+1)/2-1e-4*distance
            chosen = available[rank.argsort(descending=True, stable=True)[:min(topk,len(available))]]
            weights = prediction.new_zeros(topk)
            weights[:len(chosen)] = 1/len(chosen)
            # Zero-weight padding keeps rare fallback supports rectangular.
            if len(chosen)<topk:
                chosen = torch.cat((chosen,chosen[:1].expand(topk-len(chosen))))
            records.append((bi,gid,category,chosen,target,weights))
        bg = torch.where(negative)[0]
        if len(bg):
            backgrounds.append(torch.stack((torch.full_like(bg,bi),bg),-1))
    device = prediction.device
    if records:
        batch_ids = torch.tensor([r[0] for r in records],device=device)
        gt_ids = torch.tensor([r[1] for r in records],device=device)
        categories = torch.tensor([r[2] for r in records],device=device)
        chosen = torch.stack([r[3] for r in records])
        targets = torch.stack([r[4] for r in records])
        weights = torch.stack([r[5] for r in records])
    else:
        batch_ids=gt_ids=categories=torch.empty(0,dtype=torch.long,device=device)
        chosen=torch.empty(0,topk,dtype=torch.long,device=device)
        targets=prediction.new_empty((0,4))
        weights=prediction.new_empty((0,topk))
    background = torch.cat(backgrounds) if backgrounds else torch.empty(0,2,dtype=torch.long,device=device)
    assert len(records) == len(batch['bboxes']), 'A training GT was omitted from support'
    return FixedInstanceSupport(batch_ids,gt_ids,categories,chosen,weights,targets,background,
                                tuple(prediction.shape),tuple(tuple(f.shape[-2:]) for f in features))


def measure_on_support(output, support):
    """Return per-GT class/location error and every permitted background score."""
    prediction = output[0].float()
    if tuple(prediction.shape) != support.prediction_shape:
        raise ValueError('Paired predictions have different anchor geometry')
    if tuple(tuple(f.shape[-2:]) for f in output[1]['feats']) != support.feature_shapes:
        raise ValueError('Paired predictions have different pyramid geometry')
    boxes = _xyxy(prediction[:, :4].permute(0,2,1))
    probability = prediction[:,4:].permute(0,2,1).clamp(1e-6,1-1e-6)
    bi, ai = support.batch_indices[:,None], support.anchor_indices
    positive = probability[bi,ai]
    targets = F.one_hot(support.categories,probability.shape[-1]).to(probability)[:,None].expand_as(positive)
    classification = (F.binary_cross_entropy(positive,targets,reduction='none').mean(-1)*support.anchor_weights).sum(-1)
    localization = ((1-_giou(boxes[bi,ai],support.targets_xyxy[:,None]))*support.anchor_weights).sum(-1)
    # Equal GT weighting; every instance contributes irrespective of box area.
    instance_error = classification+localization
    bg = support.background_indices
    background = probability[bg[:,0],bg[:,1]]
    return dict(instance_error=instance_error,classification=classification,
                localization=localization,background_probability=background)


def fixed_pair_objective(base_output, reply_output, support, hard_background_count=64):
    if hard_background_count < 1:
        raise ValueError('Hard background count must be positive')
    before = measure_on_support(base_output,support)
    after = measure_on_support(reply_output,support)
    zero = reply_output[0].sum()*0
    repaired_error = after['instance_error'].mean() if len(support.gt_indices) else zero
    damage = (after['instance_error']-before['instance_error'].detach()).relu().mean() if len(support.gt_indices) else zero
    changed_bg = (after['background_probability']-before['background_probability'].detach()).relu().square().flatten()
    bg_damage = changed_bg.topk(min(hard_background_count,len(changed_bg))).values.mean() if len(changed_bg) else zero
    # The caller combines this with standard base/reply detection and real rate.
    return repaired_error+damage+bg_damage, dict(repaired_instance_error=repaired_error,
            instance_damage=damage,background_damage=bg_damage,before=before,after=after)
