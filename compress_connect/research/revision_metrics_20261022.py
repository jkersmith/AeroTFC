"""COCO-style four-class metrics with crowd exclusion and source bootstrap."""
import contextlib
import copy
import io
from collections import Counter

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def evaluate(gt, predictions):
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(); coco.dataset = copy.deepcopy(gt); coco.createIndex()
        if predictions:
            result = coco.loadRes(copy.deepcopy(predictions))
        else:
            result = COCO(); result.dataset = dict(images=gt['images'], categories=gt['categories'], annotations=[]); result.createIndex()
        ev = COCOeval(coco, result, 'bbox')
        ev.params.imgIds = sorted(coco.getImgIds())
        ev.params.catIds = sorted(coco.getCatIds())
        ev.params.maxDets = [1, 10, 300]
        ev.evaluate(); ev.accumulate()
    return summarize(ev, gt), ev


def valid_mean(values):
    values = np.asarray(values); valid = values[values > -1]
    return float(valid.mean()) if valid.size else None


def summarize(ev, gt):
    precision = ev.eval['precision'] # IoU x recall x category x area x maxdet
    recall = ev.eval['recall']
    counts = Counter(a['category_id'] for a in gt['annotations'] if not a.get('iscrowd') and not a.get('ignore'))
    categories = ev.params.catIds
    per_class = {str(c): valid_mean(precision[:, :, k, 0, -1]) for k,c in enumerate(categories)}
    n = sum(counts.values())
    weighted = sum(counts[c]*(per_class[str(c)] or 0) for c in categories)/n if n else None
    neg = {}
    for c in categories:
        positive = {a['image_id'] for a in gt['annotations'] if a['category_id']==c and not a.get('iscrowd') and not a.get('ignore')}
        selected = [e for e in ev.evalImgs if e is not None and e['category_id']==c and e['aRng']==ev.params.areaRng[0] and e['image_id'] not in positive]
        fp = sum(int(np.sum((e['dtMatches'][0]==0)&~e['dtIgnore'][0]&(np.asarray(e['dtScores'])>=.25))) for e in selected)
        # Images with no GT and no predictions have evalImg=None and still enter denominator.
        nneg = len(gt['images'])-len(positive)
        neg[str(c)] = dict(images=nneg,false_positives_at_confidence_025=fp,fp_per_negative_image=fp/nneg if nneg else None)
    return dict(macro_ap=valid_mean(precision[:,:,:,0,-1]),gt_weighted_ap=weighted,
        ap50=valid_mean(precision[0,:,:,0,-1]),ap75=valid_mean(precision[5,:,:,0,-1]),
        ap_small=valid_mean(precision[:,:,:,1,-1]),ap_medium=valid_mean(precision[:,:,:,2,-1]),ap_large=valid_mean(precision[:,:,:,3,-1]),
        ar300=valid_mean(recall[:,:,0,-1]),ar_small=valid_mean(recall[:,:,1,-1]),
        per_class_ap=per_class,ground_truth_counts=dict(counts),per_class_negative_fp=neg,
        protocol='COCOeval bbox: IoU .50:.05:.95, 101 recall points, maxDets300, four categories, crowd ignore; macro AP and separate GT-weighted AP; not official VisDrone score')


def cluster_bootstrap(gt, evaluators, repetitions=300, seed=20261022, return_samples=False, all_area_only=False):
    """Resample source groups, reuse exact per-image matches, re-accumulate AP.

    Concatenation and precision envelopes are rebuilt for every replicate;
    this never averages per-image AP. Paired methods share every group draw.
    """
    groups = {}
    for image in gt['images']:
        groups.setdefault(image['source_group'], []).append(image['id'])
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    draws = [rng.choice(keys,len(keys),replace=True).tolist() for _ in range(repetitions)]
    counts_by_image = {}
    for image in gt['images']:
        counts_by_image[image['id']] = Counter(a['category_id'] for a in gt['annotations'] if a['image_id']==image['id'] and not a.get('iscrowd') and not a.get('ignore'))
    result = {}
    for name, original in evaluators.items():
        lookup = {(e['category_id'],tuple(e['aRng']),e['image_id']):e for e in original.evalImgs if e is not None}
        values = []
        for draw in draws:
            ids = [iid for group in draw for iid in groups[group]]
            ev = copy.copy(original)
            ev.params = copy.deepcopy(original.params)
            if all_area_only:
                # Only all-area AP at maxDets300 enters the returned bootstrap
                # statistics. Keep its exact matches/ranking and omit unused
                # scale/maxDet accumulation; this is not per-image AP averaging.
                ev.params.areaRng=ev.params.areaRng[:1]
                ev.params.areaRngLbl=ev.params.areaRngLbl[:1]
                ev.params.maxDets=[ev.params.maxDets[-1]]
            ev.params.imgIds = list(range(1,len(ids)+1))
            ev._paramsEval = copy.deepcopy(ev.params)
            ev.evalImgs = []
            for category in ev.params.catIds:
                for area in ev.params.areaRng:
                    for new_id, old_id in enumerate(ids,1):
                        row = lookup.get((category,tuple(area),old_id))
                        ev.evalImgs.append(None if row is None else dict(row,image_id=new_id))
            with contextlib.redirect_stdout(io.StringIO()):
                ev.accumulate()
            per_class = [valid_mean(ev.eval['precision'][:,:,k,0,-1]) for k in range(len(ev.params.catIds))]
            counts = sum((counts_by_image[i] for i in ids),Counter())
            weighted = sum(counts[c]*(per_class[k] or 0) for k,c in enumerate(ev.params.catIds))/sum(counts.values())
            values.append([valid_mean(ev.eval['precision'][:,:,:,0,-1]),weighted])
        result[name] = np.asarray(values)
    out = dict(repetitions=repetitions,seed=seed,sampling_unit='source group',method='paired percentile cluster bootstrap, complete AP re-accumulated per draw',
        accumulation_scope='all area, maxDets300 only' if all_area_only else 'all configured areas and maxDets',intervals={},paired_differences={})
    for name, values in result.items():
        out['intervals'][name] = {metric:np.quantile(values[:,j],[.025,.975]).tolist() for j,metric in enumerate(['macro_ap','gt_weighted_ap'])}
    names = list(result)
    for i,a in enumerate(names):
        for b in names[i+1:]:
            out['paired_differences'][a+' minus '+b] = {metric:dict(mean=float((result[a][:,j]-result[b][:,j]).mean()),ci95=np.quantile(result[a][:,j]-result[b][:,j],[.025,.975]).tolist()) for j,metric in enumerate(['macro_ap','gt_weighted_ap'])}
    if return_samples:
        out['samples']={name:values.tolist() for name,values in result.items()}
    return out
