"""Frozen downstream-task teachers used only during codec training."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _resize_presence_mask(
    mask: torch.Tensor, output_size: tuple[int, int]
) -> torch.Tensor:
    """Resize a presence mask without dropping small positive regions."""
    target_h, target_w = (int(value) for value in output_size)
    source_h, source_w = mask.shape[-2:]
    value = mask.detach().float()
    if target_h <= source_h and target_w <= source_w:
        return F.adaptive_max_pool2d(value, (target_h, target_w))
    return F.interpolate(value, size=(target_h, target_w), mode="nearest")


def extract_detector_features(output: Any) -> tuple[torch.Tensor, ...]:
    """Extract P3/P4/P5 feature maps from common Ultralytics outputs."""
    if isinstance(output, dict):
        features = output.get("feats")
        if isinstance(features, (list, tuple)) and features:
            if all(torch.is_tensor(item) and item.ndim == 4 for item in features):
                return tuple(features)
        for value in output.values():
            try:
                return extract_detector_features(value)
            except ValueError:
                continue

    if isinstance(output, (list, tuple)):
        if output and all(
            torch.is_tensor(item) and item.ndim == 4 for item in output
        ):
            return tuple(output)
        # Ultralytics detection models generally return (decoded, raw_output).
        for value in reversed(output):
            try:
                return extract_detector_features(value)
            except ValueError:
                continue

    raise ValueError(
        "Ultralytics teacher did not expose multi-scale detector features; "
        "the installed ultralytics version may be incompatible with this weight."
    )


def extract_detector_scores(output: Any) -> torch.Tensor:
    """Extract concatenated class logits from an Ultralytics detect head."""
    if isinstance(output, dict):
        scores = output.get("scores")
        if torch.is_tensor(scores) and scores.ndim == 3:
            return scores
        for value in output.values():
            try:
                return extract_detector_scores(value)
            except ValueError:
                continue
    if isinstance(output, (list, tuple)):
        for value in reversed(output):
            try:
                return extract_detector_scores(value)
            except ValueError:
                continue
    raise ValueError("Ultralytics teacher did not expose detection class scores")


def extract_detector_boxes(output: Any) -> torch.Tensor:
    """Extract box responses from an Ultralytics detection head.

    Depending on the Ultralytics head/version, ``boxes`` may contain either
    raw ``4 * reg_max`` DFL logits or four continuous regression values per
    location.  The distillation loss handles both representations.
    """
    if isinstance(output, dict):
        boxes = output.get("boxes")
        if torch.is_tensor(boxes) and boxes.ndim == 3:
            return boxes
        for value in output.values():
            try:
                return extract_detector_boxes(value)
            except ValueError:
                continue
    if isinstance(output, (list, tuple)):
        for value in reversed(output):
            try:
                return extract_detector_boxes(value)
            except ValueError:
                continue
    raise ValueError("Ultralytics teacher did not expose raw box distributions")


def multiscale_detection_response(
    scores: torch.Tensor,
    features: Sequence[torch.Tensor],
    output_size: tuple[int, int],
    level_weights: Sequence[float] | None = None,
) -> torch.Tensor:
    """Convert class logits into a normalized spatial task-response map."""
    if not features:
        raise ValueError("detector features must not be empty")
    counts = [int(feature.shape[-2] * feature.shape[-1]) for feature in features]
    if scores.shape[-1] != sum(counts):
        raise ValueError(
            f"score locations ({scores.shape[-1]}) do not match feature "
            f"locations ({sum(counts)})"
        )
    weights = (
        [1.0] * len(features)
        if level_weights is None else [float(value) for value in level_weights]
    )
    if len(weights) != len(features) or sum(weights) <= 0:
        raise ValueError("invalid detection-response level weights")

    response = scores.float().sigmoid().amax(dim=1, keepdim=True)
    maps = []
    offset = 0
    for feature, count, weight in zip(features, counts, weights):
        height, width = feature.shape[-2:]
        level = response[:, :, offset:offset + count].reshape(
            response.shape[0], 1, height, width
        )
        maps.append(
            float(weight) * F.interpolate(
                level, size=output_size, mode="bilinear", align_corners=False
            )
        )
        offset += count
    combined = sum(maps) / sum(weights)
    flat = combined.flatten(1)
    low = flat.amin(dim=1).view(-1, 1, 1, 1)
    high = flat.amax(dim=1).view(-1, 1, 1, 1)
    return ((combined - low) / (high - low).clamp_min(1e-6)).clamp(0.0, 1.0)


def detection_gradient_importance(
    output: Any,
    prepared_images: torch.Tensor,
    prepared_foreground: torch.Tensor,
    activity_weight: float = 0.5,
    foreground_topk_fraction: float = 0.15,
) -> torch.Tensor:
    """Estimate target-response sensitivity per input pixel.

    The detector response is differentiated only at reviewed foreground
    locations. Multiplying the sensitivity by local image activity favors
    target edges and chromatic transitions where coarse quantization has the
    largest expected effect. This is an offline supervision signal; it is not
    part of deployment-time inference.
    """
    if not prepared_images.requires_grad:
        raise ValueError("prepared_images must require gradients")
    if activity_weight < 0:
        raise ValueError("activity_weight must be nonnegative")
    if not 0 < foreground_topk_fraction <= 1:
        raise ValueError("foreground top-k fraction must be in (0, 1]")
    features = extract_detector_features(output)
    scores = extract_detector_scores(output).float()
    foreground_locations = torch.cat(
        [
            F.adaptive_max_pool2d(
                prepared_foreground.float(), feature.shape[-2:]
            ).flatten(2)
            for feature in features
        ],
        dim=2,
    )[:, 0]
    if foreground_locations.shape[-1] != scores.shape[-1]:
        raise ValueError("detection response and foreground locations differ")
    selected = foreground_locations > 0
    if not selected.any():
        return prepared_images.new_zeros(
            prepared_images.shape[0], 1, *prepared_images.shape[-2:]
        )

    # LogSumExp avoids the vanishing derivative of a saturated sigmoid while
    # retaining contributions from competing classes at each target location.
    response = torch.logsumexp(scores, dim=1)
    weights = torch.zeros_like(response)
    confidence = scores.sigmoid().amax(dim=1)
    for index in range(scores.shape[0]):
        candidates = selected[index].nonzero(as_tuple=False).flatten()
        count = max(
            1,
            math.ceil(candidates.numel() * foreground_topk_fraction),
        )
        chosen = candidates[
            torch.topk(
                confidence[index, candidates],
                k=min(count, candidates.numel()),
                sorted=False,
            ).indices
        ]
        weights[index, chosen] = 0.25 + confidence[index, chosen]
    objective = (response * weights).sum() / weights.sum().clamp_min(1.0)
    gradient = torch.autograd.grad(
        objective,
        prepared_images,
        retain_graph=False,
        create_graph=False,
        allow_unused=False,
    )[0]
    sensitivity = gradient.detach().abs().mean(dim=1, keepdim=True)

    image = prepared_images.detach().float()
    horizontal = F.pad(
        (image[:, :, :, 1:] - image[:, :, :, :-1]).abs(),
        (0, 1, 0, 0),
    )
    vertical = F.pad(
        (image[:, :, 1:, :] - image[:, :, :-1, :]).abs(),
        (0, 0, 0, 1),
    )
    activity = (horizontal + vertical).mean(dim=1, keepdim=True)

    def normalize(value: torch.Tensor) -> torch.Tensor:
        flat = value.flatten(1)
        low = flat.amin(dim=1).view(-1, 1, 1, 1)
        high = flat.amax(dim=1).view(-1, 1, 1, 1)
        return (value - low) / (high - low).clamp_min(1e-8)

    utility = normalize(sensitivity) * (
        1.0 + float(activity_weight) * normalize(activity)
    )
    return normalize(utility).clamp(0.0, 1.0)


@dataclass(frozen=True)
class TeacherReference:
    features: tuple[torch.Tensor, ...]
    scores: torch.Tensor
    boxes: torch.Tensor
    original_size: tuple[int, int]
    prepared_size: tuple[int, int]


def compact_multiscale_feature_target(
    features: Sequence[torch.Tensor],
    output_size: tuple[int, int],
    output_channels: int,
    level_weights: Sequence[float] | None = None,
    projection_seed: int = 1729,
    target_gain: float = 2.0,
    target_mode: str = "mixed",
) -> torch.Tensor:
    """Project a detector pyramid to a fixed, deployment-free target.

    The projection is deterministic and has no learned parameters.  It keeps
    the signed channel structure of P3/P4/P5 while reducing hundreds of
    detector channels to the small semantic stream carried by the codec.
    """
    if not features:
        raise ValueError("detector features must not be empty")
    if output_channels <= 0 or target_gain <= 0:
        raise ValueError("compact target channels and gain must be positive")
    target_mode = str(target_mode).lower()
    if target_mode not in {"mixed", "pyramid"}:
        raise ValueError("compact target mode must be 'mixed' or 'pyramid'")
    weights = (
        [1.0] * len(features)
        if level_weights is None
        else [float(value) for value in level_weights]
    )
    if len(weights) != len(features) or sum(weights) <= 0:
        raise ValueError("invalid compact-target level weights")

    if target_mode == "pyramid":
        # Reserve distinct channels for every teacher scale.  Channel counts
        # encode the requested level importance without destructively adding
        # unrelated P3/P4/P5 projections together.
        allocations = [0] * len(features)
        if output_channels >= len(features):
            allocations = [1] * len(features)
            remaining = output_channels - len(features)
            raw = [remaining * weight / sum(weights) for weight in weights]
            whole = [int(math.floor(value)) for value in raw]
            allocations = [a + b for a, b in zip(allocations, whole)]
            remaining -= sum(whole)
            order = sorted(
                range(len(features)),
                key=lambda index: raw[index] - whole[index],
                reverse=True,
            )
            for index in order[:remaining]:
                allocations[index] += 1
        else:
            order = sorted(
                range(len(features)),
                key=lambda index: weights[index],
                reverse=True,
            )
            for index in order[:output_channels]:
                allocations[index] = 1
    else:
        allocations = [int(output_channels)] * len(features)

    projected_levels = []
    for level_index, (feature, weight) in enumerate(zip(features, weights)):
        level_channels = allocations[level_index]
        if level_channels <= 0:
            continue
        value = feature.detach().float()
        value = value - value.mean(dim=1, keepdim=True)
        value = value / value.square().mean(
            dim=1, keepdim=True
        ).add(1e-6).sqrt()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(projection_seed) + 104729 * level_index)
        projection = torch.randint(
            0,
            2,
            (int(level_channels), int(value.shape[1])),
            generator=generator,
            dtype=torch.float32,
        ).mul_(2.0).sub_(1.0)
        projection = projection.to(value.device).div_(
            math.sqrt(float(value.shape[1]))
        )
        projected = F.conv2d(value, projection[:, :, None, None])
        projected = F.interpolate(
            projected,
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )
        if target_mode == "pyramid":
            projected = projected - projected.mean(
                dim=(2, 3), keepdim=True
            )
            projected = projected / projected.square().mean(
                dim=(2, 3), keepdim=True
            ).add(1e-6).sqrt()
            projected_levels.append(projected)
        else:
            projected_levels.append(float(weight) * projected)
    if target_mode == "pyramid":
        combined = torch.cat(projected_levels, dim=1)
    else:
        combined = sum(projected_levels) / sum(weights)
        combined = combined - combined.mean(dim=(2, 3), keepdim=True)
        combined = combined / combined.square().mean(
            dim=(2, 3), keepdim=True
        ).add(1e-6).sqrt()
    return float(target_gain) * torch.tanh(combined)


def compact_feature_distillation_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    spatial_mask: torch.Tensor | None = None,
    cosine_weight: float = 1.0,
    magnitude_weight: float = 0.25,
    background_weight: float = 0.05,
) -> torch.Tensor:
    """Match the quantized semantic latent to a compact detector target."""
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("compact feature prediction and target must match")
    if min(cosine_weight, magnitude_weight, background_weight) < 0:
        raise ValueError("compact feature loss weights must be non-negative")

    pred = prediction.float()
    ref = target.detach().float()
    # A conventional cosine loss has a 1/eps derivative when the freshly
    # initialized semantic stream is exactly zero.  Give only the prediction
    # norm a small energy floor so the initial gradient remains bounded while
    # the target direction is still normalized normally.
    dot = (pred * ref).sum(dim=1)
    pred_norm = pred.square().sum(dim=1).add(0.25).sqrt()
    ref_norm = ref.square().sum(dim=1).add(1e-6).sqrt()
    cosine = 1.0 - dot / (pred_norm * ref_norm)
    magnitude = F.smooth_l1_loss(pred, ref, reduction="none").mean(dim=1)
    foreground_loss = (
        float(cosine_weight) * cosine
        + float(magnitude_weight) * magnitude
    )
    if spatial_mask is None:
        active = ref.square().mean(dim=1).gt(1e-8).float()
    else:
        active = _resize_presence_mask(
            spatial_mask, tuple(int(value) for value in pred.shape[-2:])
        )[:, 0].clamp(0.0, 1.0)

    per_sample = []
    pred_energy = pred.square().mean(dim=1)
    for index in range(pred.shape[0]):
        selected = active[index]
        if selected.sum() > 0:
            foreground = (
                foreground_loss[index] * selected
            ).sum() / selected.sum().clamp_min(1.0)
            background = 1.0 - selected
            background_term = (
                pred_energy[index] * background
            ).sum() / background.sum().clamp_min(1.0)
            per_sample.append(
                foreground + float(background_weight) * background_term
            )
        else:
            per_sample.append(
                float(background_weight) * pred_energy[index].mean()
            )
    return torch.stack(per_sample).mean()


def detection_region_losses(reference_scores, scores, features, foreground, background,
                            topk_fraction=0.02):
    """Penalize hard reviewed-background responses while preserving GT responses."""
    if not 0 < topk_fraction <= 1:
        raise ValueError("background top-k fraction must be in (0, 1]")
    fg = torch.cat([F.adaptive_max_pool2d(foreground.float(), f.shape[-2:]).flatten(2)
                    for f in features], dim=2) > 0
    bg = torch.cat([F.adaptive_avg_pool2d(background.float(), f.shape[-2:]).flatten(2)
                    for f in features], dim=2) >= 1 - 1e-6
    if scores.shape != reference_scores.shape or scores.shape[-1] != fg.shape[-1]:
        raise ValueError("Detection score/mask shape mismatch")
    bg = bg & ~fg
    negative, positive = [], []
    for b in range(scores.shape[0]):
        logits = scores[b].float()
        background_logits = logits[:, bg[b, 0]].flatten()
        if background_logits.numel():
            k = max(1, math.ceil(background_logits.numel() * topk_fraction))
            negative.append(F.softplus(background_logits.topk(k).values).mean())
        else:
            negative.append(logits.sum() * 0)
        if fg[b, 0].any():
            positive.append(F.smooth_l1_loss(logits[:, fg[b, 0]],
                                            reference_scores[b].detach().float()[:, fg[b, 0]]))
        else:
            positive.append(logits.sum() * 0)
    return torch.stack(negative).mean(), torch.stack(positive).mean()


def detection_ground_truth_class_loss(
    scores: torch.Tensor,
    features: Sequence[torch.Tensor],
    class_targets: torch.Tensor,
    topk_fraction: float = 0.10,
    target_logit: float = 2.0,
    normalization_logit: float = -8.0,
    class_weights: Sequence[float] | None = None,
) -> torch.Tensor:
    """Require a confident class response inside each reviewed class region.

    This is an absolute ground-truth objective, not teacher imitation.  Taking
    the strongest fraction inside each class region avoids forcing every
    detector location in a bounding box to become positive.
    """
    if class_targets.ndim != 4:
        raise ValueError("class_targets must have shape [B,C,H,W]")
    if class_targets.shape[:2] != scores.shape[:2]:
        raise ValueError("class target count must match detector class count")
    if not 0 < topk_fraction <= 1:
        raise ValueError("ground-truth top-k fraction must be in (0, 1]")
    locations = torch.cat(
        [
            F.adaptive_max_pool2d(
                class_targets.float(), feature.shape[-2:]
            ).flatten(2)
            for feature in features
        ],
        dim=2,
    ) > 0
    if locations.shape != scores.shape:
        raise ValueError("class targets and detector responses differ")
    weights = torch.ones(scores.shape[1], device=scores.device)
    if class_weights is not None:
        weights = torch.as_tensor(
            class_weights, device=scores.device, dtype=torch.float32
        )
        if weights.numel() != scores.shape[1] or not torch.all(weights > 0):
            raise ValueError("invalid ground-truth class weights")
        weights = weights / weights.mean()
    terms = []
    term_weights = []
    logits = scores.float()
    for batch_index in range(scores.shape[0]):
        for class_index in range(scores.shape[1]):
            candidates = locations[batch_index, class_index].nonzero(
                as_tuple=False
            ).flatten()
            if not candidates.numel():
                continue
            count = max(1, math.ceil(candidates.numel() * topk_fraction))
            selected = torch.topk(
                logits[batch_index, class_index, candidates],
                k=min(count, candidates.numel()),
                sorted=False,
            ).values
            normalizer = F.softplus(
                selected.new_tensor(
                    float(target_logit) - float(normalization_logit)
                )
            ).clamp_min(1.0)
            terms.append(
                F.softplus(float(target_logit) - selected).mean()
                / normalizer
            )
            term_weights.append(weights[class_index])
    if not terms:
        return logits.sum() * 0.0
    stacked_weights = torch.stack(term_weights)
    return (
        torch.stack(terms) * stacked_weights
    ).sum() / stacked_weights.sum().clamp_min(1e-6)


def detection_positive_recall_loss(
    reference_scores: torch.Tensor,
    scores: torch.Tensor,
    features: Sequence[torch.Tensor],
    class_targets: torch.Tensor,
    topk_fraction: float = 0.05,
    minimum_logit: float = 1.0,
    maximum_logit_drop: float = 0.5,
    class_weights: Sequence[float] | None = None,
) -> torch.Tensor:
    """Preserve the strongest source-detector response for each GT class.

    Unlike dense teacher imitation, this objective spends gradient only on
    reviewed positive regions. It therefore targets detector recall directly
    without copying low-confidence background responses from the teacher.
    """
    if reference_scores.shape != scores.shape:
        raise ValueError("teacher and reconstruction score shapes must match")
    if class_targets.ndim != 4 or class_targets.shape[:2] != scores.shape[:2]:
        raise ValueError("class targets must match detector classes")
    if not 0.0 < topk_fraction <= 1.0:
        raise ValueError("positive recall top-k fraction must be in (0, 1]")
    locations = torch.cat(
        [
            F.adaptive_max_pool2d(
                class_targets.float(), feature.shape[-2:]
            ).flatten(2)
            for feature in features
        ],
        dim=2,
    ) > 0
    if locations.shape != scores.shape:
        raise ValueError("class targets and detector responses differ")
    weights = torch.ones(scores.shape[1], device=scores.device)
    if class_weights is not None:
        weights = torch.as_tensor(
            class_weights, device=scores.device, dtype=torch.float32
        )
        if weights.numel() != scores.shape[1] or not torch.all(weights > 0):
            raise ValueError("invalid positive recall class weights")
        weights = weights / weights.mean()

    teacher = reference_scores.detach().float()
    rebuilt = scores.float()
    terms = []
    term_weights = []
    for batch_index in range(scores.shape[0]):
        for class_index in range(scores.shape[1]):
            candidates = locations[batch_index, class_index].nonzero(
                as_tuple=False
            ).flatten()
            if not candidates.numel():
                continue
            count = max(1, math.ceil(candidates.numel() * topk_fraction))
            selected = candidates[
                torch.topk(
                    teacher[batch_index, class_index, candidates],
                    k=min(count, candidates.numel()),
                    sorted=False,
                ).indices
            ]
            target = torch.maximum(
                teacher[batch_index, class_index, selected]
                - float(maximum_logit_drop),
                teacher.new_tensor(float(minimum_logit)),
            )
            normalizer = F.softplus(target).mean().clamp_min(1.0)
            # Preserve only the degradation relative to the detector's own
            # source-image response. The previous absolute softplus term had a
            # positive floor even for an exact reconstruction, making a small
            # task-loss constraint mathematically infeasible.
            source_floor = F.softplus(
                target - teacher[batch_index, class_index, selected]
            ).mean().detach()
            terms.append(
                (
                    F.softplus(
                        target - rebuilt[
                            batch_index, class_index, selected
                        ]
                    ).mean()
                    - source_floor
                ).clamp_min(0.0) / normalizer
            )
            term_weights.append(weights[class_index])
    if not terms:
        return rebuilt.sum() * 0.0
    stacked_weights = torch.stack(term_weights)
    return (
        torch.stack(terms) * stacked_weights
    ).sum() / stacked_weights.sum().clamp_min(1e-6)


def _instance_feature_locations(
    features: Sequence[torch.Tensor],
    box: torch.Tensor,
) -> torch.Tensor:
    """Return flattened detector locations whose centers fall in one box."""
    indices = []
    offset = 0
    x1, y1, x2, y2 = box.float().clamp(0.0, 1.0)
    center_x = (x1 + x2) * 0.5
    center_y = (y1 + y2) * 0.5
    for feature in features:
        height, width = feature.shape[-2:]
        xs = (
            torch.arange(width, device=box.device, dtype=torch.float32) + 0.5
        ) / float(width)
        ys = (
            torch.arange(height, device=box.device, dtype=torch.float32) + 0.5
        ) / float(height)
        selected = (
            (xs[None, :] >= x1)
            & (xs[None, :] <= x2)
            & (ys[:, None] >= y1)
            & (ys[:, None] <= y2)
        )
        level = selected.flatten().nonzero(as_tuple=False).flatten()
        if not level.numel():
            nearest_x = torch.clamp(
                torch.floor(center_x * width).long(), 0, width - 1
            )
            nearest_y = torch.clamp(
                torch.floor(center_y * height).long(), 0, height - 1
            )
            level = (nearest_y * width + nearest_x).reshape(1)
        indices.append(level + offset)
        offset += height * width
    return torch.cat(indices).unique()


def detection_error_aware_supervision(
    reference_scores: torch.Tensor,
    scores: torch.Tensor,
    features: Sequence[torch.Tensor],
    instance_targets: torch.Tensor,
    reviewed_background: torch.Tensor,
    source_positive_threshold: float = 0.25,
    reconstructed_positive_threshold: float = 0.25,
    source_false_positive_threshold: float = 0.25,
    instance_topk_fraction: float = 0.10,
    background_topk_fraction: float = 0.01,
    positive_minimum_logit: float = 1.0,
    positive_maximum_logit_drop: float = 0.5,
    native_false_negative_target_logit: float = 1.5,
    false_positive_margin: float = 0.02,
    false_positive_target_logit: float = -4.0,
    class_weights: Sequence[float] | None = None,
) -> dict[str, torch.Tensor]:
    """Separate compression-induced detector errors from teacher errors.

    Each reviewed instance is evaluated independently at the detector's raw
    P3/P4/P5 locations. Source detections are preserved with a source-relative
    zero floor. Reviewed objects missed on the source image receive a weaker
    absolute recovery objective. In exhaustively reviewed background, novel
    reconstruction responses and teacher-native false positives are optimized
    separately so a codec is not trained to imitate teacher mistakes.
    """
    if reference_scores.shape != scores.shape:
        raise ValueError("teacher and reconstruction score shapes must match")
    if instance_targets.ndim != 3 or instance_targets.shape[-1] != 5:
        raise ValueError(
            "instance_targets must have shape [B,max_instances,5]"
        )
    if instance_targets.shape[0] != scores.shape[0]:
        raise ValueError("instance target batch size must match detector scores")
    if not features or sum(
        int(feature.shape[-2] * feature.shape[-1]) for feature in features
    ) != scores.shape[-1]:
        raise ValueError("detector feature locations do not match class scores")
    for name, value in (
        ("source_positive_threshold", source_positive_threshold),
        ("reconstructed_positive_threshold", reconstructed_positive_threshold),
        ("source_false_positive_threshold", source_false_positive_threshold),
    ):
        if not 0.0 < float(value) < 1.0:
            raise ValueError(f"{name} must be in (0, 1)")
    if not 0.0 < instance_topk_fraction <= 1.0:
        raise ValueError("instance_topk_fraction must be in (0, 1]")
    if not 0.0 < background_topk_fraction <= 1.0:
        raise ValueError("background_topk_fraction must be in (0, 1]")
    if false_positive_margin < 0.0:
        raise ValueError("false_positive_margin must be non-negative")

    weights = torch.ones(
        scores.shape[1], device=scores.device, dtype=torch.float32
    )
    if class_weights is not None:
        weights = torch.as_tensor(
            class_weights, device=scores.device, dtype=torch.float32
        )
        if weights.numel() != scores.shape[1] or not torch.all(weights > 0):
            raise ValueError("invalid error-aware class weights")
        weights = weights / weights.mean()

    teacher_logits = reference_scores.detach().float()
    rebuilt_logits = scores.float()
    teacher_probability = teacher_logits.sigmoid()
    rebuilt_probability = rebuilt_logits.sigmoid()
    background_locations = torch.cat(
        [
            F.adaptive_avg_pool2d(
                reviewed_background.float(), feature.shape[-2:]
            ).flatten(2)
            for feature in features
        ],
        dim=2,
    )[:, 0] >= 1.0 - 1e-6

    preservation_terms = []
    preservation_weights = []
    native_fn_terms = []
    native_fn_weights = []
    compression_fp_terms = []
    teacher_fp_terms = []
    per_sample_errors = []
    source_detected_count = rebuilt_detected_count = 0
    compression_fn_count = native_fn_count = 0
    valid_instance_count = 0
    compression_fp_count = teacher_fp_count = 0

    for batch_index in range(scores.shape[0]):
        sample_terms = []
        valid_rows = instance_targets[batch_index, :, 0] >= 0
        for instance in instance_targets[batch_index, valid_rows]:
            class_index = int(instance[0].detach().item())
            if class_index >= scores.shape[1]:
                raise ValueError(
                    f"instance class {class_index} exceeds detector classes"
                )
            box = instance[1:5]
            if not torch.all(box[2:] > box[:2]):
                continue
            valid_instance_count += 1
            candidates = _instance_feature_locations(features, box)
            source_values = teacher_logits[
                batch_index, class_index, candidates
            ]
            count = max(
                1,
                math.ceil(candidates.numel() * instance_topk_fraction),
            )
            selected = candidates[
                torch.topk(
                    source_values,
                    k=min(count, candidates.numel()),
                    sorted=False,
                ).indices
            ]
            source_confidence = teacher_probability[
                batch_index, class_index, candidates
            ].amax()
            rebuilt_confidence = rebuilt_probability[
                batch_index, class_index, candidates
            ].amax()
            source_detected = bool(
                source_confidence >= float(source_positive_threshold)
            )
            rebuilt_detected = bool(
                rebuilt_confidence >= float(reconstructed_positive_threshold)
            )
            rebuilt_detected_count += int(rebuilt_detected)
            class_weight = weights[class_index]
            if source_detected:
                source_detected_count += 1
                compression_fn_count += int(not rebuilt_detected)
                target = torch.maximum(
                    teacher_logits[batch_index, class_index, selected]
                    - float(positive_maximum_logit_drop),
                    teacher_logits.new_tensor(float(positive_minimum_logit)),
                )
                identity = F.softplus(
                    target
                    - teacher_logits[batch_index, class_index, selected]
                ).mean().detach()
                term = (
                    F.softplus(
                        target
                        - rebuilt_logits[
                            batch_index, class_index, selected
                        ]
                    ).mean()
                    - identity
                ).clamp_min(0.0)
                preservation_terms.append(term)
                preservation_weights.append(class_weight)
            else:
                native_fn_count += 1
                target = rebuilt_logits.new_tensor(
                    float(native_false_negative_target_logit)
                )
                normalizer = F.softplus(target).clamp_min(1.0)
                term = F.softplus(
                    target
                    - rebuilt_logits[
                        batch_index, class_index, selected
                    ]
                ).mean() / normalizer
                native_fn_terms.append(term)
                native_fn_weights.append(class_weight)
            sample_terms.append(term.detach())

        locations = background_locations[batch_index]
        if locations.any():
            source_bg = teacher_probability[batch_index, :, locations]
            rebuilt_bg = rebuilt_probability[batch_index, :, locations]
            source_confidence, source_class = source_bg.max(dim=0)
            rebuilt_confidence = rebuilt_bg.amax(dim=0)

            novel = F.relu(
                rebuilt_confidence
                - source_confidence
                - float(false_positive_margin)
            )
            count = max(
                1,
                math.ceil(novel.numel() * background_topk_fraction),
            )
            compression_fp = novel.topk(
                min(count, novel.numel())
            ).values.mean()
            compression_fp_terms.append(compression_fp)
            compression_fp_count += int(
                (
                    (rebuilt_confidence >= reconstructed_positive_threshold)
                    & (source_confidence < source_false_positive_threshold)
                ).sum().detach().item()
            )
            sample_terms.append(compression_fp.detach())

            native_locations = (
                source_confidence >= float(source_false_positive_threshold)
            ).nonzero(as_tuple=False).flatten()
            teacher_fp_count += int(native_locations.numel())
            if native_locations.numel():
                native_logits = rebuilt_logits[
                    batch_index,
                    source_class[native_locations],
                    locations.nonzero(as_tuple=False).flatten()[native_locations],
                ]
                native_count = max(
                    1,
                    math.ceil(
                        native_logits.numel() * background_topk_fraction
                    ),
                )
                native_term = F.softplus(
                    native_logits - float(false_positive_target_logit)
                ).topk(min(native_count, native_logits.numel())).values.mean()
            else:
                native_term = rebuilt_logits[batch_index].sum() * 0.0
            teacher_fp_terms.append(native_term)
            sample_terms.append(native_term.detach())
        else:
            zero = rebuilt_logits[batch_index].sum() * 0.0
            compression_fp_terms.append(zero)
            teacher_fp_terms.append(zero)
            sample_terms.extend((zero.detach(), zero.detach()))
        per_sample_errors.append(
            torch.stack(sample_terms).mean()
            if sample_terms else rebuilt_logits[batch_index].sum() * 0.0
        )

    def weighted_mean(
        terms: list[torch.Tensor], term_weights: list[torch.Tensor]
    ) -> torch.Tensor:
        if not terms:
            return rebuilt_logits.sum() * 0.0
        stacked_weights = torch.stack(term_weights)
        return (
            torch.stack(terms) * stacked_weights
        ).sum() / stacked_weights.sum().clamp_min(1e-6)

    zero = rebuilt_logits.new_zeros(())
    instance_denominator = max(valid_instance_count, 1)
    background_denominator = max(
        int(background_locations.sum().detach().item()), 1
    )
    return {
        "compression_fn_loss": weighted_mean(
            preservation_terms, preservation_weights
        ),
        "teacher_fn_recovery_loss": weighted_mean(
            native_fn_terms, native_fn_weights
        ),
        "compression_fp_loss": (
            torch.stack(compression_fp_terms).mean()
            if compression_fp_terms else zero
        ),
        "teacher_fp_suppression_loss": (
            torch.stack(teacher_fp_terms).mean()
            if teacher_fp_terms else zero
        ),
        "error_aware_per_sample": torch.stack(per_sample_errors),
        "reviewed_instances": zero.new_tensor(float(valid_instance_count)),
        "source_detected_instance_rate": zero.new_tensor(
            source_detected_count / instance_denominator
        ),
        "rebuilt_detected_instance_rate": zero.new_tensor(
            rebuilt_detected_count / instance_denominator
        ),
        "compression_fn_rate": zero.new_tensor(
            compression_fn_count / max(source_detected_count, 1)
        ),
        "teacher_fn_rate": zero.new_tensor(
            native_fn_count / instance_denominator
        ),
        "compression_fp_location_rate": zero.new_tensor(
            compression_fp_count / background_denominator
        ),
        "teacher_fp_location_rate": zero.new_tensor(
            teacher_fp_count / background_denominator
        ),
    }


def detection_response_distillation(
    reference_scores: torch.Tensor,
    scores: torch.Tensor,
    reference_boxes: torch.Tensor,
    boxes: torch.Tensor,
    features: Sequence[torch.Tensor],
    foreground: torch.Tensor,
    background: torch.Tensor,
    topk_fraction: float = 0.02,
    foreground_topk_fraction: float = 0.15,
    temperature: float = 1.0,
    relative_class_loss: bool = False,
    class_weights: Sequence[float] | None = None,
    return_per_sample: bool = False,
) -> dict[str, torch.Tensor]:
    """Distill pre-NMS classification and DFL localization responses.

    Reviewed foreground determines where teacher responses are preserved. Fully
    reviewed background is used as an absolute hard-negative target, so false
    teacher detections are not copied into the reconstruction.
    """
    if not 0 < topk_fraction <= 1:
        raise ValueError("background top-k fraction must be in (0, 1]")
    if not 0 < foreground_topk_fraction <= 1:
        raise ValueError("foreground top-k fraction must be in (0, 1]")
    if temperature <= 0:
        raise ValueError("distillation temperature must be positive")
    if scores.shape != reference_scores.shape:
        raise ValueError("teacher and reconstruction score shapes must match")
    if boxes.shape != reference_boxes.shape or boxes.shape[-1] != scores.shape[-1]:
        raise ValueError("teacher and reconstruction box shapes must match scores")
    if boxes.shape[1] % 4:
        raise ValueError("DFL box channels must be divisible by four")

    foreground_locations = torch.cat(
        [
            F.adaptive_max_pool2d(foreground.float(), feature.shape[-2:]).flatten(2)
            for feature in features
        ],
        dim=2,
    ) > 0
    background_locations = torch.cat(
        [
            F.adaptive_avg_pool2d(background.float(), feature.shape[-2:]).flatten(2)
            for feature in features
        ],
        dim=2,
    ) >= 1 - 1e-6
    if foreground_locations.shape[-1] != scores.shape[-1]:
        raise ValueError("detection response and region-mask locations differ")
    background_locations &= ~foreground_locations

    teacher_scores = reference_scores.detach().float()
    rebuilt_scores = scores.float()
    teacher_probability = torch.sigmoid(teacher_scores / temperature)
    teacher_confidence = teacher_probability.amax(dim=1)
    positive_weight = torch.zeros_like(teacher_confidence)
    for index in range(scores.shape[0]):
        candidates = foreground_locations[index, 0].nonzero(
            as_tuple=False
        ).flatten()
        if not candidates.numel():
            continue
        count = max(
            1,
            math.ceil(candidates.numel() * foreground_topk_fraction),
        )
        selected = candidates[
            torch.topk(
                teacher_confidence[index, candidates],
                k=min(count, candidates.numel()),
                sorted=False,
            ).indices
        ]
        positive_weight[index, selected] = (
            0.25 + teacher_confidence[index, selected]
        )
    class_terms = F.binary_cross_entropy_with_logits(
        rebuilt_scores / temperature,
        teacher_probability,
        reduction="none",
    )
    if class_weights is None:
        class_element = class_terms.mean(dim=1)
    else:
        weights = torch.as_tensor(
            class_weights,
            device=class_terms.device,
            dtype=class_terms.dtype,
        )
        if weights.ndim != 1 or weights.numel() != class_terms.shape[1]:
            raise ValueError(
                "class_weights must contain one value per detector class"
            )
        if not torch.all(weights > 0):
            raise ValueError("class_weights must be strictly positive")
        weights = weights / weights.mean()
        class_element = (
            class_terms * weights.view(1, -1, 1)
        ).sum(dim=1) / weights.sum()
    class_element = class_element * (temperature ** 2)
    if relative_class_loss:
        teacher_entropy_terms = F.binary_cross_entropy_with_logits(
            teacher_scores / temperature,
            teacher_probability,
            reduction="none",
        )
        if class_weights is None:
            teacher_entropy = teacher_entropy_terms.mean(dim=1)
        else:
            teacher_entropy = (
                teacher_entropy_terms * weights.view(1, -1, 1)
            ).sum(dim=1) / weights.sum()
        teacher_entropy = teacher_entropy * (temperature ** 2)
        class_element = (class_element - teacher_entropy).clamp_min(0.0)
    class_loss = (
        (class_element * positive_weight).sum()
        / positive_weight.sum().clamp_min(1.0)
    )

    bins = boxes.shape[1] // 4
    if bins == 1:
        # Some Ultralytics heads expose already-projected four-channel box
        # responses.  Treating those values as one-bin DFL distributions makes
        # softmax identically one and the KL loss identically zero.  Normalize
        # by the teacher's local box scale so large-object locations do not
        # dominate the task objective, then regress the four responses.
        teacher_boxes = reference_boxes.detach().float()
        rebuilt_boxes = boxes.float()
        local_scale = teacher_boxes.abs().mean(dim=1).clamp_min(1.0)
        normalized_delta = (
            (rebuilt_boxes - teacher_boxes) / local_scale.unsqueeze(1)
        )
        box_element = F.smooth_l1_loss(
            normalized_delta,
            torch.zeros_like(normalized_delta),
            beta=0.1,
            reduction="none",
        ).mean(dim=1)
    else:
        rebuilt_distribution = boxes.float().reshape(
            boxes.shape[0], 4, bins, boxes.shape[-1]
        )
        teacher_distribution = reference_boxes.detach().float().reshape_as(
            rebuilt_distribution
        )
        box_element = F.kl_div(
            F.log_softmax(rebuilt_distribution / temperature, dim=2),
            F.softmax(teacher_distribution / temperature, dim=2),
            reduction="none",
        ).sum(dim=2).mean(dim=1) * (temperature ** 2)
    box_loss = (
        (box_element * positive_weight).sum()
        / positive_weight.sum().clamp_min(1.0)
    )

    hard_negative_terms = []
    novelty_terms = []
    rebuilt_probability = torch.sigmoid(rebuilt_scores)
    for index in range(scores.shape[0]):
        locations = background_locations[index, 0]
        if not locations.any():
            zero = rebuilt_scores[index].sum() * 0.0
            hard_negative_terms.append(zero)
            novelty_terms.append(zero)
            continue
        background_logits = rebuilt_scores[index, :, locations].amax(dim=0)
        count = max(1, math.ceil(background_logits.numel() * topk_fraction))
        hard_negative_terms.append(
            F.softplus(background_logits).topk(count).values.mean()
        )
        rebuilt_confidence = rebuilt_probability[index, :, locations].amax(dim=0)
        teacher_background = teacher_probability[index, :, locations].amax(dim=0)
        novelty = F.relu(rebuilt_confidence - teacher_background - 0.02)
        novelty_terms.append(novelty.topk(count).values.mean())

    background_fp_per_sample = torch.stack(hard_negative_terms)
    background_novelty_per_sample = torch.stack(novelty_terms)
    result = {
        "detection_class_loss": class_loss,
        "detection_box_loss": box_loss,
        "background_fp_loss": background_fp_per_sample.mean(),
        "background_novelty_loss": background_novelty_per_sample.mean(),
    }
    if return_per_sample:
        result["background_fp_per_sample"] = background_fp_per_sample
        result["background_novelty_per_sample"] = (
            background_novelty_per_sample
        )
    return result


def multiscale_feature_consistency(
    reference: Sequence[torch.Tensor],
    reconstructed: Sequence[torch.Tensor],
    level_weights: Sequence[float] | None = None,
    spatial_mask: torch.Tensor | None = None,
    roi_weight: float = 6.0,
    activation_weight: float = 1.0,
    magnitude_weight: float = 0.25,
) -> torch.Tensor:
    """Object-weighted feature distillation with magnitude preservation."""
    if len(reference) != len(reconstructed) or not reference:
        raise ValueError("teacher feature pyramids must have equal non-zero length")

    if level_weights is None:
        weights = [1.0] * len(reference)
    else:
        if len(level_weights) != len(reference):
            raise ValueError(
                f"expected {len(reference)} feature weights, got {len(level_weights)}"
            )
        weights = [float(value) for value in level_weights]
    weight_sum = sum(weights)
    if weight_sum <= 0:
        raise ValueError("teacher feature weights must have a positive sum")

    losses = []
    for ref_feature, rec_feature, weight in zip(
        reference, reconstructed, weights
    ):
        if ref_feature.shape != rec_feature.shape:
            raise ValueError(
                "teacher feature shape mismatch: "
                f"{tuple(ref_feature.shape)} != {tuple(rec_feature.shape)}"
            )
        ref_float = ref_feature.detach().float()
        rec_float = rec_feature.float()
        cosine_loss = 1.0 - F.cosine_similarity(
            rec_float, ref_float, dim=1, eps=1e-6
        )
        reference_scale = ref_float.abs().mean(
            dim=(1, 2, 3), keepdim=True
        ).clamp_min(1e-4)
        magnitude_loss = F.smooth_l1_loss(
            rec_float / reference_scale,
            ref_float / reference_scale,
            reduction="none",
        ).mean(dim=1)

        feature_weight = torch.ones_like(cosine_loss)
        activation = ref_float.abs().mean(dim=1)
        activation = activation / activation.mean(
            dim=(1, 2), keepdim=True
        ).clamp_min(1e-4)
        feature_weight = feature_weight + float(activation_weight) * activation.clamp(0.0, 4.0)
        if spatial_mask is not None:
            level_mask = F.interpolate(
                spatial_mask,
                size=ref_float.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )[:, 0].clamp(0.0, 1.0)
            feature_weight = feature_weight + float(roi_weight) * level_mask
        level_loss = cosine_loss + float(magnitude_weight) * magnitude_loss
        losses.append(
            float(weight)
            * (level_loss * feature_weight).sum()
            / feature_weight.sum().clamp_min(1.0)
        )
    return torch.stack(losses).sum() / weight_sum


class UltralyticsFeatureTeacher(nn.Module):
    """Frozen Ultralytics detector exposing differentiable feature supervision.

    Teacher parameters never receive gradients. The reconstructed input still
    receives gradients through the detector, so the compression model learns to
    preserve the feature pyramid used by the detection head.
    """

    def __init__(
        self,
        weights: str | Path,
        input_size: int | None = 512,
        level_weights: Sequence[float] = (0.6, 0.3, 0.1),
        expected_classes: Sequence[str] | None = None,
        roi_weight: float = 6.0,
        activation_weight: float = 1.0,
        magnitude_weight: float = 0.25,
        background_fp_weight: float = 0.0,
        foreground_response_weight: float = 1.0,
        background_topk_fraction: float = 0.02,
        background_margin: int = 8,
        detection_distillation_enabled: bool = False,
        detection_feature_weight: float = 0.25,
        detection_class_weight: float = 1.0,
        detection_box_weight: float = 1.0,
        detection_novelty_weight: float = 1.0,
        detection_temperature: float = 1.0,
        detection_foreground_topk_fraction: float = 0.15,
        detection_relative_class_loss: bool = False,
        detection_class_weights: Sequence[float] | None = None,
        ground_truth_class_weight: float = 0.0,
        ground_truth_target_logit: float = 2.0,
        ground_truth_normalization_logit: float = -8.0,
        ground_truth_topk_fraction: float = 0.10,
        positive_recall_weight: float = 0.0,
        positive_recall_topk_fraction: float = 0.05,
        positive_recall_minimum_logit: float = 1.0,
        positive_recall_maximum_logit_drop: float = 0.5,
        error_aware_enabled: bool = False,
        error_compression_fn_weight: float = 1.0,
        error_teacher_fn_weight: float = 0.25,
        error_compression_fp_weight: float = 1.0,
        error_teacher_fp_weight: float = 0.10,
        error_source_positive_threshold: float = 0.25,
        error_reconstructed_positive_threshold: float = 0.25,
        error_source_false_positive_threshold: float = 0.25,
        error_instance_topk_fraction: float = 0.10,
        error_background_topk_fraction: float = 0.01,
        error_positive_minimum_logit: float = 1.0,
        error_positive_maximum_logit_drop: float = 0.5,
        error_native_false_negative_target_logit: float = 1.5,
        error_false_positive_margin: float = 0.02,
        error_false_positive_target_logit: float = -4.0,
        normalize_task_components: bool = False,
        separate_background_constraint: bool = False,
    ) -> None:
        super().__init__()
        weight_path = Path(weights)
        if not weight_path.is_file():
            raise FileNotFoundError(f"Ultralytics teacher weights not found: {weight_path}")

        try:
            from ultralytics import YOLO
        except ImportError as error:  # pragma: no cover - dependency error
            raise RuntimeError(
                "ultralytics is required for the VisDrone task teacher"
            ) from error

        wrapper = YOLO(str(weight_path))
        self.detector = wrapper.model
        self.input_size = int(input_size) if input_size else None
        self.level_weights = tuple(float(value) for value in level_weights)
        self.roi_weight = float(roi_weight)
        self.activation_weight = float(activation_weight)
        self.magnitude_weight = float(magnitude_weight)
        self.background_fp_weight = float(background_fp_weight)
        self.foreground_response_weight = float(foreground_response_weight)
        self.background_topk_fraction = float(background_topk_fraction)
        self.background_margin = int(background_margin)
        self.detection_distillation_enabled = bool(
            detection_distillation_enabled
        )
        self.detection_feature_weight = float(detection_feature_weight)
        self.detection_class_weight = float(detection_class_weight)
        self.detection_box_weight = float(detection_box_weight)
        self.detection_novelty_weight = float(detection_novelty_weight)
        self.detection_temperature = float(detection_temperature)
        self.detection_foreground_topk_fraction = float(
            detection_foreground_topk_fraction
        )
        self.detection_relative_class_loss = bool(
            detection_relative_class_loss
        )
        self.detection_class_weights = (
            tuple(float(value) for value in detection_class_weights)
            if detection_class_weights is not None else None
        )
        self.ground_truth_class_weight = float(ground_truth_class_weight)
        self.ground_truth_target_logit = float(ground_truth_target_logit)
        self.ground_truth_normalization_logit = float(
            ground_truth_normalization_logit
        )
        self.ground_truth_topk_fraction = float(ground_truth_topk_fraction)
        self.positive_recall_weight = float(positive_recall_weight)
        self.positive_recall_topk_fraction = float(
            positive_recall_topk_fraction
        )
        self.positive_recall_minimum_logit = float(
            positive_recall_minimum_logit
        )
        self.positive_recall_maximum_logit_drop = float(
            positive_recall_maximum_logit_drop
        )
        self.error_aware_enabled = bool(error_aware_enabled)
        self.error_compression_fn_weight = float(
            error_compression_fn_weight
        )
        self.error_teacher_fn_weight = float(error_teacher_fn_weight)
        self.error_compression_fp_weight = float(
            error_compression_fp_weight
        )
        self.error_teacher_fp_weight = float(error_teacher_fp_weight)
        self.error_source_positive_threshold = float(
            error_source_positive_threshold
        )
        self.error_reconstructed_positive_threshold = float(
            error_reconstructed_positive_threshold
        )
        self.error_source_false_positive_threshold = float(
            error_source_false_positive_threshold
        )
        self.error_instance_topk_fraction = float(
            error_instance_topk_fraction
        )
        self.error_background_topk_fraction = float(
            error_background_topk_fraction
        )
        self.error_positive_minimum_logit = float(
            error_positive_minimum_logit
        )
        self.error_positive_maximum_logit_drop = float(
            error_positive_maximum_logit_drop
        )
        self.error_native_false_negative_target_logit = float(
            error_native_false_negative_target_logit
        )
        self.error_false_positive_margin = float(
            error_false_positive_margin
        )
        self.error_false_positive_target_logit = float(
            error_false_positive_target_logit
        )
        self.normalize_task_components = bool(normalize_task_components)
        self.separate_background_constraint = bool(
            separate_background_constraint
        )
        if self.background_margin < 0 or self.background_fp_weight < 0 or self.foreground_response_weight < 0:
            raise ValueError("Task loss weights and background margin must be nonnegative")
        if not 0 < self.background_topk_fraction <= 1:
            raise ValueError("Invalid background top-k fraction")
        if not 0 < self.detection_foreground_topk_fraction <= 1:
            raise ValueError("Invalid foreground top-k fraction")
        if self.ground_truth_class_weight < 0:
            raise ValueError("ground-truth class weight must be non-negative")
        if not 0 < self.ground_truth_topk_fraction <= 1:
            raise ValueError("invalid ground-truth top-k fraction")
        if self.positive_recall_weight < 0:
            raise ValueError("positive recall weight must be non-negative")
        if not 0 < self.positive_recall_topk_fraction <= 1:
            raise ValueError("invalid positive recall top-k fraction")
        if self.positive_recall_maximum_logit_drop < 0:
            raise ValueError("positive recall logit drop must be non-negative")
        error_weights = (
            self.error_compression_fn_weight,
            self.error_teacher_fn_weight,
            self.error_compression_fp_weight,
            self.error_teacher_fp_weight,
        )
        if min(error_weights) < 0 or not all(
            math.isfinite(value) for value in error_weights
        ):
            raise ValueError(
                "error-aware task weights must be finite and non-negative"
            )
        for name, value in (
            ("source positive", self.error_source_positive_threshold),
            (
                "reconstructed positive",
                self.error_reconstructed_positive_threshold,
            ),
            (
                "source false-positive",
                self.error_source_false_positive_threshold,
            ),
        ):
            if not 0.0 < value < 1.0:
                raise ValueError(f"error-aware {name} threshold is invalid")
        if not 0.0 < self.error_instance_topk_fraction <= 1.0:
            raise ValueError("invalid error-aware instance top-k fraction")
        if not 0.0 < self.error_background_topk_fraction <= 1.0:
            raise ValueError("invalid error-aware background top-k fraction")
        if self.error_positive_maximum_logit_drop < 0:
            raise ValueError("error-aware positive logit drop must be non-negative")
        if self.error_false_positive_margin < 0:
            raise ValueError("error-aware false-positive margin must be non-negative")
        names = getattr(self.detector, "names", {})
        if isinstance(names, dict):
            self.class_names = tuple(names[index] for index in sorted(names))
        else:
            self.class_names = tuple(names)

        if expected_classes is not None:
            expected = tuple(str(name) for name in expected_classes)
            if self.class_names != expected:
                raise ValueError(
                    "VisDrone teacher class mismatch: "
                    f"expected {expected}, got {self.class_names}"
                )
        if (
            self.detection_class_weights is not None
            and len(self.detection_class_weights) != len(self.class_names)
        ):
            raise ValueError(
                "detection class weights must match the teacher class count"
            )

        self.detector.eval()
        for parameter in self.detector.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> "UltralyticsFeatureTeacher":
        # A teacher must keep BatchNorm and other stateful layers frozen.
        super().train(False)
        self.detector.eval()
        return self

    def _prepare_input(self, images: torch.Tensor, fill: float = 0.5) -> torch.Tensor:
        if self.input_size is None:
            return images
        target = self.input_size
        height, width = images.shape[-2:]
        if (height, width) == (target, target):
            return images
        scale = min(target / float(height), target / float(width))
        resized_h = max(1, int(round(height * scale)))
        resized_w = max(1, int(round(width * scale)))
        resized = F.interpolate(
            images,
            size=(resized_h, resized_w),
            mode="bilinear",
            align_corners=False,
        )
        pad_h = target - resized_h
        pad_w = target - resized_w
        return F.pad(
            resized,
            (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2),
            value=float(fill),
        )

    def _prepare_instance_targets(
        self,
        instances: torch.Tensor,
        original_size: tuple[int, int],
        prepared_size: tuple[int, int],
    ) -> torch.Tensor:
        """Map normalized source-image boxes through teacher letterboxing."""
        if instances.ndim != 3 or instances.shape[-1] != 5:
            raise ValueError(
                "instance targets must have shape [B,max_instances,5]"
            )
        original_h, original_w = original_size
        prepared_h, prepared_w = prepared_size
        if (original_h, original_w) == (prepared_h, prepared_w):
            return instances.detach().float()
        scale = min(
            prepared_h / float(original_h),
            prepared_w / float(original_w),
        )
        resized_h = max(1, int(round(original_h * scale)))
        resized_w = max(1, int(round(original_w * scale)))
        top = (prepared_h - resized_h) // 2
        left = (prepared_w - resized_w) // 2
        result = instances.detach().float().clone()
        valid = result[:, :, 0] >= 0
        if valid.any():
            result_x1 = (
                result[:, :, 1] * float(original_w) * scale + left
            ) / float(prepared_w)
            result_y1 = (
                result[:, :, 2] * float(original_h) * scale + top
            ) / float(prepared_h)
            result_x2 = (
                result[:, :, 3] * float(original_w) * scale + left
            ) / float(prepared_w)
            result_y2 = (
                result[:, :, 4] * float(original_h) * scale + top
            ) / float(prepared_h)
            result[:, :, 1] = torch.where(valid, result_x1, result[:, :, 1])
            result[:, :, 2] = torch.where(valid, result_y1, result[:, :, 2])
            result[:, :, 3] = torch.where(valid, result_x2, result[:, :, 3])
            result[:, :, 4] = torch.where(valid, result_y2, result[:, :, 4])
        return result

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        images = self._prepare_input(images)
        return extract_detector_features(self.detector(images))

    @torch.no_grad()
    def reference(self, images: torch.Tensor) -> TeacherReference:
        """Run the original image once for feature loss and sparse supervision."""
        prepared = self._prepare_input(images)
        output = self.detector(prepared)
        return TeacherReference(
            features=extract_detector_features(output),
            scores=extract_detector_scores(output),
            boxes=extract_detector_boxes(output),
            original_size=tuple(int(value) for value in images.shape[-2:]),
            prepared_size=tuple(int(value) for value in prepared.shape[-2:]),
        )

    def _restore_letterbox_map(
        self,
        response: torch.Tensor,
        original_size: tuple[int, int],
        output_size: tuple[int, int],
        clamp: bool = True,
    ) -> torch.Tensor:
        original_h, original_w = original_size
        prepared_h, prepared_w = response.shape[-2:]
        scale = min(
            prepared_h / float(original_h), prepared_w / float(original_w)
        )
        resized_h = max(1, int(round(original_h * scale)))
        resized_w = max(1, int(round(original_w * scale)))
        top = (prepared_h - resized_h) // 2
        left = (prepared_w - resized_w) // 2
        response = response[:, :, top:top + resized_h, left:left + resized_w]
        restored = F.interpolate(
            response, size=output_size, mode="bilinear", align_corners=False
        )
        return restored.clamp(0.0, 1.0) if clamp else restored

    def compact_feature_target(
        self,
        reference: TeacherReference,
        output_size: tuple[int, int],
        output_channels: int,
        reviewed_foreground: torch.Tensor | None = None,
        context_cells: int = 1,
        projection_seed: int = 1729,
        target_gain: float = 2.0,
        target_mode: str = "mixed",
    ) -> torch.Tensor:
        """Build a narrow P3/P4/P5 target for the transmitted semantic stream."""
        target = compact_multiscale_feature_target(
            reference.features,
            reference.prepared_size,
            output_channels,
            self.level_weights,
            projection_seed=projection_seed,
            target_gain=target_gain,
            target_mode=target_mode,
        )
        target = self._restore_letterbox_map(
            target,
            reference.original_size,
            output_size,
            clamp=False,
        )
        if reviewed_foreground is not None:
            mask = _resize_presence_mask(
                reviewed_foreground, output_size
            ).clamp(0.0, 1.0)
            radius = max(0, int(context_cells))
            if radius:
                mask = F.max_pool2d(
                    mask,
                    kernel_size=2 * radius + 1,
                    stride=1,
                    padding=radius,
                )
            target = target * mask
        return target.detach()

    def pyramid_feature_targets(
        self,
        reference: TeacherReference,
        output_sizes: Sequence[tuple[int, int]],
        output_channels: Sequence[int],
        reviewed_foreground: torch.Tensor | None = None,
        context_cells: int = 1,
        projection_seed: int = 1729,
        target_gain: float = 2.0,
    ) -> tuple[torch.Tensor, ...]:
        """Project P3/P4/P5 independently at their decoder-native scales."""
        if not (
            len(reference.features)
            == len(output_sizes)
            == len(output_channels)
        ):
            raise ValueError(
                "teacher features, output sizes, and channel groups must match"
            )
        targets = []
        radius = max(0, int(context_cells))
        for level_index, (feature, size, channels) in enumerate(
            zip(reference.features, output_sizes, output_channels)
        ):
            target = compact_multiscale_feature_target(
                (feature,),
                reference.prepared_size,
                int(channels),
                (1.0,),
                projection_seed=(
                    int(projection_seed) + 104729 * level_index
                ),
                target_gain=target_gain,
                target_mode="mixed",
            )
            target = self._restore_letterbox_map(
                target,
                reference.original_size,
                tuple(int(value) for value in size),
                clamp=False,
            )
            if reviewed_foreground is not None:
                mask = _resize_presence_mask(
                    reviewed_foreground,
                    tuple(int(value) for value in target.shape[-2:]),
                ).clamp(0.0, 1.0)
                if radius:
                    mask = F.max_pool2d(
                        mask,
                        kernel_size=2 * radius + 1,
                        stride=1,
                        padding=radius,
                    )
                target = target * mask
            targets.append(target.detach())
        return tuple(targets)

    def importance_from_reference(
        self,
        reference: TeacherReference,
        output_size: tuple[int, int],
    ) -> torch.Tensor:
        prepared_response = multiscale_detection_response(
            reference.scores,
            reference.features,
            reference.prepared_size,
            self.level_weights,
        )
        return self._restore_letterbox_map(
            prepared_response, reference.original_size, output_size
        )

    def task_gradient_importance(
        self,
        images: torch.Tensor,
        reviewed_foreground: torch.Tensor,
        output_size: tuple[int, int],
        activity_weight: float = 0.5,
    ) -> torch.Tensor:
        """Compute an offline GT-conditioned task-utility map."""
        self.eval()
        prepared = self._prepare_input(images.detach().float())
        prepared.requires_grad_(True)
        prepared_foreground = self._prepare_input(
            reviewed_foreground.detach().float(), fill=0.0
        )
        output = self.detector(prepared)
        importance = detection_gradient_importance(
            output,
            prepared,
            prepared_foreground,
            activity_weight=activity_weight,
            foreground_topk_fraction=(
                self.detection_foreground_topk_fraction
            ),
        )
        return self._restore_letterbox_map(
            importance,
            tuple(int(value) for value in images.shape[-2:]),
            output_size,
        )

    def consistency_from_reference(
        self,
        reference: TeacherReference,
        reconstructed: torch.Tensor,
        spatial_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        prepared_mask = (
            self._prepare_input(spatial_mask, fill=0.0)
            if spatial_mask is not None else None
        )
        reconstructed_features = self(reconstructed)
        return multiscale_feature_consistency(
            reference.features,
            reconstructed_features,
            self.level_weights,
            spatial_mask=prepared_mask,
            roi_weight=self.roi_weight,
            activation_weight=self.activation_weight,
            magnitude_weight=self.magnitude_weight,
        )

    def consistency_loss(
        self,
        original: torch.Tensor,
        reconstructed: torch.Tensor,
        spatial_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.eval()
        reference = self.reference(original)
        return self.consistency_from_reference(
            reference, reconstructed, spatial_mask=spatial_mask
        )

    def reviewed_consistency_from_reference(
        self,
        reference,
        reconstructed,
        reviewed_foreground,
        spatial_mask=None,
        reviewed_classes=None,
        reviewed_instances=None,
    ):
        """One reconstructed-image teacher pass for features and FP suppression.

        reviewed_foreground must cover ALL annotated objects, not sparse hot
        cells. Its complement is used only on exhaustively reviewed images.
        """
        mask = reviewed_foreground.detach().float().clamp(0, 1)
        radius = self.background_margin
        expanded = F.max_pool2d(mask, 2 * radius + 1, stride=1, padding=radius)
        prepared_fg = self._prepare_input(mask, fill=0.)
        prepared_bg = self._prepare_input(1 - expanded, fill=0.)
        output = self.detector(self._prepare_input(reconstructed))
        features = extract_detector_features(output)
        scores = extract_detector_scores(output)
        boxes = extract_detector_boxes(output)
        error_response: dict[str, torch.Tensor] = {}
        if self.error_aware_enabled:
            if reviewed_instances is None:
                raise ValueError(
                    "error-aware detection supervision requires reviewed "
                    "instance targets; regenerate task patches in V2 format"
                )
            prepared_instances = self._prepare_instance_targets(
                reviewed_instances,
                reference.original_size,
                reference.prepared_size,
            )
            error_response = detection_error_aware_supervision(
                reference.scores,
                scores,
                features,
                prepared_instances,
                prepared_bg,
                source_positive_threshold=(
                    self.error_source_positive_threshold
                ),
                reconstructed_positive_threshold=(
                    self.error_reconstructed_positive_threshold
                ),
                source_false_positive_threshold=(
                    self.error_source_false_positive_threshold
                ),
                instance_topk_fraction=self.error_instance_topk_fraction,
                background_topk_fraction=(
                    self.error_background_topk_fraction
                ),
                positive_minimum_logit=self.error_positive_minimum_logit,
                positive_maximum_logit_drop=(
                    self.error_positive_maximum_logit_drop
                ),
                native_false_negative_target_logit=(
                    self.error_native_false_negative_target_logit
                ),
                false_positive_margin=self.error_false_positive_margin,
                false_positive_target_logit=(
                    self.error_false_positive_target_logit
                ),
                class_weights=self.detection_class_weights,
            )
        ground_truth_class_loss = scores.sum() * 0.0
        ground_truth_identity_floor = scores.sum() * 0.0
        positive_recall_loss = scores.sum() * 0.0
        prepared_classes = None
        if reviewed_classes is not None and self.ground_truth_class_weight > 0:
            prepared_classes = self._prepare_input(
                reviewed_classes.detach().float(), fill=0.0
            )
            ground_truth_class_loss = detection_ground_truth_class_loss(
                scores,
                features,
                prepared_classes,
                topk_fraction=self.ground_truth_topk_fraction,
                target_logit=self.ground_truth_target_logit,
                normalization_logit=self.ground_truth_normalization_logit,
                class_weights=self.detection_class_weights,
            )
            ground_truth_identity_floor = detection_ground_truth_class_loss(
                reference.scores,
                reference.features,
                prepared_classes,
                topk_fraction=self.ground_truth_topk_fraction,
                target_logit=self.ground_truth_target_logit,
                normalization_logit=self.ground_truth_normalization_logit,
                class_weights=self.detection_class_weights,
            ).detach()
        if reviewed_classes is not None and self.positive_recall_weight > 0:
            if prepared_classes is None:
                prepared_classes = self._prepare_input(
                    reviewed_classes.detach().float(), fill=0.0
                )
            positive_recall_loss = detection_positive_recall_loss(
                reference.scores,
                scores,
                features,
                prepared_classes,
                topk_fraction=self.positive_recall_topk_fraction,
                minimum_logit=self.positive_recall_minimum_logit,
                maximum_logit_drop=self.positive_recall_maximum_logit_drop,
                class_weights=self.detection_class_weights,
            )
        feature_loss = multiscale_feature_consistency(reference.features, features,
            self.level_weights, spatial_mask=self._prepare_input(spatial_mask, fill=0.) if spatial_mask is not None else None,
            roi_weight=self.roi_weight, activation_weight=self.activation_weight,
            magnitude_weight=self.magnitude_weight)
        if self.detection_distillation_enabled:
            response = detection_response_distillation(
                reference.scores,
                scores,
                reference.boxes,
                boxes,
                features,
                prepared_fg,
                prepared_bg,
                topk_fraction=self.background_topk_fraction,
                foreground_topk_fraction=(
                    self.detection_foreground_topk_fraction
                ),
                temperature=self.detection_temperature,
                relative_class_loss=self.detection_relative_class_loss,
                class_weights=self.detection_class_weights,
                return_per_sample=True,
            )
            weighted_components = (
                (self.detection_feature_weight, feature_loss),
                (
                    self.detection_class_weight,
                    response["detection_class_loss"],
                ),
                (self.detection_box_weight, response["detection_box_loss"]),
                (
                    self.detection_novelty_weight,
                    response["background_novelty_loss"],
                ),
                (
                    self.ground_truth_class_weight
                    if reviewed_classes is not None else 0.0,
                    ground_truth_class_loss,
                ),
                (
                    self.positive_recall_weight
                    if reviewed_classes is not None else 0.0,
                    positive_recall_loss,
                ),
                (
                    self.error_compression_fn_weight
                    if self.error_aware_enabled else 0.0,
                    error_response.get(
                        "compression_fn_loss", scores.sum() * 0.0
                    ),
                ),
                (
                    self.error_teacher_fn_weight
                    if self.error_aware_enabled else 0.0,
                    error_response.get(
                        "teacher_fn_recovery_loss", scores.sum() * 0.0
                    ),
                ),
                (
                    self.error_compression_fp_weight
                    if self.error_aware_enabled else 0.0,
                    error_response.get(
                        "compression_fp_loss", scores.sum() * 0.0
                    ),
                ),
                (
                    self.error_teacher_fp_weight
                    if self.error_aware_enabled else 0.0,
                    error_response.get(
                        "teacher_fp_suppression_loss", scores.sum() * 0.0
                    ),
                ),
            )
            task_normalization_divisor = (
                sum(weight for weight, _ in weighted_components if weight > 0)
                if self.normalize_task_components else 1.0
            )
            task_normalization_divisor = max(
                float(task_normalization_divisor), 1e-8
            )
            consistency_loss = sum(
                float(weight) * component
                for weight, component in weighted_components
            ) / task_normalization_divisor
            task_identity_floor = (
                self.ground_truth_class_weight
                * ground_truth_identity_floor
                / task_normalization_divisor
                if reviewed_classes is not None else scores.sum() * 0.0
            )
            task_excess_loss = (
                consistency_loss - task_identity_floor
            ).clamp_min(0.0)
            background_penalty = (
                self.background_fp_weight * response["background_fp_loss"]
            )
            loss = (
                consistency_loss
                if self.separate_background_constraint
                else consistency_loss + background_penalty
            )
            statistics = {
                "task_feature_component": feature_loss.detach(),
                **{key: value.detach() for key, value in response.items()},
                "task_constraint_loss": consistency_loss.detach(),
                "task_identity_floor": task_identity_floor.detach(),
                "task_excess_loss": task_excess_loss.detach(),
                "ground_truth_class_loss": ground_truth_class_loss.detach(),
                "positive_recall_loss": positive_recall_loss.detach(),
                "task_normalization_divisor": scores.new_tensor(
                    task_normalization_divisor
                ),
                # Optimization-only copies keep gradients while the public
                # validation metrics above retain their existing definition.
                "_detection_class_penalty": response[
                    "detection_class_loss"
                ],
                "_background_novelty_penalty": response[
                    "background_novelty_loss"
                ],
                "_background_fp_penalty": (
                    background_penalty
                    if self.separate_background_constraint
                    else background_penalty.new_zeros(())
                ),
                "_task_identity_floor": task_identity_floor.detach(),
                "foreground_response_loss": (
                    response["detection_class_loss"]
                    + response["detection_box_loss"]
                ).detach(),
            }
            if error_response:
                statistics.update({
                    key: value.detach()
                    for key, value in error_response.items()
                    if key != "error_aware_per_sample"
                })
                statistics["error_aware_per_sample"] = error_response[
                    "error_aware_per_sample"
                ].detach()
            return loss, statistics
        negative, positive = detection_region_losses(
            reference.scores,
            scores,
            features,
            prepared_fg,
            prepared_bg,
            self.background_topk_fraction,
        )
        loss = (
            feature_loss
            + self.background_fp_weight * negative
            + self.foreground_response_weight * positive
        )
        if error_response:
            loss = (
                loss
                + self.error_compression_fn_weight
                * error_response["compression_fn_loss"]
                + self.error_teacher_fn_weight
                * error_response["teacher_fn_recovery_loss"]
                + self.error_compression_fp_weight
                * error_response["compression_fp_loss"]
                + self.error_teacher_fp_weight
                * error_response["teacher_fp_suppression_loss"]
            )
        statistics = {
            "background_fp_loss": negative.detach(),
            "foreground_response_loss": positive.detach(),
        }
        if error_response:
            statistics.update({
                key: value.detach()
                for key, value in error_response.items()
            })
        return loss, statistics
