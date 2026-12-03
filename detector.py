import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import utils
from pointcept.models.builder import build_model

# box head output: center offset (3), log size (3), heading as (sin, cos) (2)
BOX_OUTPUT_DIM = 8

def make_mlp(in_dim, hidden_dim, out_dim):
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, out_dim),
    )

class PointTransformerDetector(nn.Module):
    def __init__(self, model_config, num_classes):
        super().__init__()
        backbone_config = dict(
            type=model_config["backbone_type"],
            in_channels=model_config["in_channels"],
            num_classes=model_config["feature_dim"],
        )
        self.backbone = build_model(backbone_config)
        self.class_head = make_mlp(model_config["feature_dim"], model_config["head_hidden_dim"], num_classes)
        self.box_head = make_mlp(model_config["feature_dim"], model_config["head_hidden_dim"], BOX_OUTPUT_DIM)

    def forward(self, batch):
        data_dict = dict(coord=batch["coord"], feat=batch["feat"], offset=batch["offset"])
        point_features = self.backbone(data_dict)
        return dict(
            class_logits=self.class_head(point_features),  # (total_points, num_classes)
            box_pred=self.box_head(point_features),  # (total_points, 8)
        )

def compute_loss(outputs, batch, loss_config):
    # cross entropy loss on every point
    class_logits = outputs["class_logits"]
    box_pred = outputs["box_pred"]
    segment = batch["segment"]

    class_weights = torch.ones(class_logits.shape[1], device=class_logits.device)
    class_weights[0] = loss_config["background_weight"]
    class_loss = F.cross_entropy(class_logits, segment, weight=class_weights)

    foreground = segment > 0
    if foreground.any():
        pred = box_pred[foreground]
        target = batch["point_box"][foreground]
        target_heading = torch.stack([torch.sin(target[:, 6]), torch.cos(target[:, 6])], dim=1)

        center_loss = F.smooth_l1_loss(pred[:, 0:3], target[:, 0:3])
        size_loss = F.smooth_l1_loss(pred[:, 3:6], torch.log(target[:, 3:6]))
        heading_loss = F.smooth_l1_loss(pred[:, 6:8], target_heading)
        box_loss = center_loss + size_loss + heading_loss
    else:
        box_loss = box_pred.sum() * 0.0

    total_loss = class_loss + loss_config["box_loss_weight"] * box_loss
    loss_values = dict(total=total_loss.item(), class_loss=class_loss.item(), box_loss=box_loss.item())
    
    return total_loss, loss_values

def empty_detections():
    return dict(
        center=np.zeros((0, 3), dtype=np.float32),
        size=np.zeros((0, 3), dtype=np.float32),
        yaw=np.zeros(0, dtype=np.float32),
        label=np.zeros(0, dtype=np.int64),
        score=np.zeros(0, dtype=np.float32),
    )

def cluster_sample_votes(score, label, center, size, heading, decode_config):
    # 
    keep = score > decode_config["score_threshold"]
    score, label, center, size, heading = score[keep], label[keep], center[keep], size[keep], heading[keep]

    remaining = torch.ones(len(score), dtype=torch.bool, device=score.device)
    found_center, found_size, found_yaw, found_label, found_score = [], [], [], [], []

    while remaining.any() and len(found_score) < decode_config["max_detections"]:
        seed = score.masked_fill(~remaining, -1.0).argmax()
        distance_to_seed = torch.norm(center - center[seed], dim=1)
        members = remaining & (distance_to_seed < decode_config["cluster_radius"])
        remaining = remaining & ~members
        if members.sum() < decode_config["min_cluster_points"]:
            continue

        weight = score[members].unsqueeze(1)
        weight_sum = weight.sum()
        heading_sum = (heading[members] * weight).sum(dim=0)

        found_center.append((center[members] * weight).sum(dim=0) / weight_sum)
        found_size.append((size[members] * weight).sum(dim=0) / weight_sum)
        found_yaw.append(torch.atan2(heading_sum[0], heading_sum[1]))
        found_label.append(label[seed])
        found_score.append(score[seed])

    if len(found_score) == 0:
        return empty_detections()
    
    return dict(
        center=torch.stack(found_center).cpu().numpy(),
        size=torch.stack(found_size).cpu().numpy(),
        yaw=torch.stack(found_yaw).cpu().numpy(),
        label=torch.stack(found_label).cpu().numpy(),
        score=torch.stack(found_score).cpu().numpy(),
    )

def decode_detections(outputs, batch, decode_config):
    # converts the raw per-point outputs into probabilities, votes, sizes and headings for the whole batch, then cuts the batch into frames and clusters each frame
    class_probs = torch.softmax(outputs["class_logits"], dim=1)
    object_score = 1.0 - class_probs[:, 0]  # proablity of being an object
    object_label = class_probs[:, 1:].argmax(dim=1) + 1

    voted_center = batch["coord"] + outputs["box_pred"][:, 0:3]
    box_size = torch.exp(outputs["box_pred"][:, 3:6].clamp(max=4.0))
    heading = outputs["box_pred"][:, 6:8]

    detections = []
    start = 0

    for end in batch["offset"].tolist():
        detections.append(
            cluster_sample_votes(
                object_score[start:end],
                object_label[start:end],
                voted_center[start:end],
                box_size[start:end],
                heading[start:end],
                decode_config,
            )
        )
        start = end

    return detections