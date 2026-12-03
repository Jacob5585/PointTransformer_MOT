"""
Runs detection + tracking on every validation scene, prints tracking metrics and
saves everything needed for visualization.

Run:  python test.py --config configs --output_dir outputs --checkpoint outputs/best.pth
"""

import argparse
import pickle
import numpy as np
import torch
import os

import configs
from dataset import NuScenesDataset, collate_fn, move_batch_to_device
from detector import PointTransformerDetector, decode_detections
from tracking import Tracker, TrackingMetrics, boxes_to_global, transform_points

from models.point_transformer_mod import PointTransformerDet26

MAX_STORED_POINTS = 15000  # points kept per frame for the visualization (keeps the file small)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="outputs/best.pth")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--config", default="config_org", choices=["config_org", "config_mod"])
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    config = getattr(configs, args.config)

    assert torch.cuda.is_available(), "Point Transformer (pointops) needs a CUDA GPU"
    device = torch.device("cuda")

    val_set = NuScenesDataset(config["data"], config["data"]["val_split"], is_train=False)
    model = PointTransformerDetector(config["model"], num_classes=len(val_set.class_names)).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    metrics = TrackingMetrics(config["evaluation"]["match_distance"])
    random_state = np.random.RandomState(0)
    results = dict(class_names=val_set.class_names, scenes={})

    for scene_name in val_set.scene_names:
        tracker = Tracker(config["tracking"])  # new tracker (and new track ids) for every scene
        metrics.start_scene()
        frames = []

        for dataset_index in val_set.scene_indices[scene_name]:
            sample = val_set[dataset_index]
            batch = move_batch_to_device(collate_fn([sample]), device)

            with torch.no_grad():
                outputs = model(batch)
            detections = decode_detections(outputs, batch, config["decode"])[0]

            lidar_to_global = sample["lidar_to_global"]
            detections_global = boxes_to_global(detections, lidar_to_global)
            tracks = tracker.update(detections_global, sample["timestamp"])

            ground_truth = dict(
                center=sample["box_center"],
                size=sample["box_size"],
                yaw=sample["box_yaw"],
                label=sample["box_class"],
                track_id=sample["box_track_id"],
            )
            ground_truth_global = boxes_to_global(ground_truth, lidar_to_global)
            metrics.update(ground_truth_global, tracks)

            points_global = transform_points(sample["coord"], lidar_to_global)
            if len(points_global) > MAX_STORED_POINTS:
                keep = random_state.choice(len(points_global), MAX_STORED_POINTS, replace=False)
                points_global = points_global[keep]

            frames.append(
                dict(
                    sample_token=sample["sample_token"],
                    frame_index=sample["frame_index"],
                    ego_position=lidar_to_global[:3, 3],
                    points=points_global.astype(np.float32),
                    tracks=tracks,
                    ground_truth=ground_truth_global,
                )
            )

        results["scenes"][scene_name] = frames
        print(f"{scene_name}: {len(frames)} frames processed")

    print("\nTracking metrics on the validation split:")
    for name, value in metrics.summary().items():
        print(f"  {name}: {value:.4f}" if isinstance(value, float) else f"  {name}: {value}")
    
    with open(args.output_dir + "/metrics_summary.txt", "w", encoding="utf-8") as f:
        for name, value in metrics.summary().items():
            line = f"{name}: {value:.4f}" if isinstance(value, float) else f"{name}: {value}"
            f.write(line + "\n")

    with open(args.output_dir + "/tracking_results.pkl", "wb") as results_file:
        pickle.dump(results, results_file)
    
    print(f"\nsaved results to {args.output_dir}")


if __name__ == "__main__":
    main()
