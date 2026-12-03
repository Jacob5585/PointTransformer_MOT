"""
nuScenes dataset for 3D detection + tracking with Point Transformer.

DATASET CONTRACT
----------------
To add another dataset later, write a class with the same interface and the
detector / tracker / train / test / visualize files will work unchanged.

Attributes:
    class_names      list of str, index 0 must be "background"
    scene_names      list of str
    scene_indices    dict: scene name -> list of dataset indices in time order

__getitem__ returns a dict with:
    Per point (N points, all in the lidar frame):
        coord      float32 (N, 3)
        feat       float32 (N, in_channels)   network input
        segment    int64   (N,)               0 = background, 1.. = class index
        point_box  float32 (N, 7)             center offset (3), size (3), yaw (1) of the box the point lies in
    Per ground-truth box (M boxes, lidar frame):
        box_center float32 (M, 3)
        box_size   float32 (M, 3)             length, width, height
        box_yaw    float32 (M,)
        box_class  int64   (M,)               1.. = class index
        box_track_id int64 (M,)               same object keeps the same id across frames
    Per frame:
        lidar_to_global float64 (4, 4)
        timestamp  int (microseconds)
        scene_name str
        frame_index int
        sample_token str
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes
from nuscenes.eval.detection.utils import category_to_detection_name
from nuscenes.utils.geometry_utils import transform_matrix
from nuscenes.utils.splits import create_splits_scenes

DETECTION_CLASSES = [
    "car",
    "truck",
    "bus",
    "trailer",
    "construction_vehicle",
    "pedestrian",
    "motorcycle",
    "bicycle",
    "traffic_cone",
    "barrier",
]

# keys of a sample that are stacked along the point dimension when batching
POINT_KEYS = ["coord", "feat", "segment", "point_box"]


def grid_sample_indices(coord, grid_size, random_state):
    """Keeps one random point per voxel. Returns the indices of the kept points."""
    order = random_state.permutation(len(coord))
    voxel = np.floor(coord[order] / grid_size).astype(np.int64)
    voxel -= voxel.min(axis=0)
    voxel_dims = voxel.max(axis=0) + 1
    voxel_key = (voxel[:, 0] * voxel_dims[1] + voxel[:, 1]) * voxel_dims[2] + voxel[:, 2]
    _, first_in_voxel = np.unique(voxel_key, return_index=True)
    return order[first_in_voxel]


def assign_points_to_boxes(coord, box_center, box_size, box_yaw, box_class):
    """
    For every point, finds the ground-truth box it lies in (if any).
    Returns the class label per point and the regression target per point.
    """
    segment = np.zeros(len(coord), dtype=np.int64)
    point_box = np.zeros((len(coord), 7), dtype=np.float32)

    for box_index in range(len(box_center)):
        relative = coord - box_center[box_index]
        cos_yaw, sin_yaw = np.cos(box_yaw[box_index]), np.sin(box_yaw[box_index])
        # rotate points into the box frame (x axis = box heading)
        local_x = cos_yaw * relative[:, 0] + sin_yaw * relative[:, 1]
        local_y = -sin_yaw * relative[:, 0] + cos_yaw * relative[:, 1]
        local_z = relative[:, 2]

        length, width, height = box_size[box_index]
        inside = (
            (np.abs(local_x) <= length / 2)
            & (np.abs(local_y) <= width / 2)
            & (np.abs(local_z) <= height / 2)
        )

        segment[inside] = box_class[box_index]
        point_box[inside, 0:3] = box_center[box_index] - coord[inside]
        point_box[inside, 3:6] = box_size[box_index]
        point_box[inside, 6] = box_yaw[box_index]

    return segment, point_box


class NuScenesDataset(Dataset):
    def __init__(self, data_config, split, is_train):
        self.nusc = NuScenes(
            version=data_config["version"], dataroot=data_config["dataroot"], verbose=False
        )
        self.is_train = is_train
        self.grid_size = data_config["grid_size"]
        self.max_points = data_config["max_points"]
        self.min_lidar_points = data_config["min_lidar_points"]
        self.range_min = np.array(data_config["point_cloud_range"][:3], dtype=np.float32)
        self.range_max = np.array(data_config["point_cloud_range"][3:], dtype=np.float32)
        self.half_range = (self.range_max - self.range_min) / 2.0

        self.class_names = ["background"] + DETECTION_CLASSES
        self.class_to_index = {name: index for index, name in enumerate(self.class_names)}

        # one integer id per object instance, so tracks have stable ids across frames
        self.instance_to_track_id = {
            record["token"]: track_id for track_id, record in enumerate(self.nusc.instance)
        }

        # walk every scene of the split frame by frame, in time order
        scene_names_in_split = create_splits_scenes()[split]
        self.sample_infos = []
        self.scene_names = []
        self.scene_indices = {}
        for scene in self.nusc.scene:
            if scene["name"] not in scene_names_in_split:
                continue
            self.scene_names.append(scene["name"])
            self.scene_indices[scene["name"]] = []
            sample_token = scene["first_sample_token"]
            frame_index = 0
            while sample_token != "":
                self.scene_indices[scene["name"]].append(len(self.sample_infos))
                self.sample_infos.append(
                    dict(sample_token=sample_token, scene_name=scene["name"], frame_index=frame_index)
                )
                sample_token = self.nusc.get("sample", sample_token)["next"]
                frame_index += 1

    def __len__(self):
        return len(self.sample_infos)

    def load_points(self, lidar_token):
        lidar_path = self.nusc.get_sample_data_path(lidar_token)
        # file layout: x, y, z, intensity, ring_index (float32)
        raw_points = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 5)
        return raw_points[:, :3], raw_points[:, 3]

    def load_lidar_to_global(self, lidar_token):
        lidar_data = self.nusc.get("sample_data", lidar_token)
        sensor = self.nusc.get("calibrated_sensor", lidar_data["calibrated_sensor_token"])
        ego_pose = self.nusc.get("ego_pose", lidar_data["ego_pose_token"])
        lidar_to_ego = transform_matrix(sensor["translation"], Quaternion(sensor["rotation"]))
        ego_to_global = transform_matrix(ego_pose["translation"], Quaternion(ego_pose["rotation"]))
        return ego_to_global @ lidar_to_ego

    def load_boxes(self, lidar_token):
        """Ground-truth boxes in the lidar frame, kept only if they are a detection class."""
        _, boxes, _ = self.nusc.get_sample_data(lidar_token)

        centers, sizes, yaws, classes, track_ids = [], [], [], [], []
        for box in boxes:
            annotation = self.nusc.get("sample_annotation", box.token)
            class_name = category_to_detection_name(annotation["category_name"])
            if class_name is None:
                continue
            if annotation["num_lidar_pts"] < self.min_lidar_points:
                continue
            outside_range = np.any(box.center[:2] < self.range_min[:2]) or np.any(
                box.center[:2] > self.range_max[:2]
            )
            if outside_range:
                continue

            heading = box.rotation_matrix @ np.array([1.0, 0.0, 0.0])
            width, length, height = box.wlh
            centers.append(box.center)
            sizes.append([length, width, height])
            yaws.append(np.arctan2(heading[1], heading[0]))
            classes.append(self.class_to_index[class_name])
            track_ids.append(self.instance_to_track_id[annotation["instance_token"]])

        return (
            np.array(centers, dtype=np.float32).reshape(-1, 3),
            np.array(sizes, dtype=np.float32).reshape(-1, 3),
            np.array(yaws, dtype=np.float32),
            np.array(classes, dtype=np.int64),
            np.array(track_ids, dtype=np.int64),
        )

    def random_rotation(self, coord, box_center, box_yaw):
        """Rotates the whole scene (points and boxes) around the z axis."""
        angle = np.random.uniform(-np.pi, np.pi)
        cos_angle, sin_angle = np.cos(angle), np.sin(angle)
        rotation = np.array(
            [[cos_angle, -sin_angle, 0.0], [sin_angle, cos_angle, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        return coord @ rotation.T, box_center @ rotation.T, box_yaw + angle

    def __getitem__(self, index):
        info = self.sample_infos[index]
        sample = self.nusc.get("sample", info["sample_token"])
        lidar_token = sample["data"]["LIDAR_TOP"]

        coord, intensity = self.load_points(lidar_token)
        box_center, box_size, box_yaw, box_class, box_track_id = self.load_boxes(lidar_token)

        # crop to the range, then keep one point per voxel
        in_range = np.all((coord >= self.range_min) & (coord <= self.range_max), axis=1)
        coord, intensity = coord[in_range], intensity[in_range]

        random_state = np.random if self.is_train else np.random.RandomState(0)
        keep = grid_sample_indices(coord, self.grid_size, random_state)
        if len(keep) > self.max_points:
            keep = random_state.choice(keep, self.max_points, replace=False)
        coord, intensity = coord[keep], intensity[keep]

        if self.is_train:
            coord, box_center, box_yaw = self.random_rotation(coord, box_center, box_yaw)
            box_yaw = box_yaw.astype(np.float32)

        segment, point_box = assign_points_to_boxes(coord, box_center, box_size, box_yaw, box_class)

        # network input: normalized xyz and normalized intensity
        feat = np.concatenate([coord / self.half_range, intensity[:, None] / 255.0], axis=1)

        return dict(
            coord=coord.astype(np.float32),
            feat=feat.astype(np.float32),
            segment=segment,
            point_box=point_box,
            box_center=box_center,
            box_size=box_size,
            box_yaw=box_yaw,
            box_class=box_class,
            box_track_id=box_track_id,
            lidar_to_global=self.load_lidar_to_global(lidar_token),
            timestamp=sample["timestamp"],
            scene_name=info["scene_name"],
            frame_index=info["frame_index"],
            sample_token=info["sample_token"],
        )


def collate_fn(samples):
    """
    Point tensors are concatenated into one long (total_points, ...) tensor and
    `offset` marks where each sample ends (Pointcept convention).
    Everything else stays a list with one entry per sample.
    """
    batch = {}
    for key in POINT_KEYS:
        batch[key] = torch.cat([torch.from_numpy(sample[key]) for sample in samples], dim=0)

    points_per_sample = [len(sample["coord"]) for sample in samples]
    batch["offset"] = torch.tensor(np.cumsum(points_per_sample), dtype=torch.int32)

    for key in samples[0]:
        if key not in POINT_KEYS:
            batch[key] = [sample[key] for sample in samples]
    return batch


def move_batch_to_device(batch, device):
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
    return moved
