"""
The tracker's job is to decide which box in frame t+1 is the same object as which box in frame t, and to give each object a persistent id.
This tracking-by-detection design means the tracker never sees points. It only sees boxes
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

LARGE_COST = 1e6

def transform_points(points, transform):
    # Applies a 4x4 transform to (K, 3) points
    return points @ transform[:3, :3].T + transform[:3, 3]

def boxes_to_global(boxes, lidar_to_global):
    global_boxes = dict(boxes)
    global_boxes["center"] = transform_points(boxes["center"], lidar_to_global)
    ego_yaw = np.arctan2(lidar_to_global[1, 0], lidar_to_global[0, 0])
    global_boxes["yaw"] = boxes["yaw"] + ego_yaw

    return global_boxes

def stack_tracks(tracks):
    if len(tracks) == 0:
        return dict(
            track_id=np.zeros(0, dtype=np.int64),
            center=np.zeros((0, 3)),
            size=np.zeros((0, 3)),
            yaw=np.zeros(0),
            label=np.zeros(0, dtype=np.int64),
            score=np.zeros(0),
        )
    
    return dict(
        track_id=np.array([track.track_id for track in tracks], dtype=np.int64),
        center=np.stack([track.center for track in tracks]),
        size=np.stack([track.size for track in tracks]),
        yaw=np.array([track.yaw for track in tracks]),
        label=np.array([track.label for track in tracks], dtype=np.int64),
        score=np.array([track.score for track in tracks]),
    )

class Track:
    def __init__(self, track_id, detections, detection_index, time_seconds):
        # object being tracked
        self.track_id = track_id
        self.center = detections["center"][detection_index].copy()
        self.size = detections["size"][detection_index].copy()
        self.yaw = float(detections["yaw"][detection_index])
        self.label = int(detections["label"][detection_index])
        self.score = float(detections["score"][detection_index])
        self.velocity = np.zeros(2)  # meters / second in x, y
        self.last_update_time = time_seconds
        self.hits = 1
        self.frames_since_update = 0

    def predict_center(self, time_seconds):
        # where the track is assume constant velcocity since the last match
        predicted = self.center.copy()
        predicted[:2] += self.velocity * (time_seconds - self.last_update_time)

        return predicted

    def update(self, detections, detection_index, time_seconds, velocity_momentum):
        new_center = detections["center"][detection_index]
        elapsed = time_seconds - self.last_update_time

        if elapsed > 0:
            measured_velocity = (new_center[:2] - self.center[:2]) / elapsed
            self.velocity = velocity_momentum * self.velocity + (1 - velocity_momentum) * measured_velocity

        self.center = new_center.copy()
        self.size = detections["size"][detection_index].copy()
        self.yaw = float(detections["yaw"][detection_index])
        self.label = int(detections["label"][detection_index])
        self.score = float(detections["score"][detection_index])
        self.last_update_time = time_seconds
        self.hits += 1
        self.frames_since_update = 0

class Tracker:
    # predict each track forward with its velocity
    # match tracks to detections (Hungarian algorithm on center distance, same class only)
    # update matched tracks, age unmatched ones, start new tracks from unmatched detections
    def __init__(self, tracking_config):
        self.max_match_distance = tracking_config["max_match_distance"]
        self.max_age = tracking_config["max_age"]
        self.min_hits = tracking_config["min_hits"]
        self.velocity_momentum = tracking_config["velocity_momentum"]
        self.tracks = []
        self.next_track_id = 0

    def associate(self, detections, time_seconds):
        # deciding which detection belongs to which track
        # Returns three things, in this order: the matched pairs as (track position, detection position),
        # the tracks that found no detection, and the detections that found no track
        num_tracks = len(self.tracks)
        num_detections = len(detections["center"])
        
        if num_tracks == 0 or num_detections == 0:
            return [], list(range(num_tracks)), list(range(num_detections))

        cost = np.zeros((num_tracks, num_detections))

        for track_index, track in enumerate(self.tracks):
            predicted = track.predict_center(time_seconds)
            cost[track_index] = np.linalg.norm(detections["center"][:, :2] - predicted[:2], axis=1)
            cost[track_index, detections["label"] != track.label] = LARGE_COST

        rows, cols = linear_sum_assignment(cost)
        matches = []
        for track_index, detection_index in zip(rows, cols):
            if cost[track_index, detection_index] <= self.max_match_distance:
                matches.append((track_index, detection_index))

        matched_tracks = [track_index for track_index, _ in matches]
        matched_detections = [detection_index for _, detection_index in matches]
        unmatched_tracks = [index for index in range(num_tracks) if index not in matched_tracks]
        unmatched_detections = [index for index in range(num_detections) if index not in matched_detections]

        return matches, unmatched_tracks, unmatched_detections

    def update(self, detections, timestamp_microseconds):
        time_seconds = timestamp_microseconds * 1e-6
        matches, unmatched_tracks, unmatched_detections = self.associate(detections, time_seconds)

        for track_index, detection_index in matches:
            self.tracks[track_index].update(detections, detection_index, time_seconds, self.velocity_momentum)

        for track_index in unmatched_tracks:
            self.tracks[track_index].frames_since_update += 1

        for detection_index in unmatched_detections:
            self.tracks.append(Track(self.next_track_id, detections, detection_index, time_seconds))
            self.next_track_id += 1

        self.tracks = [track for track in self.tracks if track.frames_since_update <= self.max_age]

        reported = [track for track in self.tracks if track.frames_since_update == 0 and track.hits >= self.min_hits]
        return stack_tracks(reported)

class TrackingMetrics:
    """
    CLEAR-MOT numbers. Every frame, ground-truth boxes are matched to
    reported tracks (same class, center distance below `match_distance`):
      FN    ground-truth boxes nobody matched
      FP    reported tracks matching no ground truth
      IDSW  a ground-truth object matched to a different track id than last time
      MOTA  1 - (FN + FP + IDSW) / number of ground-truth boxes
      MOTP  mean center distance of matches (meters)
    """
    def __init__(self, match_distance):
        self.match_distance = match_distance
        self.num_gt = 0
        self.num_matches = 0
        self.false_negatives = 0
        self.false_positives = 0
        self.id_switches = 0
        self.total_match_distance = 0.0
        self.last_track_for_gt = {}

    def start_scene(self):
        self.last_track_for_gt = {}

    def update(self, gt_boxes, tracks):
        num_gt = len(gt_boxes["center"])
        num_tracks = len(tracks["center"])
        num_matched = 0

        if num_gt > 0 and num_tracks > 9:
            cost = np.linalg.norm(gt_boxes["center"][:, None, :2] - tracks["center"][None, :, :2], axis=2)
            cost[gt_boxes["label"][:, None] != tracks["label"][None, :]] = LARGE_COST
            rows, cols = linear_sum_assignment(cost)

            for gt_index, track_index in zip(rows, cols):
                if cost[gt_index, track_index] > self.match_distance:
                    continue
                num_matched += 1
                self.total_match_distance += cost[gt_index, track_index]

                gt_id = int(gt_boxes["track_id"][gt_index])
                track_id = int(tracks["track_id"][track_index])
                previous_track_id = self.last_track_for_gt.get(gt_id)
                if previous_track_id is not None and previous_track_id != track_id:
                    self.id_switches += 1
                self.last_track_for_gt[gt_id] = track_id

        self.num_gt += num_gt
        self.num_matches += num_matched
        self.false_negatives += num_gt - num_matched
        self.false_positives += num_tracks - num_matched

    def summary(self):
        mota = 1.0 - (self.false_negatives + self.false_positives + self.id_switches) / max(self.num_gt, 1)
        motp = self.total_match_distance / max(self.num_matches, 1)
        return dict(
            MOTA=mota,
            MOTP_meters=motp,
            ground_truth_boxes=self.num_gt,
            matches=self.num_matches,
            false_negatives=self.false_negatives,
            false_positives=self.false_positives,
            id_switches=self.id_switches,
        )