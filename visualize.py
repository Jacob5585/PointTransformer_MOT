"""
Renders a bird's-eye-view animation of the tracking results saved by test.py.

  gray points        lidar points
  white dashed boxes ground truth
  colored boxes      tracked objects, labeled "<class> <track id>", with a short trail

The same track id always has the same color, so id switches show up as color changes.

Run:  python visualize.py --results outputs
      .gif and .mp4 outputs are supported, mp4 needs ffmpeg)
"""

import argparse
import pickle
import numpy as np
import matplotlib
import os

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation

def draw_box(axis, center, size, yaw, color, linestyle, linewidth):
    """Draws a box outline seen from above, plus a line from the center to the front."""
    half_length, half_width = size[0] / 2, size[1] / 2
    corners = np.array(
        [[half_length, half_width], [half_length, -half_width], [-half_length, -half_width], [-half_length, half_width]]
    )
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    corners = corners @ rotation.T + center[:2]
    closed_outline = np.vstack([corners, corners[:1]])
    axis.plot(closed_outline[:, 0], closed_outline[:, 1], color=color, linestyle=linestyle, linewidth=linewidth)

    front = np.array([half_length, 0.0]) @ rotation.T + center[:2]
    axis.plot([center[0], front[0]], [center[1], front[1]], color=color, linestyle=linestyle, linewidth=linewidth)

def build_track_history(frames):
    """track id -> list of (frame number, x, y) over the whole scene."""
    history = {}
    for frame_number, frame in enumerate(frames):
        for track_id, center in zip(frame["tracks"]["track_id"], frame["tracks"]["center"]):
            history.setdefault(int(track_id), []).append((frame_number, center[0], center[1]))
    return history

class TrackingVideo:
    def __init__(self, scene_name, frames, class_names, view_radius, trail_length):
        self.scene_name = scene_name
        self.frames = frames
        self.class_names = class_names
        self.view_radius = view_radius
        self.trail_length = trail_length
        self.track_history = build_track_history(frames)
        self.figure, self.axis = plt.subplots(figsize=(8, 8))

    def draw_frame(self, frame_number):
        frame = self.frames[frame_number]
        axis = self.axis
        axis.clear()
        axis.set_facecolor("black")

        points = frame["points"]
        axis.scatter(points[:, 0], points[:, 1], s=0.3, color="0.5")

        ground_truth = frame["ground_truth"]
        for index in range(len(ground_truth["center"])):
            draw_box(
                axis, ground_truth["center"][index], ground_truth["size"][index], ground_truth["yaw"][index],
                color="white", linestyle="--", linewidth=0.8,
            )

        tracks = frame["tracks"]
        for index in range(len(tracks["center"])):
            track_id = int(tracks["track_id"][index])
            color = plt.cm.tab20(track_id % 20)
            center = tracks["center"][index]
            draw_box(axis, center, tracks["size"][index], tracks["yaw"][index], color=color, linestyle="-", linewidth=1.5)

            class_name = self.class_names[int(tracks["label"][index])]
            axis.text(center[0], center[1], f"{class_name} {track_id}", color=color, fontsize=7)

            trail = [
                (x, y) for number, x, y in self.track_history[track_id] if number <= frame_number
            ][-self.trail_length:]
            trail = np.array(trail)
            axis.plot(trail[:, 0], trail[:, 1], color=color, linewidth=1.0, alpha=0.7)

        ego_x, ego_y = frame["ego_position"][0], frame["ego_position"][1]
        axis.plot(ego_x, ego_y, marker="^", color="cyan", markersize=8)
        axis.set_xlim(ego_x - self.view_radius, ego_x + self.view_radius)
        axis.set_ylim(ego_y - self.view_radius, ego_y + self.view_radius)
        axis.set_aspect("equal")
        axis.set_title(f"{self.scene_name}  frame {frame['frame_index']}  (white dashed = ground truth)")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--fps", type=int, default=4)
    parser.add_argument("--view_radius", type=float, default=50.0)
    parser.add_argument("--trail_length", type=int, default=10)
    args = parser.parse_args()

    results_path = os.path.join(args.output_dir, "tracking_results.pkl")
    with open(results_path, "rb") as results_file:
        results = pickle.load(results_file)

    for scene_name in results["scenes"].keys():
        print(f"Processing scene: {scene_name}")

        output_path = f"{args.output_dir}/tracking_{scene_name}.gif"

        video = TrackingVideo(
            scene_name,
            results["scenes"][scene_name],
            results["class_names"],
            args.view_radius,
            args.trail_length
        )

        frame_animation = animation.FuncAnimation(
            video.figure,
            video.draw_frame,
            frames=len(video.frames),
            interval=1000 // args.fps
        )

        frame_animation.save(output_path, writer="pillow", fps=args.fps)
        print(f"Saved {output_path}")

if __name__ == "__main__":
    main()
