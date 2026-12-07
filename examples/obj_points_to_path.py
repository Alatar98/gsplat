
from pathlib import Path

import numpy as np
import json
import sys

import gsplat.geometry.functional.quaternion as quat

import torch

#get output obj pats from viewer. get number camera positions. extrapolate path with that many points from base path.
#
"""
   "header": {
        "name": "object_0",
        "ply_file": "/tmp/tmp15sqme9h.ply",
        "origin": [
            0.01564720846900557,
            0.591904053858955,
            0.3609776757186657
        ],
        "xyzw_origin": [
            -0.5826188184876501,
            0.6925406341203477,
            0.013044256243169298,
            0.4251736466613425
        ]
    },
    "path": [
        {
            "position": [
                -0.6871157954596443,
                0.820180309947733,
                0.8563006081438028
            ],
            "xyzw": [
                -0.05789212986567563,
                -0.2875583904081431,
                -0.21177683623370674,
                0.932260288245904
            ],
            "scale": 0.3
        },
        {
            "position": [
                0.056679226088196435,
                1.385762899196541,
                -0.15632223228963638
            ],
            "xyzw": [
                -0.036629900944407545,
                -0.5707663477167705,
                -0.39191173526704765,
                0.720617248219076
            ],
            "scale": 0.3
        },
"""


number_points = 2 * 5 * 30
loop = True

def main():

    args = sys.argv[1:]
    if len(args) < 1:
        print("Usage: python obj_points_to_path.py <keyframes.json>")
        sys.exit(1)

    with open(args[0], "r") as f:
        keyframe_file = json.load(f)

    # Process the keyframe file to generate the path
    old_path = keyframe_file["path"]

    frames_to_add = number_points - len(old_path)
    frames_between = frames_to_add // (len(old_path) - 1)

    new_path = []
    new_path.append(old_path[0])  # Add the first keyframe
    for i in range(1, len(old_path)):
        start_frame = old_path[i - 1]
        end_frame = old_path[i]
        start_xyzw = torch.tensor(start_frame["xyzw"], device=torch.device("cuda"), dtype=torch.float64)
        end_xyzw = torch.tensor(end_frame["xyzw"], device=torch.device("cuda"), dtype=torch.float64)

        # Interpolate between start_frame and end_frame
        for j in range(frames_between):
            t = (j + 1) / (frames_between + 1)
            interpolated_position = [
                (1 - t) * start_frame["position"][k] + t * end_frame["position"][k]
                for k in range(3)
            ]
            interpolated_xyzw = quat.quat_slerp(start_xyzw.unsqueeze(0), end_xyzw.unsqueeze(0), torch.tensor([j / (frames_between + 1)], device=torch.device("cuda"), dtype=torch.float64)).squeeze(0).tolist()
            interpolated_scale = (1 - t) * start_frame["scale"] + t * end_frame["scale"]

            new_path.append(
                {
                    "position": interpolated_position,
                    "xyzw": interpolated_xyzw,
                    "scale": interpolated_scale,
                }
            )

        new_path.append(end_frame)  # Add the end keyframe

    if loop:
        # If loop is True, connect the last keyframe to the first keyframe
        start_frame = old_path[-1]
        end_frame = old_path[0]
        start_xyzw = torch.tensor(start_frame["xyzw"], device=torch.device("cuda"), dtype=torch.float64)
        end_xyzw = torch.tensor(end_frame["xyzw"], device=torch.device("cuda"), dtype=torch.float64)
        todo_quart = quat.quat_slerp(start_xyzw.unsqueeze(0), end_xyzw.unsqueeze(0), torch.tensor([1 / (frames_between + 1)], device=torch.device("cuda"), dtype=torch.float64)).squeeze(0)

        for j in range(frames_between):
            t = (j + 1) / (frames_between + 1)
            interpolated_position = [
                (1 - t) * start_frame["position"][k] + t * end_frame["position"][k]
                for k in range(3)
            ]
            interpolated_xyzw = quat.quat_slerp(start_xyzw.unsqueeze(0), end_xyzw.unsqueeze(0), torch.tensor([j / (frames_between + 1)], device=torch.device("cuda"), dtype=torch.float64)).squeeze(0).tolist()

            interpolated_scale = (1 - t) * start_frame["scale"] + t * end_frame["scale"]

            new_path.append(
                {
                    "position": interpolated_position,
                    "xyzw": interpolated_xyzw,
                    "scale": interpolated_scale,
                }
            )

    # new file with the new path
    new_keyframe_file = keyframe_file.copy()
    new_keyframe_file["path"] = new_path
    new_name = Path(args[0]).parent / (Path(args[0]).stem + f"_extrapolated{number_points}.json")
    with open(new_name, "w") as f:
        json.dump(new_keyframe_file, f, indent=4)

    print(f"Extrapolated path saved to {new_name} with {len(new_path)} frames.")
    print(f"Total frames: {len(new_path)}")
    print("Make shure the camera path is the same length as the object path. If not, adjust camera path (is easy).")


if __name__ == "__main__":
    main()