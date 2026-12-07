
import math
import json
import os
import sys

import numpy as np

#get 3 camera positions and number points. generate circle with that many points. adjust camera angle accordingly.

#target json:
"""
{"default_fov": float, 
"default_transition_sec": float, 
"keyframes": 
    [{"matrix": 
    [4x4 ,float],
    "fov": float, 
    "aspect": float,
    "override_transition_enabled": bool, 
    "override_transition_sec": null}, 
    
    ...
    ]

"render_height": float, 
"render_width": float, 
"fps": float,
"seconds": float, 
"is_cycle": bool, 
"smoothness_value": float, 

"camera_path": 
    [{"camera_to_world": 
    [4x4, float],
    "fov": float, 
    "aspect": float}

    ...
    ]
}
"""


name = "circle_path"

n_points = 2 * 5 * 30


DEFAULT_FOV = 50.0
DEFAULT_TRANSITION_SEC = 2.0
RENDER_HEIGHT = 960.0
RENDER_WIDTH = 1280.0
FPS = 30.0
SECONDS = 2.0
IS_CYCLE = False
SMOOTHNESS_VALUE = 0.0


output_dir = "results/camera_paths"

def get_rotation_matrix(axis, angle):
    """
    Get the rotation matrix for a given axis and angle.
    """
    axis = axis / np.linalg.norm(axis)
    a = math.cos(angle / 2.0)
    b, c, d = -axis * math.sin(angle / 2.0)
    aa, bb, cc, dd = a * a, b * b, c * c, d * d
    bc, ad, ac, ab, bd, cd = b * c, a * d, a * c, a * b, b * d, c * d
    return np.array([[aa + bb - cc - dd, 2 * (bc + ad), 2 * (bd - ac)],
                     [2 * (bc - ad), aa + cc - bb - dd, 2 * (cd + ab)],
                     [2 * (bd + ac), 2 * (cd - ab), aa + dd - bb - cc]])


#keyframes= [
#    [-0.9589013064037215, 0.0483739876355308, -0.2795858399445051, -0.10700442640555796, 0.17939705775078377, -0.6600526513514023, -0.7294841966172719, -0.47540022929634435, -0.21982943444315833, -0.7496602262119968, 0.6242471986226124, 0.4308812032738463, 0.0, 0.0, 0.0, 1.0],
#    [-0.8061907629636517, 0.05323482528277185, -0.5892558927063847, -0.4232044649040058, 0.48487010068824626, -0.5112890704762396, -0.709566397083538, -0.4550624248389858, -0.33905374082976214, -0.8577584390658339, 0.3863845507272369, 0.18800276620490972, 0.0, 0.0, 0.0, 1.0],
#    [-0.31884059984526114, 0.2751460095891272, -0.9069924725693671, -0.7476411286659206, 0.8423566932138193, -0.3564073215684539, -0.40423881868306555, -0.14329643008486914, -0.43448345571286573, -0.892898927393006, -0.11813395859034626, -0.327154481474022, 0.0, 0.0, 0.0, 1.0],
#]

def main():

    args = sys.argv[1:]
    if len(args) < 1:
        print("Usage: python points_to_circle.py <keyframes.json>")
        sys.exit(1)
    
    with open(args[0], "r") as f:
        keyframe_file = json.load(f)

    keyframes = []
    keyframes_in_file = keyframe_file["keyframes"]
    for keyframe in keyframes_in_file:
        keyframes.append(keyframe["matrix"])

    #print(f"Loaded {keyframes} keyframes from {args[0]}")
    keyframe_positions = []
    keyframe_rotations = []
    for keyframe in keyframes:
        keyframe_positions.append(np.array([keyframe[3], keyframe[7], keyframe[11]]))        
        keyframe_rotations.append(np.array([[keyframe[0], keyframe[1], keyframe[2]], [keyframe[4], keyframe[5], keyframe[6]], [keyframe[8], keyframe[9], keyframe[10]]]))


    u = keyframe_positions[1] - keyframe_positions[0]
    v = keyframe_positions[2] - keyframe_positions[0]
    normal = np.cross(u, v)
    v1_sq = np.dot(u, u)
    v2_sq = np.dot(v, v)
    norm_sq = np.dot(normal, normal)
    center = keyframe_positions[0] + np.cross(v1_sq * keyframe_positions[2] - v2_sq * keyframe_positions[1], normal) / (2.0 * norm_sq)

    radius1 = np.linalg.norm(keyframe_positions[0] - center)
    radius2 = np.linalg.norm(keyframe_positions[1] - center)
    radius3 = np.linalg.norm(keyframe_positions[2] - center)

    print(f"center: {center}, radius1: {radius1}, radius2: {radius2}, radius3: {radius3}")

    rotation_axis = normal / np.linalg.norm(normal)
    rotation_angle = 2 * math.pi / n_points
    rotation_matrix = get_rotation_matrix(rotation_axis, rotation_angle)

    last_position = keyframe_positions[0]
    last_rotation = keyframe_rotations[0]



    positions = []
    rotations = []

    for i in range(n_points):
        #rotate by rotation_quart around center
        positions.append(last_position)
        rotations.append(last_rotation)
        last_position = rotation_matrix @ (last_position - center) + center
        last_rotation = rotation_matrix @ last_rotation

        

    print(f"first position: {positions[0]}, last position: {positions[-1]}")
    print(f"first wxyz: {rotations[0]}, last wxyz: {rotations[-1]}")
    print(f"last: {last_position}, last wxyz: {last_rotation}")


    #save to json
    json_data = {
        "default_fov": DEFAULT_FOV,
        "default_transition_sec": DEFAULT_TRANSITION_SEC,
        "keyframes": [],
        "render_height": RENDER_HEIGHT,
        "render_width": RENDER_WIDTH,
        "fps": FPS,
        "seconds": SECONDS,
        "is_cycle": IS_CYCLE,
        "smoothness_value": SMOOTHNESS_VALUE,
        "camera_path": []
    }
    for i in range(n_points):
        camera_to_world = np.eye(4)
        camera_to_world[:3, :3] = rotations[i]
        camera_to_world[:3, 3] = positions[i]
        json_data["keyframes"].append({
            "matrix": camera_to_world.tolist(),
            "fov": DEFAULT_FOV,
            "aspect": RENDER_WIDTH / RENDER_HEIGHT,
            "override_transition_enabled": False,
            "override_transition_sec": None
        })
        json_data["camera_path"].append({
            "camera_to_world": camera_to_world.tolist(),
            "fov": DEFAULT_FOV,
            "aspect": RENDER_WIDTH / RENDER_HEIGHT
        })

    filename = f"{output_dir}/{name}.json"
    os.makedirs(output_dir, exist_ok=True)
    with open(filename, "w") as f:
        json.dump(json_data, f, indent=4)


if __name__ == "__main__":
    main()