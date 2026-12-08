
import argparse
import torch
import torch.nn.functional as F
import math
import numpy as np

from typing import Dict, List, Optional, Tuple, Union

import imageio

from gsplat_combined_object import GsplatCombinedObject
from gsplat.rendering import rasterization

import gsplat.geometry.functional.quaternion as quat

NEAR_PLANE: float = 1e-2
FAR_PLANE: float = 1e2
RADIUS_CLIP: float = 0.0
EPS2D: float = 0.3
SH_DEGREE: int = 3
BG_COLOR: list[float] = [0.0, 0.0, 0.0]
RASTERIZE_MODE: str = "gaussian"
CAMERA_MODEL: str = "pinhole"
WITH_UT: bool = False
WITH_EVAL3D: bool = False

#K: [[1.03128242e+03 0.00000000e+00 1.02400000e+03]
# [0.00000000e+00 1.03128242e+03 6.87000000e+02]
# [0.00000000e+00 0.00000000e+00 1.00000000e+00]], c2w: [[ 0.61106461 -0.2827507   0.73935924 -2.53230335]
# [ 0.36515803  0.9293994   0.05363181  1.39110646]
# [-0.70232446  0.23721046  0.67117177 -1.51718393]
# [ 0.          0.          0.          1.        ]]

#c2w2:[0.07733434940933936, 0.06867132131166148, -0.9946374455200977, -0.3763290986719199, 0.4975326667296773, -0.8671864333285692, -0.021188095424827552, -0.0015469335462446328, -0.8639911133445126, -0.4932260531239061, -0.10122952425811205, -0.008439116100868537, 0.0, 0.0, 0.0, 1.0]

K = torch.tensor([[1.03128242e03, 0.00000000e00, 1.02400000e03],
                  [0.00000000e00, 1.03128242e03, 6.87000000e02],
                  [0.00000000e00, 0.00000000e00, 1.00000000e00]], dtype=torch.float64)

c2w = torch.tensor([[ 0.61106461, -0.2827507 ,  0.73935924, -2.53230335],
                   [ 0.36515803,  0.9293994 ,  0.05363181,  1.39110646],
                   [-0.70232446,  0.23721046,  0.67117177, -1.51718393],
                   [ 0.,          0.,          0.,          1.        ]], dtype=torch.float64)

def viewer_render_fn(K, c2w, gaussian_scene):
        
        device = gaussian_scene.splats["means"].device
        height = K[1, 2] * 2.0
        width = K[0, 2] * 2.0
        height = int(height)
        width = int(width)

        c2w = c2w.float().to(device)
        K = K.float().to(device)
        #print(f"K: {K}, c2w: {c2w}")
        viewmat = c2w.inverse().contiguous()

        splats = gaussian_scene.splats

        render_kwargs = dict(
            viewmats=viewmat[None],
            Ks=K[None],
            width=width,
            height=height,
            sh_degree=SH_DEGREE,
            near_plane=NEAR_PLANE,
            far_plane=FAR_PLANE,
            radius_clip=RADIUS_CLIP,
            eps2d=EPS2D,
            backgrounds=torch.tensor([BG_COLOR], device=device)
            / 255.0,
            render_mode="RGB",
            rasterize_mode=RASTERIZE_MODE,
            camera_model=CAMERA_MODEL,
            packed=False,
            with_ut=WITH_UT,
            with_eval3d=WITH_EVAL3D,
        )

        with torch.inference_mode():
            render_colors_out, render_alphas_out, render_info = rasterization(
                splats["means"],
                splats["quats"],
                splats["scales"].exp(),
                splats["opacities"].sigmoid(),
                splats.get("colors", splats.get("sh0")),
                **render_kwargs,
            )
        render_colors = render_colors_out[0, ..., 0:3].clamp(0, 1)
        #renders = render_colors.cpu().numpy()
        return render_colors

def render_rotate(ply: str, output_dir: str):
    from gsplat.exporter import load_ply_to_splats
    from gsplat.scene import GaussianScene
    from pathlib import Path
    import time

    device = torch.device("cuda", 0)

    splats_dict = load_ply_to_splats(ply)
    means = splats_dict["means"].to(device)
    quats = F.normalize(splats_dict["quats"].to(device), p=2, dim=-1)
    scales_raw = splats_dict["scales"].to(device)
    opacities_raw = splats_dict["opacities"].to(device)
    sh0_t = splats_dict["sh0"].to(device)
    shN_t = splats_dict["shN"].to(device)
    colors = torch.cat([sh0_t, shN_t], dim=-2)
    sh_degree = int(math.sqrt(colors.shape[-2]) - 1)
    print("Number of Gaussians:", len(means))

    splats = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(means, requires_grad=False),
            "quats": torch.nn.Parameter(quats, requires_grad=False),
            "scales": torch.nn.Parameter(scales_raw, requires_grad=False),
            "opacities": torch.nn.Parameter(opacities_raw, requires_grad=False),
            "colors": torch.nn.Parameter(colors, requires_grad=False),
        }
    )
    gaussian_scene = GaussianScene.from_splats(splats, id="viewer_scene")

    obj = GsplatCombinedObject(
        name="rotated", ply_file=ply, scene=gaussian_scene
    )

    rot_as_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=torch.float64)
    obj.move_to(position=torch.tensor([0.0, 0.0, 0.0], device=device, dtype=torch.float64),
                wxyz=rot_as_quat)

    img1 = viewer_render_fn(K, c2w, gaussian_scene)

    rotated_c2w = c2w.clone().cuda()
    rotated_c2w[:3, :3] = quat.quat_to_matrix(rot_as_quat).to(device) @ rotated_c2w[:3, :3]
    rotated_c2w[:3, 3] = quat.quat_rotate_vector(rot_as_quat, rotated_c2w[:3, 3])
    img2 = viewer_render_fn(K, rotated_c2w, gaussian_scene)

    dist = torch.norm(img1 - img2)
    print(f"Distance between original and rotated render: {dist}")

    import matplotlib.pyplot as plt
    plt.rcParams['savefig.directory'] = str(Path(output_dir).resolve())
    plt.subplot(2, 1, 1)
    plt.imshow(img1.cpu().numpy())
    plt.title("Original")
    plt.subplot(2, 1, 2)
    plt.imshow(img2.cpu().numpy())
    plt.title("Rotated")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ply",
        type=str,
        default=None,
        help="Path to the PLY file.",
        required=True,
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/sh_test_rot",
        help="Directory for output renders.",
    )

    args = parser.parse_args()
    render_rotate(
        ply=args.ply,
        output_dir=args.output_dir,
    )