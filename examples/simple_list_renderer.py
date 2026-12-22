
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

import postprocessing as pp

import matplotlib.pyplot as plt

NEAR_PLANE: float = 1e-2
FAR_PLANE: float = 1e2
RADIUS_CLIP: float = 0.0
EPS2D: float = 0.3
SH_DEGREE: int = 1
BG_COLOR: list[float] = [0.0, 0.0, 0.0]
RASTERIZE_MODE: str = "gaussian"
CAMERA_MODEL: str = "pinhole"
WITH_UT: bool = False
WITH_EVAL3D: bool = False



#np.array([
#[1.03128242e+03, 0.00000000e+00, 1.02400000e+03],
#[0.00000000e+00, 1.03128242e+03, 6.87000000e+02],
#[0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
#])

#K: [[1.03128242e+03 0.00000000e+00 1.02400000e+03]
# [0.00000000e+00 1.03128242e+03 6.87000000e+02]
# [0.00000000e+00 0.00000000e+00 1.00000000e+00]], c2w: [[ 0.61106461 -0.2827507   0.73935924 -2.53230335]
# [ 0.36515803  0.9293994   0.05363181  1.39110646]
# [-0.70232446  0.23721046  0.67117177 -1.51718393]
# [ 0.          0.          0.          1.        ]]

def viewer_render_fn(K, c2w, gaussian_scene):
        
        device = gaussian_scene.splats["means"].device
        height = K[1, 2] * 2.0
        width = K[0, 2] * 2.0
        height = int(height)
        width = int(width)

        c2w = torch.from_numpy(c2w).float().to(device)
        K = torch.from_numpy(K).float().to(device)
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


def render_video(ply, output_dir, objects, camera_path):
    """
    Render a video of the scene with the given objects and camera path.
    """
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

    #load camera path
    import json
    with open(camera_path, "r") as f:
        trajectory_data = json.load(f)

    ply_name = Path(ply).stem
    camera_path_data = trajectory_data["camera_path"]
    height = int(trajectory_data["render_height"])
    width = int(trajectory_data["render_width"])
    fov = trajectory_data["keyframes"][0]["fov"]
    fov_radians = fov * math.pi / 180.0
    focal_length = height / 2.0 / np.tan(fov_radians / 2.0)
    K = np.array(
        [
            [focal_length, 0.0, width / 2.0],
            [0.0, focal_length, height / 2.0],
            [0.0, 0.0, 1.0],
        ]
    )
    objects_data = []
    object_gaussians = []
    if objects is not None:
        for obj_file in objects:
            with open(obj_file, "r") as f:
                obj_data = json.load(f)
                objects_data.append(obj_data)
            obj = GsplatCombinedObject(
                name=obj_data["header"]["name"], ply_file=obj_data["header"]["ply_file"], scene=gaussian_scene
            )

            obj.origin = torch.tensor(obj_data["header"]["origin"], device=device, dtype=torch.float64)
            obj.xyzw_origin = torch.tensor(obj_data["header"]["xyzw_origin"], device=device, dtype=torch.float64)
            #viser_rotation = torch.tensor([0.0, 0.0, 1.0, 0.0], device=device, dtype=torch.float64)
            viser_rotation = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device, dtype=torch.float64)
            obj.xyzw_origin = quat.quat_multiply(viser_rotation.unsqueeze(0), obj.xyzw_origin.unsqueeze(0)).squeeze(0)
            object_gaussians.append(obj)

    for i, camera_state_data in enumerate(camera_path_data):
        for obj, obj_data in zip(object_gaussians, objects_data):
            new_position_t = torch.tensor(obj_data["path"][i]["position"], device=device, dtype=torch.float64)
            new_xyzw_t = torch.tensor(obj_data["path"][i]["xyzw"], device=device, dtype=torch.float64)
            new_scale = obj_data["path"][i]["scale"]
            obj.adjust_scale(new_scale)
            obj.move_to(new_position_t, new_xyzw_t)

        camera_c2w = np.array(camera_state_data["camera_to_world"]).reshape(4, 4)
        #correct factors: - row 1 and 2.  multiply position by 10
        camera_c2w = camera_c2w @ np.diag([1, -1, -1, 1])
        camera_c2w[0:3, 3] = camera_c2w[0:3, 3] * 10.0

        K_T = torch.from_numpy(K).float().to(device)

        render = viewer_render_fn(K, camera_c2w, gaussian_scene)

        light_position = np.array([-2.53230335, 1.39110646, -1.51718393], dtype=np.float32)
        #light_position = None
        if light_position is None:
            renders = render
        else:
            
            shadow, distance_to_light, closest_depth = pp.get_lighting(gaussian_scene, light_position, camera_c2w, K_T)
            shadow = shadow.squeeze(0)

            dist_to_loght_path = Path(output_dir) / ply_name / f"distance_to_light/distance_to_light_{i:04d}.png"
            dist_to_loght_path.parent.mkdir(parents=True, exist_ok=True)
            plt.imsave(dist_to_loght_path, distance_to_light.squeeze().cpu().numpy(), cmap='viridis')

            closest_depth_path = Path(output_dir) / ply_name / f"closest_depth/closest_depth_{i:04d}.png"
            closest_depth_path.parent.mkdir(parents=True, exist_ok=True)
            plt.imsave(closest_depth_path, closest_depth.squeeze().cpu().numpy(), cmap='viridis')

            renders = torch.where((shadow == 0.0).unsqueeze(-1), render, render * 0.2)
            

            
            shd_img_path = Path(output_dir) / ply_name / f"shadow/shadow_{i:04d}.png"
            shd_img_path.parent.mkdir(parents=True, exist_ok=True)
            plt.imsave(shd_img_path, shadow.cpu().numpy(), cmap='gray')
            #print(f"Saved shadow frame {i} to {shd_img_path}")

        metallic = True
        if metallic:
            metallic_map, normal_map = pp.get_metallic_map(gaussian_scene, ply, camera_c2w, K_T, objects_data=objects_data, i=i)
            obj_map = pp.get_object_map(gaussian_scene, camera_c2w, K_T)

            obj_map_img = obj_map/obj_map.max()
            obj_map_img = obj_map_img.clamp(0, 1)
            obj_map_path = Path(output_dir) / ply_name / f"object_map/object_map_{i:04d}.png"
            obj_map_path.parent.mkdir(parents=True, exist_ok=True)
            plt.imsave(obj_map_path, obj_map_img.cpu().numpy(), cmap='viridis')
            #print(f"Saved object map frame {i} to {obj_map_path}")
            
            metallic_map_img = metallic_map - metallic_map.min()
            metallic_map_img = metallic_map_img / (metallic_map.max()-metallic_map.min())
            metallic_map_img = metallic_map_img.clamp(0, 1)
            normal_map_img = (normal_map + 1.0) / 2.0

            metallic_map_path = Path(output_dir) / ply_name / f"metallic_map/metallic_map_{i:04d}.png"
            metallic_map_path.parent.mkdir(parents=True, exist_ok=True)
            plt.imsave(metallic_map_path, metallic_map_img.cpu().numpy(), cmap='viridis')
            #print(f"Saved metallic map frame {i} to {metallic_map_path}")

            normal_map_path = Path(output_dir) / ply_name / f"normal_map/normal_map_{i:04d}.png"
            normal_map_path.parent.mkdir(parents=True, exist_ok=True)
            plt.imsave(normal_map_path, normal_map_img.cpu().numpy(), cmap='viridis')
            #print(f"Saved normal map frame {i} to {normal_map_path}")


            depth_map = pp.get_depth_map(gaussian_scene.splats, camera_c2w, K_T).cpu()  # [H, W, 1]
            ssr_map = pp.get_ssr(render.cuda(), depth_map.cuda().squeeze(), normal_map.cuda(), camera_c2w, K_T)

            ssr_map_path = Path(output_dir) / ply_name / f"ssr_map/ssr_map_{i:04d}.png"
            ssr_map_path.parent.mkdir(parents=True, exist_ok=True)
            plt.imsave(ssr_map_path, ssr_map.cpu().numpy(), cmap='viridis')
            #print(f"Saved SSR map frame {i} to {ssr_map_path}")

            ssr_object_map = pp.get_object_ssr(render.cuda(), depth_map.cuda().squeeze(), normal_map.cuda(), obj_map.cuda(), camera_c2w, K_T)

            ssr_object_map_path = Path(output_dir) / ply_name / f"ssr_object_map/ssr_object_map_{i:04d}.png"
            ssr_object_map_path.parent.mkdir(parents=True, exist_ok=True)
            plt.imsave(ssr_object_map_path, ssr_object_map.cpu().numpy(), cmap='viridis')
            #print(f"Saved SSR object map frame {i} to {ssr_object_map_path}")

            METALLIC_THRESHOLD = 0.3
            METALLIC_MAX = 15
            METALLIC_MIN = -15
            print(f"METALLIC_max: {metallic_map.max()}, METALLIC_min: {metallic_map.min()}")
            metallic_range = METALLIC_MAX - METALLIC_MIN
            
            object_reflections = torch.where((metallic_map > METALLIC_THRESHOLD), ssr_object_map, torch.zeros_like(ssr_object_map))
            metallic_clamped = torch.clamp(metallic_map, METALLIC_MIN, METALLIC_MAX)
            metallic_clamped = metallic_clamped - METALLIC_MIN
            object_reflections_combined = renders*(1-metallic_clamped/metallic_range) + object_reflections*(metallic_clamped/metallic_range)

            object_reflections_img = object_reflections.cpu().numpy()
            object_reflections_path = Path(output_dir) / ply_name / f"object_reflections/object_reflections_{i:04d}.png"
            object_reflections_path.parent.mkdir(parents=True, exist_ok=True)
            plt.imsave(object_reflections_path, object_reflections_img, cmap='viridis')
            #print(f"Saved object reflections frame {i} to {object_reflections_path}")

            renders = torch.where((object_reflections.sum(dim=-1) > 0.1)[..., None], object_reflections_combined, renders)

        #save depth image

        #TODO s:
        #cubemap combie to one function
        #metallic

        #depth = get_depth_map(gaussian_scene.splats, camera_c2w, K).cpu().numpy()[0][..., 0]
        #depth_output_path = Path(output_dir) / ply_name / f"depth/depth_{i:04d}.png"
        #depth_output_path.parent.mkdir(parents=True, exist_ok=True)
        #import matplotlib.pyplot as plt
        #plt.imsave(depth_output_path, depth, cmap='viridis')
        #depth_image = (depth.cpu().numpy() * 255).astype("uint8")
        #imageio.imwrite(depth_output_path, depth)
        #print(f"Saved depth frame {i} to {depth_output_path}")
        renders = renders.cpu().numpy()
        output_path = Path(output_dir) / ply_name / f"frames/frame_{i:04d}.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        imageio.imwrite(output_path, (renders * 255).astype("uint8"))
        print(f"Saved frame {i} to {output_path}")

    #make video from frames
    import cv2
    video_path = Path(output_dir) / ply_name / f"video.mp4"
    frame_files = sorted((Path(output_dir) / ply_name / "frames").glob("frame_*.png"))
    if frame_files:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(video_path), fourcc, 30, (width, height))
        for frame_file in frame_files:
            frame = cv2.imread(str(frame_file))
            video_writer.write(frame)
        video_writer.release()
        print(f"Saved video to {video_path}")

    video_objects_path = Path(output_dir) / ply_name / f"video_objects.mp4"
    frame_files = sorted((Path(output_dir) / ply_name / "object_map").glob("object_map_*.png"))
    if frame_files:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(video_objects_path), fourcc, 30, (width, height))
        for frame_file in frame_files:
            frame = cv2.imread(str(frame_file))
            video_writer.write(frame)
        video_writer.release()
        print(f"Saved object map video to {video_objects_path}")

    video_metallic_path = Path(output_dir) / ply_name / f"video_metallic.mp4"
    frame_files = sorted((Path(output_dir) / ply_name / "metallic_map").glob("metallic_map_*.png"))
    if frame_files:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(video_metallic_path), fourcc, 30, (width, height))
        for frame_file in frame_files:
            frame = cv2.imread(str(frame_file))
            video_writer.write(frame)
        video_writer.release()
        print(f"Saved metallic map video to {video_metallic_path}")

    video_normal_path = Path(output_dir) / ply_name / f"video_normal.mp4"
    frame_files = sorted((Path(output_dir) / ply_name / "normal_map").glob("normal_map_*.png"))
    if frame_files:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(video_normal_path), fourcc, 30, (width, height))
        for frame_file in frame_files:
            frame = cv2.imread(str(frame_file))
            video_writer.write(frame)
        video_writer.release()
        print(f"Saved normal map video to {video_normal_path}")

    video_ssr_path = Path(output_dir) / ply_name / f"video_ssr.mp4"
    frame_files = sorted((Path(output_dir) / ply_name / "ssr_map").glob("ssr_map_*.png"))
    if frame_files:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(video_ssr_path), fourcc, 30, (width, height))
        for frame_file in frame_files:
            frame = cv2.imread(str(frame_file))
            video_writer.write(frame)
        video_writer.release()
        print(f"Saved SSR map video to {video_ssr_path}")

    video_ssr_object_path = Path(output_dir) / ply_name / f"video_ssr_object.mp4"
    frame_files = sorted((Path(output_dir) / ply_name / "ssr_object_map").glob("ssr_object_map_*.png"))
    if frame_files:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(video_ssr_object_path), fourcc, 30, (width, height))
        for frame_file in frame_files:
            frame = cv2.imread(str(frame_file))
            video_writer.write(frame)
        video_writer.release()
        print(f"Saved SSR object map video to {video_ssr_object_path}")

    video_object_reflections_path = Path(output_dir) / ply_name / f"video_object_reflections.mp4"
    frame_files = sorted((Path(output_dir) / ply_name / "object_reflections").glob("object_reflections_*.png"))
    if frame_files:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(video_object_reflections_path), fourcc, 30, (width, height))
        for frame_file in frame_files:
            frame = cv2.imread(str(frame_file))
            video_writer.write(frame)
        video_writer.release()
        print(f"Saved object reflections video to {video_object_reflections_path}")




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
        default="results/list_renderer",
        help="Directory for output renders.",
    )

    parser.add_argument(
        "-o", "--objects",
        type=str,
        default=None,
        help="Path to JSON files containing object data.",
        nargs="+",
    )

    parser.add_argument(
        "-c", "--camera_path",
        type=str,
        default=None,
        help="Path to JSON file containing camera path data.",
        required=True,
    )

    args = parser.parse_args()
    render_video(
        ply=args.ply,
        output_dir=args.output_dir,
        objects=args.objects,
        camera_path=args.camera_path
    )



    