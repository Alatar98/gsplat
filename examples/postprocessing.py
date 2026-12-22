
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
SH_DEGREE: int = 1
BG_COLOR: list[float] = [0.0, 0.0, 0.0]
RASTERIZE_MODE: str = "gaussian"
CAMERA_MODEL: str = "pinhole"
WITH_UT: bool = False
WITH_EVAL3D: bool = False

def get_depth_map(splats, c2w, K) -> torch.Tensor:
    """
    Get the depth map of the scene from the given camera position and orientation.
    """
    device = splats["means"].device
    height = K[1, 2] * 2.0
    width = K[0, 2] * 2.0
    height = int(height)
    width = int(width)

    c2w = torch.from_numpy(c2w).float().to(device)
    #K = torch.from_numpy(K).float().to(device)
    #print(f"K: {K}, c2w: {c2w}")
    viewmat = c2w.inverse().contiguous()


    render_kwargs = dict(
        viewmats=viewmat[None],
        Ks=K[None],
        width=width,
        height=height,
        sh_degree=None,
        near_plane=NEAR_PLANE,
        far_plane=FAR_PLANE,
        radius_clip=RADIUS_CLIP,
        eps2d=0.0,
        backgrounds=torch.tensor([BG_COLOR], device=device)
        / 255.0,
        render_mode="ED",
        rasterize_mode=RASTERIZE_MODE,
        camera_model=CAMERA_MODEL,
        packed=False,
        with_ut=WITH_UT,
        with_eval3d=WITH_EVAL3D,
    )

    with torch.inference_mode():
        render_distance_out, render_alphas_out, render_info = rasterization(
            splats["means"],
            splats["quats"],
            splats["scales"].exp(),
            splats["opacities"].sigmoid(),
            splats.get("colors", splats.get("sh0")),
            **render_kwargs,
        )
    return render_distance_out

def get_canonical_rays(H: int, W: int, tan_fovx: float, tan_fovy: float) -> torch.Tensor:
    cen_x = W / 2
    cen_y = H / 2
    focal_x = W / (2.0 * tan_fovx)
    focal_y = H / (2.0 * tan_fovy)

    x, y = torch.meshgrid(
        torch.arange(W),
        torch.arange(H),
        indexing="xy",
    )
    x = x.flatten()  # [H * W]
    y = y.flatten()  # [H * W]
    camera_dirs = F.pad(
        torch.stack(
            [
                (x - cen_x + 0.5) / focal_x,
                (y - cen_y + 0.5) / focal_y,
            ],
            dim=-1,
        ),
        (0, 1),
        value=1.0,
    )  # [H * W, 3]
    # NOTE: it is not normalized
    return camera_dirs.cuda()

# inverse the mapping from https://github.com/NVlabs/nvdiffrec/blob/dad3249af8ede96c7dd72c30328272117fabb710/render/light.py#L22
def get_envmap_dirs(res: List[int] = [256, 512]) -> torch.Tensor:
    gy, gx = torch.meshgrid(
        torch.linspace(0.0, 1.0 - 1.0 / res[0], res[0], device="cuda"),
        torch.linspace(-1.0, 1.0 - 1.0 / res[1], res[1], device="cuda"),
        indexing="ij",
    )

    sintheta, costheta = torch.sin(gy * np.pi), torch.cos(gy * np.pi)
    sinphi, cosphi = torch.sin(gx * np.pi), torch.cos(gx * np.pi)

    reflvec = torch.stack((sintheta * sinphi, costheta, -sintheta * cosphi), dim=-1)  # [H, W, 3]

    return reflvec

def getProjectionMatrix(znear: float, zfar: float, fovX: float, fovY: float) -> torch.Tensor:
    tanHalfFovY = math.tan((fovY / 2))
    tanHalfFovX = math.tan((fovX / 2))

    top = tanHalfFovY * znear
    bottom = -top
    right = tanHalfFovX * znear
    left = -right

    P = torch.zeros(4, 4)

    z_sign = 1.0

    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P

def get_depth_cubemap(
    gaussians: dict, position: np.ndarray, res: int = 2048
) -> torch.Tensor:
    # get canonical ray and its norm to normalize depth
    canonical_rays = get_canonical_rays(H=res, W=res, tan_fovx=1.0, tan_fovy=1.0)  # [HW, 3]
    norm = torch.norm(canonical_rays, p=2, dim=-1).reshape(res, res, 1)  # [H, W]

    rotations: List[torch.Tensor] = [
        torch.tensor(
            [
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        ).cuda(),  # lookAt(torch.tensor([0, 0, 0]), torch.tensor([-1.0, 0.0, 0.0]), torch.tensor([0.0, -1.0, 0.0]))  [eye, center, up]
        torch.tensor(
            [
                [0.0, 0.0, -1.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        ).cuda(),  # lookAt(torch.tensor([0, 0, 0]), torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, -1.0, 0.0]))  [eye, center, up]
        torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        ).cuda(),  # lookAt(torch.tensor([0, 0, 0]), torch.tensor([0.0, -1.0, 0.0]), torch.tensor([0.0, 0.0, -1.0]))  [eye, center, up]
        torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        ).cuda(),  # lookAt(torch.tensor([0, 0, 0]), torch.tensor([0.0, 1.0, 0.0]), torch.tensor([0.0, 0.0, 1.0]))  [eye, center, up]
        torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        ).cuda(),  # lookAt(torch.tensor([0, 0, 0]), torch.tensor([0.0, 0.0, -1.0]), torch.tensor([0.0, 1.0, 0.0]))  [eye, center, up]
        torch.tensor(
            [
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        ).cuda(),  # lookAt(torch.tensor([0, 0, 0]), torch.tensor([0.0, 0.0, 1.0]), torch.tensor([0.0, -1.0, 0.0]))  [eye, center, up]
    ]

    depth_cubemap = []
    K = torch.tensor(
        [
            [res / 2.0, 0.0, res / 2.0],
            [0.0, res / 2.0, res / 2.0],
            [0.0, 0.0, 1.0],
        ],
        device=gaussians["means"].device,
    )
    for r_idx, rotation in enumerate(rotations):
        c2w = rotation
        c2w[:3, 3] = torch.tensor(position).cuda()
        depth_map = get_depth_map(gaussians, c2w.cpu().numpy(), K).squeeze(-1)  # [H, W]
        depth_cubemap.append(depth_map.permute(1, 2, 0) * norm)
        #depth_cubemap.append(depth_map.permute(1, 2, 0))

    return torch.stack(depth_cubemap)




def sample_cubemap_torch(cubemap, dirs):
    """
    cubemap: [6, H, W, C] or [6, H, W]
             Face order: +X, -X, +Y, -Y, +Z, -Z
    dirs:    [H_out, W_out, 3]
    returns: [H_out, W_out, C] (or [H_out, W_out] if input had no C)
    """
    had_channel = cubemap.ndim == 4
    if not had_channel:
        cubemap = cubemap[..., None]

    # grid_sample expects [N, C, H, W].
    faces = cubemap.permute(0, 3, 1, 2).contiguous()
    x, y, z = dirs.unbind(dim=-1)
    ax, ay, az = x.abs(), y.abs(), z.abs()

    valid = torch.isfinite(dirs).all(dim=-1) & (torch.stack([ax, ay, az]).amax(dim=0) > 0)
    # Make invalid directions safe for the coordinate calculations below.
    x = torch.where(valid, x, torch.zeros_like(x))
    y = torch.where(valid, y, torch.zeros_like(y))
    z = torch.where(valid, z, torch.zeros_like(z))
    ax, ay, az = x.abs(), y.abs(), z.abs()

    z_major = az > torch.maximum(ax, ay)
    y_major = (~z_major) & (ay > ax)
    x_major = ~(z_major | y_major)

    face = torch.zeros_like(x, dtype=torch.long)
    u = torch.zeros_like(x)
    v = torch.zeros_like(x)
    eps = torch.finfo(dirs.dtype).eps

    # ±X faces: indices 0, 1
    den = ax.clamp_min(eps)
    face = torch.where(x_major, torch.where(x >= 0, 0, 1), face)
    u = torch.where(x_major, 0.5 + torch.where(x >= 0, -z, z) / (2 * den), u)
    v = torch.where(x_major, 0.5 - y / (2 * den), v)

    # ±Y faces: indices 2, 3
    den = ay.clamp_min(eps)
    face = torch.where(y_major, torch.where(y >= 0, 2, 3), face)
    u = torch.where(y_major, 0.5 + x / (2 * den), u)
    v = torch.where(y_major, 0.5 + torch.where(y >= 0, z, -z) / (2 * den), v)

    # ±Z faces: indices 4, 5
    den = az.clamp_min(eps)
    face = torch.where(z_major, torch.where(z >= 0, 4, 5), face)
    u = torch.where(z_major, 0.5 + torch.where(z >= 0, x, -x) / (2 * den), u)
    v = torch.where(z_major, 0.5 - y / (2 * den), v)

    # Convert [0, 1] face coordinates to grid_sample's [-1, 1].
    grid = (torch.stack([u, v], dim=-1).clamp(0, 1) * 2 - 1)
    grid = grid.unsqueeze(0).expand(6, -1, -1, -1)

    # Sample all faces at these coordinates, then select the face for each direction.
    sampled = F.grid_sample(
        faces, grid, mode="bilinear", padding_mode="border", align_corners=False
    )  # [6, C, H_out, W_out]

    sampled = sampled.permute(2, 3, 0, 1)  # [H_out, W_out, 6, C]
    idx = face[..., None, None].expand(-1, -1, 1, sampled.shape[-1])
    result = sampled.gather(dim=2, index=idx).squeeze(dim=2)
    result = torch.where(valid[..., None], result, torch.zeros_like(result))

    return result if had_channel else result.squeeze(-1)


def get_closest_depth(light_position, splats, query_dirs):
    """
    Get the closest depth from the depth cubemap for the given query directions.
    """
    depth_cubemap = get_depth_cubemap(
        gaussians=splats, position=light_position, res=256
    )  # [6, res, res, 1]
    closest_depth = sample_cubemap_torch(depth_cubemap, query_dirs.squeeze(0))
    return closest_depth


def get_lighting(gaussian_scene, light_position, c2w, K) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Calculate the shadow_map
    """
    #canonical_rays = gaussian_scene.get_canonical_rays()
    fovx = math.atan(K[0, 2] / K[0, 0])
    fovy = math.atan(K[1, 2] / K[1, 1])
    tan_fovx = math.tan(fovx)
    tan_fovy = math.tan(fovy)
    canonical_rays = get_canonical_rays(H=int(K[1, 2] * 2.0), W=int(K[0, 2] * 2.0), tan_fovx=tan_fovx, tan_fovy=tan_fovy).cpu()  # [HW, 3]
    H = K[1, 2] * 2.0
    W = K[0, 2] * 2.0
    H = int(H)
    W = int(W)
    norm = torch.norm(canonical_rays, p=2, dim=-1).reshape(H, W, 1).cpu()  # [H, W]
    depth_map = get_depth_map(gaussian_scene.splats, c2w, K).cpu()  # [H, W, 1]
    view_dirs = -(
        (F.normalize(canonical_rays[:, None, :], p=2, dim=-1) * c2w[None, :3, :3])
        .sum(dim=-1)
        .reshape(H, W, 3)
    )  # [H, W, 3]

    points = (
        -view_dirs.reshape(-1, 3) * norm.reshape(-1, 1) * depth_map.reshape(-1, 1) + c2w[:3, 3]
    ).contiguous()  # [HW, 3]
    light_position_t = torch.tensor(light_position, dtype=torch.float32)
    to_light = (light_position_t[None, ...] - points).reshape(H, W, 3)  # [H, W, 3]
    distance_to_light = torch.norm(to_light, p=2, dim=-1).reshape(H, W, 1).cuda()
    query_dirs = F.normalize(-to_light, p=2, dim=-1)  # [H, W, 3]
    query_dirs = query_dirs.cuda()
    query_dirs = query_dirs.to(torch.float32)

    closest_depth = get_closest_depth(light_position, gaussian_scene.splats, query_dirs)

    threshold = 2e-1
    shadow = (distance_to_light - threshold > closest_depth).float().permute(2, 0, 1)

    return shadow, distance_to_light, closest_depth


def get_object_map(scene, camera_c2w, K_T):
    splats = scene.splats
    device = splats["means"].device
    height = K_T[1, 2] * 2.0
    width = K_T[0, 2] * 2.0
    height = int(height)
    width = int(width)
    c2w = torch.from_numpy(camera_c2w).float().to(device)
    viewmat = c2w.inverse().contiguous()


    render_kwargs = dict(
        viewmats=viewmat[None],
        Ks=K_T[None],
        width=width,
        height=height,
        sh_degree=None,
        near_plane=NEAR_PLANE,
        far_plane=FAR_PLANE,
        radius_clip=RADIUS_CLIP,
        eps2d=0.0,
        colors=scene.component_index.unsqueeze(-1).expand(-1, 3).float().to(device),
        backgrounds=torch.tensor([BG_COLOR], device=device)
        / 255.0,
        rasterize_mode=RASTERIZE_MODE,
        camera_model=CAMERA_MODEL,
        packed=False,
        with_ut=WITH_UT,
        with_eval3d=WITH_EVAL3D,
    )

    with torch.inference_mode():
        object_map, render_alphas_out, render_info = rasterization(
            splats["means"],
            splats["quats"],
            splats["scales"].exp(),
            splats["opacities"].sigmoid(),
            **render_kwargs,
        )
    object_map = object_map.squeeze(0)
    print(f"object_map shape: {object_map.shape}")
    return object_map

def load_metallic_and_normal_from_ply(ply_path):
    from plyfile import PlyData


    ply = PlyData.read(ply_path)
    vertex = ply.elements[0]
    metallic = vertex.data['metallic']
    normals = np.stack([vertex.data['normal_0'], vertex.data['normal_1'], vertex.data['normal_2']], axis=-1)

    return metallic, normals


def get_metallic_map(scene, ply, camera_c2w, K_T, objects_data=None, i = None):
    metallic, normal = load_metallic_and_normal_from_ply(ply)
    # Process the metallic and normal maps based on the scene and camera parameters
    import json
    if objects_data is not None:
        if i is None:
            raise ValueError("Frame index 'i' must be provided when 'objects_data' is not None.")
        for obj in objects_data:
            obj_metallic, obj_normal = load_metallic_and_normal_from_ply(obj["header"]["ply_file"])
            #rotate normals according to object rotation
            #xyzw_origin = torch.tensor(obj["header"]["xyzw_origin"], device="cuda", dtype=torch.float64)
            #xyzw_origin = quat.quat_inverse(xyzw_origin.unsqueeze(0)).squeeze(0)
            #viser_rotation = torch.tensor([0.0, 0.0, 0.0, 1.0], device="cuda", dtype=torch.float64)
            #xyzw_origin = quat.quat_multiply(viser_rotation.unsqueeze(0), xyzw_origin.unsqueeze(0)).squeeze(0)
            new_xyzw_t = torch.tensor(obj["path"][i]["xyzw"], device="cuda", dtype=torch.float64)
            total_rotation = new_xyzw_t
            #total_rotation = quat.quat_multiply(new_xyzw_t.unsqueeze(0), xyzw_origin.unsqueeze(0))
            total_rotation = total_rotation.repeat(obj_normal.shape[0], 1)
            obj_normal_rotated = quat.quat_rotate_vector(total_rotation, torch.tensor(obj_normal, device="cuda", dtype=torch.float64)).squeeze(0).cpu().numpy()
            # append to metallic and normal maps
            #print(f"shape normal: {normal.shape}, shape obj_normal_rotated: {obj_normal_rotated.shape}")
            metallic = np.concatenate((metallic, obj_metallic), axis=0)
            normal = np.concatenate((normal, obj_normal_rotated), axis=0)
    splats = scene.splats
    device = splats["means"].device
    height = K_T[1, 2] * 2.0
    width = K_T[0, 2] * 2.0
    height = int(height)
    width = int(width)
    c2w = torch.from_numpy(camera_c2w).float().to(device)
    viewmat = c2w.inverse().contiguous()

    render_kwargs = dict(
        viewmats=viewmat[None],
        Ks=K_T[None],
        width=width,
        height=height,
        sh_degree=None,
        near_plane=NEAR_PLANE,
        far_plane=FAR_PLANE,
        radius_clip=RADIUS_CLIP,
        eps2d=0.0,
        backgrounds=torch.tensor([BG_COLOR], device=device)
        / 255.0,
        rasterize_mode=RASTERIZE_MODE,
        camera_model=CAMERA_MODEL,
        packed=False,
        with_ut=WITH_UT,
        with_eval3d=WITH_EVAL3D,
    )

    with torch.inference_mode():
        metallic_map, render_alphas_out, render_info = rasterization(
            splats["means"],
            splats["quats"],
            splats["scales"].exp(),
            splats["opacities"].sigmoid(),
            torch.from_numpy(metallic).float().to(device).unsqueeze(-1).expand(-1, 3),
            **render_kwargs,
        )
        normal_map, render_alphas_out, render_info = rasterization(
            splats["means"],
            splats["quats"],
            splats["scales"].exp(),
            splats["opacities"].sigmoid(),
            torch.from_numpy(normal).float().to(device),
            **render_kwargs,
        )
    
    normal_map = normal_map.squeeze(0)
    normal_map = F.normalize(normal_map, p=2, dim=-1)
    print(f"normal_map shape: {normal_map.shape}")
    metallic_map = metallic_map.squeeze(0)
    print(f"metallic_map shape: {metallic_map.shape}")

    return metallic_map, normal_map
    

def get_ssr(img, depth_map, normal_map, camera_c2w, K_T):
    H,W = normal_map.shape[0], normal_map.shape[1]
    tan_fovx = math.tan(math.atan(K_T[0, 2] / K_T[0, 0]))
    tan_fovy = math.tan(math.atan(K_T[1, 2] / K_T[1, 1]))
    # Get the reflection directions based on the camera and normal map
    c2w = torch.from_numpy(camera_c2w).float().to(normal_map.device)
    canonical_rays = get_canonical_rays(H=H, W=W, tan_fovx=tan_fovx, tan_fovy=tan_fovy).cuda()  # [HW, 3]
    norm = torch.norm(canonical_rays, p=2, dim=-1).reshape(H, W, 1).cuda()  # [H, W]
    
    view_dirs = -(
            (F.normalize(canonical_rays[:, None, :], p=2, dim=-1) * c2w[None, :3, :3])
            .sum(dim=-1)
            .reshape(H, W, 3)
        )  # [H, W, 3]
    print(f"view_dirs shape: {view_dirs.shape}, normal_map shape: {normal_map.shape}")

    view_dirs = view_dirs.reshape(-1, 3) * norm.reshape(-1, 1)
    view_dirs = F.normalize(view_dirs, p=2, dim=-1)
    view_dirs = view_dirs.reshape(H, W, 3)
    reflection_dirs = view_dirs - 2 * (view_dirs * normal_map) * normal_map  # [H, W, 3]
    #reflection_dirs = F.normalize(reflection_dirs, p=2, dim=-1)

    points = (
        -view_dirs.reshape(-1, 3) * depth_map.reshape(-1, 1) + c2w[:3, 3]
    ).contiguous()

    print(f"points shape: {points.shape}, reflection_dirs shape: {reflection_dirs.shape}")
    
    # now use SSR
    ssr_map_flat = torch.zeros_like(img).reshape(H*W,-1)
    
    reflection_dirs = -reflection_dirs.reshape(-1, 3)
    #reflection_dirs = reflection_dirs * norm.reshape(-1, 1)
    #reflection_dirs = F.normalize(reflection_dirs, p=2, dim=-1)
    points = points + reflection_dirs * 0.1
    c2w_inv = c2w.inverse().contiguous()
    camera_pos = c2w[:3, 3]
    for step in range(300):
        #ssr_map_flat = torch.zeros_like(img).reshape(H*W,-1)
        points = points + reflection_dirs * 0.1
        
        Q_1 = torch.cat([points, torch.ones(points.shape[0], 1, device=normal_map.device)], dim=-1)
        point_camera_space = (c2w_inv @ Q_1.T).T[:, :3]
        projected = (K_T @ point_camera_space.T).T
        uv = projected[:, :2] / projected[:, 2:3]
        u = uv[:, 0].round().long()
        v = uv[:, 1].round().long()
        #u = (x / w).int()
        #v = (y / w).int()
        #ray_depth = point_camera_space[:, 2]
        ray_depth = torch.norm(points - camera_pos, p=2, dim=-1)
        #ray_depth = ray_depth * norm.reshape(-1)
        valid_mask = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        valid_indices = torch.nonzero(valid_mask).squeeze(-1)
        hit_mask = ray_depth[valid_indices] > depth_map[v[valid_indices], u[valid_indices]]
        hit_indices = valid_indices[hit_mask]
        ssr_map_flat[hit_indices, :] = img[v[hit_indices], u[hit_indices], :]
        reflection_dirs[hit_indices] = torch.tensor([0.0, 0.0, 0.0], device=normal_map.device)

        if False:
            ssr_map = ssr_map_flat.reshape(H, W, -1)
            import matplotlib.pyplot as plt
            import os
            path = "results/list_renderer/output/ssr_debug"
            os.makedirs(path, exist_ok=True)
            ray_depth_img = ray_depth.reshape(H, W).cpu().numpy()
            reflection_dirs_img = reflection_dirs.reshape(H, W, 3).cpu().numpy()
            reflection_dirs_img = (reflection_dirs_img + 1.0) / 2.0  # Normalize to [0, 1] for visualization
            max_depth = depth_map.max()
            min_depth = depth_map.min()
            fig = plt.figure(figsize=(10, 10))
            ax=fig.add_subplot(2, 2, 1)
            ax.imshow(depth_map.cpu().numpy(), cmap='viridis', vmin=min_depth, vmax=max_depth)
            ax.set_title(f"Depth Map Step {step}")
            ax.axis('off')
            ax=fig.add_subplot(2, 2, 2)
            ax.imshow(ray_depth_img, cmap='viridis', vmin=min_depth, vmax=max_depth)
            ax.set_title(f"Ray Depth Step {step}")
            ax.axis('off')

            ax=fig.add_subplot(2, 2, 3)
            ax.imshow(ssr_map.cpu().numpy(), cmap='viridis', vmin=0, vmax=1)
            ax.set_title(f"SSR Map Step {step}")
            ax.axis('off')

            view_dirs_img = view_dirs.reshape(H, W, 3).cpu().numpy()
            view_dirs_img = (view_dirs_img + 1.0) / 2.0  # Normalize to [0, 1] for visualization
            #ax=fig.add_subplot(2, 2, 3)
            #ax.imshow(view_dirs_img, cmap='viridis', vmin=-1, vmax=1)
            #ax.set_title(f"View Dirs Step {step}")
            #ax.axis('off')

            #ax=fig.add_subplot(2, 2, 4)
            #ax.imshow(normal_map.cpu().numpy(), cmap='viridis', vmin=-1, vmax=1)
            #ax.set_title(f"Normal Map Step {step}")
            #ax.axis('off')


            ax=fig.add_subplot(2, 2, 4)
            ax.imshow(reflection_dirs_img, cmap='viridis', vmin=-1, vmax=1)
            ax.set_title(f"Reflection Dirs Step {step}")
            ax.axis('off')

            plt.tight_layout()
            plt.savefig(f"{path}/ssr_debug_step_{step:04d}.png")
            plt.close(fig)
            #plt.imsave(f"{path}/ssr_map_step_{step:04d}.png", depth_map.cpu().numpy(), cmap='viridis')
            #plt.imsave(f"{path}/ssr_map_step_{step:04d}_2.png", ray_depth_img, cmap='viridis')
    
    #exit(0)
    ssr_map = ssr_map_flat.reshape(H, W, -1)
    return ssr_map       



def get_object_ssr(img, depth_map, normal_map, object_map, camera_c2w, K_T):
    H,W = normal_map.shape[0], normal_map.shape[1]
    tan_fovx = math.tan(math.atan(K_T[0, 2] / K_T[0, 0]))
    tan_fovy = math.tan(math.atan(K_T[1, 2] / K_T[1, 1]))
    # Get the reflection directions based on the camera and normal map
    c2w = torch.from_numpy(camera_c2w).float().to(normal_map.device)
    canonical_rays = get_canonical_rays(H=H, W=W, tan_fovx=tan_fovx, tan_fovy=tan_fovy).cuda()  # [HW, 3]
    norm = torch.norm(canonical_rays, p=2, dim=-1).reshape(H, W, 1).cuda()  # [H, W]
    
    view_dirs = -(
            (F.normalize(canonical_rays[:, None, :], p=2, dim=-1) * c2w[None, :3, :3])
            .sum(dim=-1)
            .reshape(H, W, 3)
        )  # [H, W, 3]
    print(f"view_dirs shape: {view_dirs.shape}, normal_map shape: {normal_map.shape}")

    view_dirs = view_dirs.reshape(-1, 3) * norm.reshape(-1, 1)
    view_dirs = F.normalize(view_dirs, p=2, dim=-1)
    view_dirs = view_dirs.reshape(H, W, 3)
    reflection_dirs = view_dirs - 2 * (view_dirs * normal_map) * normal_map  # [H, W, 3]
    #reflection_dirs = F.normalize(reflection_dirs, p=2, dim=-1)

    points = (
        -view_dirs.reshape(-1, 3) * depth_map.reshape(-1, 1) + c2w[:3, 3]
    ).contiguous()

    print(f"points shape: {points.shape}, reflection_dirs shape: {reflection_dirs.shape}")
    
    # now use SSR
    ssr_map_flat = torch.zeros_like(img).reshape(H*W,-1)
    
    reflection_dirs = -reflection_dirs.reshape(-1, 3)
    #reflection_dirs = reflection_dirs * norm.reshape(-1, 1)
    #reflection_dirs = F.normalize(reflection_dirs, p=2, dim=-1)
    points = points + reflection_dirs * 0.05
    c2w_inv = c2w.inverse().contiguous()
    camera_pos = c2w[:3, 3]
    for step in range(300):
        #ssr_map_flat = torch.zeros_like(img).reshape(H*W,-1)
        points = points + reflection_dirs * 0.1
        
        Q_1 = torch.cat([points, torch.ones(points.shape[0], 1, device=normal_map.device)], dim=-1)
        point_camera_space = (c2w_inv @ Q_1.T).T[:, :3]
        projected = (K_T @ point_camera_space.T).T
        uv = projected[:, :2] / projected[:, 2:3]
        u = uv[:, 0].round().long()
        v = uv[:, 1].round().long()
        #u = (x / w).int()
        #v = (y / w).int()
        #ray_depth = point_camera_space[:, 2]
        ray_depth = torch.norm(points - camera_pos, p=2, dim=-1)
        #ray_depth = ray_depth * norm.reshape(-1)
        valid_mask = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        valid_indices = torch.nonzero(valid_mask).squeeze(-1)
        hit_mask = ray_depth[valid_indices] > depth_map[v[valid_indices], u[valid_indices]]
        hit_indices = valid_indices[hit_mask]
        h_map, w_map = hit_indices // W, hit_indices % W
        obj_hit_mask = object_map[v[hit_indices], u[hit_indices], 0] > 0.5
        obj_hit_mask2 = abs(object_map[v[hit_indices], u[hit_indices], 0] - object_map[h_map, w_map, 0]) > 0.2
        obj_hit_mask = obj_hit_mask & obj_hit_mask2
        obj_hit_indices = hit_indices[obj_hit_mask]
        ssr_map_flat[obj_hit_indices, :] = img[v[obj_hit_indices], u[obj_hit_indices], :]
        reflection_dirs[hit_indices] = torch.tensor([0.0, 0.0, 0.0], device=normal_map.device)

        if False:
            ssr_map = ssr_map_flat.reshape(H, W, -1)
            import matplotlib.pyplot as plt
            import os
            path = "results/list_renderer/output/ssr_debug"
            os.makedirs(path, exist_ok=True)
            ray_depth_img = ray_depth.reshape(H, W).cpu().numpy()
            reflection_dirs_img = reflection_dirs.reshape(H, W, 3).cpu().numpy()
            reflection_dirs_img = (reflection_dirs_img + 1.0) / 2.0  # Normalize to [0, 1] for visualization
            max_depth = depth_map.max()
            min_depth = depth_map.min()
            fig = plt.figure(figsize=(10, 10))
            ax=fig.add_subplot(2, 2, 1)
            ax.imshow(depth_map.cpu().numpy(), cmap='viridis', vmin=min_depth, vmax=max_depth)
            ax.set_title(f"Depth Map Step {step}")
            ax.axis('off')
            ax=fig.add_subplot(2, 2, 2)
            ax.imshow(ray_depth_img, cmap='viridis', vmin=min_depth, vmax=max_depth)
            ax.set_title(f"Ray Depth Step {step}")
            ax.axis('off')

            ax=fig.add_subplot(2, 2, 3)
            ax.imshow(ssr_map.cpu().numpy(), cmap='viridis', vmin=0, vmax=1)
            ax.set_title(f"SSR Map Step {step}")
            ax.axis('off')

            view_dirs_img = view_dirs.reshape(H, W, 3).cpu().numpy()
            view_dirs_img = (view_dirs_img + 1.0) / 2.0  # Normalize to [0, 1] for visualization
            #ax=fig.add_subplot(2, 2, 3)
            #ax.imshow(view_dirs_img, cmap='viridis', vmin=-1, vmax=1)
            #ax.set_title(f"View Dirs Step {step}")
            #ax.axis('off')

            #ax=fig.add_subplot(2, 2, 4)
            #ax.imshow(normal_map.cpu().numpy(), cmap='viridis', vmin=-1, vmax=1)
            #ax.set_title(f"Normal Map Step {step}")
            #ax.axis('off')


            ax=fig.add_subplot(2, 2, 4)
            ax.imshow(reflection_dirs_img, cmap='viridis', vmin=-1, vmax=1)
            ax.set_title(f"Reflection Dirs Step {step}")
            ax.axis('off')

            plt.tight_layout()
            plt.savefig(f"{path}/ssr_debug_step_{step:04d}.png")
            plt.close(fig)
            #plt.imsave(f"{path}/ssr_map_step_{step:04d}.png", depth_map.cpu().numpy(), cmap='viridis')
            #plt.imsave(f"{path}/ssr_map_step_{step:04d}_2.png", ray_depth_img, cmap='viridis')
    
    #exit(0)
    ssr_map = ssr_map_flat.reshape(H, W, -1)
    return ssr_map       



