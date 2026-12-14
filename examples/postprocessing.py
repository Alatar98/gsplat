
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
        render_mode="D",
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

def getWorld2ViewTorch(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    Rt = torch.zeros((4, 4), device=R.device)
    Rt[:3, :3] = R[:3, :3].T
    Rt[:3, 3] = t
    Rt[3, 3] = 1.0
    return Rt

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

    bg_color = torch.zeros([3, res, res], device="cuda")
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
    zfar = FAR_PLANE
    znear = NEAR_PLANE
    projection_matrix = (
        getProjectionMatrix(znear=znear, zfar=zfar, fovX=np.pi * 0.5, fovY=np.pi * 0.5)
        .transpose(0, 1)
        .cuda()
    )

    depth_cubemap = []
    for r_idx, rotation in enumerate(rotations):
        c2w = rotation
        c2w[:3, 3] = torch.tensor(position).cuda()
        #w2c = torch.inverse(c2w)
        #T = w2c[:3, 3]
        #R = w2c[:3, :3].T
        #world_view_transform = getWorld2ViewTorch(R, T).transpose(0, 1)
        #full_proj_transform = (
        #    world_view_transform.unsqueeze(0).bmm(projection_matrix.unsqueeze(0))
        #).squeeze(0)
        #camera_center = world_view_transform.inverse()[3, :3]
        K = torch.tensor(
            [
                [res / 2.0, 0.0, res / 2.0],
                [0.0, res / 2.0, res / 2.0],
                [0.0, 0.0, 1.0],
            ],
            device=gaussians["means"].device,
        )


        depth_map = get_depth_map(gaussians, c2w.cpu().numpy(), K).squeeze(-1)  # [H, W]
        #depth_map = get_depth_map(gaussians, full_proj_transform.cpu().numpy(), K).squeeze(-1)  # [H, W]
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



def get_lighting(gaussian_scene, light_position, c2w, K) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Add lighting to the rendered image.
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
        (F.normalize(canonical_rays[:, None, :], p=2, dim=-1) * c2w[None, :3, :3])  # [HW, 3, 3]
        .sum(dim=-1)
        .reshape(H, W, 3)
    )  # [H, W, 3]

    points = (
        -view_dirs.reshape(-1, 3) * norm.reshape(-1, 1) * depth_map.reshape(-1, 1) + c2w[:3, 3]
    ).contiguous()  # [HW, 3]
    depth_cubemap = get_depth_cubemap(
        gaussians=gaussian_scene.splats, position=light_position, res=256
    )  # [6, res, res, 1]
    light_position_t = torch.tensor(light_position, dtype=torch.float32)
    to_light = (light_position_t[None, ...] - points).reshape(H, W, 3)  # [H, W, 3]
    distance_to_light = torch.norm(to_light, p=2, dim=-1).reshape(H, W, 1).cuda()
    query_dirs = F.normalize(-to_light, p=2, dim=-1)  # [H, W, 3]
    #print(distance_to_light)
    query_dirs = query_dirs.cuda()
    query_dirs = query_dirs.to(torch.float32)
    #print("Query dirs shape: ", query_dirs.shape)
    #closest_depth = torch.nn.functional.grid_sample(
    #    depth_cubemap[None, ...], query_dirs[None, ...].contiguous(), mode="bilinear", padding_mode="zeros", align_corners=False
    #)
    closest_depth = sample_cubemap_torch(depth_cubemap, query_dirs.squeeze(0))
    #print("Closest depth shape: ", closest_depth.shape)

    #closest_depth = dr.texture(
    #    depth_cubemap[None, ...],
    #    query_dirs[None, ...].contiguous(),
    #    filter_mode="linear",
    #    filter_mode="nearest",
    #    boundary_mode="cube",
    #)[
    #    0
    #]  # [H, W, 1]

    threshold = 2e-1
    #threshold = 1e-2
    shadow = (distance_to_light - threshold > closest_depth).float().permute(2, 0, 1)



    #print("Returning a shadow map with shape: ", shadow.shape)
    
    return shadow, distance_to_light, closest_depth, depth_cubemap



def get_metallic_map():
    pass

def get_reflections():
    pass


