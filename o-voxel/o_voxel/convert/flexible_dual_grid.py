from typing import *
import numpy as np
import torch
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
import networkx as nx
from get_table import get_qmc_table
from .. import _C

__all__ = [
    "mesh_to_flexible_dual_grid",
    "flexible_dual_grid_to_mesh",
    "flexible_dual_grid_to_mesh_with_normal",
    "mesh_to_flexible_dual_grid_uni",
    "flexible_dual_grid_to_mesh_modify",
    "flexible_dual_grid_to_mesh_native",
    "flexible_dual_grid_to_mesh_field"
]


def _init_hashmap(grid_size, capacity, device):
    VOL = (grid_size[0] * grid_size[1] * grid_size[2]).item()
        
    # If the number of elements in the tensor is less than 2^32, use uint32 as the hashmap type, otherwise use uint64.
    if VOL < 2**32:
        hashmap_keys = torch.full((capacity,), torch.iinfo(torch.uint32).max, dtype=torch.uint32, device=device)
    elif VOL < 2**64:
        hashmap_keys = torch.full((capacity,), torch.iinfo(torch.uint64).max, dtype=torch.uint64, device=device)
    else:
        raise ValueError(f"The spatial size is too large to fit in a hashmap. Get volumn {VOL} > 2^64.")

    hashmap_vals = torch.empty((capacity,), dtype=torch.uint32, device=device)
    
    return hashmap_keys, hashmap_vals


@torch.no_grad()
def mesh_to_flexible_dual_grid(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    voxel_size: Union[float, list, tuple, np.ndarray, torch.Tensor] = None,
    grid_size: Union[int, list, tuple, np.ndarray, torch.Tensor] = None,
    aabb: Union[list, tuple, np.ndarray, torch.Tensor] = None,
    face_weight: float = 1.0,
    boundary_weight: float = 1.0,
    regularization_weight: float = 0.1,
    timing: bool = False,
) -> Union[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Voxelize a mesh into a sparse voxel grid.
    
    Args:
        vertices (torch.Tensor): The vertices of the mesh.
        faces (torch.Tensor): The faces of the mesh.
        voxel_size (float, list, tuple, np.ndarray, torch.Tensor): The size of each voxel.
        grid_size (int, list, tuple, np.ndarray, torch.Tensor): The size of the grid.
            NOTE: One of voxel_size and grid_size must be provided.
        aabb (list, tuple, np.ndarray, torch.Tensor): The axis-aligned bounding box of the mesh.
            If not provided, it will be computed automatically.
        face_weight (float): The weight of the face term in the QEF when solving the dual vertices.
        boundary_weight (float): The weight of the boundary term in the QEF when solving the dual vertices.
        regularization_weight (float): The weight of the regularization term in the QEF when solving the dual vertices.
        timing (bool): Whether to time the voxelization process.
        
    Returns:
        torch.Tensor: The indices of the voxels that are occupied by the mesh.
            The shape of the tensor is (N, 3), where N is the number of occupied voxels.
        torch.Tensor: The dual vertices of the mesh.
        torch.Tensor: The intersected flag of each voxel.
    """
    
    # Load mesh
    vertices = vertices.float()
    faces = faces.int()

    # Voxelize settings
    assert voxel_size is not None or grid_size is not None, "Either voxel_size or grid_size must be provided"

    if voxel_size is not None:
        if isinstance(voxel_size, float):
            voxel_size = [voxel_size, voxel_size, voxel_size]
        if isinstance(voxel_size, (list, tuple)):
            voxel_size = np.array(voxel_size)
        if isinstance(voxel_size, np.ndarray):
            voxel_size = torch.tensor(voxel_size, dtype=torch.float32)
        assert isinstance(voxel_size, torch.Tensor), f"voxel_size must be a float, list, tuple, np.ndarray, or torch.Tensor, but got {type(voxel_size)}"
        assert voxel_size.dim() == 1, f"voxel_size must be a 1D tensor, but got {voxel_size.shape}"
        assert voxel_size.size(0) == 3, f"voxel_size must have 3 elements, but got {voxel_size.size(0)}"

    if grid_size is not None:
        if isinstance(grid_size, int):
            grid_size = [grid_size, grid_size, grid_size]
        if isinstance(grid_size, (list, tuple)):
            grid_size = np.array(grid_size)
        if isinstance(grid_size, np.ndarray):
            grid_size = torch.tensor(grid_size, dtype=torch.int32)
        assert isinstance(grid_size, torch.Tensor), f"grid_size must be an int, list, tuple, np.ndarray, or torch.Tensor, but got {type(grid_size)}"
        assert grid_size.dim() == 1, f"grid_size must be a 1D tensor, but got {grid_size.shape}"
        assert grid_size.size(0) == 3, f"grid_size must have 3 elements, but got {grid_size.size(0)}"

    if aabb is not None:
        if isinstance(aabb, (list, tuple)):
            aabb = np.array(aabb)
        if isinstance(aabb, np.ndarray):
            aabb = torch.tensor(aabb, dtype=torch.float32)
        assert isinstance(aabb, torch.Tensor), f"aabb must be a list, tuple, np.ndarray, or torch.Tensor, but got {type(aabb)}"
        assert aabb.dim() == 2, f"aabb must be a 2D tensor, but got {aabb.shape}"
        assert aabb.size(0) == 2, f"aabb must have 2 rows, but got {aabb.size(0)}"
        assert aabb.size(1) == 3, f"aabb must have 3 columns, but got {aabb.size(1)}"

    # Auto adjust aabb
    if aabb is None:
        min_xyz = vertices.min(dim=0).values
        max_xyz = vertices.max(dim=0).values
        
        if voxel_size is not None:
            padding = torch.ceil((max_xyz - min_xyz) / voxel_size) * voxel_size - (max_xyz - min_xyz)
            min_xyz -= padding * 0.5
            max_xyz += padding * 0.5
        if grid_size is not None:
            padding = (max_xyz - min_xyz) / (grid_size - 1)
            min_xyz -= padding * 0.5
            max_xyz += padding * 0.5

        aabb = torch.stack([min_xyz, max_xyz], dim=0).float().cuda()

    # Fill voxel size or grid size
    if voxel_size is None:
        voxel_size = (aabb[1] - aabb[0]) / grid_size
    if grid_size is None:
        grid_size = ((aabb[1] - aabb[0]) / voxel_size).round().int()
        
    # subdivide mesh
    vertices = vertices - aabb[0].reshape(1, 3)
    grid_range = torch.stack([torch.zeros_like(grid_size), grid_size], dim=0).int()
    
    ret = _C.mesh_to_flexible_dual_grid_cpu(
        vertices,
        faces,
        voxel_size,
        grid_range,
        face_weight,
        boundary_weight,
        regularization_weight,
        timing,
    )
    
    return ret

@torch.no_grad()
def mesh_to_flexible_dual_grid_uni(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    face_partid: torch.Tensor,
    voxel_size: Union[float, list, tuple, np.ndarray, torch.Tensor] = None,
    grid_size: Union[int, list, tuple, np.ndarray, torch.Tensor] = None,
    aabb: Union[list, tuple, np.ndarray, torch.Tensor] = None,
    face_weight: float = 1.0,
    boundary_weight: float = 1.0,
    regularization_weight: float = 0.1,
    timing: bool = False,
    max_parts: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Voxelize a mesh with per-part voxel BDF and legacy per-edge BDF.

    Args:
        vertices (torch.Tensor): CPU mesh vertices, shape (V, 3).
        faces (torch.Tensor): CPU triangle indices, shape (F, 3).
        face_partid (torch.Tensor): CPU integer part IDs in [0, 255], shape (F,).
        max_parts (int): Slots per voxel, in [1, 256], default 8. Overflow raises.
            IDs occupy slots in first-encounter order; BDF uses the same order.
        voxel_size (float, list, tuple, np.ndarray, torch.Tensor): The size of each voxel.
        grid_size (int, list, tuple, np.ndarray, torch.Tensor): The size of the grid.
            NOTE: One of voxel_size and grid_size must be provided.
        aabb (list, tuple, np.ndarray, torch.Tensor): The axis-aligned bounding box of the mesh.
            If not provided, it will be computed automatically.
        face_weight (float): Enables the face QEF term when positive.
        boundary_weight (float): The weight of the boundary term in the QEF.
        regularization_weight (float): The weight of the regularization term in the QEF.
        timing (bool): Whether to time the voxelization process.

    Returns (all CPU tensors, in order):
        coords: (N, 3), int32.
        dual_vertices: (N, 3), float32, relative to the AABB minimum.
        intersected: (N, 3), bool, legacy edge intersection flags.
        intersect_match: (N, 3), int32, legacy vertex match counts.
        intersect_field: (N, 3), float32, raw per-edge BDF means.
        part_normal: (N, max_parts, 3), float32, aligned with part_ids. Unit face
            normals use the same four-neighbor intersection samples as part_bdf,
            accumulated per part and normalized only after averaging. Empty slots
            and mean normals with norm <= 1e-8 are zero vectors.
        part_ids: (N, max_parts), int32, unique part IDs with -1 padding.
        part_bdf: (N, max_parts), float32, per-part intersection-sample means
            in [1/3, 1], with 0 padding; no normalization or peak override.
        part_match: (N, max_parts), bool, marks dual vertices selected by
            original vertices of the same part via exact Euclidean nearest neighbor.
            Shared vertices participate in every incident part; multiple vertices
            may select one slot. Exact ties select the smallest flattened slot index.
            Padding is false; parts without sampled voxels have no matches.
            This mask does not modify part_bdf.
    """

    if vertices.device.type != "cpu" or faces.device.type != "cpu":
        raise ValueError("mesh_to_flexible_dual_grid_uni requires CPU mesh tensors")
    if not isinstance(face_partid, torch.Tensor):
        raise TypeError("face_partid must be an integer tensor of shape (F,)")
    if face_partid.device.type != "cpu":
        raise ValueError("face_partid must be a CPU tensor")
    if face_partid.ndim != 1 or face_partid.shape[0] != faces.shape[0]:
        raise ValueError("face_partid must have shape (F,), one ID per face")
    if face_partid.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise TypeError("face_partid must have an integer dtype")
    face_partid = face_partid.long().contiguous()
    if face_partid.numel() and ((face_partid < 0) | (face_partid > 255)).any().item():
        raise ValueError("face_partid values must be in [0, 255]")
    if isinstance(max_parts, bool) or not isinstance(max_parts, int) or not 1 <= max_parts <= 256:
        raise ValueError("max_parts must be an integer in [1, 256]")
    vertices = vertices.float().contiguous()
    faces = faces.int().contiguous()

    # Voxelize settings
    assert voxel_size is not None or grid_size is not None, "Either voxel_size or grid_size must be provided"

    if voxel_size is not None:
        if isinstance(voxel_size, float):
            voxel_size = [voxel_size, voxel_size, voxel_size]
        if isinstance(voxel_size, (list, tuple)):
            voxel_size = np.array(voxel_size)
        if isinstance(voxel_size, np.ndarray):
            voxel_size = torch.tensor(voxel_size, dtype=torch.float32)
        assert isinstance(voxel_size, torch.Tensor), f"voxel_size must be a float, list, tuple, np.ndarray, or torch.Tensor, but got {type(voxel_size)}"
        assert voxel_size.dim() == 1, f"voxel_size must be a 1D tensor, but got {voxel_size.shape}"
        assert voxel_size.size(0) == 3, f"voxel_size must have 3 elements, but got {voxel_size.size(0)}"

    if grid_size is not None:
        if isinstance(grid_size, int):
            grid_size = [grid_size, grid_size, grid_size]
        if isinstance(grid_size, (list, tuple)):
            grid_size = np.array(grid_size)
        if isinstance(grid_size, np.ndarray):
            grid_size = torch.tensor(grid_size, dtype=torch.int32)
        assert isinstance(grid_size, torch.Tensor), f"grid_size must be an int, list, tuple, np.ndarray, or torch.Tensor, but got {type(grid_size)}"
        assert grid_size.dim() == 1, f"grid_size must be a 1D tensor, but got {grid_size.shape}"
        assert grid_size.size(0) == 3, f"grid_size must have 3 elements, but got {grid_size.size(0)}"

    if aabb is not None:
        if isinstance(aabb, (list, tuple)):
            aabb = np.array(aabb)
        if isinstance(aabb, np.ndarray):
            aabb = torch.tensor(aabb, dtype=torch.float32)
        assert isinstance(aabb, torch.Tensor), f"aabb must be a list, tuple, np.ndarray, or torch.Tensor, but got {type(aabb)}"
        assert aabb.dim() == 2, f"aabb must be a 2D tensor, but got {aabb.shape}"
        assert aabb.size(0) == 2, f"aabb must have 2 rows, but got {aabb.size(0)}"
        assert aabb.size(1) == 3, f"aabb must have 3 columns, but got {aabb.size(1)}"

    # Auto adjust aabb
    if aabb is None:
        min_xyz = vertices.min(dim=0).values
        max_xyz = vertices.max(dim=0).values
        
        if voxel_size is not None:
            padding = torch.ceil((max_xyz - min_xyz) / voxel_size) * voxel_size - (max_xyz - min_xyz)
            min_xyz -= padding * 0.5
            max_xyz += padding * 0.5
        if grid_size is not None:
            padding = (max_xyz - min_xyz) / (grid_size - 1)
            min_xyz -= padding * 0.5
            max_xyz += padding * 0.5

        aabb = torch.stack([min_xyz, max_xyz], dim=0).float()

    # Fill voxel size or grid size
    if voxel_size is None:
        voxel_size = (aabb[1] - aabb[0]) / grid_size
    if grid_size is None:
        grid_size = ((aabb[1] - aabb[0]) / voxel_size).round().int()

    vertices = (vertices - aabb[0].reshape(1, 3)).contiguous()
    grid_range = torch.stack([torch.zeros_like(grid_size), grid_size], dim=0).int().contiguous()

    ret = _C.mesh_to_flexible_dual_grid_uni_cpu(
        vertices,
        faces,
        face_partid,
        voxel_size.float().contiguous(),
        grid_range,
        face_weight,
        boundary_weight,
        regularization_weight,
        timing,
        max_parts,
    )
    
    return ret


def flexible_dual_grid_to_mesh(
    coords: torch.Tensor,
    dual_vertices: torch.Tensor,
    intersected_flag: torch.Tensor,
    split_weight: Union[torch.Tensor, None],
    aabb: Union[list, tuple, np.ndarray, torch.Tensor],
    voxel_size: Union[float, list, tuple, np.ndarray, torch.Tensor] = None,
    grid_size: Union[int, list, tuple, np.ndarray, torch.Tensor] = None,
    train: bool = False,
):
    """
    Extract mesh from sparse voxel structures using flexible dual grid.
    
    Args:
        coords (torch.Tensor): The coordinates of the voxels.
        dual_vertices (torch.Tensor): The dual vertices.
        intersected_flag (torch.Tensor): The intersected flag.
        split_weight (torch.Tensor): The split weight of each dual quad. If None, the algorithm
            will split based on minimum angle.
        aabb (list, tuple, np.ndarray, torch.Tensor): The axis-aligned bounding box of the mesh.
        voxel_size (float, list, tuple, np.ndarray, torch.Tensor): The size of each voxel.
        grid_size (int, list, tuple, np.ndarray, torch.Tensor): The size of the grid.
            NOTE: One of voxel_size and grid_size must be provided.
        train (bool): Whether to use training mode.
        
    Returns:
        vertices (torch.Tensor): The vertices of the mesh.
        faces (torch.Tensor): The faces of the mesh.
    """
    # 缓存设备变化时重新创建索引张量，防止跨 GPU 调用设备不一致。
    for name in ("edge_neighbor_voxel_offset", "quad_split_1", "quad_split_2", "quad_split_train"):
        cached = getattr(flexible_dual_grid_to_mesh, name, None)
        if cached is not None and cached.device != coords.device:
            delattr(flexible_dual_grid_to_mesh, name)
    if not hasattr(flexible_dual_grid_to_mesh, "edge_neighbor_voxel_offset"):
        flexible_dual_grid_to_mesh.edge_neighbor_voxel_offset = torch.tensor([
            [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],     # x-axis
            [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],     # y-axis
            [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],     # z-axis
        ], dtype=torch.int, device=coords.device).unsqueeze(0)
    if not hasattr(flexible_dual_grid_to_mesh, "quad_split_1"):
        flexible_dual_grid_to_mesh.quad_split_1 = torch.tensor([0, 1, 2, 0, 2, 3], dtype=torch.long, device=coords.device, requires_grad=False)
    if not hasattr(flexible_dual_grid_to_mesh, "quad_split_2"):
        flexible_dual_grid_to_mesh.quad_split_2 = torch.tensor([0, 1, 3, 3, 1, 2], dtype=torch.long, device=coords.device, requires_grad=False)
    if not hasattr(flexible_dual_grid_to_mesh, "quad_split_train"):
        flexible_dual_grid_to_mesh.quad_split_train = torch.tensor([0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4], dtype=torch.long, device=coords.device, requires_grad=False)

    # AABB
    if isinstance(aabb, (list, tuple)):
        aabb = np.array(aabb)
    if isinstance(aabb, np.ndarray):
        aabb = torch.tensor(aabb, dtype=torch.float32, device=coords.device)
    assert isinstance(aabb, torch.Tensor), f"aabb must be a list, tuple, np.ndarray, or torch.Tensor, but got {type(aabb)}"
    assert aabb.dim() == 2, f"aabb must be a 2D tensor, but got {aabb.shape}"
    assert aabb.size(0) == 2, f"aabb must have 2 rows, but got {aabb.size(0)}"
    assert aabb.size(1) == 3, f"aabb must have 3 columns, but got {aabb.size(1)}"

    # Voxel size
    if voxel_size is not None:
        if isinstance(voxel_size, float):
            voxel_size = [voxel_size, voxel_size, voxel_size]
        if isinstance(voxel_size, (list, tuple)):
            voxel_size = np.array(voxel_size)
        if isinstance(voxel_size, np.ndarray):
            voxel_size = torch.tensor(voxel_size, dtype=torch.float32, device=coords.device)
        grid_size = ((aabb[1] - aabb[0]) / voxel_size).round().int()
    else:
        assert grid_size is not None, "Either voxel_size or grid_size must be provided"
        if isinstance(grid_size, int):
            grid_size = [grid_size, grid_size, grid_size]
        if isinstance(grid_size, (list, tuple)):
            grid_size = np.array(grid_size)
        if isinstance(grid_size, np.ndarray):
            grid_size = torch.tensor(grid_size, dtype=torch.int32, device=coords.device)
        voxel_size = (aabb[1] - aabb[0]) / grid_size
    assert isinstance(voxel_size, torch.Tensor), f"voxel_size must be a float, list, tuple, np.ndarray, or torch.Tensor, but got {type(voxel_size)}"
    assert voxel_size.dim() == 1, f"voxel_size must be a 1D tensor, but got {voxel_size.shape}"
    assert voxel_size.size(0) == 3, f"voxel_size must have 3 elements, but got {voxel_size.size(0)}"
    assert isinstance(grid_size, torch.Tensor), f"grid_size must be an int, list, tuple, np.ndarray, or torch.Tensor, but got {type(grid_size)}"
    assert grid_size.dim() == 1, f"grid_size must be a 1D tensor, but got {grid_size.shape}"
    assert grid_size.size(0) == 3, f"grid_size must have 3 elements, but got {grid_size.size(0)}"

    # Extract mesh
    N = dual_vertices.shape[0]
    mesh_vertices = (coords.float() + dual_vertices) / (2 * N) - 0.5

    # Store active voxels into hashmap
    hashmap = _init_hashmap(grid_size, 2 * N, device=coords.device)
    _C.hashmap_insert_3d_idx_as_val_cuda(*hashmap, torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=-1), *grid_size.tolist())

    # Find connected voxels
    edge_neighbor_voxel = coords.reshape(N, 1, 1, 3) + flexible_dual_grid_to_mesh.edge_neighbor_voxel_offset      # (N, 3, 4, 3)
    connected_voxel = edge_neighbor_voxel[intersected_flag]                           # (M, 4, 3)
    M = connected_voxel.shape[0]
    connected_voxel_hash_key = torch.cat([
        torch.zeros((M * 4, 1), dtype=torch.int, device=coords.device),
        connected_voxel.reshape(-1, 3)
    ], dim=1)
    connected_voxel_indices = _C.hashmap_lookup_3d_cuda(*hashmap, connected_voxel_hash_key, *grid_size.tolist()).reshape(M, 4).int()
    connected_voxel_valid = (connected_voxel_indices != 0xffffffff).all(dim=1)
    quad_indices = connected_voxel_indices[connected_voxel_valid].int()                             # (L, 4)
    L = quad_indices.shape[0]

    # Construct triangles
    if not train:
        mesh_vertices = (coords.float() + dual_vertices) * voxel_size + aabb[0].reshape(1, 3)
        if split_weight is None:
            # 比较两种切分的真实三角形单位法向，选择夹角更小的一组。
            def split_alignment(indices):
                triangles = mesh_vertices[indices.long()].reshape(-1, 2, 3, 3)
                normals = torch.cross(triangles[:, :, 1] - triangles[:, :, 0],
                                      triangles[:, :, 2] - triangles[:, :, 0], dim=-1)
                lengths = torch.linalg.vector_norm(normals, dim=-1, keepdim=True)
                normals = normals / lengths.clamp_min(1e-20)
                alignment = (normals[:, 0] * normals[:, 1]).sum(dim=-1, keepdim=True)
                valid = (lengths > 1e-20).all(dim=1)
                return torch.where(valid, alignment, torch.full_like(alignment, -2))

            triangles_0 = quad_indices[:, flexible_dual_grid_to_mesh.quad_split_1]
            triangles_1 = quad_indices[:, flexible_dual_grid_to_mesh.quad_split_2]
            mesh_triangles = torch.where(split_alignment(triangles_0) >= split_alignment(triangles_1),
                                         triangles_0, triangles_1).reshape(-1, 3)
        else:
            split_weight_ws = split_weight[quad_indices]
            split_weight_ws_02 = split_weight_ws[:, 0] * split_weight_ws[:, 2]
            split_weight_ws_13 = split_weight_ws[:, 1] * split_weight_ws[:, 3]
            mesh_triangles = torch.where(
                split_weight_ws_02 > split_weight_ws_13,
                quad_indices[:, flexible_dual_grid_to_mesh.quad_split_1],
                quad_indices[:, flexible_dual_grid_to_mesh.quad_split_2]
            ).reshape(-1, 3)
    else:
        assert split_weight is not None, "split_weight must be provided in training mode"
        mesh_vertices = (coords.float() + dual_vertices) * voxel_size + aabb[0].reshape(1, 3)
        quad_vs = mesh_vertices[quad_indices]
        mean_v02 = (quad_vs[:, 0] + quad_vs[:, 2]) / 2
        mean_v13 = (quad_vs[:, 1] + quad_vs[:, 3]) / 2
        split_weight_ws = split_weight[quad_indices]
        split_weight_ws_02 = split_weight_ws[:, 0] * split_weight_ws[:, 2]
        split_weight_ws_13 = split_weight_ws[:, 1] * split_weight_ws[:, 3]
        mid_vertices = (
            split_weight_ws_02 * mean_v02 +
            split_weight_ws_13 * mean_v13
        ) / (split_weight_ws_02 + split_weight_ws_13)
        mesh_vertices = torch.cat([mesh_vertices, mid_vertices], dim=0)
        quad_indices = torch.cat([quad_indices, torch.arange(N, N + L, device='cuda').unsqueeze(1)], dim=1)
        mesh_triangles = quad_indices[:, flexible_dual_grid_to_mesh.quad_split_train].reshape(-1, 3)
    
    return mesh_vertices, mesh_triangles


def _fill_zero_normals_via_neighbors(
    vertex_normals: torch.Tensor,
    triangles: torch.Tensor,
    max_iters: int = 4,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fill in (0, 0, 0) per-vertex normals by averaging non-zero normals from
    mesh-adjacent vertices, iterating until convergence or ``max_iters``.

    A vertex is considered "invalid" iff its normal length < ``eps``. For each
    invalid vertex, we gather all normals of the vertices it shares an edge
    with (via ``triangles``), sum only the valid ones, then re-normalize. If
    a component remains invalid after ``max_iters`` iterations (isolated pocket
    of all-zero normals), its normal is left as (0, 0, 0) and the caller (or
    the OBJ writer) will fall back to grey.

    :param vertex_normals: (V, 3) float, per-vertex normal
    :param triangles:       (F, 3) long, triangle vertex indices
    :param max_iters:       max propagation iterations
    :param eps:             length threshold below which a normal is invalid
    :return:                (V, 3) float, patched per-vertex normal
    """
    if vertex_normals.numel() == 0 or triangles.numel() == 0:
        return vertex_normals

    V = vertex_normals.shape[0]
    device = vertex_normals.device
    dtype = vertex_normals.dtype
    tri_long = triangles.to(dtype=torch.long)

    # Build undirected edges (both directions) so scatter_add can sum both
    # neighbors of an edge into either endpoint.
    e01 = tri_long[:, [0, 1]]
    e12 = tri_long[:, [1, 2]]
    e20 = tri_long[:, [2, 0]]
    edges = torch.cat([e01, e12, e20], dim=0)                        # (3F, 2)
    edges_undirected = torch.cat([edges, edges.flip(1)], dim=0)      # (6F, 2)
    src = edges_undirected[:, 0]                                     # neighbor index
    dst = edges_undirected[:, 1]                                     # this vertex

    normals = vertex_normals.clone()
    for _ in range(max_iters):
        n_len = normals.norm(dim=1)
        invalid_mask = n_len < eps
        if not bool(invalid_mask.any()):
            break

        valid_mask = ~invalid_mask
        # A neighbor contributes only if its own normal is valid.
        valid_at_src = valid_mask[src]                                # (E,)
        contrib = normals[src] * valid_at_src.to(dtype=dtype).unsqueeze(1)

        summed = torch.zeros((V, 3), dtype=dtype, device=device)
        summed.index_add_(0, dst, contrib)

        # Only update the invalid vertices (leave valid ones untouched).
        summed_len = summed.norm(dim=1, keepdim=True)
        can_fill = (summed_len.squeeze(1) > eps) & invalid_mask
        if not bool(can_fill.any()):
            break

        new_normals = summed / summed_len.clamp_min(eps)
        # Where can_fill, replace; else keep original (either valid or still-zero).
        normals = torch.where(can_fill.unsqueeze(1), new_normals, normals)

    return normals


def flexible_dual_grid_to_mesh_with_normal(
    coords: torch.Tensor,
    dual_vertices: torch.Tensor,
    dual_vertices_normal: torch.Tensor,
    intersected_flag: torch.Tensor,
    split_weight: Union[torch.Tensor, None],
    aabb: Union[list, tuple, np.ndarray, torch.Tensor],
    voxel_size: Union[float, list, tuple, np.ndarray, torch.Tensor] = None,
    grid_size: Union[int, list, tuple, np.ndarray, torch.Tensor] = None,
    train: bool = False,
):
    """
    Same as ``flexible_dual_grid_to_mesh`` but additionally returns a per-vertex normal.

    The first ``N`` mesh vertices are one-to-one with the ``N`` voxels, so their normals
    are taken directly from ``dual_vertices_normal``. In training mode, ``L`` extra "mid"
    vertices are appended (one per quad). Their normal is the (re-normalized) mean of the
    4 corner dual-vertex normals of that quad.

    Args:
        coords (torch.Tensor):                (N, 3) int voxel coordinates.
        dual_vertices (torch.Tensor):         (N, 3) float dual vertices in voxel-local [0, 1].
        dual_vertices_normal (torch.Tensor):  (N, 3) float per-voxel unit normal
                                              (components in [-1, 1]; may be (0, 0, 0) for invalid).
        intersected_flag (torch.Tensor):      (N, 3) bool.
        split_weight (torch.Tensor | None):   quad split weight; if None, chosen by min-angle.
        aabb / voxel_size / grid_size / train: same as ``flexible_dual_grid_to_mesh``.

    Returns:
        mesh_vertices (torch.Tensor):        (V, 3) float
        mesh_triangles (torch.Tensor):       (F, 3) long
        mesh_vertex_normals (torch.Tensor):  (V, 3) float, unit-length or (0, 0, 0) for invalid
    """
    # Static tensors (shared with flexible_dual_grid_to_mesh to avoid duplication)
    if not hasattr(flexible_dual_grid_to_mesh, "edge_neighbor_voxel_offset"):
        flexible_dual_grid_to_mesh.edge_neighbor_voxel_offset = torch.tensor([
            [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],     # x-axis
            [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],     # y-axis
            [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],     # z-axis
        ], dtype=torch.int, device=coords.device).unsqueeze(0)
    if not hasattr(flexible_dual_grid_to_mesh, "quad_split_1"):
        flexible_dual_grid_to_mesh.quad_split_1 = torch.tensor([0, 1, 2, 0, 2, 3], dtype=torch.long, device=coords.device, requires_grad=False)
    if not hasattr(flexible_dual_grid_to_mesh, "quad_split_2"):
        flexible_dual_grid_to_mesh.quad_split_2 = torch.tensor([0, 1, 3, 3, 1, 2], dtype=torch.long, device=coords.device, requires_grad=False)
    if not hasattr(flexible_dual_grid_to_mesh, "quad_split_train"):
        flexible_dual_grid_to_mesh.quad_split_train = torch.tensor([0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4], dtype=torch.long, device=coords.device, requires_grad=False)

    # AABB
    if isinstance(aabb, (list, tuple)):
        aabb = np.array(aabb)
    if isinstance(aabb, np.ndarray):
        aabb = torch.tensor(aabb, dtype=torch.float32, device=coords.device)
    assert isinstance(aabb, torch.Tensor), f"aabb must be a list, tuple, np.ndarray, or torch.Tensor, but got {type(aabb)}"
    assert aabb.dim() == 2 and aabb.size(0) == 2 and aabb.size(1) == 3, f"aabb must be a (2, 3) tensor, but got {aabb.shape}"

    # Voxel size / grid size
    if voxel_size is not None:
        if isinstance(voxel_size, float):
            voxel_size = [voxel_size, voxel_size, voxel_size]
        if isinstance(voxel_size, (list, tuple)):
            voxel_size = np.array(voxel_size)
        if isinstance(voxel_size, np.ndarray):
            voxel_size = torch.tensor(voxel_size, dtype=torch.float32, device=coords.device)
        grid_size = ((aabb[1] - aabb[0]) / voxel_size).round().int()
    else:
        assert grid_size is not None, "Either voxel_size or grid_size must be provided"
        if isinstance(grid_size, int):
            grid_size = [grid_size, grid_size, grid_size]
        if isinstance(grid_size, (list, tuple)):
            grid_size = np.array(grid_size)
        if isinstance(grid_size, np.ndarray):
            grid_size = torch.tensor(grid_size, dtype=torch.int32, device=coords.device)
        voxel_size = (aabb[1] - aabb[0]) / grid_size
    assert isinstance(voxel_size, torch.Tensor) and voxel_size.dim() == 1 and voxel_size.size(0) == 3
    assert isinstance(grid_size, torch.Tensor) and grid_size.dim() == 1 and grid_size.size(0) == 3

    # Sanity check on the new normal input
    assert dual_vertices_normal.dim() == 2 and dual_vertices_normal.size(1) == 3, \
        f"dual_vertices_normal must be (N, 3), but got {dual_vertices_normal.shape}"
    assert dual_vertices_normal.size(0) == dual_vertices.size(0), \
        f"dual_vertices_normal and dual_vertices must have the same N, but got {dual_vertices_normal.size(0)} vs {dual_vertices.size(0)}"

    # Build vertices (world coords) and per-vertex normal (first-N block)
    N = dual_vertices.shape[0]
    mesh_vertices = (coords.float() + dual_vertices) * voxel_size + aabb[0].reshape(1, 3)   # (N, 3)
    mesh_vertex_normals = dual_vertices_normal.to(dtype=mesh_vertices.dtype)                # (N, 3)

    # Store active voxels into hashmap
    hashmap = _init_hashmap(grid_size, 2 * N, device=coords.device)
    _C.hashmap_insert_3d_idx_as_val_cuda(*hashmap, torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=-1), *grid_size.tolist())

    # Find connected voxels around each intersected edge
    edge_neighbor_voxel = coords.reshape(N, 1, 1, 3) + flexible_dual_grid_to_mesh.edge_neighbor_voxel_offset      # (N, 3, 4, 3)
    connected_voxel = edge_neighbor_voxel[intersected_flag]                                                       # (M, 4, 3)
    M = connected_voxel.shape[0]
    connected_voxel_hash_key = torch.cat([
        torch.zeros((M * 4, 1), dtype=torch.int, device=coords.device),
        connected_voxel.reshape(-1, 3)
    ], dim=1)
    connected_voxel_indices = _C.hashmap_lookup_3d_cuda(*hashmap, connected_voxel_hash_key, *grid_size.tolist()).reshape(M, 4).int()
    connected_voxel_valid = (connected_voxel_indices != 0xffffffff).all(dim=1)
    quad_indices = connected_voxel_indices[connected_voxel_valid].int()                                            # (L, 4)
    L = quad_indices.shape[0]

    # Construct triangles
    if not train:
        if split_weight is None:
            # if split 1
            atempt_triangles_0 = quad_indices[:, flexible_dual_grid_to_mesh.quad_split_1]
            normals0 = torch.cross(mesh_vertices[atempt_triangles_0[:, 1]] - mesh_vertices[atempt_triangles_0[:, 0]], mesh_vertices[atempt_triangles_0[:, 2]] - mesh_vertices[atempt_triangles_0[:, 0]])
            normals1 = torch.cross(mesh_vertices[atempt_triangles_0[:, 2]] - mesh_vertices[atempt_triangles_0[:, 1]], mesh_vertices[atempt_triangles_0[:, 3]] - mesh_vertices[atempt_triangles_0[:, 1]])
            align0 = (normals0 * normals1).sum(dim=1, keepdim=True).abs()
            # if split 2
            atempt_triangles_1 = quad_indices[:, flexible_dual_grid_to_mesh.quad_split_2]
            normals0 = torch.cross(mesh_vertices[atempt_triangles_1[:, 1]] - mesh_vertices[atempt_triangles_1[:, 0]], mesh_vertices[atempt_triangles_1[:, 2]] - mesh_vertices[atempt_triangles_1[:, 0]])
            normals1 = torch.cross(mesh_vertices[atempt_triangles_1[:, 2]] - mesh_vertices[atempt_triangles_1[:, 1]], mesh_vertices[atempt_triangles_1[:, 3]] - mesh_vertices[atempt_triangles_1[:, 1]])
            align1 = (normals0 * normals1).sum(dim=1, keepdim=True).abs()
            # select split
            mesh_triangles = torch.where(align0 > align1, atempt_triangles_0, atempt_triangles_1).reshape(-1, 3)
        else:
            split_weight_ws = split_weight[quad_indices]
            split_weight_ws_02 = split_weight_ws[:, 0] * split_weight_ws[:, 2]
            split_weight_ws_13 = split_weight_ws[:, 1] * split_weight_ws[:, 3]
            mesh_triangles = torch.where(
                split_weight_ws_02 > split_weight_ws_13,
                quad_indices[:, flexible_dual_grid_to_mesh.quad_split_1],
                quad_indices[:, flexible_dual_grid_to_mesh.quad_split_2]
            ).reshape(-1, 3)
        # No new vertices in eval mode; normals stay as-is.
    else:
        assert split_weight is not None, "split_weight must be provided in training mode"
        quad_vs = mesh_vertices[quad_indices]
        mean_v02 = (quad_vs[:, 0] + quad_vs[:, 2]) / 2
        mean_v13 = (quad_vs[:, 1] + quad_vs[:, 3]) / 2
        split_weight_ws = split_weight[quad_indices]
        split_weight_ws_02 = split_weight_ws[:, 0] * split_weight_ws[:, 2]
        split_weight_ws_13 = split_weight_ws[:, 1] * split_weight_ws[:, 3]
        mid_vertices = (
            split_weight_ws_02 * mean_v02 +
            split_weight_ws_13 * mean_v13
        ) / (split_weight_ws_02 + split_weight_ws_13)
        mesh_vertices = torch.cat([mesh_vertices, mid_vertices], dim=0)

        # Newly-introduced mid vertex normal: mean of the 4 quad-corner normals, then re-normalize.
        quad_ns = mesh_vertex_normals[quad_indices]                                             # (L, 4, 3)
        mid_normals = quad_ns.mean(dim=1)                                                       # (L, 3)
        mid_norm_len = mid_normals.norm(dim=1, keepdim=True).clamp_min(1e-12)
        valid = mid_norm_len.squeeze(1) > 1e-6
        mid_normals_normed = torch.where(
            valid.unsqueeze(1),
            mid_normals / mid_norm_len,
            torch.zeros_like(mid_normals),
        )
        mesh_vertex_normals = torch.cat([mesh_vertex_normals, mid_normals_normed], dim=0)

        quad_indices = torch.cat([quad_indices, torch.arange(N, N + L, device='cuda').unsqueeze(1)], dim=1)
        mesh_triangles = quad_indices[:, flexible_dual_grid_to_mesh.quad_split_train].reshape(-1, 3)

    # -------- Zero-normal fallback: propagate from neighbors along mesh edges --------
    # Some dual vertices may have a zero normal because the corresponding voxel
    # has no intersected edge (e.g. voxels only touched by face_qef / boundary_qef)
    # or because the per-edge normals cancel out. Fill them in by averaging the
    # (non-zero) normals of the mesh-adjacent vertices, then re-normalize.
    mesh_vertex_normals = _fill_zero_normals_via_neighbors(
        mesh_vertex_normals, mesh_triangles, max_iters=4,
    )

    return mesh_vertices, mesh_triangles, mesh_vertex_normals


def edge_key(a, b):
    """创建无序边的键，确保 (a,b) 和 (b,a) 返回相同的键"""
    return tuple(sorted([a, b]))

# 预定义颜色表 (R, G, B)
DEBUG_COLORS = torch.tensor([
    [135, 206, 250],  # 浅天蓝
    [144, 238, 144],  # 浅绿色
    [255, 182, 193],  # 浅粉色
    [210, 180, 140],  # 黄褐色
    [218, 112, 214],  # 兰花紫
    [255, 215, 0],    # 金色
    [255, 99, 71],    # 番茄红
    [240, 128, 128],  # 浅珊瑚色
    [173, 216, 230],  # 淡蓝色
    [152, 251, 152],  # 苍绿色
], dtype=torch.uint8)


def flexible_dual_grid_to_mesh_modify(
    
    coords: torch.Tensor,
    dual_vertices: torch.Tensor,
    dual_vertices_o: torch.Tensor,
    intersected_flag: torch.Tensor,
    intersected_points: torch.Tensor,
    intersected_ids: torch.Tensor,
    intersected_rel: torch.Tensor,
    intersected_match: torch.Tensor,
    split_weight: Union[torch.Tensor, None],
    aabb: Union[list, tuple, np.ndarray, torch.Tensor],
    voxel_size: Union[float, list, tuple, np.ndarray, torch.Tensor] = None,
    grid_size: Union[int, list, tuple, np.ndarray, torch.Tensor] = None,
    train: bool = False,
    mode: str = "quad_id"
):
    # Static variables
    if not hasattr(flexible_dual_grid_to_mesh_modify, "edge_neighbor_voxel_offset"):
        flexible_dual_grid_to_mesh_modify.edge_neighbor_voxel_offset = torch.tensor([
            [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],     # x-axis
            [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],     # y-axis
            [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],     # z-axis
        ], dtype=torch.int, device=coords.device).unsqueeze(0)
    if not hasattr(flexible_dual_grid_to_mesh_modify, "quad_split_1"):
        flexible_dual_grid_to_mesh_modify.quad_split_1 = torch.tensor([0, 1, 2, 0, 2, 3], dtype=torch.long, device=coords.device)
        flexible_dual_grid_to_mesh_modify.quad_split_2 = torch.tensor([0, 1, 3, 3, 1, 2], dtype=torch.long, device=coords.device)
        flexible_dual_grid_to_mesh_modify.quad_split_train = torch.tensor([0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4], dtype=torch.long, device=coords.device)

    # AABB
    if isinstance(aabb, (list, tuple)): aabb = np.array(aabb)
    if isinstance(aabb, np.ndarray): aabb = torch.tensor(aabb, dtype=torch.float32, device=coords.device)
    
    # Voxel size
    if voxel_size is not None:
        if isinstance(voxel_size, float): voxel_size = [voxel_size]*3
        if isinstance(voxel_size, (list, tuple, np.ndarray)): voxel_size = torch.tensor(voxel_size, dtype=torch.float32, device=coords.device)
        grid_size = ((aabb[1] - aabb[0]) / voxel_size).round().int()
    else:
        if isinstance(grid_size, int): grid_size = [grid_size]*3
        if isinstance(grid_size, (list, tuple, np.ndarray)): grid_size = torch.tensor(grid_size, dtype=torch.int32, device=coords.device)
        voxel_size = (aabb[1] - aabb[0]) / grid_size

    # Extract mesh
    N = dual_vertices.shape[0]
    
    # Hashmap
    hashmap = _init_hashmap(grid_size, 2 * N, device=coords.device)
    _C.hashmap_insert_3d_idx_as_val_cuda(*hashmap, torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=-1), *grid_size.tolist())

    # N, 3, 4, 3, 体素数，维度，相邻四个，体素id
    edge_neighbor_voxel = coords.reshape(N, 1, 1, 3) + flexible_dual_grid_to_mesh_modify.edge_neighbor_voxel_offset
    
    quad_lookup = torch.full((N, 3), -1, dtype=torch.long, device=coords.device)
    # intersected_flag: N, 3 体素数，维度
    # connected_voxel: M,4,3 激活的竖棱，相邻4个，体素id
    connected_voxel = edge_neighbor_voxel[intersected_flag]   # N343[N3]= (M, 4, 3) M>N
    # active_intersected_ids: M,1 激活的竖棱，竖棱patch id == quad id
    active_intersected_ids = intersected_ids[intersected_flag]       # N3[N3]= (M,)
    active_intersected_points = intersected_points[intersected_flag]  # N33[N3] = (M, 3)
    active_intersected_match = intersected_match[intersected_flag]  # N3[N3]=(M, )

    if (active_intersected_ids == -1).any():
        print("Warning: Found active intersected with face_id == -1. This causes topology breaks.")

    repeat_intersect_cnt = (active_intersected_ids == -2).sum()
    print(f"repeat intersect cnt: {repeat_intersect_cnt}/{len(active_intersected_ids)}, ratio: {repeat_intersect_cnt/len(active_intersected_ids)}")
    
    
    M = connected_voxel.shape[0]
    connected_voxel_hash_key = torch.cat([torch.zeros((M * 4, 1), dtype=torch.int, device=coords.device), connected_voxel.reshape(-1, 3)], dim=1) #  (4M, 1 cat 4M, 3) --> 4M, 4
    # 输入：4M个彼此相邻体素，体素坐标        输出：4M个彼此相邻体素各自的索引
    # 就是输入坐标查索引的功能，并且索引有可能查不到，就返回0xffffffff
    connected_voxel_indices = _C.hashmap_lookup_3d_cuda(*hashmap, connected_voxel_hash_key, *grid_size.tolist()).reshape(M, 4).int() # 因为4个相邻体素的索引=quad四个顶点，体素的索引=quad顶点的索引，0~N-1
    
    connected_voxel_valid = (connected_voxel_indices != 0xffffffff).all(dim=1) # (M, ) bool,筛选有效边,因为有可能四个相邻体素不一定都能查的到（大部分都能查到，但是在边界的话有可能查不到，一旦有一个相邻体素查不到，这个有效边就作废）

    # 重新进行有效性评估
    quad_indices = connected_voxel_indices[connected_voxel_valid].int() # L, 4, 也就是quad顶点的索引=体素的索引
    final_intersected_ids = active_intersected_ids[connected_voxel_valid]  # L, 1 , 也就是quad id, 作为gt
    final_intersected_points = active_intersected_points[connected_voxel_valid] # L, 3 , 也就是marching cube顶点
    final_intersected_match = active_intersected_match[connected_voxel_valid] # L, 1, 每个quad的匹配数（0-x）


    L = quad_indices.shape[0]
    print(f" 最终相交边数量L: {L}, 相交边数量M: {M}, 体素数量N: {N}") # 可以理解为L是非边缘情况下的M数量
    

    # Fill Lookup
    active_indices = torch.nonzero(intersected_flag, as_tuple=False) # M, 2: [第几个体素，第几列] 哪个体素的哪条棱激活
    valid_active_indices = active_indices[connected_voxel_valid] # L, 2 哪个体素的哪个棱是激活的
    quad_lookup[valid_active_indices[:, 0], valid_active_indices[:, 1]] = torch.arange(L, device=coords.device) # N,3
    # 第几个体素的哪个棱--->对应的quad 索引  =  给quad本身分配索引  =  给最终相交棱分配索引，0~L-1

    mesh_vertices = (coords.float() + dual_vertices) * voxel_size + aabb[0].reshape(1, 3) # 需要通过体素索引查找
    mesh_vertices_o = (coords.float() + dual_vertices_o) * voxel_size + aabb[0].reshape(1, 3) # 需要通过体素索引查找
    mesh_intersected_points = final_intersected_points * voxel_size + aabb[0].reshape(1, 3) # 需要通过边索引查找
    # =================================================================================
    # [NEW] 计算 Quad 重心 (Centroids)
    # =================================================================================
    # 1. 根据 quad_indices 从 mesh_vertices 中取出对应的顶点坐标
    # quad_indices: (L, 4) -> quad_verts: (L, 4, 3)
    quad_verts = mesh_vertices[quad_indices.long()]
    quad_verts_o = mesh_vertices_o[quad_indices.long()]

    # 2. 对 4 个顶点求均值，得到重心
    # quad_centers: (L, 3)
    quad_centers = torch.mean(quad_verts, dim=1)
    quad_centers_o = torch.mean(quad_verts_o, dim=1)
    quad_centers_mc = mesh_intersected_points


    match_counts = final_intersected_match
    
    # 打印匹配统计信息
    unique_counts, counts_of_counts = torch.unique(match_counts, return_counts=True)
    print("=== 点云匹配统计 ===")
    for c, freq in zip(unique_counts.tolist(), counts_of_counts.tolist()):
        print(f"匹配 {c} 个的点云B有多少: {freq}")
    print("====================")

    # 定义颜色
    RED_COLOR = torch.tensor([255, 0, 0], dtype=torch.uint8, device=coords.device)
    WHITE_COLOR = torch.tensor([255, 255, 255], dtype=torch.uint8, device=coords.device)
    BLACK_COLOR = torch.tensor([0, 0, 0], dtype=torch.uint8, device=coords.device)
    
    # 获取匹配次数 >= 1 的点云 B 的索引 (形状为 [K], K 是被匹配到的点云 B 的数量)
    matched_B_indices = torch.nonzero(match_counts >= 1, as_tuple=True)[0]
    
    # 如果你想分别获取匹配次数 == 1 和 > 1 的索引，也可以这样：
    matched_1_indices = torch.nonzero(match_counts == 1, as_tuple=True)[0]
    matched_gt_1_indices = torch.nonzero(match_counts > 1, as_tuple=True)[0]

    if mode == "quad_gt":
        # 直接根据intersected_id本身计算颜色
        colors_device = DEBUG_COLORS.to(coords.device)
        
        # 1. 先给所有 quad 分配常规颜色（把负数 id 暂时当 0 处理以防越界）
        safe_ids = final_intersected_ids.clone()
        safe_ids[safe_ids < 0] = 0
        quad_colors = colors_device[safe_ids % len(colors_device)]

        # 2. 覆盖 final_intersected_ids == -2 的颜色为红色
        multi_intersect_mask = (final_intersected_ids == -2)
        quad_colors[multi_intersect_mask] = RED_COLOR

        # 3. [新增] 根据匹配数量覆盖颜色
        mask_match_1 = (match_counts == 1)
        mask_match_gt_1 = (match_counts > 1)
        
        quad_colors[mask_match_1] = WHITE_COLOR
        quad_colors[mask_match_gt_1] = BLACK_COLOR

        return mesh_vertices, mesh_vertices_o, quad_indices, quad_colors, None, mesh_intersected_points

    elif mode == "quad_conn":
        # 根据图的valid_edge组成的连通分量计算颜色，由于一楞多面对应的quads被设置成valid_edge，所以连通分量偏少
        # 这里红色代表洪水填充起点
        if intersected_rel.dtype != torch.uint8 and intersected_rel.dtype != torch.bool:
             intersected_rel = intersected_rel.byte()
        
        _, _, _, quad_colors, all_edges, valid_edges = compute_quad_connectivity_subtractive(
            coords, hashmap, grid_size, 
            intersected_rel, 
            quad_lookup,       
        )

        quad_colors[matched_B_indices] = RED_COLOR
        
        flood_dic={
            'quad_center': quad_centers,
            'quad_center_o': quad_centers_o,
            'quad_center_mc': quad_centers_mc,
            'start_nodes': matched_B_indices,
            'all_edges': all_edges,
            'valid_edges': valid_edges 
        }

        return mesh_vertices, mesh_vertices_o, quad_indices, quad_colors, flood_dic, mesh_intersected_points

    else:
        raise Exception('not implement')
    
def flexible_dual_grid_to_mesh_native(
    coords: torch.Tensor,
    dual_vertices: torch.Tensor,
    intersected_flag: torch.Tensor,
    intersected_rel: torch.Tensor,
    intersected_match: torch.Tensor,
    aabb: Union[list, tuple, np.ndarray, torch.Tensor],
    voxel_size: Union[float, list, tuple, np.ndarray, torch.Tensor] = None,
    grid_size: Union[int, list, tuple, np.ndarray, torch.Tensor] = None,
):
    # Static variables
    if not hasattr(flexible_dual_grid_to_mesh_modify, "edge_neighbor_voxel_offset"):
        flexible_dual_grid_to_mesh_modify.edge_neighbor_voxel_offset = torch.tensor([
            [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],     # x-axis
            [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],     # y-axis
            [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],     # z-axis
        ], dtype=torch.int, device=coords.device).unsqueeze(0)
    if not hasattr(flexible_dual_grid_to_mesh_modify, "quad_split_1"):
        flexible_dual_grid_to_mesh_modify.quad_split_1 = torch.tensor([0, 1, 2, 0, 2, 3], dtype=torch.long, device=coords.device)
        flexible_dual_grid_to_mesh_modify.quad_split_2 = torch.tensor([0, 1, 3, 3, 1, 2], dtype=torch.long, device=coords.device)
        flexible_dual_grid_to_mesh_modify.quad_split_train = torch.tensor([0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4], dtype=torch.long, device=coords.device)

    # AABB
    if isinstance(aabb, (list, tuple)): aabb = np.array(aabb)
    if isinstance(aabb, np.ndarray): aabb = torch.tensor(aabb, dtype=torch.float32, device=coords.device)
    
    # Voxel size
    if voxel_size is not None:
        if isinstance(voxel_size, float): voxel_size = [voxel_size]*3
        if isinstance(voxel_size, (list, tuple, np.ndarray)): voxel_size = torch.tensor(voxel_size, dtype=torch.float32, device=coords.device)
        grid_size = ((aabb[1] - aabb[0]) / voxel_size).round().int()
    else:
        if isinstance(grid_size, int): grid_size = [grid_size]*3
        if isinstance(grid_size, (list, tuple, np.ndarray)): grid_size = torch.tensor(grid_size, dtype=torch.int32, device=coords.device)
        voxel_size = (aabb[1] - aabb[0]) / grid_size

    # Extract mesh
    N = dual_vertices.shape[0]
    
    # Hashmap
    hashmap = _init_hashmap(grid_size, 2 * N, device=coords.device)
    _C.hashmap_insert_3d_idx_as_val_cuda(*hashmap, torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=-1), *grid_size.tolist())

    # N, 3, 4, 3, 体素数，维度，相邻四个，体素id
    edge_neighbor_voxel = coords.reshape(N, 1, 1, 3) + flexible_dual_grid_to_mesh_modify.edge_neighbor_voxel_offset
    
    quad_lookup = torch.full((N, 3), -1, dtype=torch.long, device=coords.device)
    # intersected_flag: N, 3 体素数，维度
    # connected_voxel: M,4,3 激活的竖棱，相邻4个，体素id
    connected_voxel = edge_neighbor_voxel[intersected_flag]   # N343[N3]= (M, 4, 3) M>N
    # active_intersected_ids: M,1 激活的竖棱，竖棱patch id == quad id
    active_intersected_match = intersected_match[intersected_flag]  # N3[N3]=(M, )

    if (active_intersected_match == -1).any():
        print("[Warning]: Found active intersected with face_id == -1. This causes topology breaks.")
    
    M = connected_voxel.shape[0]
    connected_voxel_hash_key = torch.cat([torch.zeros((M * 4, 1), dtype=torch.int, device=coords.device), connected_voxel.reshape(-1, 3)], dim=1) #  (4M, 1 cat 4M, 3) --> 4M, 4
    # 输入：4M个彼此相邻体素，体素坐标        输出：4M个彼此相邻体素各自的索引
    # 就是输入坐标查索引的功能，并且索引有可能查不到，就返回0xffffffff
    connected_voxel_indices = _C.hashmap_lookup_3d_cuda(*hashmap, connected_voxel_hash_key, *grid_size.tolist()).reshape(M, 4).int() # 因为4个相邻体素的索引=quad四个顶点，体素的索引=quad顶点的索引，0~N-1
    
    connected_voxel_valid = (connected_voxel_indices != 0xffffffff).all(dim=1) # (M, ) bool,筛选有效边,因为有可能四个相邻体素不一定都能查的到（大部分都能查到，但是在边界的话有可能查不到，一旦有一个相邻体素查不到，这个有效边就作废）
    # 重新进行有效性评估
    quad_indices = connected_voxel_indices[connected_voxel_valid].int() # L, 4, 也就是quad顶点的索引=体素的索引
    final_intersected_match = active_intersected_match[connected_voxel_valid] # L, 1, 每个quad的匹配数（0-x）

    L = quad_indices.shape[0]
    print(f" 最终相交边数量L: {L}, 相交边数量M: {M}, 体素数量N: {N}") # 可以理解为L是非边缘情况下的M数量
    
    # Fill Lookup
    active_indices = torch.nonzero(intersected_flag, as_tuple=False) # M, 2: [第几个体素，第几列] 哪个体素的哪条棱激活
    valid_active_indices = active_indices[connected_voxel_valid] # L, 2 哪个体素的哪个棱是激活的
    quad_lookup[valid_active_indices[:, 0], valid_active_indices[:, 1]] = torch.arange(L, device=coords.device) # N,3
    # 第几个体素的哪个棱--->对应的quad 索引  =  给quad本身分配索引  =  给最终相交棱分配索引，0~L-1

    mesh_vertices = (coords.float() + dual_vertices) * voxel_size + aabb[0].reshape(1, 3) # 需要通过体素索引查找
    mesh_vertices_o = (coords.float() + 0.5) * voxel_size + aabb[0].reshape(1, 3) # 需要通过体素索引查找
    # =================================================================================
    # [NEW] 计算 Quad 重心 (Centroids)
    # =================================================================================
    # 1. 根据 quad_indices 从 mesh_vertices 中取出对应的顶点坐标
    # quad_indices: (L, 4) -> quad_verts: (L, 4, 3)
    quad_verts = mesh_vertices[quad_indices.long()]
    quad_verts_o = mesh_vertices_o[quad_indices.long()]

    # 2. 对 4 个顶点求均值，得到重心
    # quad_centers: (L, 3)
    quad_centers = torch.mean(quad_verts, dim=1)
    quad_centers_o = torch.mean(quad_verts_o, dim=1)

    match_counts = final_intersected_match

    # 定义颜色
    RED_COLOR = torch.tensor([255, 0, 0], dtype=torch.uint8, device=coords.device)
    
    # 获取匹配次数 >= 1 的点云 B 的索引 (形状为 [K], K 是被匹配到的点云 B 的数量)
    matched_B_indices = torch.nonzero(match_counts >= 1, as_tuple=True)[0]

    # 根据图的valid_edge组成的连通分量计算颜色，由于一楞多面对应的quads被设置成valid_edge，所以连通分量偏少
    # 这里红色代表洪水填充起点
    if intersected_rel.dtype != torch.uint8 and intersected_rel.dtype != torch.bool:
            intersected_rel = intersected_rel.byte()
    
    _, _, _, quad_colors, all_edges, valid_edges, all_c3, all_c4 = compute_quad_connectivity_qmc(
        coords, hashmap, grid_size, 
        intersected_rel, 
        quad_lookup,       
    )

    quad_colors[matched_B_indices] = RED_COLOR
    
    flood_dic={
        'quad_center': quad_centers,
        'quad_center_o': quad_centers_o,
        'start_nodes': matched_B_indices,
        'all_edges': all_edges,
        'valid_edges': valid_edges,
        'all_c3': all_c3,
        'all_c4': all_c4
    }

    return mesh_vertices, mesh_vertices_o, quad_indices, quad_colors, flood_dic

    
    
def compute_quad_connectivity_subtractive(
    coords: torch.Tensor,
    hashmap: tuple,
    grid_size: torch.Tensor,
    intersected_rel: torch.Tensor,
    quad_lookup: torch.Tensor,
):

    device = coords.device
    N = coords.shape[0]
    L = int(quad_lookup.max().item()) + 1
    Q_l = 12
    
    # ==========================================================
    # 1. 查找体素
    # ==========================================================
    offsets = torch.tensor([[-1, 0, 0], [0, -1, 0], [0, 0, -1],
                            [1, 0, 0], [0, 1, 0], [0, 0, 1],
                            [1, -1, 0], [1, 0, -1], [-1, 1, 0],
                            [0, 1, -1], [-1, 0, 1], [0, -1, 1]], device=device, dtype=torch.int32)
    neighbor_coords = coords.unsqueeze(1) + offsets.unsqueeze(0) 
    flat_query = torch.cat([torch.zeros((Q_l*N, 1), dtype=torch.int, device=device), neighbor_coords.reshape(-1, 3)], dim=1)
    neighbor_indices = _C.hashmap_lookup_3d_cuda(*hashmap, flat_query, *grid_size.tolist()).long().reshape(N, Q_l)

    idx_0, idx_1, idx_2, idx_3, idx_4, idx_5, idx_6, idx_7, idx_8, idx_9, idx_10, idx_11 = neighbor_indices[:, 0], neighbor_indices[:, 1], neighbor_indices[:, 2], neighbor_indices[:, 3], neighbor_indices[:, 4], neighbor_indices[:, 5], neighbor_indices[:, 6], neighbor_indices[:, 7], neighbor_indices[:, 8], neighbor_indices[:, 9], neighbor_indices[:, 10], neighbor_indices[:, 11]


    def get_quads_batch(vox_indices, axis):
        valid = (vox_indices != -1) & (vox_indices < N)
        out = torch.full_like(vox_indices, -1, dtype=torch.long)
        safe_idx = vox_indices.clone(); safe_idx[~valid] = 0
        out[valid] = quad_lookup[safe_idx[valid], axis]
        return out

    quads_x_view = torch.stack([
        get_quads_batch(idx_1, 0), get_quads_batch(idx_2, 0),
        get_quads_batch(idx_0, 1), get_quads_batch(idx_10, 2), 
        quad_lookup[:, 1], get_quads_batch(idx_4, 1),
        quad_lookup[:, 0]], dim=1)

    quads_y_view = torch.stack([
        get_quads_batch(idx_2, 1), get_quads_batch(idx_0, 1), 
        get_quads_batch(idx_1, 2), get_quads_batch(idx_6, 0), 
        quad_lookup[:, 2], get_quads_batch(idx_5, 2),
        quad_lookup[:, 1]], dim=1)

    quads_z_view = torch.stack([
        get_quads_batch(idx_0, 2), get_quads_batch(idx_1, 2), 
        get_quads_batch(idx_2, 0), get_quads_batch(idx_9, 1), 
        quad_lookup[:, 0], get_quads_batch(idx_3, 0),
        quad_lookup[:, 2]], dim=1)
    
    # ==========================================================
    # 2. 构建图 (减法逻辑)
    # ==========================================================
    coords_cpu = coords.cpu().numpy()
    conn_bits = intersected_rel.cpu().numpy() # (N, 36)
    
    q_lists = [quads_x_view.cpu().numpy(), quads_y_view.cpu().numpy(), quads_z_view.cpu().numpy()]
    
    conn_bits = intersected_rel.cpu().numpy()

    assert intersected_rel.shape[1] == 18, intersected_rel.shape # change
    print("face dtype:", intersected_rel.dtype)
    print("face unique:", torch.unique(intersected_rel).tolist())

    fc = intersected_rel
    zeros = (fc == 0).view(fc.shape[0], 3, 6).sum(dim=2) # change
    print("zeros per face (min/mean/max):",
        zeros.min().item(), zeros.float().mean().item(), zeros.max().item())

    G = nx.Graph()
    G.add_nodes_from(range(L))
    
    all_edges=[]
    valid_edges=[]

    used = set()
    for i in range(N):
        bits = conn_bits[i] # 36 bits
        
        for f in range(3): # 遍历 3 个edge
            quad_ids = q_lists[f][i]
            for q in quad_ids:
                if q != -1:
                    used.add(int(q))

            if np.all(quad_ids == -1): continue

            # face_bits = bits[f*12 : (f+1)*12]
            face_bits = bits[f*6 : (f+1)*6]
            
            # for ind_quad in range(Q_l):
            # for ind_quad in [0,3,4,5,8,10]:
            Q_l=6
            for ind_quad in range(Q_l):
                if quad_ids[ind_quad] != -1 and quad_ids[Q_l] != -1:
                    all_edges.append((quad_ids[ind_quad], quad_ids[Q_l]))
                    if face_bits[ind_quad] == 1:
                        G.add_edge(quad_ids[ind_quad], quad_ids[Q_l])
                        valid_edges.append((quad_ids[ind_quad], quad_ids[Q_l]))
    
    valid_edges_set=set([edge_key(ele[0], ele[1]) for ele in valid_edges])
    print(f'valid edges num: {len(valid_edges)}')
    print(f'valid edges set num: {len(valid_edges_set)}')
    # import ipdb;ipdb.set_trace()
    print("Used quad ids:", len(used), " / L:", L)
    print("Used id min/max:", (min(used), max(used)) if len(used)>0 else None)
    # ==========================================================
    # 3. 统计
    # ==========================================================
    from collections import Counter
    hist_list = nx.degree_histogram(G)

    print("度数 -> 节点个数")
    for degree, count in enumerate(hist_list):
        if count > 0:
            print(f"度为 {degree} 的节点有: {count} 个")


    components = list(nx.connected_components(G))

    component_ids = torch.zeros(L, dtype=torch.long, device=device)

    for comp_id, comp_set in enumerate(components):
        for q_id in comp_set:
            component_ids[q_id] = comp_id
            
    print(f'有效边的组成连通分量:{len(components)}')
    print(f'总图顶点个数:{len(component_ids)}')

    colors_device = DEBUG_COLORS.to(coords.device)
    quad_colors = colors_device[component_ids % len(colors_device)]
    
    
    return torch.empty(0), torch.empty(0), component_ids, quad_colors, all_edges, valid_edges


def compute_quad_connectivity_qmc(
    coords: torch.Tensor,
    hashmap: tuple,
    grid_size: torch.Tensor,
    intersected_rel: torch.Tensor,
    quad_lookup: torch.Tensor,
):

    device = coords.device
    N = coords.shape[0]
    L = int(quad_lookup.max().item()) + 1
    
    offsets = torch.tensor([[-1, 0, 0], [0, -1, 0], [0, 0, -1],
                            [1, 0, 0], [0, 1, 0], [0, 0, 1],
                            [1, -1, 0], [0, 1, -1], [-1, 0, 1],
                            [-1, -1, 0], [-1, 0, -1], [0, -1, -1]], device=device, dtype=torch.int32)
    neighbor_coords = coords.unsqueeze(1) + offsets.unsqueeze(0) 
    flat_query = torch.cat([torch.zeros((12*N, 1), dtype=torch.int, device=device), neighbor_coords.reshape(-1, 3)], dim=1)
    neighbor_indices = _C.hashmap_lookup_3d_cuda(*hashmap, flat_query, *grid_size.tolist()).long().reshape(N, 12)

    idx_0, idx_1, idx_2, idx_3, idx_4, idx_5, idx_6, idx_7, idx_8, idx_9, idx_10, idx_11 = neighbor_indices[:, 0], neighbor_indices[:, 1], neighbor_indices[:, 2], neighbor_indices[:, 3], neighbor_indices[:, 4], neighbor_indices[:, 5], neighbor_indices[:, 6], neighbor_indices[:, 7], neighbor_indices[:, 8], neighbor_indices[:, 9], neighbor_indices[:, 10], neighbor_indices[:, 11]


    def get_quads_batch(vox_indices, axis):
        valid = (vox_indices != -1) & (vox_indices < N)
        out = torch.full_like(vox_indices, -1, dtype=torch.long)
        safe_idx = vox_indices.clone(); safe_idx[~valid] = 0
        out[valid] = quad_lookup[safe_idx[valid], axis]
        return out
    
    quads_voxel_18 = torch.stack([
        get_quads_batch(idx_11, 0), 
        get_quads_batch(idx_2, 1),
        get_quads_batch(idx_2, 0),
        get_quads_batch(idx_10, 1),
        get_quads_batch(idx_9, 2),
        get_quads_batch(idx_1, 2),
        quad_lookup[:, 2],
        get_quads_batch(idx_0, 2),
        get_quads_batch(idx_1, 0),
        quad_lookup[:, 1],
        quad_lookup[:, 0],
        get_quads_batch(idx_0, 1),
        get_quads_batch(idx_8, 2),
        get_quads_batch(idx_4, 1),
        get_quads_batch(idx_6, 0),
        get_quads_batch(idx_5, 2),
        get_quads_batch(idx_7, 1),
        get_quads_batch(idx_3, 0),
    ], dim=1)


    # ==========================================================
    # 1. 提取前 12 条核心棱，并计算查表索引 (全 GPU 向量化计算)
    # ==========================================================
    # 取出每个体素的前 12 条棱对应的 quad_id
    voxel_edges_12 = quads_voxel_18[:, :12]  # (N, 12)
    
    # 判断每条棱是否激活 (不等于 -1 即为激活)
    active_mask = (voxel_edges_12 != -1).int()  # (N, 12), 值为 0 或 1
    
    # 计算 12 位二进制对应的 10 进制索引 (棱 0 是最低位)
    # powers: [1, 2, 4, 8, 16, ..., 2048]
    powers = (2 ** torch.arange(12, device=device)).int() 
    table_indices = (active_mask * powers).sum(dim=1)  # (N,) 范围在 0 ~ 4095 之间
    
    # ==========================================================
    # 2. 基于查表法构建图的边 (all_edges) 和面 (c3, c4)
    # ==========================================================
    # 引入你的查找表
    
    qmc_list = get_qmc_table()
    
    # 找到当前 Batch 中实际存在的所有唯一状态索引
    unique_indices = torch.unique(table_indices).cpu().numpy()
    
    all_edges_list = []
    all_c3_list = []
    all_c4_list = []
    
    # 遍历当前存在的状态 (最多 4096 次循环，通常远小于这个数，且内部全是张量并行)
    for idx in unique_indices:
        if idx == 0: 
            continue # 索引 0 代表没有任何棱激活，直接跳过
            
        config = qmc_list[idx]
        if not config: 
            continue
            
        # 找出所有属于当前状态 idx 的体素的掩码
        vox_mask = (table_indices == idx)
        
        # 取出这些体素对应的 12 条棱的 quad_id，形状为 (V, 12)，V 是处于该状态的体素数量
        matched_quads = voxel_edges_12[vox_mask] 
        
        # --- 处理边 (Edges) ---
        if "e" in config:
            if config['e']:
                for e1, e2 in config["e"]:
                    q1 = matched_quads[:, e1]
                    q2 = matched_quads[:, e2]
                    # 理论上查表得到的边一定是激活的，这里加个保险
                    valid = (q1 != -1) & (q2 != -1) 
                    edges_to_add = torch.stack([q1[valid], q2[valid]], dim=1) # (V_valid, 2)
                    all_edges_list.append(edges_to_add)
                
        # --- 处理三角形 (c3) ---
        if "c3" in config:
            if config['c3']:
                for t1, t2, t3 in config["c3"]:
                    q1, q2, q3 = matched_quads[:, t1], matched_quads[:, t2], matched_quads[:, t3]
                    valid = (q1 != -1) & (q2 != -1) & (q3 != -1)
                    tris_to_add = torch.stack([q1[valid], q2[valid], q3[valid]], dim=1)
                    all_c3_list.append(tris_to_add)
                
        # --- 处理四边形 (c4) ---
        if "c4" in config:
            if config['c4']:
                # 兼容处理：c4 可能是单个列表 [0,1,2,3]，也可能是嵌套列表 [[0,1,2,3], [4,5,6,7]]
                c4_configs = config["c4"]
                if isinstance(c4_configs[0], int):
                    c4_configs = [c4_configs] # 统一转为嵌套列表处理
                    
                for q1_idx, q2_idx, q3_idx, q4_idx in c4_configs:
                    q1, q2, q3, q4 = matched_quads[:, q1_idx], matched_quads[:, q2_idx], matched_quads[:, q3_idx], matched_quads[:, q4_idx]
                    valid = (q1 != -1) & (q2 != -1) & (q3 != -1) & (q4 != -1)
                    quads_to_add = torch.stack([q1[valid], q2[valid], q3[valid], q4[valid]], dim=1)
                    all_c4_list.append(quads_to_add)

    # 拼接所有的张量
    all_edges = torch.cat(all_edges_list, dim=0) if all_edges_list else torch.empty((0, 2), dtype=torch.long, device=device)
    all_c3 = torch.cat(all_c3_list, dim=0) if all_c3_list else torch.empty((0, 3), dtype=torch.long, device=device)
    all_c4 = torch.cat(all_c4_list, dim=0) if all_c4_list else torch.empty((0, 4), dtype=torch.long, device=device)
    
    # ==========================================================
    # 3. 排序与去重 (Deduplication)
    # ==========================================================
    # 记录去重前的数量
    num_edges_raw = all_edges.shape[0]
    num_c3_raw = all_c3.shape[0]
    num_c4_raw = all_c4.shape[0]

    # --- 边去重 ---
    # 边没有方向/环绕顺序的问题，可以直接 sort 然后 unique
    if num_edges_raw > 0:
        all_edges_sorted, _ = torch.sort(all_edges, dim=1)
        all_edges = torch.unique(all_edges_sorted, dim=0)
    num_edges_dedup = all_edges.shape[0]

    # --- 三角形去重 ---
    if num_c3_raw > 0:
        # 1. 仅用于寻找重复项的 sorted 副本
        c3_sorted, _ = torch.sort(all_c3, dim=1)
        # 2. 使用 numpy 找到唯一项在原数组中的索引 (return_index=True)
        _, unique_indices_c3 = np.unique(c3_sorted.cpu().numpy(), axis=0, return_index=True)
        # 3. 使用这些索引从【原始未排序】的 all_c3 中提取数据，保留正确的环绕顺序
        all_c3 = all_c3[unique_indices_c3]
    num_c3_dedup = all_c3.shape[0]

    # --- 四边形去重 ---
    if num_c4_raw > 0:
        # 1. 仅用于寻找重复项的 sorted 副本
        c4_sorted, _ = torch.sort(all_c4, dim=1)
        # 2. 使用 numpy 找到唯一项在原数组中的索引
        _, unique_indices_c4 = np.unique(c4_sorted.cpu().numpy(), axis=0, return_index=True)
        # 3. 使用这些索引从【原始未排序】的 all_c4 中提取数据，保留正确的环绕顺序
        all_c4 = all_c4[unique_indices_c4]
    num_c4_dedup = all_c4.shape[0]

    # 打印去重前后的数量及比例
    print("="*40)
    print("拓扑基元去重统计:")
    if num_edges_raw > 0:
        ratio_e = num_edges_dedup / num_edges_raw
        print(f"  Edges: 去重前 {num_edges_raw} -> 去重后 {num_edges_dedup} (保留率: {ratio_e:.2%})")
    else:
        print("  Edges: 0")

    if num_c3_raw > 0:
        ratio_c3 = num_c3_dedup / num_c3_raw
        print(f"  Tris : 去重前 {num_c3_raw} -> 去重后 {num_c3_dedup} (保留率: {ratio_c3:.2%})")
    else:
        print("  Tris : 0")

    if num_c4_raw > 0:
        ratio_c4 = num_c4_dedup / num_c4_raw
        print(f"  Quads: 去重前 {num_c4_raw} -> 去重后 {num_c4_dedup} (保留率: {ratio_c4:.2%})")
    else:
        print("  Quads: 0")
    print("="*40)


    # ==========================================================
    # 4. 计算无效边 (Invalid Edges) 并筛选出有效边 (Valid Edges)
    # ==========================================================
    # 定义 18 对关系的中心棱和相邻棱的索引 (对应 quads_voxel_18 的列索引)
    # 前 6 维: 中心棱 10, 相邻棱 8, 2, 11, 12, 9, 13
    # 中 6 维: 中心棱 9,  相邻棱 1, 11, 5, 14, 6, 15
    # 后 6 维: 中心棱 6,  相邻棱 7, 5, 2, 16, 10, 17
    centers_idx = [10, 10, 10, 10, 10, 10, 9, 9, 9, 9, 9, 9, 6, 6, 6, 6, 6, 6]
    neighbors_idx = [8, 2, 11, 12, 9, 13, 1, 11, 5, 14, 6, 15, 7, 5, 2, 16, 10, 17]

    # 提取中心棱和相邻棱的 quad_id (N, 18)
    q_centers = quads_voxel_18[:, centers_idx]    
    q_neighbors = quads_voxel_18[:, neighbors_idx] 

    # 核心逻辑：找出同时被激活 (quad_id != -1)，但在 intersected_rel 中被标记为 0 (无效) 的边
    if intersected_rel.dtype != torch.bool:
        intersected_rel = intersected_rel.bool()
        
    is_invalid = (q_centers != -1) & (q_neighbors != -1) & (intersected_rel)

    # 提取这些无效边的两个端点
    invalid_q1 = q_centers[is_invalid]
    invalid_q2 = q_neighbors[is_invalid]
    invalid_edges = torch.stack([invalid_q1, invalid_q2], dim=1) # (K, 2)

    # 对无效边进行排序和去重 (统一格式以便后续做集合减法)
    if invalid_edges.shape[0] > 0:
        invalid_edges_sorted, _ = torch.sort(invalid_edges, dim=1)
        invalid_edges = torch.unique(invalid_edges_sorted, dim=0)
    else:
        invalid_edges = torch.empty((0, 2), dtype=torch.long, device=device)

    # --- 集合减法：valid_edges = all_edges - invalid_edges ---
    if all_edges.shape[0] > 0 and invalid_edges.shape[0] > 0:
        # 使用哈希技巧进行集合减法：将 2D 边压缩成 1D 的唯一 Hash 值
        # 因为 L 是最大顶点数，所以 hash_val = node1 * L + node2 是绝对唯一的
        hash_multiplier = L
        all_edges_hash = all_edges[:, 0] * hash_multiplier + all_edges[:, 1]
        invalid_edges_hash = invalid_edges[:, 0] * hash_multiplier + invalid_edges[:, 1]
        
        # 找出不在 invalid_edges 中的掩码
        valid_mask = ~torch.isin(all_edges_hash, invalid_edges_hash)
        valid_edges = all_edges[valid_mask]
    elif all_edges.shape[0] > 0:
        valid_edges = all_edges.clone()
    else:
        valid_edges = torch.empty((0, 2), dtype=torch.long, device=device)

    print("="*40)
    print("边有效性统计:")
    print(f"  总边数 (all_edges): {all_edges.shape[0]}")
    print(f"  无效边 (invalid_edges): {invalid_edges.shape[0]}")
    print(f"  最终有效边 (valid_edges): {valid_edges.shape[0]}")
    print("="*40)

    # ==========================================================
    # 5. 计算连通分量 (Connected Components) 和 颜色
    # ==========================================================
    # 弃用极慢的 NetworkX，改用 scipy.sparse 的图算法 (C++ 底层，毫秒级)
    

    if valid_edges.shape[0] > 0:
        row = valid_edges[:, 0].cpu().numpy()
        col = valid_edges[:, 1].cpu().numpy()
        data = np.ones_like(row)
        
        # 构建稀疏邻接矩阵 (L x L)
        adj = sp.coo_matrix((data, (row, col)), shape=(L, L))
        
        # 计算连通分量 (directed=False 表示无向图)
        n_components, labels = connected_components(csgraph=adj, directed=False, return_labels=True)
        component_ids = torch.tensor(labels, dtype=torch.long, device=device)
    else:
        n_components = L
        component_ids = torch.arange(L, dtype=torch.long, device=device)

    print(f'有效边的组成连通分量: {n_components}')
    print(f'总图顶点个数: {len(component_ids)}')

    # ==========================================================
    # 6. 分配颜色
    # ==========================================================
    # 尝试使用全局的 DEBUG_COLORS，如果没有则定义一个默认的调色板
    if 'DEBUG_COLORS' in globals():
        colors_device = DEBUG_COLORS.to(device)
    else:
        colors_device = torch.tensor([
            [255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], 
            [255, 0, 255], [0, 255, 255], [255, 128, 0], [128, 0, 255], 
            [0, 255, 128], [128, 255, 0], [0, 128, 255], [255, 0, 128]
        ], dtype=torch.uint8, device=device)
        
    quad_colors = colors_device[component_ids % len(colors_device)]
    
    # 保持与原函数相同的输出格式
    return torch.empty(0), torch.empty(0), component_ids, quad_colors, all_edges, valid_edges, all_c3, all_c4


def flexible_dual_grid_to_mesh_field(
    coords: torch.Tensor,
    dual_vertices: torch.Tensor,
    intersected_flag: torch.Tensor,
    intersected_match: torch.Tensor,
    intersected_field: torch.Tensor,
    aabb: Union[list, tuple, np.ndarray, torch.Tensor],
    voxel_size: Union[float, list, tuple, np.ndarray, torch.Tensor] = None,
    grid_size: Union[int, list, tuple, np.ndarray, torch.Tensor] = None,
):
    # Static variables
    if not hasattr(flexible_dual_grid_to_mesh_modify, "edge_neighbor_voxel_offset"):
        flexible_dual_grid_to_mesh_modify.edge_neighbor_voxel_offset = torch.tensor([
            [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],     # x-axis
            [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],     # y-axis
            [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],     # z-axis
        ], dtype=torch.int, device=coords.device).unsqueeze(0)
    if not hasattr(flexible_dual_grid_to_mesh_modify, "quad_split_1"):
        flexible_dual_grid_to_mesh_modify.quad_split_1 = torch.tensor([0, 1, 2, 0, 2, 3], dtype=torch.long, device=coords.device)
        flexible_dual_grid_to_mesh_modify.quad_split_2 = torch.tensor([0, 1, 3, 3, 1, 2], dtype=torch.long, device=coords.device)
        flexible_dual_grid_to_mesh_modify.quad_split_train = torch.tensor([0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4], dtype=torch.long, device=coords.device)

    # AABB
    if isinstance(aabb, (list, tuple)): aabb = np.array(aabb)
    if isinstance(aabb, np.ndarray): aabb = torch.tensor(aabb, dtype=torch.float32, device=coords.device)
    
    # Voxel size
    if voxel_size is not None:
        if isinstance(voxel_size, float): voxel_size = [voxel_size]*3
        if isinstance(voxel_size, (list, tuple, np.ndarray)): voxel_size = torch.tensor(voxel_size, dtype=torch.float32, device=coords.device)
        grid_size = ((aabb[1] - aabb[0]) / voxel_size).round().int()
    else:
        if isinstance(grid_size, int): grid_size = [grid_size]*3
        if isinstance(grid_size, (list, tuple, np.ndarray)): grid_size = torch.tensor(grid_size, dtype=torch.int32, device=coords.device)
        voxel_size = (aabb[1] - aabb[0]) / grid_size

    # Extract mesh
    N = dual_vertices.shape[0]
    
    # Hashmap
    hashmap = _init_hashmap(grid_size, 2 * N, device=coords.device)
    _C.hashmap_insert_3d_idx_as_val_cuda(*hashmap, torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=-1), *grid_size.tolist())

    # N, 3, 4, 3, 体素数，维度，相邻四个，体素id
    edge_neighbor_voxel = coords.reshape(N, 1, 1, 3) + flexible_dual_grid_to_mesh_modify.edge_neighbor_voxel_offset
    
    quad_lookup = torch.full((N, 3), -1, dtype=torch.long, device=coords.device)
    # intersected_flag: N, 3 体素数，维度
    # connected_voxel: M,4,3 激活的竖棱，相邻4个，体素id
    connected_voxel = edge_neighbor_voxel[intersected_flag]   # N343[N3]= (M, 4, 3) M>N
    # active_intersected_ids: M,1 激活的竖棱，竖棱patch id == quad id
    active_intersected_match = intersected_match[intersected_flag]  # N3[N3]=(M, )
    active_intersected_field = intersected_field[intersected_flag]

    if (active_intersected_field == -1).any():
        print("[Warning]: Found active intersected with face_id == -1. This causes topology breaks.")
    
    M = connected_voxel.shape[0]
    connected_voxel_hash_key = torch.cat([torch.zeros((M * 4, 1), dtype=torch.int, device=coords.device), connected_voxel.reshape(-1, 3)], dim=1) #  (4M, 1 cat 4M, 3) --> 4M, 4
    # 输入：4M个彼此相邻体素，体素坐标        输出：4M个彼此相邻体素各自的索引
    # 就是输入坐标查索引的功能，并且索引有可能查不到，就返回0xffffffff
    connected_voxel_indices = _C.hashmap_lookup_3d_cuda(*hashmap, connected_voxel_hash_key, *grid_size.tolist()).reshape(M, 4).int() # 因为4个相邻体素的索引=quad四个顶点，体素的索引=quad顶点的索引，0~N-1
    
    connected_voxel_valid = (connected_voxel_indices != 0xffffffff).all(dim=1) # (M, ) bool,筛选有效边,因为有可能四个相邻体素不一定都能查的到（大部分都能查到，但是在边界的话有可能查不到，一旦有一个相邻体素查不到，这个有效边就作废）
    # 重新进行有效性评估
    quad_indices = connected_voxel_indices[connected_voxel_valid].int() # L, 4, 也就是quad顶点的索引=体素的索引
    final_intersected_match = active_intersected_match[connected_voxel_valid] # L, 1, 每个quad的匹配数（0-x）
    final_intersected_field = active_intersected_field[connected_voxel_valid]

    L = quad_indices.shape[0]
    print(f" 最终相交边数量L: {L}, 相交边数量M: {M}, 体素数量N: {N}") # 可以理解为L是非边缘情况下的M数量
    
    # Fill Lookup
    active_indices = torch.nonzero(intersected_flag, as_tuple=False) # M, 2: [第几个体素，第几列] 哪个体素的哪条棱激活
    valid_active_indices = active_indices[connected_voxel_valid] # L, 2 哪个体素的哪个棱是激活的
    quad_lookup[valid_active_indices[:, 0], valid_active_indices[:, 1]] = torch.arange(L, device=coords.device) # N,3
    # 第几个体素的哪个棱--->对应的quad 索引  =  给quad本身分配索引  =  给最终相交棱分配索引，0~L-1

    mesh_vertices = (coords.float() + dual_vertices) * voxel_size + aabb[0].reshape(1, 3) # 需要通过体素索引查找
    mesh_vertices_o = (coords.float() + 0.5) * voxel_size + aabb[0].reshape(1, 3) # 需要通过体素索引查找
    # =================================================================================
    # [NEW] 计算 Quad 重心 (Centroids)
    # =================================================================================
    # 1. 根据 quad_indices 从 mesh_vertices 中取出对应的顶点坐标
    # quad_indices: (L, 4) -> quad_verts: (L, 4, 3)
    quad_verts = mesh_vertices[quad_indices.long()]
    quad_verts_o = mesh_vertices_o[quad_indices.long()]

    # 2. 对 4 个顶点求均值，得到重心
    # quad_centers: (L, 3)
    quad_centers = torch.mean(quad_verts, dim=1)
    quad_centers_o = torch.mean(quad_verts_o, dim=1)

    match_counts = final_intersected_match

    # 定义颜色
    RED_COLOR = torch.tensor([255, 0, 0], dtype=torch.uint8, device=coords.device)
    
    # 获取匹配次数 >= 1 的点云 B 的索引 (形状为 [K], K 是被匹配到的点云 B 的数量)
    matched_B_indices = torch.nonzero(match_counts >= 1, as_tuple=True)[0]
    
    all_edges, all_c3, all_c4 = marching_cube_extended(
        coords, hashmap, grid_size, 
        quad_lookup,       
    )

    # quad_colors[matched_B_indices] = RED_COLOR
    
    flood_dic={
        'quad_center': quad_centers, # (L, 3) float, MC 网格节点空间坐标
        'quad_center_o': quad_centers_o, # (L, 3) float, MC 网格节点（棱中心）
        'field': final_intersected_field, # (L, 3) float, MC 网格节点场 (0-1)
        'start_nodes': matched_B_indices, # (L, ) int, flood 起点
        'all_edges': all_edges,
        'all_c3': all_c3,
        'all_c4': all_c4
    }

    return mesh_vertices, mesh_vertices_o, quad_indices, flood_dic


def marching_cube_extended(
    coords: torch.Tensor,
    hashmap: tuple,
    grid_size: torch.Tensor,
    quad_lookup: torch.Tensor,
):

    device = coords.device
    N = coords.shape[0]
    L = int(quad_lookup.max().item()) + 1
    
    offsets = torch.tensor([[-1, 0, 0], [0, -1, 0], [0, 0, -1],
                            [1, 0, 0], [0, 1, 0], [0, 0, 1],
                            [1, -1, 0], [0, 1, -1], [-1, 0, 1],
                            [-1, -1, 0], [-1, 0, -1], [0, -1, -1]], device=device, dtype=torch.int32)
    neighbor_coords = coords.unsqueeze(1) + offsets.unsqueeze(0) 
    flat_query = torch.cat([torch.zeros((12*N, 1), dtype=torch.int, device=device), neighbor_coords.reshape(-1, 3)], dim=1)
    neighbor_indices = _C.hashmap_lookup_3d_cuda(*hashmap, flat_query, *grid_size.tolist()).long().reshape(N, 12)

    idx_0, idx_1, idx_2, idx_3, idx_4, idx_5, idx_6, idx_7, idx_8, idx_9, idx_10, idx_11 = neighbor_indices[:, 0], neighbor_indices[:, 1], neighbor_indices[:, 2], neighbor_indices[:, 3], neighbor_indices[:, 4], neighbor_indices[:, 5], neighbor_indices[:, 6], neighbor_indices[:, 7], neighbor_indices[:, 8], neighbor_indices[:, 9], neighbor_indices[:, 10], neighbor_indices[:, 11]


    def get_quads_batch(vox_indices, axis):
        valid = (vox_indices != -1) & (vox_indices < N)
        out = torch.full_like(vox_indices, -1, dtype=torch.long)
        safe_idx = vox_indices.clone(); safe_idx[~valid] = 0
        out[valid] = quad_lookup[safe_idx[valid], axis]
        return out
    
    quads_voxel_18 = torch.stack([
        get_quads_batch(idx_11, 0), 
        get_quads_batch(idx_2, 1),
        get_quads_batch(idx_2, 0),
        get_quads_batch(idx_10, 1),
        get_quads_batch(idx_9, 2),
        get_quads_batch(idx_1, 2),
        quad_lookup[:, 2],
        get_quads_batch(idx_0, 2),
        get_quads_batch(idx_1, 0),
        quad_lookup[:, 1],
        quad_lookup[:, 0],
        get_quads_batch(idx_0, 1),
        get_quads_batch(idx_8, 2),
        get_quads_batch(idx_4, 1),
        get_quads_batch(idx_6, 0),
        get_quads_batch(idx_5, 2),
        get_quads_batch(idx_7, 1),
        get_quads_batch(idx_3, 0),
    ], dim=1)


    # ==========================================================
    # 1. 提取前 12 条核心棱，并计算查表索引 (全 GPU 向量化计算)
    # ==========================================================
    # 取出每个体素的前 12 条棱对应的 quad_id
    voxel_edges_12 = quads_voxel_18[:, :12]  # (N, 12)
    
    # 判断每条棱是否激活 (不等于 -1 即为激活)
    active_mask = (voxel_edges_12 != -1).int()  # (N, 12), 值为 0 或 1
    
    # 计算 12 位二进制对应的 10 进制索引 (棱 0 是最低位)
    # powers: [1, 2, 4, 8, 16, ..., 2048]
    powers = (2 ** torch.arange(12, device=device)).int() 
    table_indices = (active_mask * powers).sum(dim=1)  # (N,) 范围在 0 ~ 4095 之间
    
    # ==========================================================
    # 2. 基于查表法构建图的边 (all_edges) 和面 (c3, c4)
    # ==========================================================
    # 引入你的查找表
    
    qmc_list = get_qmc_table()
    
    # 找到当前 Batch 中实际存在的所有唯一状态索引
    unique_indices = torch.unique(table_indices).cpu().numpy()
    
    all_edges_list = []
    all_c3_list = []
    all_c4_list = []
    
    # 遍历当前存在的状态 (最多 4096 次循环，通常远小于这个数，且内部全是张量并行)
    for idx in unique_indices:
        if idx == 0: 
            continue # 索引 0 代表没有任何棱激活，直接跳过
            
        config = qmc_list[idx]
        if not config: 
            continue
            
        # 找出所有属于当前状态 idx 的体素的掩码
        vox_mask = (table_indices == idx)
        
        # 取出这些体素对应的 12 条棱的 quad_id，形状为 (V, 12)，V 是处于该状态的体素数量
        matched_quads = voxel_edges_12[vox_mask] 
        
        # --- 处理边 (Edges) ---
        if "e" in config:
            if config['e']:
                for e1, e2 in config["e"]:
                    q1 = matched_quads[:, e1]
                    q2 = matched_quads[:, e2]
                    # 理论上查表得到的边一定是激活的，这里加个保险
                    valid = (q1 != -1) & (q2 != -1) 
                    edges_to_add = torch.stack([q1[valid], q2[valid]], dim=1) # (V_valid, 2)
                    all_edges_list.append(edges_to_add)
                
        # --- 处理三角形 (c3) ---
        if "c3" in config:
            if config['c3']:
                for t1, t2, t3 in config["c3"]:
                    q1, q2, q3 = matched_quads[:, t1], matched_quads[:, t2], matched_quads[:, t3]
                    valid = (q1 != -1) & (q2 != -1) & (q3 != -1)
                    tris_to_add = torch.stack([q1[valid], q2[valid], q3[valid]], dim=1)
                    all_c3_list.append(tris_to_add)
                
        # --- 处理四边形 (c4) ---
        if "c4" in config:
            if config['c4']:
                # 兼容处理：c4 可能是单个列表 [0,1,2,3]，也可能是嵌套列表 [[0,1,2,3], [4,5,6,7]]
                c4_configs = config["c4"]
                if isinstance(c4_configs[0], int):
                    c4_configs = [c4_configs] # 统一转为嵌套列表处理
                    
                for q1_idx, q2_idx, q3_idx, q4_idx in c4_configs:
                    q1, q2, q3, q4 = matched_quads[:, q1_idx], matched_quads[:, q2_idx], matched_quads[:, q3_idx], matched_quads[:, q4_idx]
                    valid = (q1 != -1) & (q2 != -1) & (q3 != -1) & (q4 != -1)
                    quads_to_add = torch.stack([q1[valid], q2[valid], q3[valid], q4[valid]], dim=1)
                    all_c4_list.append(quads_to_add)

    # 拼接所有的张量
    all_edges = torch.cat(all_edges_list, dim=0) if all_edges_list else torch.empty((0, 2), dtype=torch.long, device=device)
    all_c3 = torch.cat(all_c3_list, dim=0) if all_c3_list else torch.empty((0, 3), dtype=torch.long, device=device)
    all_c4 = torch.cat(all_c4_list, dim=0) if all_c4_list else torch.empty((0, 4), dtype=torch.long, device=device)
    
    # ==========================================================
    # 3. 排序与去重 (Deduplication)
    # ==========================================================
    # 记录去重前的数量
    num_edges_raw = all_edges.shape[0]
    num_c3_raw = all_c3.shape[0]
    num_c4_raw = all_c4.shape[0]

    # --- 边去重 ---
    # 边没有方向/环绕顺序的问题，可以直接 sort 然后 unique
    if num_edges_raw > 0:
        all_edges_sorted, _ = torch.sort(all_edges, dim=1)
        all_edges = torch.unique(all_edges_sorted, dim=0)
    

    # --- 三角形去重 ---
    if num_c3_raw > 0:
        # 1. 仅用于寻找重复项的 sorted 副本
        c3_sorted, _ = torch.sort(all_c3, dim=1)
        # 2. 使用 numpy 找到唯一项在原数组中的索引 (return_index=True)
        _, unique_indices_c3 = np.unique(c3_sorted.cpu().numpy(), axis=0, return_index=True)
        # 3. 使用这些索引从【原始未排序】的 all_c3 中提取数据，保留正确的环绕顺序
        all_c3 = all_c3[unique_indices_c3]


    # --- 四边形去重 ---
    if num_c4_raw > 0:
        # 1. 仅用于寻找重复项的 sorted 副本
        c4_sorted, _ = torch.sort(all_c4, dim=1)
        # 2. 使用 numpy 找到唯一项在原数组中的索引
        _, unique_indices_c4 = np.unique(c4_sorted.cpu().numpy(), axis=0, return_index=True)
        # 3. 使用这些索引从【原始未排序】的 all_c4 中提取数据，保留正确的环绕顺序
        all_c4 = all_c4[unique_indices_c4]


    return all_edges, all_c3, all_c4