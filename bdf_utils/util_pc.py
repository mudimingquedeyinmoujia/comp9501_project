import numpy as np
from scipy.spatial import cKDTree
from typing import Union, List, Dict, Optional, Tuple
import json
import os
from datetime import datetime
import torch
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def compute_pointcloud_metrics(
    points_a: Union[np.ndarray, "torch.Tensor"],
    points_b: Union[np.ndarray, "torch.Tensor"],
    f_score_thresholds: List[float],
) -> Dict:
    """
    Calculate CD、HD、F-Score between 2 groups of point cloud

    Args:
        points_a           : shape (N, 3), point cloud A
        points_b           : shape (M, 3), point cloud B
        f_score_thresholds : F-Score 's threshold, like [0.5*vs, 1.0*vs]

    Returns:
        dict, including
            "chamfer_distance"  : float, bi Chamfer Distance
            "chamfer_a2b"       : float, A->B single Chamfer Distance
            "chamfer_b2a"       : float, B->A single Chamfer Distance
            "hausdorff_distance": float, bi Hausdorff Distance
            "hausdorff_a2b"     : float, A->B single Hausdorff Distance
            "hausdorff_b2a"     : float, B->A single Hausdorff Distance
            "f_scores"          : dict, key --> threshold, value --> F-Score
            "precisions"        : dict, key --> threshold, value --> Precision
            "recalls"           : dict, key --> threshold, value --> Recall
    """
    # ---------- to numpy float32 ----------
    if HAS_TORCH and isinstance(points_a, torch.Tensor):
        points_a = points_a.detach().cpu().numpy()
    if HAS_TORCH and isinstance(points_b, torch.Tensor):
        points_b = points_b.detach().cpu().numpy()

    points_a = np.asarray(points_a, dtype=np.float32)
    points_b = np.asarray(points_b, dtype=np.float32)

    assert points_a.ndim == 2 and points_a.shape[1] == 3, "points_a must be (N, 3)"
    assert points_b.ndim == 2 and points_b.shape[1] == 3, "points_b must be (M, 3)"

    tree_a = cKDTree(points_a)
    tree_b = cKDTree(points_b)

    dist_a2b, _ = tree_b.query(points_a, k=1)
    dist_b2a, _ = tree_a.query(points_b, k=1)

    cd_a2b = float(np.mean(dist_a2b ** 2))
    cd_b2a = float(np.mean(dist_b2a ** 2))
    cd     = cd_a2b + cd_b2a

    hd_a2b = float(dist_a2b.max())
    hd_b2a = float(dist_b2a.max())
    hd     = max(hd_a2b, hd_b2a)

    f_scores   = {}
    precisions = {}
    recalls    = {}

    for tau in f_score_thresholds:
        precision = float(np.mean(dist_a2b < tau))
        recall    = float(np.mean(dist_b2a < tau))
        denom     = precision + recall
        f         = 2.0 * precision * recall / denom if denom > 0 else 0.0

        f_scores[tau]   = f
        precisions[tau] = precision
        recalls[tau]    = recall

    return {
        "chamfer_distance"  : cd,
        "chamfer_a2b"       : cd_a2b,
        "chamfer_b2a"       : cd_b2a,
        "hausdorff_distance": hd,
        "hausdorff_a2b"     : hd_a2b,
        "hausdorff_b2a"     : hd_b2a,
        "f_scores"          : f_scores,
        "precisions"        : precisions,
        "recalls"           : recalls,
        'num_points_a': len(points_a),
        'num_points_b': len(points_b),
        'ratio': len(points_a)/len(points_b)
    }


def log_metrics(
    metrics: Dict,
    save_path: str,
    voxel_size: Optional[float] = None,
    extra_info: Optional[Dict] = None,
):

    if os.path.isdir(save_path) or not save_path.endswith(".json"):
        os.makedirs(save_path, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(save_path, f"metrics_{timestamp}.json")
    else:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

    def float_key_dict(d: Dict, vs: Optional[float]) -> Dict:
        result = {}
        for tau, val in d.items():
            label = f"{tau:.6f}"
            if vs is not None:
                label += f"  ({tau / vs:.2f}x_vs)"
            result[label] = round(val, 6)
        return result

    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "chamfer_distance": {
            "total": round(metrics["chamfer_distance"], 6),
            "a2b"  : round(metrics["chamfer_a2b"],      6),
            "b2a"  : round(metrics["chamfer_b2a"],      6),
        },
        "hausdorff_distance": {
            "max": round(metrics["hausdorff_distance"], 6),
            "a2b": round(metrics["hausdorff_a2b"],      6),
            "b2a": round(metrics["hausdorff_b2a"],      6),
        },
        "f_score": {
            "f_scores" : float_key_dict(metrics["f_scores"],   voxel_size),
            "precisions": float_key_dict(metrics["precisions"], voxel_size),
            "recalls"  : float_key_dict(metrics["recalls"],    voxel_size),
        },
    }

    if voxel_size is not None:
        record["voxel_size"] = voxel_size

    if extra_info is not None:
        record["extra_info"] = extra_info

    if 'num_points_a' in metrics.keys():
        record["num_gt"] = metrics['num_points_a']
    if 'num_points_b' in metrics.keys():
        record["num_pred"] = metrics['num_points_b']
    if 'ratio' in metrics.keys():
        record["ratio"] = metrics['ratio']

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=4, ensure_ascii=False)

    print(f"[log_metrics] saved to {save_path}")
    return save_path


def field_to_match(tensor: torch.Tensor, thre: float) -> torch.Tensor:
    return tensor > thre


def filter_sparse_intersections(
    voxels: Union[torch.Tensor, np.ndarray],
    intersected_field: Union[torch.Tensor, np.ndarray],
    threshold: float,
    radius: float = 1.5
) -> Union[torch.Tensor, np.ndarray]:
    """
    vertex NMS based on BDF
    """

    is_tensor = isinstance(intersected_field, torch.Tensor)
    device = intersected_field.device if is_tensor else None


    if is_tensor:
        voxels_np = voxels.detach().cpu().numpy()
        field_np = intersected_field.detach().cpu().numpy()
    else:
        voxels_np = np.asarray(voxels)
        field_np = np.asarray(intersected_field)

    N = voxels_np.shape[0]
    result_mask = np.zeros((N, 3), dtype=bool)


    cand_mask = field_np > threshold
    if not np.any(cand_mask):
        return torch.from_numpy(result_mask).to(device) if is_tensor else result_mask

    # candidate index: (K, 2) -> [voxel_idx, edge_axis]
    cand_indices = np.argwhere(cand_mask)
    cand_vals = field_np[cand_mask]

    offsets = np.array([
        [0.5, 1.0, 1.0],  
        [1.0, 0.5, 1.0], 
        [1.0, 1.0, 0.5]
    ], dtype=np.float32)
    
    cand_coords = voxels_np[cand_indices[:, 0]].astype(np.float32)
    cand_coords += offsets[cand_indices[:, 1]]

    sort_idx = np.argsort(-cand_vals)
    cand_indices = cand_indices[sort_idx]
    cand_coords = cand_coords[sort_idx]

    keep_mask = np.ones(len(cand_coords), dtype=bool)
    
    tree = cKDTree(cand_coords)
    
    for i in range(len(cand_coords)):
        if not keep_mask[i]:
            continue 
        
        neighbors = tree.query_ball_point(cand_coords[i], r=radius)
        
        for n in neighbors:
            if n > i:
                keep_mask[n] = False

    final_indices = cand_indices[keep_mask]
    result_mask[final_indices[:, 0], final_indices[:, 1]] = True

    if is_tensor:
        return torch.from_numpy(result_mask).to(device)
    return result_mask

def recover_intersect_points(
    voxels: Union[torch.Tensor, np.ndarray],
    intersected: Union[torch.Tensor, np.ndarray],
    voxel_size: Union[torch.Tensor, np.ndarray, list, tuple],
) -> Tuple[np.ndarray, np.ndarray]:

    if isinstance(voxels, torch.Tensor):
        voxels = voxels.cpu().numpy()
    if isinstance(intersected, torch.Tensor):
        intersected = intersected.cpu().numpy()
    if isinstance(voxel_size, (torch.Tensor, list, tuple)):
        voxel_size = np.array(voxel_size, dtype=np.float32)

    voxels     = np.asarray(voxels,     dtype=np.int32)
    intersected = np.asarray(intersected, dtype=bool)
    voxel_size  = np.asarray(voxel_size,  dtype=np.float32)

    vx = voxels[:, 0].astype(np.float32)
    vy = voxels[:, 1].astype(np.float32)
    vz = voxels[:, 2].astype(np.float32)
    vs_x, vs_y, vs_z = voxel_size[0], voxel_size[1], voxel_size[2]

    # axis=0: ax0=1(y), ax1=2(z), ax2=0(x)
    # center: ((vx+0.5)*vs_x, (vy+1)*vs_y, (vz+1)*vs_z)
    mask_x = intersected[:, 0]
    pts_x = np.stack([
        (vx[mask_x] + 0.5) * vs_x,
        (vy[mask_x] + 1.0) * vs_y,
        (vz[mask_x] + 1.0) * vs_z,
    ], axis=-1)

    # axis=1: ax0=2(z), ax1=0(x), ax2=1(y)
    # center: ((vx+1)*vs_x, (vy+0.5)*vs_y, (vz+1)*vs_z)
    mask_y = intersected[:, 1]
    pts_y = np.stack([
        (vx[mask_y] + 1.0) * vs_x,
        (vy[mask_y] + 0.5) * vs_y,
        (vz[mask_y] + 1.0) * vs_z,
    ], axis=-1)

    # axis=2: ax0=0(x), ax1=1(y), ax2=2(z)
    # center: ((vx+1)*vs_x, (vy+1)*vs_y, (vz+0.5)*vs_z)
    mask_z = intersected[:, 2]
    pts_z = np.stack([
        (vx[mask_z] + 1.0) * vs_x,
        (vy[mask_z] + 1.0) * vs_y,
        (vz[mask_z] + 0.5) * vs_z,
    ], axis=-1)

    points = np.concatenate([pts_x, pts_y, pts_z], axis=0)  # (M, 3)
    labels = np.concatenate([
        voxels[mask_x],
        voxels[mask_y],
        voxels[mask_z],
    ], axis=0)

    if len(points) == 0:
        points = np.zeros((1, 3), dtype=np.float32)
        labels = np.zeros((1, 3), dtype=np.int32)

    return points, labels


def average_metrics(metrics_list: List[Dict]) -> Dict:
    
    assert len(metrics_list) > 0, "metrics_list can not be none"

    tau_keys = list(metrics_list[0]["f_scores"].keys())

    accum = {
        "chamfer_distance": 0.0,
        "chamfer_a2b"     : 0.0,
        "chamfer_b2a"     : 0.0,
        "hausdorff_distance": 0.0,
        "hausdorff_a2b"   : 0.0,
        "hausdorff_b2a"   : 0.0,
        "f_scores"  : {tau: 0.0 for tau in tau_keys},
        "precisions": {tau: 0.0 for tau in tau_keys},
        "recalls"   : {tau: 0.0 for tau in tau_keys},
        'ratio': 0.0,
    }

    for m in metrics_list:
        accum["chamfer_distance"] += m["chamfer_distance"]
        accum["chamfer_a2b"]      += m["chamfer_a2b"]
        accum["chamfer_b2a"]      += m["chamfer_b2a"]
        accum["hausdorff_distance"] += m["hausdorff_distance"]
        accum["hausdorff_a2b"]    += m["hausdorff_a2b"]
        accum["hausdorff_b2a"]    += m["hausdorff_b2a"]
        accum["ratio"] += m["ratio"]
        for tau in tau_keys:
            accum["f_scores"][tau]   += m["f_scores"][tau]
            accum["precisions"][tau] += m["precisions"][tau]
            accum["recalls"][tau]    += m["recalls"][tau]

    n = len(metrics_list)
    avg = {
        "chamfer_distance"  : accum["chamfer_distance"]   / n,
        "chamfer_a2b"       : accum["chamfer_a2b"]        / n,
        "chamfer_b2a"       : accum["chamfer_b2a"]        / n,
        "hausdorff_distance": accum["hausdorff_distance"] / n,
        "hausdorff_a2b"     : accum["hausdorff_a2b"]      / n,
        "hausdorff_b2a"     : accum["hausdorff_b2a"]      / n,
        "ratio"             : accum["ratio"]              / n,
        "f_scores"  : {tau: accum["f_scores"][tau]   / n for tau in tau_keys},
        "precisions": {tau: accum["precisions"][tau] / n for tau in tau_keys},
        "recalls"   : {tau: accum["recalls"][tau]    / n for tau in tau_keys},
    }

    return avg