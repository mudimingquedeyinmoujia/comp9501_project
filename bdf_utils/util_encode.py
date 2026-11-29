    
import os
import o_voxel
from util_vis import save_v, save_vf, get_asset
from util_pc import recover_intersect_points
from util_decode import vxz_to_native_gatherfield, get_path_dic
from util_csv_sample import get_time_str
import torch
import numpy as np
from util_field import plot_tensor_distribution_no_zeros, field_normalize
# python setup.py build_ext --inplace
# export PYTHONPATH="/public/home/gcsong/workspace/release_BDF/MeshBDF/o-voxel:$PYTHONPATH"

def encode_mesh_from_origin(sha256, input_path, target_dir, resolution, save_orinorm=True, save_pc_ori=True, remap=False, save_pc_match=False, save_vxz=False):
    target_dir = os.path.join(target_dir, "encode_results")
    os.makedirs(target_dir, exist_ok=True)
    asset, mesh = get_asset(input_path)

    verts_numpy = mesh.vertices
    faces_numpy = mesh.faces

    verts_torch = torch.from_numpy(verts_numpy).float()
    faces_torch = torch.from_numpy(faces_numpy).long()

    if save_orinorm:
        save_name_origin=f"originNorm_{sha256}.ply"
        save_path_origin = os.path.join(
        target_dir, save_name_origin)
        save_vf(save_path_origin, vertices=verts_numpy, faces=faces_numpy)

    if save_pc_ori:
        save_name_v=f"originPc_{sha256}.ply"
        save_path_v = os.path.join(
            target_dir, save_name_v)
        save_v(save_path_v, vertices=verts_numpy)

    voxel_indices, dual_vertices, dual_vertices_o, intersected, intersected_points, intersected_ids, intersected_rel, intersected_match_int32, intersected_field = o_voxel.convert.mesh_to_flexible_dual_grid_uni(
        verts_torch, faces_torch,
        grid_size=resolution,                              # Resolution
        aabb=[[-0.5,-0.5,-0.5],[0.5,0.5,0.5]],      # Axis-aligned bounding box
        face_weight=1.0,                            # Face term weight in QEF
        boundary_weight=0.2,                        # Boundary term weight in QEF
        regularization_weight=1e-2,                 # Regularization term weight in QEF
        timing=True
    )

    if remap:
        vid = o_voxel.serialize.encode_seq(voxel_indices)
        mapping = torch.argsort(vid)

        voxel_indices = voxel_indices[mapping] # N, 3 torch.int32
        dual_vertices = dual_vertices[mapping] # N, 3 torch.float32
        dual_vertices_o = dual_vertices_o[mapping]
        intersected = intersected[mapping] # N, 3 torch.bool
        intersected_points = intersected_points[mapping] 
        intersected_ids = intersected_ids[mapping]
        intersected_rel = intersected_rel[mapping] # N, 18 torch.uint8->torch.bool
        intersected_match_int32 = intersected_match_int32[mapping] # N, 3 torch.int32
        intersected_field = intersected_field[mapping] # N,3 torch.float32

    intersected_match = intersected_match_int32 > 0

    # transform
    intersected_field[intersected_match] = 1.0
    intersected_field = field_normalize(intersected_field) # [1/3,1]---> [0,1]
    plot_tensor_distribution_no_zeros(intersected_field, save_path=os.path.join(target_dir, f"field_stat_{sha256}.png"))
    
    dual_vertices = dual_vertices * resolution - voxel_indices # 0-1 global ---> 0-1 (N, 3) local
    assert torch.all(dual_vertices >= -1e-3) and torch.all(dual_vertices <= 1+1e-3), 'dual_vertices out of range'
    dual_vertices = torch.clamp(dual_vertices, 0, 1)
    dual_vertices_o = dual_vertices_o * resolution - voxel_indices # # 0-1 global ---> 0-1 (N, 3) local == 0.5
    intersected_points = intersected_points * resolution # (N, 3, 3) 0-1 ---> 0-reso


    # recover pc
    aabb=np.array([[-0.5,-0.5,-0.5],[0.5,0.5,0.5]])
    voxel_size_recover = (aabb[1] - aabb[0]) / resolution
    voxel_size=voxel_size_recover[0]

    pc_recover, _ = recover_intersect_points(voxel_indices, intersected_match, voxel_size_recover)
    pc_recover = pc_recover + aabb[0].reshape(1, 3)
    
    if save_pc_match:
        save_name_pcm = f"pcMatch_{sha256}.ply"
        save_path_pcm = os.path.join(target_dir, save_name_pcm)
        save_v(filepath=save_path_pcm, vertices=pc_recover)
    

    if save_vxz:
        
        dual_vertices_s = (dual_vertices * 255).type(torch.uint8)
        intersected_field_s = (intersected_field * 255).type(torch.uint8)
        intersected_s = (intersected[:, 0:1] + 2 * intersected[:, 1:2] + 4 * intersected[:, 2:3]).type(torch.uint8)

        intersected_match_s = (intersected_match[:, 0:1] + 2 * intersected_match[:, 1:2] + 4 * intersected_match[:, 2:3]).type(torch.uint8)
        o_voxel.io.write_vxz(
            os.path.join(target_dir, f'reso{resolution}_{sha256}.vxz'),
            voxel_indices,
            {'vertices': dual_vertices_s, 'intersected': intersected_s, 'intersected_match': intersected_match_s,
                'intersected_rel': intersected_rel, 'intersected_field': intersected_field_s},
        )

    return {
        'coords': voxel_indices,
        'dual_vertices': dual_vertices,
        'intersected': intersected,
        'intersected_match': intersected_match,
        'intersected_rel': intersected_rel.bool(),
        'intersected_field': intersected_field
    }



if __name__ == "__main__":
    
    pass

