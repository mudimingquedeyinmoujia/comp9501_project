import numpy as np
import os
import torch
import o_voxel
# from trellis2.modules import sparse as sp
from util_vis import save_v, save_vf, save_colored_quad_ply_fast
from util_flood import save_edge_nx_fast, generate_node_colors,graph_flood_fill2
from util_graph import save_mesh_from_frame, export_multimesh_field_to_obj_fast
from util_pc import recover_intersect_points, filter_sparse_intersections

def get_path_dic():
    path_dic = {
        's00_pc': "",
        's01_mcface': "",
        's02_mcedgeAll': "",
        's02_mcedgeValid': "",
        's03_floodcolor': "",
        's04_floodedge': "",
        's05_floodface': "",
        's06_vxz': "",
        's07_video': "",
        's08_pbr': "",
        's09_glbmeta': "",
    }
    return path_dic

def save_vxz_dic(vxz_dic, save_path):
    # vxz dic to .vxz file
    assert save_path.endswith('.vxz')
    coords = vxz_dic['coords']
    dual_vertices = vxz_dic['dual_vertices']
    dual_vertices = torch.clamp(dual_vertices, 0, 1)
    dual_vertices = (dual_vertices * 255).type(torch.uint8)
    intersected = vxz_dic['intersected']
    intersected = (intersected[:, 0:1] + 2 * intersected[:, 1:2] + 4 * intersected[:, 2:3]).type(torch.uint8)
    intersected_match = None
    if vxz_dic.get('intersected_match') is not None:
        intersected_match = vxz_dic['intersected_match']
        intersected_match = (intersected_match[:, 0:1] + 2 * intersected_match[:, 1:2] + 4 * intersected_match[:, 2:3]).type(torch.uint8)

    intersected_rel = None
    if vxz_dic.get('intersected_rel') is not None:
        intersected_rel = vxz_dic['intersected_rel'].type(torch.uint8)

    intersected_field = None
    if vxz_dic.get('intersected_field') is not None:
        intersected_field = vxz_dic['intersected_field']
        intersected_field = torch.clamp(intersected_field, 0, 1)
        intersected_field = (intersected_field * 255).type(torch.uint8)

    if intersected_field is not None:
        o_voxel.io.write_vxz(
            save_path,
            coords,
            {'vertices': dual_vertices, 'intersected': intersected, 'intersected_field': intersected_field},
        )
    else: # old version, just ignore
        o_voxel.io.write_vxz(
            save_path,
            coords,
            {'vertices': dual_vertices, 'intersected': intersected, 'intersected_match': intersected_match,
                'intersected_rel': intersected_rel},
        )

def read_vxz_dic(vxz_path):
    coords, attr = o_voxel.io.read_vxz(vxz_path, num_threads=1)
    dual_vertices = (attr['vertices'] / 255.0).float()  # 0-1 (N, 3) local
    intersected = torch.cat([
        attr['intersected'] % 2,
        attr['intersected'] // 2 % 2,
        attr['intersected'] // 4 % 2,
    ], dim=-1).bool()

    # new
    intersected_match = None
    if attr.get('intersected_match') is not None:
        intersected_match = torch.cat([
            attr['intersected_match'] % 2,
            attr['intersected_match'] // 2 % 2,
            attr['intersected_match'] // 4 % 2,
        ], dim=-1).bool()

    intersected_rel = None
    if attr.get('intersected_rel') is not None:
        intersected_rel = attr['intersected_rel'].bool()

    intersected_field = None
    if attr.get('intersected_field') is not None:
        intersected_field = (attr['intersected_field'] / 255.0).float()

    return {
        'coords': coords,
        'dual_vertices': dual_vertices,
        'intersected': intersected,
        'intersected_match': intersected_match,
        'intersected_rel': intersected_rel,
        'intersected_field': intersected_field
    }

def read_vxz_sp(vxz_path):
    vxz_dic = read_vxz_dic(vxz_path)
    coords=vxz_dic['coords']
    vertices = sp.SparseTensor(
        vxz_dic['dual_vertices'],
        torch.cat([torch.zeros_like(coords[:, 0:1]), coords], dim=-1),
    )
    intersected = vertices.replace(vxz_dic['intersected'])
    # new
    intersected_match = vertices.replace(vxz_dic['intersected_match'])
    intersected_rel = vertices.replace(vxz_dic['intersected_rel'])
    return coords, vertices, intersected, intersected_match, intersected_rel

def read_vxz_spfield(vxz_path):
    vxz_dic = read_vxz_dic(vxz_path)
    coords=vxz_dic['coords']
    vertices = sp.SparseTensor(
        vxz_dic['dual_vertices'],
        torch.cat([torch.zeros_like(coords[:, 0:1]), coords], dim=-1),
    )
    intersected = vertices.replace(vxz_dic['intersected'])
    intersected_field = vertices.replace(vxz_dic['intersected_field'])
    return coords, vertices, intersected, intersected_field


def vxz_to_native_gatherfield(sha256, vxz_info, path_dic, resolution, rec_mode="pc_mcedge_mcface_contour_floodc", ret_pc=False, threshold=0.99, radius=1.5):
    # rec_mode: pc_quads
    if isinstance(vxz_info, str):
        vxz_dic=read_vxz_dic(vxz_info)
    elif isinstance(vxz_info, dict):
        vxz_dic=vxz_info
    else:
        raise Exception('not implement')
    
    
    voxel_indices=vxz_dic['coords']
    dual_vertices=vxz_dic['dual_vertices']
    intersected=vxz_dic['intersected']
    # intersected_match=vxz_dic['intersected_match']
    intersected_field=vxz_dic['intersected_field']

    assert intersected_field is not None

    intersected_match_filtered = filter_sparse_intersections(voxel_indices, intersected_field, threshold=threshold, radius=radius)
    
    aabb=np.array([[-0.5,-0.5,-0.5],[0.5,0.5,0.5]])
    voxel_size_recover = (aabb[1] - aabb[0]) / resolution

    pc_recover_from_field, _ = recover_intersect_points(voxel_indices, intersected_match_filtered, voxel_size_recover)
    pc_recover_from_field = pc_recover_from_field + aabb[0].reshape(1, 3)

    # pc_recover_from_match, _ = recover_intersect_points(voxel_indices, intersected_match, voxel_size_recover)
    # pc_recover_from_match = pc_recover_from_match + aabb[0].reshape(1, 3)
    
    if "pc" in rec_mode:
        save_name_pc = f"pc_field_{sha256}_reso{resolution}.ply"
        save_path_pc = os.path.join(path_dic['s00_pc'], save_name_pc)
        save_v(filepath=save_path_pc, vertices=pc_recover_from_field)

        # save_name_pc = f"pc_match_{sha256}_reso{resolution}.ply"
        # save_path_pc = os.path.join(path_dic['s00_pc'], save_name_pc)
        # save_v(filepath=save_path_pc, vertices=pc_recover_from_match)

    if ret_pc: # np.array [-0.5, 0.5]
        return pc_recover_from_field

    rec_verts, rec_verts_o, rec_faces,  flood_dic = o_voxel.convert.flexible_dual_grid_to_mesh_field(
        voxel_indices.cuda(), 
        dual_vertices.cuda(), 
        intersected.cuda(), 
        intersected_match_filtered.cuda(),
        intersected_field.cuda(),
        aabb=aabb,
        grid_size=resolution,
    )


    vertex_key = "quad_center_o" if "debug" in rec_mode else "quad_center"
    
    if "mcface" in rec_mode:
        save_name_mcavg = f"s01_mcface_{sha256}_reso{resolution}.obj"
        save_path_mcavg = os.path.join(
            path_dic['s01_mcface'], 
            save_name_mcavg)
        export_multimesh_field_to_obj_fast(flood_dic, output_filepath=save_path_mcavg, vertex_key=vertex_key)

    if "mcedge" in rec_mode:
        save_name_mcedgesall = f"s02_mcedgeAll_{sha256}_reso{resolution}.obj"
        save_path_mcedgesall = os.path.join(
            path_dic['s02_mcedgeAll'], 
            save_name_mcedgesall)
        save_edge_nx_fast(node_vertex=flood_dic[vertex_key], final_start_nodes=None, collision_edges=flood_dic['all_edges'], file_path=save_path_mcedgesall)
        
    print('start flood filling')
    
    strategys = []
    if "contour" in rec_mode:
        strategys.append("contour")
    if "voro" in rec_mode:
        strategys.append("voro")

    for strategy in strategys:
        
        collisions, node_owner = graph_flood_fill2(
            flood_dic[vertex_key], 
            flood_dic['start_nodes'], 
            flood_dic['all_edges'], 
            flood_dic['field'],
            strategy=strategy, 
        )
        collisions = collisions.cpu().tolist()
        node_colors = generate_node_colors(node_owner, num_starts=len(flood_dic['start_nodes']))
        RED_COLOR = torch.tensor([255, 0, 0], dtype=torch.uint8, device=flood_dic['start_nodes'].device)
        node_colors[flood_dic['start_nodes']] = RED_COLOR

        # save flood results
        if "floodc" in rec_mode:
            save_name_floodc = f"s03_floodcolor_{strategy}_{sha256}_reso{resolution}.ply"
            save_path_floodc = os.path.join(
            path_dic['s03_floodcolor'], 
            save_name_floodc)
            save_colored_quad_ply_fast(rec_verts, rec_faces, node_colors, save_path_floodc)

        # saving frames
        save_name_floode = f"s04_floodedge_{strategy}_{sha256}_reso{resolution}.obj"
        save_path_floode = os.path.join(
        path_dic['s04_floodedge'], 
        save_name_floode)
        print(f'saving flood edges: {save_path_floode}')
        save_edge_nx_fast(node_vertex=flood_dic[vertex_key], final_start_nodes=flood_dic['start_nodes'], collision_edges=collisions, file_path=save_path_floode)
        
        # saving faces
        save_name_flood = f"s05_floodface_{strategy}_{sha256}_reso{resolution}.obj"
        save_path_flood = os.path.join(path_dic['s05_floodface'], save_name_flood)
        print(f'saving flood faces: {save_path_flood}')
        save_mesh_from_frame(node_vertex=flood_dic[vertex_key], final_start_nodes=flood_dic['start_nodes'], collision_edges=collisions, file_path=save_path_flood, mani_check=True)


def vxz_to_remesh(sha256, vxz_info, save_dir, resolution):
    # rec_mode: pc_quads
    if isinstance(vxz_info, str):
        vxz_dic=read_vxz_dic(vxz_info)
    elif isinstance(vxz_info, dict):
        vxz_dic=vxz_info
    else:
        raise Exception('not implement')
    
    os.makedirs(save_dir, exist_ok=True)

    voxel_indices=vxz_dic['coords']
    dual_vertices=vxz_dic['dual_vertices']
    intersected=vxz_dic['intersected']

    aabb=np.array([[-0.5,-0.5,-0.5],[0.5,0.5,0.5]])
    mesh_verts_torch, mesh_triangles_torch = o_voxel.convert.flexible_dual_grid_to_mesh(
        voxel_indices.cuda(), 
        dual_vertices.cuda(), 
        intersected.cuda(), 
        aabb=aabb,
        grid_size=resolution,
        train=False
    )

    mesh_verts_numpy, mesh_triangles_numpy = mesh_verts_torch.cpu().numpy(), mesh_triangles_torch.cpu().numpy()
    save_path = os.path.join(save_dir, f"remesh{resolution}_{sha256}.ply")
    save_vf(save_path, mesh_verts_numpy, mesh_triangles_numpy)
    return mesh_verts_numpy, mesh_triangles_numpy

def apply_threshold_b(feats, threshold=0.5):
    """logit → bool"""
    prob = torch.sigmoid(feats) if isinstance(feats, torch.Tensor) else torch.sigmoid(torch.tensor(feats))
    return (prob > threshold).bool()


def logits_field_to_vxzinfo_list_bdf(logits_dic):
    pred_vertice, pred_intersected, pred_field  = logits_dic['vertices'], logits_dic['intersected'], logits_dic['logits_field']
    
    vxz_dic_per_batch = []
    for pred_d, pred_i, pred_f in zip(pred_vertice, pred_intersected, pred_field):
        pred_i_bin = pred_i.feats
        clean_field = torch.sigmoid(pred_f.feats)
        clean_field[~pred_i_bin.view_as(clean_field)] = 0.0
        
        vxz_dic_per_batch.append({
            'coords': pred_d.coords[:, 1:], 
            'dual_vertices': pred_d.feats, 
            'intersected': pred_i_bin, 
            'intersected_field': clean_field,
        })
    return vxz_dic_per_batch


if __name__ == "__main__":
    
    pass

                