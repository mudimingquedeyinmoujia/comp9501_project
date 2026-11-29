import os
import sys
import types
# cheat system that you can only use cpu nodes to run this code
sys.modules['o_voxel.postprocess'] = types.ModuleType('o_voxel.postprocess')
sys.modules['o_voxel.rasterize'] = types.ModuleType('o_voxel.rasterize')
import importlib
import argparse
import pandas as pd
import numpy as np
import torch
import pickle
sys.path.append('/path/to/your/o-voxel')
import o_voxel.io as oio
import o_voxel.convert as oconvert
from easydict import EasyDict as edict
from functools import partial
from bdf_utils.util_field import field_normalize, calc_masked_distribution_metrics, calc_true_proportion
import json


def _dual_grid_mesh(file, metadatum, mesh_dump_root, root):
    sha256 = metadatum['sha256']
    try:
        pack = {'sha256': sha256}
        data = None
        for res in opt.resolution:
            need_process = False

            # check if already processed
            j_path=os.path.join(root, f'dual_grid_{res}', 'info', f'{sha256}.json')
            v_path=os.path.join(root, f'dual_grid_{res}', f'{sha256}.vxz')
            if os.path.exists(v_path) and os.path.exists(j_path):
                try:
                    with open(j_path, 'r', encoding='utf-8') as f:
                        vxz_json_data = json.load(f)
                    info = oio.read_vxz_info(os.path.join(root, f'dual_grid_{res}', f'{sha256}.vxz'))
                    pack[f'dual_grid_converted_{res}'] = True
                    pack[f'dual_grid_size_{res}'] = info['num_voxel']
                    pack[f'dual_gird_match_ratio_{res}'] = vxz_json_data['match_ratio']
                except Exception as e:
                    print(f'Error reading {sha256}.vxz: {e}')
                    need_process = True
            else:
                need_process = True
                # raise Exception('not exist')

            # process mesh
            if need_process:
                if data is None:
                    with open(os.path.join(mesh_dump_root, 'mesh_dumps', f'{sha256}.pickle'), 'rb') as f:
                        dump = pickle.load(f)
                    start = 0
                    vertices = []
                    faces = []
                    for obj in dump['objects']:
                        if obj['vertices'].size == 0 or obj['faces'].size == 0:
                            continue
                        vertices.append(obj['vertices'])
                        faces.append(obj['faces'] + start)
                        start += len(obj['vertices'])
                    vertices = torch.from_numpy(np.concatenate(vertices, axis=0)).float()
                    faces = torch.from_numpy(np.concatenate(faces, axis=0)).long()
                    vertices_min = vertices.min(dim=0)[0]
                    vertices_max = vertices.max(dim=0)[0]
                    center = (vertices_min + vertices_max) / 2
                    scale = 0.99999 / (vertices_max - vertices_min).max()
                    vertices = (vertices - center) * scale
                    assert torch.all(vertices >= -0.5) and torch.all(vertices <= 0.5), 'vertices out of range'
                    data = {'vertices': vertices, 'faces': faces}

                voxel_indices, dual_vertices, dual_vertices_o, intersected, intersected_points, intersected_ids, intersected_rel, intersected_match_int32, intersected_field = oconvert.mesh_to_flexible_dual_grid_uni(
                    **data,
                    grid_size=res,
                    aabb=[[-0.5,-0.5,-0.5],[0.5,0.5,0.5]],
                    face_weight=1.0,
                    boundary_weight=0.2,
                    regularization_weight=1e-2,
                    timing=False,
                )
                dual_vertices = dual_vertices * res - voxel_indices
                assert torch.all(dual_vertices >= -1e-3) and torch.all(dual_vertices <= 1+1e-3), 'dual_vertices out of range'
                dual_vertices = torch.clamp(dual_vertices, 0, 1)
                dual_vertices = (dual_vertices * 255).type(torch.uint8)
                intersected_s = (intersected[:, 0:1] + 2 * intersected[:, 1:2] + 4 * intersected[:, 2:3]).type(torch.uint8)
                
                # compress 3 bool into uint8 (0~7)
                intersected_match = intersected_match_int32 > 0
                match_ratio = calc_true_proportion(intersected, intersected_match)


                intersected_field[intersected_match] = 1.0
                intersected_field = field_normalize(intersected_field) # [1/3,1]---> [0,1]

                field_info = calc_masked_distribution_metrics(intersected, intersected_field)
                field_info['match_ratio'] = match_ratio

                intersected_field = (intersected_field * 255).type(torch.uint8)

                intersected_match = (intersected_match[:, 0:1] + 2 * intersected_match[:, 1:2] + 4 * intersected_match[:, 2:3]).type(torch.uint8)

                save_v_path=os.path.join(root, f'dual_grid_{res}', f'{sha256}.vxz')
                save_j_path=os.path.join(root, f'dual_grid_{res}', 'info', f'{sha256}.json')

                oio.write_vxz(
                    save_v_path,
                    voxel_indices,
                    {'vertices': dual_vertices, 'intersected': intersected_s, 'intersected_match': intersected_match,
                     'intersected_rel': intersected_rel,'intersected_field': intersected_field},
                )
                with open(save_j_path, 'w', encoding='utf-8') as f:
                    json.dump(field_info, f, ensure_ascii=False, indent=4)

                pack[f'dual_grid_converted_{res}'] = True
                pack[f'dual_grid_size_{res}'] = len(dual_vertices)
                pack[f'dual_gird_match_ratio_{res}'] = match_ratio

        return pack
    except Exception as e:
        print(f'Error processing {sha256}: {e}')
        return {'sha256': sha256, 'error': str(e)}


if __name__ == '__main__':
    dataset_utils = importlib.import_module(f'datasets.{sys.argv[1]}')

    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, required=True,
                        help='Directory to save the metadata')
    parser.add_argument('--mesh_dump_root', type=str, default=None,
                        help='Directory to load mesh dumps')
    parser.add_argument('--dual_grid_root', type=str, default=None,
                        help='Directory to save dual grids')
    parser.add_argument('--filter_low_aesthetic_score', type=float, default=None,
                        help='Filter objects with aesthetic score lower than this value')
    parser.add_argument('--instances', type=str, default=None,
                        help='Instances to process')
    dataset_utils.add_args(parser)
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--resolution', type=str, default=512)
    parser.add_argument('--world_size', type=int, default=1)
    parser.add_argument('--max_workers', type=int, default=0)
    opt = parser.parse_args(sys.argv[2:])
    opt = edict(vars(opt))
    opt.resolution = [int(x) for x in opt.resolution.split(',')]
    
    rank_dir_name = f'rank_{opt.rank:03}'
    opt.mesh_dump_root = os.path.join(opt.root, rank_dir_name)
    opt.dual_grid_root = os.path.join(opt.root, rank_dir_name)

    for res in opt.resolution:
        os.makedirs(os.path.join(opt.dual_grid_root, f'dual_grid_{res}', 'new_records'), exist_ok=True)
        os.makedirs(os.path.join(opt.dual_grid_root, f'dual_grid_{res}', 'info'), exist_ok=True)

    # get file list
    if not os.path.exists(os.path.join(opt.root, 'metadata.csv')):
        raise ValueError('metadata.csv not found')
    metadata = pd.read_csv(os.path.join(opt.root, 'metadata.csv')).set_index('sha256')
    if os.path.exists(os.path.join(opt.root, 'aesthetic_scores', 'metadata.csv')):
        metadata = metadata.combine_first(pd.read_csv(os.path.join(opt.root, 'aesthetic_scores','metadata.csv')).set_index('sha256'))
    if os.path.exists(os.path.join(opt.mesh_dump_root, 'mesh_dumps', 'metadata.csv')):
        metadata = metadata.combine_first(pd.read_csv(os.path.join(opt.mesh_dump_root, 'mesh_dumps', 'metadata.csv')).set_index('sha256'))
    for res in opt.resolution:
        if os.path.exists(os.path.join(opt.dual_grid_root, f'dual_grid_{res}', 'metadata.csv')):
            dual_grid_metadata = pd.read_csv(os.path.join(opt.dual_grid_root, f'dual_grid_{res}', 'metadata.csv')).set_index('sha256')
            dual_grid_metadata = dual_grid_metadata.rename(columns={'dual_grid_converted': f'dual_grid_converted_{res}', 'dual_grid_size': f'dual_grid_size_{res}'})
            metadata = metadata.combine_first(dual_grid_metadata)
    metadata = metadata.reset_index()
    if opt.instances is None:
        if opt.filter_low_aesthetic_score is not None:
            metadata = metadata[metadata['aesthetic_score'] >= opt.filter_low_aesthetic_score]
        metadata = metadata[metadata['mesh_dumped'] == True]
        mask = np.zeros(len(metadata), dtype=bool)
        for res in opt.resolution:
            if f'dual_grid_converted_{res}' in metadata.columns:
                mask |= metadata[f'dual_grid_converted_{res}'] != True
            else:
                mask[:] = True
                break
        metadata = metadata[mask]
    else:
        if os.path.exists(opt.instances):
            with open(opt.instances, 'r') as f:
                instances = f.read().splitlines()
        else:
            instances = opt.instances.split(',')
        metadata = metadata[metadata['sha256'].isin(instances)]

    
    mesh_dir = os.path.join(opt.mesh_dump_root, 'mesh_dumps')
    # scan existed .pickle
    if os.path.exists(mesh_dir):
        local_sha256s = [f.replace('.pickle', '') for f in os.listdir(mesh_dir) if f.endswith('.pickle')]
    else:
        local_sha256s = []
    
    # only process dumped data
    metadata = metadata[metadata['sha256'].isin(local_sha256s)]
    
    # filter to accelerate
    if 'num_vertices' in metadata.columns and 'num_faces' in metadata.columns:

        valid_v_mask = metadata['num_vertices'] > 10
        metadata = metadata[valid_v_mask]

        valid_f_mask = metadata['num_faces'] > 10
        metadata = metadata[valid_f_mask]
        
        # V = metadata['num_vertices']
        # F = metadata['num_faces']
        
        # ratio_mask = (F / V >= 1.8) & (F / V <= 2.1)
        # ratio_mask = (F / V >= 1.6) & (F / V <= 2.3)
        
        # faces_mask = F < 10000

        # metadata = metadata[ratio_mask & faces_mask]
        # metadata = metadata[ratio_mask]


        # rend_mask = metadata['cond_rendered'] == True
        # metadata = metadata[rend_mask]
    else:
        print("can not find col 'num_vertices' or 'num_faces' in metadata.csv, skip")
    
    print(f'Rank {opt.rank} processing {len(metadata)} objects from local directory...')

    # process objects
    func = partial(_dual_grid_mesh, root=opt.dual_grid_root, mesh_dump_root=opt.mesh_dump_root)
    dual_grids = dataset_utils.foreach_instance(metadata, None, func, max_workers=opt.max_workers, no_file=True, desc='Dual griding')
    if 'error' in dual_grids.columns:
        errors = dual_grids[dual_grids[f'error'].notna()]
        with open('errors.txt', 'w') as f:
            f.write('\n'.join(errors['sha256'].tolist()))
    for res in opt.resolution:
        if f'dual_grid_converted_{res}' in dual_grids.columns:
            dual_grid_metadata = dual_grids[dual_grids[f'dual_grid_converted_{res}'] == True]
            if len(dual_grid_metadata) > 0:
                dual_grid_metadata = dual_grid_metadata[['sha256', f'dual_grid_converted_{res}', f'dual_grid_size_{res}', f'dual_gird_match_ratio_{res}']]
                # dual_grid_metadata = dual_grid_metadata.rename(columns={f'dual_grid_converted_{res}': 'dual_grid_converted', f'dual_grid_size_{res}': 'dual_grid_size'})
                dual_grid_metadata.to_csv(os.path.join(opt.dual_grid_root, f'dual_grid_{res}', 'new_records', f'part_{opt.rank}.csv'), index=False)
    