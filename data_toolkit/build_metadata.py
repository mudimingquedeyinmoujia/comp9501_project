import os
import shutil
import sys
import time
import importlib
import argparse
import pandas as pd
from easydict import EasyDict as edict
from tqdm import tqdm


def update_metadata(base_root, task_name, opt):
    # task_name: including "mesh_dumps(.pickle)","pbr_dumps(.pickle)","dual_grid_512(.vxz)","shape_latents/vae_version(.npz)","renders_cond(.png)","asset_stats"
    if not os.path.exists(base_root):
        return None
        
    timestamp = str(int(time.time()))
    df_parts = []
    files_to_move = []

    # list all rank dirs in base root
    rank_dirs = [d for d in os.listdir(base_root) if os.path.isdir(os.path.join(base_root, d)) and d.startswith('rank_')]
    
    paths_to_check = []
    if rank_dirs:
        for rank_dir in rank_dirs:
            paths_to_check.append((rank_dir, os.path.join(base_root, rank_dir, task_name)))
    else:
        # if no rank dir, back to origin trellis.2
        paths_to_check.append((None, os.path.join(base_root, task_name)))
    
    for rank_dir, task_path in tqdm(paths_to_check, desc=task_name):
        if not os.path.exists(task_path):
            continue
            
        merged_dir = os.path.join(task_path, 'merged_records')
        new_dir = os.path.join(task_path, 'new_records')
        
        os.makedirs(merged_dir, exist_ok=True)
        os.makedirs(new_dir, exist_ok=True)
        
        if opt.from_merged_records:
            df_files = [f for f in os.listdir(merged_dir) if f.endswith('.csv') and int(f.split('_')[0]) >= opt.record_start]
            source_dir = merged_dir
        else:
            df_files = [f for f in os.listdir(new_dir) if f.startswith('part_') and f.endswith('.csv')]
            source_dir = new_dir
            
        for f in df_files:
            file_path = os.path.join(source_dir, f)
            try:

                print(f"Reading: {file_path}", flush=True) 
                df = pd.read_csv(file_path, dtype={'sha256': str})
                # 只有当处于 rank 模式时，才加上 rank 列
                if rank_dir is not None:
                    df['rank'] = rank_dir

                # rename dual_grid_xxx
                if task_name.startswith('dual_grid_'):
                    
                    res = task_name.split('_')[-1]
                    
                    if 'dual_grid_size' in df.columns:
                        df = df.rename(columns={'dual_grid_size': f'dual_grid_size_{res}'})
                        
                    if 'dual_grid_converted' in df.columns:
                        df = df.rename(columns={'dual_grid_converted': f'dual_grid_converted_{res}'})

                df_parts.append(df)
                if not opt.from_merged_records:
                    files_to_move.append((file_path, os.path.join(merged_dir, f'{timestamp}_{f}')))
            except Exception as e:
                print(f"Failed to read {f}: {e}")

    if len(df_parts) > 0:
        if os.path.exists(os.path.join(opt.root, 'metadata.csv')):
            metadata = pd.read_csv(os.path.join(opt.root, 'metadata.csv'), dtype={'sha256': str})
        else:
            columns = df_parts[0].columns
            metadata = pd.DataFrame(columns=columns)
            
        metadata.set_index('sha256', inplace=True)
        print('combine_first ing...')
        for df_part in tqdm(df_parts, desc=task_name):
            if 'sha256' in df_part.columns:
                df_part.set_index('sha256', inplace=True)
                metadata = df_part.combine_first(metadata)
        print('saving new metadata.csv ...') 
        metadata.to_csv(os.path.join(opt.root, 'metadata.csv'))
        print('removing part_xxx.csv ...')
        for src, dst in tqdm(files_to_move, desc=task_name):
            shutil.move(src, dst)
            
        return metadata
    else:
        if os.path.exists(os.path.join(opt.root, 'metadata.csv')):
            return pd.read_csv(os.path.join(opt.root, 'metadata.csv'), dtype={'sha256': str})
            
    return None


if __name__ == '__main__':
    dataset_utils = importlib.import_module(f'datasets.{sys.argv[1]}')
    # python data_toolkit/build_metadata.py texverse --root /path/to/your/dataset/
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, required=True,
                        help='Directory to save the metadata')
    parser.add_argument('--vae_version', type=str, default=None,
                        help='for vae')
    parser.add_argument('--download_root', type=str, default=None,
                        help='Directory to save the downloaded files')
    parser.add_argument('--thumbnail_root', type=str, default=None,
                        help='Directory to save the thumbnail files')
    parser.add_argument('--render_cond_root', type=str, default=None,
                        help='Directory to save the render condition files')
    parser.add_argument('--mesh_dump_root', type=str, default=None,
                        help='Directory to save the mesh files')
    parser.add_argument('--pbr_dump_root', type=str, default=None,
                        help='Directory to save the pbr files')
    parser.add_argument('--dual_grid_root', type=str, default=None,
                        help='Directory to save the dual grid files')
    parser.add_argument('--pbr_voxel_root', type=str, default=None,
                        help='Directory to save the pbr voxel files')
    parser.add_argument('--ss_latent_root', type=str, default=None,
                        help='Directory to save the sparse structure latent files')
    parser.add_argument('--shape_latent_root', type=str, default=None,
                        help='Directory to save the shape latent files')
    parser.add_argument('--pbr_latent_root', type=str, default=None,
                        help='Directory to save the pbr latent files')
    parser.add_argument('--field', type=str, default='all',
                        help='Fields to process, separated by commas')
    parser.add_argument('--from_file', action='store_true',
                        help='Build metadata from file instead of from records of processings.' +
                             'Useful when some processing fail to generate records but file already exists.')
    parser.add_argument('--from_merged_records', action='store_true',
                        help='Build metadata from merged records')
    parser.add_argument('--record_start', type=int)
    parser.add_argument('--rebuild', action='store_true',
                        help='Rebuild metadata from scratch, ignore existing metadata.')
    dataset_utils.add_args(parser)
    opt = parser.parse_args(sys.argv[2:])
    opt = edict(vars(opt))
    opt.download_root = opt.download_root or opt.root
    opt.thumbnail_root = opt.thumbnail_root or opt.root
    opt.render_cond_root = opt.render_cond_root or opt.root
    opt.mesh_dump_root = opt.mesh_dump_root or opt.root
    opt.pbr_dump_root = opt.pbr_dump_root or opt.root
    opt.dual_grid_root = opt.dual_grid_root or opt.root
    opt.pbr_voxel_root = opt.pbr_voxel_root or opt.root
    opt.ss_latent_root = opt.ss_latent_root or opt.root
    opt.shape_latent_root = opt.shape_latent_root or opt.root
    opt.pbr_latent_root = opt.pbr_latent_root or opt.root

    os.makedirs(opt.root, exist_ok=True)

    opt.field = opt.field.split(',')
    
    # get file list
    # if os.path.exists(os.path.join(opt.root, 'metadata.csv')):
    #     print('Loading previous metadata...')
    #     metadata = pd.read_csv(os.path.join(opt.root, 'metadata.csv'), dtype={'sha256': str})
    # else:
    #     metadata = dataset_utils.get_metadata(**opt)
    #     metadata.to_csv(os.path.join(opt.root, 'metadata.csv'))
    
    print('update_metadata ing...')
    # downloaded_metadata = update_metadata(opt.download_root, 'raw', opt)
    # thumbnail_metadata = update_metadata(opt.thumbnail_root, 'thumbnails', opt)
    # aesthetic_score_metadata = update_metadata(opt.root, 'aesthetic_scores', opt)
    print('update_metadata ing... [renders_cond]')
    render_cond_metadata = update_metadata(opt.render_cond_root, 'renders_cond', opt)
    print('update_metadata ing... [mesh_dumps]')
    mesh_dumped_metadata = update_metadata(opt.mesh_dump_root, 'mesh_dumps', opt)
    print('update_metadata ing... [pbr_dumps]')
    pbr_dumped_metadata = update_metadata(opt.pbr_dump_root, 'pbr_dumps', opt)
    print('update_metadata ing... [asset_stats]') 
    asset_stats_metadata = update_metadata(opt.root, 'asset_stats', opt)
        

    # merge dual grid
    print('merging dual grid') 
    dual_grid_resolutions = set()
    if os.path.exists(opt.dual_grid_root):
        for rank_dir in os.listdir(opt.dual_grid_root):
            if rank_dir.startswith('rank_'):
                rank_path = os.path.join(opt.dual_grid_root, rank_dir)
                if os.path.isdir(rank_path):
                    for d in os.listdir(rank_path):
                        if os.path.isdir(os.path.join(rank_path, d)) and d.startswith('dual_grid_'):
                            dual_grid_resolutions.add(int(d.split('_')[-1]))
    dual_grid_resolutions = list(dual_grid_resolutions)
    
    dual_grid_metadata = {}
    for res in dual_grid_resolutions:
        dual_grid_metadata[res] = update_metadata(opt.dual_grid_root, f'dual_grid_{res}', opt)

    print('merging dual grid stat') 
    dual_grid_resolutions_stat = set()
    if os.path.exists(opt.root):
        for rank_dir in os.listdir(opt.root):
            if rank_dir.startswith('rank_'):
                rank_path = os.path.join(opt.root, rank_dir)
                if os.path.isdir(rank_path):
                    for d in os.listdir(rank_path):
                        if os.path.isdir(os.path.join(rank_path, d)) and d.startswith('asset_grid_stats'):
                            dual_grid_resolutions_stat.add(int(d.split('_')[-1]))
    dual_grid_resolutions_stat = list(dual_grid_resolutions_stat)
    
    dual_grid_stats_metadata = {}
    for res in dual_grid_resolutions_stat:
        dual_grid_stats_metadata[res] = update_metadata(opt.root, f'asset_grid_stats_{res}', opt)
    
    # merge pbr voxelized
    print('merging pbr voxelized') 
    pbr_voxel_resolutions = set()
    if os.path.exists(opt.pbr_voxel_root):
        for rank_dir in os.listdir(opt.pbr_voxel_root):
            if rank_dir.startswith('rank_'):
                rank_path = os.path.join(opt.pbr_voxel_root, rank_dir)
                if os.path.isdir(rank_path):
                    for d in os.listdir(rank_path):
                        if os.path.isdir(os.path.join(rank_path, d)) and d.startswith('pbr_voxels_'):
                            pbr_voxel_resolutions.add(int(d.split('_')[-1]))
    pbr_voxel_resolutions = list(pbr_voxel_resolutions)
    
    pbr_voxel_metadata = {}
    for res in pbr_voxel_resolutions:
        pbr_voxel_metadata[res] = update_metadata(opt.pbr_voxel_root, f'pbr_voxels_{res}', opt)
        
    # merge ss latents
    print(f'merging ss latents:')

    ss_latent_models = set()
    if os.path.exists(opt.ss_latent_root):
        for rank_dir in os.listdir(opt.ss_latent_root):
            if rank_dir.startswith('rank_'):
                models_path = os.path.join(opt.ss_latent_root, rank_dir, 'ss_latents')
                if os.path.exists(models_path):
                    for model in os.listdir(models_path):
                        ss_latent_models.add(model)
    ss_latent_models = list(ss_latent_models)
    
    ss_latent_metadata = {}
    for model in ss_latent_models:
        ss_latent_metadata[model] = update_metadata(opt.ss_latent_root, f'ss_latents/{model}', opt)
        
    # merge shape latents
    print('merging shape latents')
    if opt.vae_version is not None:
        update_metadata(opt.shape_latent_root, f'shape_latents/{opt.vae_version}', opt)
        
    # merge pbr latents
    print('merging pbr latents') 
    pbr_latent_models = set()
    if os.path.exists(opt.pbr_latent_root):
        for rank_dir in os.listdir(opt.pbr_latent_root):
            if rank_dir.startswith('rank_'):
                models_path = os.path.join(opt.pbr_latent_root, rank_dir, 'pbr_latents')
                if os.path.exists(models_path):
                    for model in os.listdir(models_path):
                        pbr_latent_models.add(model)
    pbr_latent_models = list(pbr_latent_models)
    
    pbr_latent_metadata = {}
    for model in pbr_latent_models:
        pbr_latent_metadata[model] = update_metadata(opt.pbr_latent_root, f'pbr_latents/{model}', opt)

    # statistics
    with open(os.path.join(opt.root, 'statistics.txt'), 'w') as f:
        f.write('Statistics:\n')
        # f.write(f'  - Number of assets: {len(metadata)}\n')
        # f.write(f'  - Number of assets downloaded: {num_downloaded}\n')
        # if thumbnail_metadata is not None and "thumbnailed" in thumbnail_metadata.columns:
        #     f.write(f'  - Number of assets with thumbnails: {thumbnail_metadata["thumbnailed"].sum()}\n')
        # if aesthetic_score_metadata is not None and "aesthetic_score" in aesthetic_score_metadata.columns:
        #     f.write(f'  - Number of assets with aesthetic scores: {aesthetic_score_metadata["aesthetic_score"].count()}\n')
        if render_cond_metadata is not None and "cond_rendered" in render_cond_metadata.columns:
            f.write(f'  - Number of assets with render conditions: {render_cond_metadata["cond_rendered"].count()}\n')
        if mesh_dumped_metadata is not None and "mesh_dumped" in mesh_dumped_metadata.columns:
            f.write(f'  - Number of assets with mesh dumped: {mesh_dumped_metadata["mesh_dumped"].sum()}\n')
        if pbr_dumped_metadata is not None and "pbr_dumped" in pbr_dumped_metadata.columns:
            f.write(f'  - Number of assets with PBR dumped: {pbr_dumped_metadata["pbr_dumped"].sum()}\n')
        if asset_stats_metadata is not None:
            f.write(f'  - Number of assets with asset stats: {len(asset_stats_metadata)}\n')
        if len(dual_grid_resolutions) != 0:
            f.write(f'  - Number of assets with dual grid:\n')
            for res in dual_grid_resolutions:
                if dual_grid_metadata[res] is not None:
                    f.write(f"    - {res}: {dual_grid_metadata[res][f'dual_grid_converted_{res}'].sum()}\n")
        if len(pbr_voxel_resolutions) != 0:
            f.write(f'  - Number of assets with PBR voxelization:\n')
            for res in pbr_voxel_resolutions:
                if pbr_voxel_metadata[res] is not None:
                    f.write(f'    - {res}: {pbr_voxel_metadata[res]["pbr_voxelized"].sum()}\n')
        if len(ss_latent_models) != 0:
            f.write(f'  - Number of assets with sparse structure latents:\n')
            for model in ss_latent_models:
                if ss_latent_metadata[model] is not None:
                    f.write(f'    - {model}: {ss_latent_metadata[model]["ss_latent_encoded"].sum()}\n')
        if len(pbr_latent_models) != 0:
            f.write(f'  - Number of assets with PBR latents:\n')
            for model in pbr_latent_models:
                if pbr_latent_metadata[model] is not None:
                    f.write(f'    - {model}: {pbr_latent_metadata[model]["pbr_latent_encoded"].sum()}\n')
        
    with open(os.path.join(opt.root, 'statistics.txt'), 'r') as f:
        print(f.read())