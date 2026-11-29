import os
import argparse
import pickle
from tqdm import tqdm
import pandas as pd
from easydict import EasyDict as edict
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures import ThreadPoolExecutor
import torch
from trellis2 import models
import multiprocessing as mp
import o_voxel
import json
from bdf_utils.util_decode import read_vxz_spfield
import numpy as np


def is_valid_sparse_tensor(tensor):
    return torch.isfinite(tensor.feats).all() and torch.isfinite(tensor.coords).all()

def clear_cuda_error():
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

def save_npz(target_path, feats, coords):
    
    try:
        pack = {
            'feats': feats,
            'coords': coords,
        }
        np.savez_compressed(target_path, **pack)
        return True, None
    except Exception as e:
        return False, str(e)


if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, required=True,
                        help='Directory to save the metadata')
    parser.add_argument('--config', type=str, required=True, help='Path to the JSON config file')
    parser.add_argument('--ckpt_dir', type=str, required=True, help='Directory containing the .pt checkpoint files')
    parser.add_argument('--vae_version', type=str, required=True, help='version of vae')
    parser.add_argument('--resolution', type=int, required=True, help='resolution of test dataset')
    parser.add_argument('--step', type=int, required=True, help='The step number of the checkpoint to load (e.g., 10000)')
    parser.add_argument('--filtered_csv', type=str, required=True, help='Path to the dataset CSV file')
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--world_size', type=int, default=200)
    parser.add_argument('--max_workers', type=int, default=1)

    opt = parser.parse_args()
    opt = edict(vars(opt))

    with open(opt.config, 'r') as f:
        config = json.load(f)
    cfg = edict(config)

    rank_dir_name = f'rank_{opt.rank:03}'

    dual_grid_root = os.path.join(opt.root, rank_dir_name, f'dual_grid_{opt.resolution}')
    if not os.path.isdir(dual_grid_root):
        raise Exception('check dual grid root dir')

    output_dir = os.path.join(opt.root, rank_dir_name, f"shape_latents", f"{opt.vae_version}_{opt.resolution}")
    output_dir_merged = os.path.join(output_dir, "merged_records")
    output_dir_new = os.path.join(output_dir, "new_records")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(output_dir_merged, exist_ok=True)
    os.makedirs(output_dir_new, exist_ok=True)
    
    df_o= pd.read_csv(opt.filtered_csv)
    query_rank = f"rank == '{rank_dir_name}'"
    df_r=df_o.query(query_rank)
    

    # init encoder
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_dict = {
        name: getattr(models, model.name)(**model.args).to(device)
        for name, model in cfg.models.items()
    }
    encoder = model_dict['encoder']

    for name, model in model_dict.items():
        ckpt_file = os.path.join(opt.ckpt_dir, 'ckpts' ,f'{name}_step{opt.step:07d}.pt')
        if os.path.exists(ckpt_file):
            state_dict = torch.load(ckpt_file, map_location=device, weights_only=True)
            model.load_state_dict(state_dict)
            print(f"Successfully loaded {name} from {ckpt_file}")
        else:
            raise Exception('can not find ckpt')

    encoder.eval()

    tasks = []
    
    
    for sha256 in df_r['sha256']:
        target_path = os.path.join(output_dir, f"{sha256}.npz")
        if not os.path.exists(target_path):
            tasks.append({'sha256': sha256, 'target_path': target_path, 'source_path': os.path.join(dual_grid_root, f'{sha256}.vxz') })

    print(f'Rank {opt.rank}, need to process {len(tasks)} tasks')
    
    records_all=[]
    print(f'process/rank/all : {len(tasks)}/{len(df_r)}/{len(df_o)}')
    # process objects
    if len(tasks) > 0:
        workers_count = opt.max_workers if opt.max_workers > 0 else os.cpu_count()
        save_executor = ProcessPoolExecutor(max_workers=workers_count)
        save_futures = {}

        with torch.no_grad():
            for task in tqdm(tasks, desc='Processing objects'):
                sha256 = task['sha256']
                try:
                    
                    coords, vertices, intersected, intersected_field = read_vxz_spfield(task['source_path'])
                    
                    if not (is_valid_sparse_tensor(vertices) and is_valid_sparse_tensor(intersected)):
                        print(f"Skipping {sha256}: NaN/Inf in input")
                        continue
                        
                    
                    z = encoder(intersected_field.cuda() - 0.5)
                    
                    if not torch.isfinite(z.feats).all():
                        print(f"Skipping {sha256}: Non-finite latent in z.feats")
                        continue

                    
                    feats_np = z.feats.cpu().numpy().astype(np.float32)
                    coords_np = z.coords[:, 1:].cpu().numpy().astype(np.uint8)
                    
                    
                    future = save_executor.submit(save_npz, task['target_path'], feats_np, coords_np)
                    save_futures[future] = {
                        'sha256': sha256,
                        'tokens': coords_np.shape[0]
                    }
                    
                except Exception as e:
                    print(f"\nError processing {sha256}: {str(e)}")
        
        
        for future in as_completed(save_futures):
            task_info = save_futures[future]
            success, err_msg = future.result()
            if success:
                records_all.append({
                    'sha256': task_info['sha256'], 
                    f'shape_latent_encoded_{opt.vae_version}_{opt.resolution}': True, 
                    f'shape_latent_tokens_{opt.vae_version}_{opt.resolution}': task_info['tokens']
                })
            else:
                print(f"\nError saving {task_info['sha256']}: {err_msg}")
                
        save_executor.shutdown()

    if records_all:
        old_path=os.path.join(output_dir_new, f'part_{opt.rank}.csv')
        records_df = pd.DataFrame.from_records(records_all)
        if os.path.exists(old_path):
            old_df = pd.read_csv(old_path)
            new_df = pd.concat([old_df, records_df], ignore_index=True)
            new_df.to_csv(old_path, index=False)
        else:
            records_df.to_csv(os.path.join(output_dir_new, f'part_{opt.rank}.csv'), index=False)
        