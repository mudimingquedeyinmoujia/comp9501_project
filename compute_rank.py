import os
import argparse
import numpy as np
import pandas as pd
import fcntl
from tqdm import tqdm

def log_error(error_log_path, message):
    # appending errors
    with open(error_log_path, "a") as f:
        try:
            # (Exclusive Lock)
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(message + "\n")
        finally:
            # release lock
            fcntl.flock(f, fcntl.LOCK_UN)

def process_rank(dataset_dir, excel_path, rank_id, output_dir, error_log_path, vae_version):
    rank_str = f"rank_{rank_id:03d}"
    
    print(f"[{rank_str}] reading Excel: {excel_path}")
    df = pd.read_csv(excel_path, dtype={'sha256': str})
    df_rank = df[df['rank'] == rank_str]
    
    if len(df_rank) == 0:
        print(f"[{rank_str}] can not find data in this rank！")
        return

    feature_dim = 32
    total_points = 0
    sum_feats = np.zeros(feature_dim, dtype=np.float64)
    sum_sq_feats = np.zeros(feature_dim, dtype=np.float64)
    
    print(f"[{rank_str}] processing {len(df_rank)} files...")
    for _, row in tqdm(df_rank.iterrows(), total=len(df_rank), desc=rank_str):
        sha256 = row['sha256']
        
        npz_path = os.path.join(dataset_dir, rank_str, "shape_latents", vae_version, f"{sha256}.npz")
        
        if not os.path.exists(npz_path):
            error_msg = f"[{rank_str}] file does not exist: {npz_path}"
            print(error_msg)
            log_error(error_log_path, error_msg)
            continue
            
        try:
            data = np.load(npz_path)
            feats = data['feats'] 
            
            N = feats.shape[0]
            total_points += N
            sum_feats += np.sum(feats, axis=0, dtype=np.float64)
            sum_sq_feats += np.sum(feats ** 2, axis=0, dtype=np.float64)
            
        except Exception as e:
            error_msg = f"[{rank_str}] reading wrong {npz_path}: {str(e)}"
            print(error_msg)
            log_error(error_log_path, error_msg)
            
    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, f"stats_{rank_str}.npz")
    np.savez(out_file, 
             total_points=np.array(total_points, dtype=np.int64), 
             sum_feats=sum_feats, 
             sum_sq_feats=sum_sq_feats)
    print(f"[{rank_str}] done, saving to {out_file}，total points: {total_points}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, required=True, help="dataset root")
    parser.add_argument("--excel_path", type=str, required=True, help="xlsx path")
    parser.add_argument("--rank_id", type=int, required=True, help="Rank ID")
    parser.add_argument("--output_dir", type=str, required=True, help="mid results")
    parser.add_argument("--error_log", type=str, required=True, help="global txt")
    parser.add_argument("--vae_version", type=str, required=True, help="BDF vae version")
    args = parser.parse_args()
    
    process_rank(args.dataset_dir, args.excel_path, args.rank_id, args.output_dir, args.error_log, args.vae_version)
