import os
import glob
import argparse
import numpy as np

def aggregate(stats_dir):
    # middle results
    npz_files = glob.glob(os.path.join(stats_dir, "stats_rank_*.npz"))
    print(f"find {len(npz_files)} ranks")
    
    if len(npz_files) == 0:
        print("can not find, please check your path")
        return

    feature_dim = 32
    global_total_points = 0
    global_sum_feats = np.zeros(feature_dim, dtype=np.float64)
    global_sum_sq_feats = np.zeros(feature_dim, dtype=np.float64)
    
    for f in npz_files:
        data = np.load(f)
        global_total_points += data['total_points'].item()
        global_sum_feats += data['sum_feats']
        global_sum_sq_feats += data['sum_sq_feats']
        
    print(f"(Total Points): {global_total_points}")
    
    # Mean / Std
    # Mean = E[X]
    mean = global_sum_feats / global_total_points
    
    # Variance = E[X^2] - (E[X])^2
    variance = (global_sum_sq_feats / global_total_points) - (mean ** 2)
    
    # Std = sqrt(Variance)
    std = np.sqrt(np.maximum(variance, 1e-8))
    
    mean_list = mean.astype(np.float32).tolist()
    std_list = std.astype(np.float32).tolist()
    
    print("\n" + "="*50)
    print("calculate done, copy this in your config file (flow/pipeline)")
    print("="*50)
    print(f"self.mean = {mean_list}")
    print(f"self.std = {std_list}")
    print("="*50)
    
    np.savez(os.path.join(stats_dir, "final_global_stats.npz"), mean=mean, std=std)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stats_dir", type=str, default="./latent_stats_results/vae_t2_512", help="mid results from compute_rank.py")
    args = parser.parse_args()
    
    aggregate(args.stats_dir)
