from util_csv_sample import  save_dic, get_time_str, filter_csv_dry,  plot_all_numeric_histograms
import os
import shutil
from tqdm import tqdm


def sample_dry(csv_list, dataset_name, save_dir, filter_query, save_csv=False, sample_num=None):

    time_str=get_time_str()
    filter_root_dir=os.path.join(save_dir, dataset_name, time_str)

    os.makedirs(filter_root_dir, exist_ok=True)

    filter_dic, filter_df = filter_csv_dry(csv_list, filter_query=filter_query, sample_num=sample_num)
    
    if save_csv:
        if sample_num is not None:
            save_csv_path=os.path.join(filter_root_dir, f'metadata_s{sample_num:04}.csv')
        else:
            save_csv_path=os.path.join(filter_root_dir, f'metadata.csv')
        print(f'saving csv: {save_csv_path}')
        filter_df.to_csv(save_csv_path)
    
    save_dic_path=os.path.join(filter_root_dir, f'statistic.json')
    save_dic(filter_dic, save_dic_path)
    print(filter_dic)
    plot_all_numeric_histograms(output_file_dir=filter_root_dir, df=filter_df)


if __name__ == "__main__":

    dataset_name = 'texverse'
    save_dir = "/path/to/your/project"
    root_dir_pre='/path/to/your/dataset' # must have metadata.csv
    csv_list=[os.path.join(root_dir_pre, 'metadata.csv')]

    # [1] For example, use this filter for collecting all of your available data (after o-voxel pre-process)
    # filter_query="dual_grid_converted_512 == True"

    # [2] For example, use this filter for training BDF VAE
    # filter_query="dual_grid_converted == True and dual_grid_size_512 < 10000000 and num_faces < 1000000"

    # [3] For example, use this filter for training BDF Flow Model, with vae version: vae_t2_512
    filter_query="cond_rendered == True and dual_grid_converted_512 == True and dual_grid_size_512 < 1000000 and num_faces < 1000000 and dual_gird_match_ratio_512 < 0.07 and shape_latent_tokens_vae_t2_512 < 32768"

    
    sample_dry(csv_list=csv_list, dataset_name=dataset_name, save_dir=save_dir, filter_query=filter_query, save_csv=True, sample_num=None)

