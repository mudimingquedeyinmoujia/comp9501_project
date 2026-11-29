from util_csv_sample import  save_dic, get_time_str, filter_csv_dry
import os
import shutil
from tqdm import tqdm
import random


def sample_images(data_root_dir, save_dir, filter_query, save_csv=False, sample_num=None):

    # dataset dir
    
    csv_list=[os.path.join(data_root_dir, 'metadata.csv')]

    # cp dir
    time_str=get_time_str()
    filter_root_dir=os.path.join(save_dir, time_str)
    # prepare to save
    os.makedirs(filter_root_dir, exist_ok=True)

    # sample csv and copy
    filter_dic, filter_df = filter_csv_dry(csv_list, filter_query=filter_query, sample_num=sample_num)
    
    if save_csv:
        if sample_num is not None:
            save_csv_path=os.path.join(filter_root_dir, f'metadata_s{sample_num:04}.csv')
        else:
            save_csv_path=os.path.join(filter_root_dir, f'metadata.csv')
        print(f'saving csv: {save_csv_path}')
        filter_df.to_csv(save_csv_path)
    df_dict=filter_df.to_dict(orient='records')
    for ele in tqdm(df_dict, desc="saving images"):
        sha256=ele['sha256']
        rank_dir=ele['rank']
        random_number=random.randint(0,15)
        cp_source_path = os.path.join(data_root_dir, rank_dir, "renders_cond", sha256, f"{random_number:03}.png")
        cp_target_path = os.path.join(filter_root_dir, f"{sha256}_{random_number:03}.png")
        try:
            shutil.copy(cp_source_path, cp_target_path)
        except Exception as e:
            print(f'can not copy: {cp_source_path}')

    save_dic_path=os.path.join(filter_root_dir, f'statistic.json')
    save_dic(filter_dic, save_dic_path)
    print(filter_dic)



if __name__ == "__main__":
    
    filter_query="cond_rendered == True and num_faces < 20000"
    data_root_dir="/path/to/your/dataset" # must have metadata.csv
    save_dir = "/path/to/your/image/savefolder"
    sample_images(data_root_dir, save_dir, filter_query, save_csv=True, sample_num=200)
