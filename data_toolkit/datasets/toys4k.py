import os
import re
import argparse
import zipfile
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import pandas as pd
import json

def add_args(parser: argparse.ArgumentParser):
    pass


def get_metadata(**kwargs):
    metadata = pd.read_csv("")
    return metadata

def generate_metadata_csv(csv_files, dataset_dir, output_csv_path):
    """
    遍历传入的 CSV 文件列表，检查 file_identifier 对应的文件是否存在于 dataset_dir 中。
    存在的保留并新增 'local_path' 列，不存在的打印并丢弃，最后导出为新的 CSV。

    :param csv_files: 包含 CSV 文件路径的列表 (例如: ['data1.csv', 'data2.csv'])
    :param dataset_dir: 数据集的根目录路径
    :param output_csv_path: 导出的新 CSV 文件路径
    """
    all_valid_dfs = []

    for csv_file in csv_files:
        print(f"正在处理文件: {csv_file}")
        try:
            # 读取 CSV 文件
            df = pd.read_csv(csv_file)
            
            # 确保包含 'file_identifier' 列
            if 'file_identifier' not in df.columns:
                print(f"警告: {csv_file} 中没有找到 'file_identifier' 列，已跳过。")
                continue

            # 1. 拼接生成完整路径
            full_paths = df['file_identifier'].apply(lambda x: os.path.join(dataset_dir, str(x)))
            
            # 2. 检查文件是否存在
            exists_mask = full_paths.apply(os.path.exists)

            # 3. 找出不存在的条目并打印
            missing_files = full_paths[~exists_mask]
            for missing_path in missing_files:
                print(f"文件不存在，已丢弃: {missing_path}")

            df['local_path'] = full_paths
            
            valid_df = df[exists_mask]
            all_valid_dfs.append(valid_df)

        except Exception as e:
            print(f"读取或处理 {csv_file} 时发生错误: {e}")

    # 如果有有效的 DataFrame，则合并并导出
    if all_valid_dfs:
        final_df = pd.concat(all_valid_dfs, ignore_index=True)
        final_df.to_csv(output_csv_path, index=False)
        print(f"\n处理完成！共保留了 {len(final_df)} 个有效条目。")
        print(f"新的 CSV 已保存至: {output_csv_path}")
    else:
        print("\n没有找到任何有效的条目，未生成新的 CSV 文件。")
    


def foreach_instance(metadata, output_dir, func, max_workers=None, no_file=False, desc='Processing objects') -> pd.DataFrame:
    import os
    from concurrent.futures import ThreadPoolExecutor
    from tqdm import tqdm
    
    # load metadata
    metadata = metadata.to_dict('records')

    # processing objects
    records = []
    max_workers = max_workers or os.cpu_count()
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor, \
            tqdm(total=len(metadata), desc=desc) as pbar:
            def worker(metadatum):
                try:
                    local_path = metadatum['local_path']
                    sha256 = metadatum['sha256']
                    
                    if no_file:
                        record=func(None, metadatum)
                    else:
                        file = os.path.join(output_dir, local_path)
                        record = func(file, metadatum)
                    if record is not None:
                        records.append(record)
                    pbar.update()
                except Exception as e:
                    print(f"Error processing object {sha256}: {e}")
                    pbar.update()
            
            executor.map(worker, metadata)
            executor.shutdown(wait=True)
    except:
        print("Error happened during processing.")
        
    return pd.DataFrame.from_records(records)


if __name__ == "__main__":

    csv_files = ["/path/to/your/csv/toys4k.csv"] # download from trellis 500k
    dataset_dir = "/path/to/your/toys4k" # download from internet
    output_csv_path = "/path/to/your/metadata.csv" # output of metadata.csv

    generate_metadata_csv(
        csv_files, dataset_dir, output_csv_path
    )