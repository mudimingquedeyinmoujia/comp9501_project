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

def generate_metadata_csv(metadata_json_path, caption_json_path, dataset_dir, output_csv_path):
    """
    处理 3D 数据集元数据并生成 CSV 文件
    """
    print("正在加载 JSON 文件...")
    # 1. 读取 metadata.json 和 caption.json
    try:
        with open(metadata_json_path, 'r', encoding='utf-8') as f:
            metadata_dict = json.load(f)
    except FileNotFoundError:
        print(f"错误: 找不到文件 {metadata_json_path}")
        return

    try:
        with open(caption_json_path, 'r', encoding='utf-8') as f:
            caption_dict = json.load(f)
    except FileNotFoundError:
        print(f"警告: 找不到文件 {caption_json_path}，captions 将为空。")
        caption_dict = {}

    records = []
    
    print("正在处理数据并检查文件是否存在...")
    # 2. 遍历 metadata.json 中的每一个物体
    for sha256, data in tqdm(metadata_dict.items(), desc="Processing objects"):
        
        # 提取所需字段 (使用 .get() 防止某些 key 不存在导致报错)
        pbr_type = data.get('pbrType', '')
        thumbnail_url = data.get('thumbnail_url', '')
        
        # 3. 从 caption.json 中获取对应的 caption
        caption = caption_dict.get(sha256, '')
        
        # 4. 处理 local_path 并检查文件是否存在
        local_path = ""
        glb_paths = data.get('glb_paths', [])
        
        for path in glb_paths:
            # 找到后缀为 _1024.glb 的路径
            if path.endswith('_1024.glb'):
                # 拼接成服务器上的绝对路径
                abs_path = os.path.abspath(os.path.join(dataset_dir, path))
                
                # 检查该绝对路径的文件是否存在
                if os.path.exists(abs_path):
                    local_path = abs_path
                # 如果存在多个 _1024.glb，找到一个就跳出循环（假设每个物体只有一个目标文件）
                break 
                
        # 5. 构建单条记录
        record = {
            'sha256': sha256,
            'file_identifier': thumbnail_url,
            'aesthetic_score': 0.0,       # 默认设为 0.0
            'captions': caption,
            'local_path': local_path,     # 如果文件不存在或没找到 _1024.glb，这里就是空字符串
            'pbrType': pbr_type
        }
        records.append(record)

    # 6. 转换为 DataFrame 并保存为 CSV
    print(f"正在保存结果到 {output_csv_path}...")
    df = pd.DataFrame.from_records(records)
    
    columns_order = ['sha256', 'file_identifier', 'aesthetic_score', 'captions', 'local_path', 'pbrType']
    df = df[columns_order]
    
    # 保存为 CSV，不保存行索引
    df.to_csv(output_csv_path, index=False, encoding='utf-8')
    
    valid_paths_count = (df['local_path'] != "").sum()
    print(f"处理完成！共处理了 {len(df)} 个物体。")
    print(f"其中在服务器上找到实际文件的有 {valid_paths_count} 个。")
        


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

    METADATA_JSON = "/path/to/your/texverse/metadata.json"
    CAPTION_JSON = "/path/to/your/texverse/caption.json"
    DATASET_DIR = "/path/to/your/texverse/TexVerse-1K"  # downloaded texverse dataset
    OUTPUT_CSV = "/path/to/your/texverse/texverse_stat/metadata.csv"

    generate_metadata_csv(
        metadata_json_path=METADATA_JSON,
        caption_json_path=CAPTION_JSON,
        dataset_dir=DATASET_DIR,
        output_csv_path=OUTPUT_CSV
    )