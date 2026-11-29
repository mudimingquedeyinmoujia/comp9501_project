import os
import argparse
import pickle
from tqdm import tqdm
import pandas as pd
from easydict import EasyDict as edict
from concurrent.futures import ThreadPoolExecutor


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, required=True,
                        help='Directory to save the metadata')
    parser.add_argument('--mesh_dump_root', type=str, default=None,
                        help='Directory to save the mesh dumps')
    parser.add_argument('--pbr_dump_root', type=str, default=None,
                        help='Directory to save the pbr dumps')
    parser.add_argument('--instances', type=str, default=None,
                        help='Instances to process')
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--world_size', type=int, default=1)
    parser.add_argument('--max_workers', type=int, default=0)
    opt = parser.parse_args()
    opt = edict(vars(opt))
    
    
    rank_dir_name = f'rank_{opt.rank:03}'
    opt.mesh_dump_root = os.path.join(opt.root, rank_dir_name)
    opt.pbr_dump_root = os.path.join(opt.root, rank_dir_name)


    output_dir = os.path.join(opt.root, rank_dir_name, 'asset_stats', 'new_records')
    os.makedirs(output_dir, exist_ok=True)
    
    tasks = []
    pbr_dir = os.path.join(opt.pbr_dump_root, 'pbr_dumps')
    mesh_dir = os.path.join(opt.mesh_dump_root, 'mesh_dumps')
    
    if os.path.exists(pbr_dir):
        for f in os.listdir(pbr_dir):
            if f.endswith('.pickle'):
                tasks.append({'sha256': f.replace('.pickle', ''), 'type': 'pbr'})
                
    if os.path.exists(mesh_dir):
        pbr_sha256s = {t['sha256'] for t in tasks}
        for f in os.listdir(mesh_dir):
            if f.endswith('.pickle'):
                sha256 = f.replace('.pickle', '')
                if sha256 not in pbr_sha256s:
                    tasks.append({'sha256': sha256, 'type': 'mesh'})

    if os.path.exists(os.path.join(opt.root, 'metadata.csv')):
        metadata = pd.read_csv(os.path.join(opt.root, 'metadata.csv'))
        if 'num_faces' in metadata.columns:
            processed_sha256 = set(metadata[metadata['num_faces'].notnull()]['sha256'])
            tasks = [t for t in tasks if t['sha256'] not in processed_sha256]
            
    if opt.instances is not None:
        if os.path.exists(opt.instances):
            with open(opt.instances, 'r') as f:
                instances = set(f.read().splitlines())
        else:
            instances = set(opt.instances.split(','))
        tasks = [t for t in tasks if t['sha256'] in instances]

    print(f'Rank {opt.rank} processing {len(tasks)} objects from local directory...')

    # process objects
    records = []
    
    with ThreadPoolExecutor(max_workers=opt.max_workers or os.cpu_count()) as executor, \
         tqdm(total=len(tasks), desc='Processing objects') as pbar:
        def worker(task):
            sha256 = task['sha256']
            try:
                if task['type'] == 'pbr':
                    with open(os.path.join(pbr_dir, f'{sha256}.pickle'), 'rb') as f:
                        dump = pickle.load(f)

                        num_faces = 0
                        num_vertices = 0
                        for obj in dump['objects']:
                            if obj['vertices'].size == 0 or obj['faces'].size == 0:
                                continue
                            num_faces += obj['faces'].shape[0]
                            num_vertices += obj['vertices'].shape[0]

                        num_basecolor_tex = 0
                        num_metallic_tex = 0
                        num_roughness_tex = 0
                        num_alpha_tex = 0
                        for mat in dump['materials']:
                            if mat['baseColorTexture'] is not None:
                                num_basecolor_tex += 1
                            if mat['metallicTexture'] is not None:
                                num_metallic_tex += 1
                            if mat['roughnessTexture'] is not None:
                                num_roughness_tex += 1
                            if mat['alphaTexture'] is not None:
                                num_alpha_tex += 1

                        record = {
                            'sha256': sha256,
                            'num_faces': num_faces,
                            'num_vertices': num_vertices,
                            'num_basecolor_tex': num_basecolor_tex,
                            'num_metallic_tex': num_metallic_tex,
                            'num_roughness_tex': num_roughness_tex,
                            'num_alpha_tex': num_alpha_tex,
                        }
                        records.append(record)
                else:
                    with open(os.path.join(opt.mesh_dump_root,'mesh_dumps', f'{sha256}.pickle'), 'rb') as f:
                        dump = pickle.load(f)

                        num_faces = 0
                        num_vertices = 0
                        for obj in dump['objects']:
                            if obj['vertices'].size == 0 or obj['faces'].size == 0:
                                continue
                            num_faces += obj['faces'].shape[0]
                            num_vertices += obj['vertices'].shape[0]

                        record = {
                            'sha256': sha256,
                            'num_faces': num_faces,
                            'num_vertices': num_vertices,
                        }
                        records.append(record)
                pbar.update()
            except Exception as e:
                print(f'Error processing {sha256}: {e}')
                pbar.update()                

        # for metadatum in metadata.to_dict('records'):
            # executor.submit(worker, metadatum)
        for task in tasks:
            executor.submit(worker, task)

        executor.shutdown(wait=True)

    # save records
    # records = pd.DataFrame.from_records(records)
    # records.to_csv(os.path.join(opt.root, 'asset_stats', 'new_records', f'part_{opt.rank}.csv'), index=False)
    if records:
        records_df = pd.DataFrame.from_records(records)
        records_df.to_csv(os.path.join(output_dir, f'part_{opt.rank}.csv'), index=False)
