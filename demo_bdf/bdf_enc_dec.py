import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from path_helper import init_project_paths
init_project_paths(['bdf_utils', 'o-voxel'])
from bdf_utils.util_decode import vxz_to_native_gatherfield, get_path_dic
from bdf_utils.util_csv_sample import get_time_str
from bdf_utils.util_encode import encode_mesh_from_origin


if __name__ == "__main__":
    path_dic=get_path_dic()
    save_dir=f'demo_bdf/output_mesh/{get_time_str()}'
    for key in path_dic.keys():
        path_dic[key] = os.path.join(save_dir, key)
        os.makedirs(path_dic[key], exist_ok=True)

    mesh_files=['DamagedHelmet.glb', 'dog.glb', 'gun.glb']
    input_dir="demo_bdf/input_mesh"
    resolution = 512
    for mesh_file in mesh_files:
        input_path=os.path.join(input_dir, mesh_file)
        sha256=mesh_file.split('.')[0]
        vxz_dic = encode_mesh_from_origin(sha256=sha256, input_path=input_path, target_dir=save_dir, resolution=resolution, save_pc_match=True, save_vxz=True)
        vxz_to_native_gatherfield(sha256=sha256, vxz_info=vxz_dic, path_dic=path_dic, resolution=resolution, rec_mode="pc_mcedge_mcface_contour_floodc")