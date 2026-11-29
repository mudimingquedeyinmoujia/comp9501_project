import trimesh
import numpy as np
import torch
import os

def save_colored_quad_ply_fast(
    vertices: torch.Tensor, 
    quads: torch.Tensor, 
    quad_colors: torch.Tensor, 
    filename: str
):

    vertices = vertices.detach().cpu()
    quads = quads.detach().cpu()
    quad_colors = quad_colors.detach().cpu()
    
    L = quads.shape[0]
    if L == 0:
        print("no quads, exit")
        return
        
    new_vertices = vertices[quads].reshape(-1, 3)
    
    new_colors = quad_colors.unsqueeze(1).expand(-1, 4, -1).reshape(-1, 3)
    
    new_faces = torch.arange(L * 4, dtype=torch.int32).reshape(L, 4)
    
    dir_path = os.path.dirname(filename)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)
        
    with open(filename, 'w') as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {new_vertices.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write(f"element face {new_faces.shape[0]}\n")
        f.write("property list uchar int vertex_index\n")
        f.write("end_header\n")
        

        v_data = torch.cat([new_vertices, new_colors.float()], dim=1).numpy()
        np.savetxt(f, v_data, fmt="%.6f %.6f %.6f %d %d %d")
            
        f_data = new_faces.numpy()
        count_column = np.full((L, 1), 4, dtype=np.int32)
        f_data_with_count = np.hstack((count_column, f_data))
        np.savetxt(f, f_data_with_count, fmt="%d %d %d %d %d")

    print(f"Saved colored quad mesh to {filename}")


def save_v(filepath, vertices):
    try:
        pcd = trimesh.PointCloud(vertices=vertices)
        pcd.export(filepath)
        file_size = os.path.getsize(filepath)
        print(f"✓ PC saved to: {filepath}")
        print(f"  - verts: {len(vertices)}")
        print(f"  - file size: {file_size / 1024:.2f} KB")
        
        return True
        
    except Exception as e:
        print(f"✗ save failed: {e}")
        return False

def save_vf(filepath, vertices, faces):
    try:
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        mesh.export(filepath)
        file_size = os.path.getsize(filepath)
        print(f"✓ Mesh saved to: {filepath}")
        print(f"  - verts: {len(vertices)}")
        print(f"  - faces: {len(faces)}")
        print(f"  - file size: {file_size / 1024:.2f} KB")
        
        return True
        
    except Exception as e:
        print(f"✗ save failed: {e}")
        return False


def get_vf(mesh_path):
    _, mesh = get_asset(mesh_path)
    vertices = np.array(mesh.vertices)
    faces = np.array(mesh.faces)
    return vertices, faces

def get_asset(mesh_path):
    asset = trimesh.load(mesh_path)
    aabb = asset.bounding_box.bounds
    center = (aabb[0] + aabb[1]) / 2
    scale = 0.99 / (aabb[1] - aabb[0]).max()
    asset.apply_translation(-center)
    asset.apply_scale(scale)
    if mesh_path.endswith('.obj'):
        return asset, asset
    mesh = asset.to_mesh()
    return asset, mesh