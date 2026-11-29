import torch
import networkx as nx
import os
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt

def save_mesh_from_frame(node_vertex, final_start_nodes, collision_edges, file_path, mani_check):
    
    if isinstance(node_vertex, torch.Tensor):
        vertices = node_vertex[final_start_nodes].detach().cpu().numpy()
    else:
        vertices = node_vertex[final_start_nodes]
        
    N = len(vertices)
    

    G = nx.Graph()

    G.add_nodes_from(range(N))
    G.add_edges_from(collision_edges)
    
    cycles = set()
    def dfs(start_node, current_node, path):
        if len(path) > 4:
            return
        for neighbor in G.neighbors(current_node):
            if neighbor < start_node:
                continue
            if neighbor == start_node and len(path) >= 3:
                cycle = tuple(path)

                if cycle[1] > cycle[-1]: 
                    cycle = (cycle[0],) + cycle[1:][::-1]
                cycles.add(cycle)
            elif neighbor not in path:
                dfs(start_node, neighbor, path + [neighbor])

    for node in G.nodes():
        dfs(node, node, [node])
        

    triangles = []
    quads = []
    
    for cycle in cycles:
        if len(cycle) == 3:
            triangles.append(cycle)
        elif len(cycle) == 4:
            subgraph = G.subgraph(cycle)

            if subgraph.number_of_edges() == 4:
                quads.append(cycle)
                

    removed_quads_count = 0
    if mani_check:
        def normalize_edge(e):
            return tuple(sorted(e))
            
        edge_face_count = defaultdict(int)
        
        for tri in triangles:
            for i in range(3):
                e = normalize_edge((tri[i], tri[(i+1)%3]))
                edge_face_count[e] += 1
                
        for quad in quads:
            for i in range(4):
                e = normalize_edge((quad[i], quad[(i+1)%4]))
                edge_face_count[e] += 1
                
        filtered_quads = []
        for quad in quads:
            is_all_non_manifold = True
            for i in range(4):
                e = normalize_edge((quad[i], quad[(i+1)%4]))
                if edge_face_count[e] < 3:
                    is_all_non_manifold = False
                    break
            
            if is_all_non_manifold:
                removed_quads_count += 1
            else:
                filtered_quads.append(quad)
                
        quads = filtered_quads

    with open(file_path, 'w') as f:
        f.write("# Exported Mesh from Wireframe\n")
        f.write(f"# Vertices: {N}\n")
        f.write(f"# Triangles: {len(triangles)}\n")
        f.write(f"# Quads: {len(quads)}\n\n")
        
        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            
        f.write("\n# Faces\n")
        
        for tri in triangles:
            f.write(f"f {tri[0]+1} {tri[1]+1} {tri[2]+1}\n")
            
        for quad in quads:
            f.write(f"f {quad[0]+1} {quad[1]+1} {quad[2]+1} {quad[3]+1}\n")

    print("="*40)
    print(f"Mesh export done: {os.path.abspath(file_path)}")
    print(f"  - verts: {N}")
    print(f"  - faces (C3): {len(triangles)}")
    print(f"  - faces (C4): {len(quads)}")
    if mani_check:
        print(f"  - Remove nonmani Quad: {removed_quads_count}")
    print("="*40)

def export_multimesh_field_to_obj_fast(flood_dic, output_filepath="output_graph_mesh.obj", vertex_key='quad_center', cmap_name='coolwarm'):
    """
    flood dic ---> obj
    support BDF visualization
    """
    if vertex_key not in flood_dic:
        raise ValueError(f"can not find key: {vertex_key}")

    vertices = flood_dic[vertex_key]
    if isinstance(vertices, torch.Tensor):
        vertices = vertices.detach().cpu().numpy()
    else:
        vertices = np.asarray(vertices)
        
    has_colors = False
    if 'field' in flood_dic:
        field = flood_dic['field']
        if isinstance(field, torch.Tensor):
            field = field.detach().cpu().numpy()
        else:
            field = np.asarray(field)
            
        field = np.clip(field.squeeze(), 0.0, 1.0)
        
        cmap = plt.get_cmap(cmap_name)

        colors = cmap(field)[:, :3] 
        

        vertices_to_save = np.hstack((vertices, colors))
        has_colors = True
        vertex_fmt = "v %.6f %.6f %.6f %.6f %.6f %.6f"
    else:
        vertices_to_save = vertices
        vertex_fmt = "v %.6f %.6f %.6f"

    triangles = flood_dic.get('all_c3', [])
    quads = flood_dic.get('all_c4', [])

    if isinstance(triangles, torch.Tensor):
        triangles = triangles.detach().cpu().numpy()
    else:
        triangles = np.asarray(triangles)

    if isinstance(quads, torch.Tensor):
        quads = quads.detach().cpu().numpy()
    else:
        quads = np.asarray(quads)
    
    if len(triangles) == 0 and len(quads) == 0:
        print("can not find tri or quads in flood dic")

    with open(output_filepath, 'w') as f:
        f.write("# Exported Graph Mesh\n")
        f.write(f"# Vertices: {len(vertices)}\n")
        f.write(f"# Triangles: {len(triangles)}\n")
        f.write(f"# Quads: {len(quads)}\n")
        if has_colors:
            f.write(f"# Vertex colors mapped from 'field' using '{cmap_name}' colormap\n")
        f.write("\n")
        

        if len(vertices) > 0:
            np.savetxt(f, vertices_to_save, fmt=vertex_fmt)
            
        f.write("\n# Faces\n")
        
        if len(triangles) > 0:
            np.savetxt(f, triangles + 1, fmt="f %d %d %d")
            
        if len(quads) > 0:
            np.savetxt(f, quads + 1, fmt="f %d %d %d %d")

    print(f"Export Mesh to: {os.path.abspath(output_filepath)}")
    print(f"Including {len(vertices)} verts, {len(triangles)} triangles, {len(quads)} quads")
    if has_colors:
        print(f"(Colormap: {cmap_name})。")
