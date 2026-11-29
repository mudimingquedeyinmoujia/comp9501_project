import torch
import networkx as nx
import numpy as np
import random
import math
import matplotlib.pyplot as plt
import heapq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

def graph_flood_fill2(node_vertex: torch.Tensor, 
                      start_nodes: torch.Tensor, 
                      all_edges: torch.Tensor, 
                      field: torch.Tensor,
                      strategy: str = 'contour',
                      alpha: float = 12):
    """
    multi-source flood fill
    
    param
        strategy: 
            - 'contour': guided by BDF
            - 'voro': ignore field, pure Voronoi)
    """
    device = node_vertex.device
    N = node_vertex.shape[0]
    L = start_nodes.shape[0]

    edges_np = all_edges.cpu().numpy()
    start_nodes_np = start_nodes.cpu().numpy()
    
    u = np.concatenate([edges_np[:, 0], edges_np[:, 1]])
    v = np.concatenate([edges_np[:, 1], edges_np[:, 0]])
    
    # edge weight calculating (like water force)
    if strategy == 'contour':
        field_np = field.cpu().numpy()
        delta_f = field_np[v] - field_np[u]
        
        # use exp to scale BDF gradient
        # high alpha ---> strict to BDF Field, default alpha=10.0
        weights = np.exp(alpha * delta_f)
        
        weights = np.clip(weights, 1e-5, None)
    elif strategy == 'voro':
        # Ignore BDF Field
        weights = np.ones(len(u), dtype=np.float32)
    else:
        raise ValueError(f"unsupported strategy: {strategy}, please use 'contour' 或 'voro'")
    
    # super source
    super_source = N
    super_u = np.full(L, super_source, dtype=np.int64)
    super_v = start_nodes_np
    super_w = np.zeros(L, dtype=np.float32)
    
    final_u = np.concatenate([u, super_u])
    final_v = np.concatenate([v, super_v])
    final_w = np.concatenate([weights, super_w])
    
    graph = csr_matrix((final_w, (final_u, final_v)), shape=(N + 1, N + 1))
    
    # Dijkstra
    dist_matrix, predecessors = dijkstra(csgraph=graph, 
                                         directed=True, 
                                         indices=super_source, 
                                         return_predecessors=True)
    
    owner = np.full(N + 1, -1, dtype=np.int64)
    owner[start_nodes_np] = np.arange(L)
    
    valid_mask = (dist_matrix < np.inf)
    valid_nodes = np.where(valid_mask)[0]
    valid_nodes = valid_nodes[valid_nodes != super_source]
    
    sorted_indices = np.argsort(dist_matrix[valid_nodes])
    sorted_nodes = valid_nodes[sorted_indices]
    
    for node in sorted_nodes:
        pred = predecessors[node]
        if pred != super_source and pred >= 0:
            owner[node] = owner[pred]
                
    owner = owner[:N]
    
    # Finding meeting Edge (indicating an edge in the reconstructed Mesh)
    edge_u = edges_np[:, 0]
    edge_v = edges_np[:, 1]
    
    owner_u = owner[edge_u]
    owner_v = owner[edge_v]
    
    meeting_mask = (owner_u != owner_v) & (owner_u != -1) & (owner_v != -1)
    
    met_owner_u = owner_u[meeting_mask]
    met_owner_v = owner_v[meeting_mask]
    
    meeting_owners_np = np.column_stack((met_owner_u, met_owner_v))
    
    if len(meeting_owners_np) > 0:
        meeting_owners_np = np.sort(meeting_owners_np, axis=1)
        meeting_owners_np = np.unique(meeting_owners_np, axis=0)
    else:
        meeting_owners_np = np.empty((0, 2), dtype=np.int64)
    
    meeting_edges = torch.tensor(meeting_owners_np, dtype=torch.long, device=device)
    node_owner = torch.tensor(owner, dtype=torch.long, device=device)
    
    return meeting_edges, node_owner

DEBUG_COLORS = torch.tensor([
    [135, 206, 250],  # 0. (Light Sky Blue)
    [144, 238, 144],  # 1. (Light Green)
    [255, 182, 193],  # 2. (Light Pink)
    [210, 180, 140],  # 3. (Tan)
    [218, 112, 214],  # 4. (Orchid)
    [255, 215,  0],   # 5. (Gold)
    [255,  99,  71],  # 6. (Tomato)
    [240, 128, 128],  # 7. (Light Coral)
    [173, 216, 230],  # 8. (Light Blue)
    [152, 251, 152],  # 9. (Pale Green)
    [255, 218, 185],  # 10. (Peach Puff)
    [221, 160, 221],  # 11. (Plum)
    [127, 255, 212],  # 12. (Aquamarine)
    [245, 222, 179],  # 13. (Wheat)
    [175, 238, 238],  # 14. (Pale Turquoise)
    [255, 228, 181],  # 15. (Moccasin)
    [188, 143, 143],  # 16. (Rosy Brown)
    [143, 188, 143],  # 17. (Dark Sea Green)
    [230, 230, 250],  # 18. (Lavender)
    [255, 250, 205],  # 19. (Lemon Chiffon)
], dtype=torch.uint8)

def generate_node_colors(node_owner, num_starts, unassigned_color=[200, 200, 200]):
    device = node_owner.device

    if isinstance(num_starts, torch.Tensor):
        num_starts = num_starts.item() if num_starts.numel() == 1 else num_starts.shape[0]
    else:
        num_starts = int(num_starts)

    base_colors = DEBUG_COLORS.to(device)
    num_base = base_colors.shape[0]
    

    if num_starts <= num_base:
        colors = base_colors[:num_starts]
    else:

        repeats = (num_starts // num_base) + 1
        colors = base_colors.repeat(repeats, 1)[:num_starts]
        

    unassigned_tensor = torch.tensor([unassigned_color], dtype=torch.uint8, device=device)
    

    palette = torch.cat([colors, unassigned_tensor], dim=0)
    
    node_colors = palette[node_owner]
    
    return node_colors


def save_edge_nx_fast(node_vertex, final_start_nodes, collision_edges, file_path="output_edges.obj"):
    
    if final_start_nodes is None:
        mesh_vertices = node_vertex.detach().cpu().numpy() if hasattr(node_vertex, 'cpu') else np.asarray(node_vertex)
    else:
        mesh_vertices = node_vertex[final_start_nodes].detach().cpu().numpy() if hasattr(node_vertex, 'cpu') else np.asarray(node_vertex[final_start_nodes])
    
    if hasattr(collision_edges, 'cpu'):
        edges_array = collision_edges.detach().cpu().numpy().astype(int)
    else:
        edges_array = np.array(collision_edges, dtype=int)
        
    with open(file_path, 'w') as f:
        f.write(f"# Generated Edge Graph\n")
        f.write(f"# Vertices: {len(mesh_vertices)}, Edges: {len(edges_array)}\n")

        if len(mesh_vertices) > 0:
            np.savetxt(f, mesh_vertices, fmt="v %.6f %.6f %.6f")
            
        if len(edges_array) > 0:
            np.savetxt(f, edges_array + 1, fmt="l %d %d")
            
    print(f"Edge graph saved to {file_path}. Vertices: {len(mesh_vertices)}, Edges: {len(edges_array)}")


if __name__ == "__main__":
    pass