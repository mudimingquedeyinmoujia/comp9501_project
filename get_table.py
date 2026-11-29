import networkx as nx
import itertools
import json

def get_qmc_table():
    with open('qmc_table.json', 'r', encoding='utf-8') as f:
        qmc_list = json.load(f)
    return qmc_list

    
def conn_list(index):
    conn=[
        [1,5,3,4,2,8], # 0
        [2,6,0,5,9,3], # 1
        [1,6,3,7,0,10], # 2
        [2,7,0,4,1,11], # 3
        [8,11,0,3,5,7], # 4
        [8,9,0,1,6,4], # 5
        [1,2,9,10,5,7], # 6
        [10,11,2,3,4,6], # 7
        [4,11,5,9,0,10], # 8
        [5,8,6,10,1,11], # 9
        [7,11,6,9,2,8], # 10
        [4,8,7,10,9,3], # 11
    ]
    return conn[index]

nodes_4 = [
    [0,1,2,3],
    [8,9,10,11],
    [1,5,9,6],
    [0,5,8,4],
    [3,4,11,7],
    [2,6,10,7]
]

nodes_5 = [
    ## 5-7-6
    {'cycle_5': [5,6,7,11,8], 'sp': [9,10], 'conn': [5,7]},
    {'cycle_5': [5,6,7,3,0], 'sp': [1,2], 'conn': [5,7]},
    ## 5-7-4
    {'cycle_5': [4,5,7,9,10], 'sp': [8,11], 'conn': [5,7]},
    {'cycle_5': [4,5,7,1,2], 'sp': [0,3], 'conn': [5,7]},
    ## 4-6-5
    {'cycle_5': [4,6,5,10,11], 'sp': [8,9], 'conn': [4,6]},
    {'cycle_5': [4,6,5,2,3], 'sp': [0,1], 'conn': [4,6]},
    ## 4-6-7
    {'cycle_5': [4,6,7,8,9], 'sp': [10,11], 'conn': [4,6]},
    {'cycle_5': [4,6,7,0,1], 'sp': [2,3], 'conn': [4,6]},

    ## 9-3-1
    {'cycle_5': [9,3,1,4,8], 'sp': [0,5], 'conn': [9,3]},
    {'cycle_5': [9,3,1,7,10], 'sp': [2,6], 'conn': [9,3]},
    ## 9-3-11
    {'cycle_5': [9,3,11,0,5], 'sp': [4,8], 'conn': [9,3]},
    {'cycle_5': [9,3,11,2,6], 'sp': [7,10], 'conn': [9,3]},
    ## 1-11-9
    {'cycle_5': [1,11,9,0,4], 'sp': [5,8], 'conn': [1,11]},
    {'cycle_5': [1,11,9,2,7], 'sp': [6,10], 'conn': [1,11]},
    ## 1-11-3
    {'cycle_5': [1,11,3,5,8], 'sp': [0,4], 'conn': [1,11]},
    {'cycle_5': [1,11,3,6,10], 'sp': [7,2], 'conn': [1,11]},

    ## 8-2-10
    {'cycle_5': [8,2,10, 3,4], 'sp': [11,7], 'conn': [8,2]},
    {'cycle_5': [8,2,10, 1,5], 'sp': [9,6], 'conn': [8,2]},
    ## 8-2-0
    {'cycle_5': [8,2,0,7,11], 'sp': [3,4], 'conn': [8,2]},
    {'cycle_5': [8,2,0,9,6], 'sp': [1,5], 'conn': [8,2]},
    ## 0-10-8
    {'cycle_5': [0,10,8,3,7], 'sp': [4,11], 'conn': [0,10]},
    {'cycle_5': [0,10,8,1,6], 'sp': [5,9], 'conn': [0,10]},
    ## 0-10-2
    {'cycle_5': [0,10,2,4,11], 'sp': [3,7], 'conn': [0,10]},
    {'cycle_5': [0,10,2,5,9], 'sp': [1,6], 'conn': [0,10]},

]

nodes_6 = [
    # situation 1
    ([8,11,5,7,1,2],[5,7]),
    ([9,10,5,7,0,3],[5,7]),
    ([8,9,4,6,2,3],[4,6]),
    ([10,11,4,6,0,1],[4,6]),

    # situation 2
    ([8,10,5,7,1,3],[5,7]),
    ([8,10,4,6,1,3],[4,6]),
    ([9,11,5,7,0,2],[5,7]),
    ([9,11,4,6,0,2],[4,6]),
    ([5,4,1,11,2,10],[1,11]),
    ([5,4,3,9,2,10],[3,9]),
    ([0,8,1,11,6,7],[1,11]),
    ([0,8,3,9,6,7],[3,9]),
    ([1,9,2,8,4,7],[2,8]),
    ([1,9,0,10,4,7],[0,10]),
    ([5,6,0,10,3,11],[0,10]),
    ([5,6,2,8,3,11],[2,8]),
]

def iterate_12bits_basic():
    ret_list=[]
    for i in range(1 << 12): 
        indices = []
        for bit in range(12):
            if (i & (1 << bit)) != 0:
                indices.append(bit)
        
        edges, cycles_3, cycles_4 = find_edges_and_cycles(indices)
        ret_list.append({'e': edges, 'c3': cycles_3, 'c4': cycles_4})
    return ret_list


def find_edges_and_cycles(node_list):

    G = nx.Graph()
    G.add_nodes_from(node_list)
    
    node_set = set(node_list)
    for u in node_list:
        allowed_neighbors = conn_list(u)
        for v in allowed_neighbors:
            if v in node_set:
                G.add_edge(u, v)
                

    # judge, 6-->5-->4
    if len(node_list) == 6:
        for ele in nodes_6:
            if set(ele[0]).issubset(set(node_list)):
                G.add_edge(*ele[1])
    
    for c5_dic in nodes_5:
        c5_nodes=c5_dic['cycle_5']
        sp1, sp2 = c5_dic['sp'][0], c5_dic['sp'][1]
        conn_edge = c5_dic['conn']
        if set(c5_nodes).issubset(set(node_list)) and sp1 not in node_list and sp2 not in node_list:
            G.add_edge(*conn_edge)

    for c4_list in nodes_4:
        if set(c4_list).issubset(set(node_list)):
            G.remove_edge(c4_list[0], c4_list[2])
            G.remove_edge(c4_list[1], c4_list[3])

    edges = list(G.edges())
    
    cycles_3 = []

    for nodes in itertools.combinations(G.nodes(), 3):
        sub_g = G.subgraph(nodes)
        if sub_g.number_of_edges() == 3:

            cycles_3.append(tuple(sorted(nodes)))
            

    cycles_4 = []

    for nodes in itertools.combinations(G.nodes(), 4):
        sub_g = G.subgraph(nodes)

        if sub_g.number_of_edges() == 4:
            if all(degree == 2 for _, degree in sub_g.degree()):

                start = min(nodes) 
                neighbors = list(sub_g.neighbors(start))
                n1, n2 = neighbors[0], neighbors[1]
                
                if n1 > n2:
                    n1, n2 = n2, n1
                    
                opposite = [n for n in nodes if n not in (start, n1, n2)][0]
                
                cycle = (start, n1, opposite, n2)
                cycles_4.append(cycle)
                
    return edges, cycles_3, cycles_4

def indices_to_decimal(indices):

    decimal_value = 0
    for bit in indices:
        decimal_value |= (1 << bit)
        
    return decimal_value


if __name__ == "__main__":
    # Generate quad version marching cube (qmc) table automatically, this can greatly accelerate Dual Contouring Mesh (Trellis.2 O-voxel decoding) ---> Dual Graph Mesh 
    # Difference between qmc and naive marching cube: our qmc have 2^12 lookup table (in qmc_table.json), while mc have 2^8 lookup table
    ret_list=iterate_12bits_basic()
    with open('qmc_table.json', 'w', encoding='utf-8') as f:
        json.dump(ret_list, f, ensure_ascii=False)

    # load qmc_list, debug
    # index=indices_to_decimal([1,3,9,11,5,8,7])
    # qmc_list=get_qmc_table()
    # print(qmc_list[index])


