import torch
from torch_geometric.utils import to_networkx
from torch_geometric.data import Data
from torch_geometric.utils import degree
import networkx as nx
import random
import numpy as np

# Set random seeds for reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

def compute_anchor_features(edge_index, num_nodes, anchors=10):
    """Computes Anchor Features using shortest path distances."""
    anchor_features = torch.zeros((num_nodes, anchors))
    
    # Create graph from edge index
    data = Data(edge_index=edge_index, num_nodes=num_nodes)
    G = to_networkx(data, to_undirected=True)
    
    available_nodes = list(G.nodes())
    if len(available_nodes) < anchors:
        anchors = len(available_nodes)
    
    if anchors == 0: 
        return torch.zeros((num_nodes, 1))  # Edge case
    
    anchor_features = torch.zeros((num_nodes, anchors))
    
    # Choose anchor nodes (random sampling)
    anchor_nodes = torch.tensor(random.sample(available_nodes, anchors))
    
    for i, anchor in enumerate(anchor_nodes):
        # Calculate shortest path distances from anchor to all nodes
        try:
            distances = nx.single_source_shortest_path_length(G, anchor.item())
            for node, dist in distances.items():
                if node < num_nodes:  # Safety check
                    anchor_features[node, i] = 1.0 / (1.0 + dist)  # Inverse distance
        except:
            # If anchor is disconnected, use zero features
            continue
    
    return anchor_features

def compute_cn_hi(edge_index, num_nodes):
    """Computes Common Neighbors and Hub Index features for nodes."""
    
    # Create adjacency matrix
    adj = torch.zeros(num_nodes, num_nodes)
    adj[edge_index[0], edge_index[1]] = 1
    
    # Common Neighbors: sum of neighbors' degrees
    degrees = torch.sum(adj, dim=1)
    cn_features = torch.mm(adj, degrees.unsqueeze(1))  # [num_nodes, 1]
    
    # Hub Index: node degree normalized by max degree  
    max_degree = torch.max(degrees) + 1e-8  # Avoid division by zero
    hi_features = (degrees / max_degree).unsqueeze(1)  # [num_nodes, 1]
    
    # Combine features
    cn_hi_features = torch.cat([cn_features, hi_features], dim=1)
    
    return cn_hi_features
