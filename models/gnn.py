import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv, Linear
import torch.nn.functional as F

class GCNEncoder(nn.Module):
    """A standard two-layer GCN encoder."""
    
    def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        return x  # The final node embeddings

class LinkPredictor(nn.Module):
    """A simple MLP for link prediction on concatenated node embeddings."""
    
    def __init__(self, in_channels, hidden_channels, out_channels=1, num_layers=2, dropout=0.5):
        super().__init__()
        
        # Input channel is double the embedding size (concatenation: z_u || z_v)
        self.lin1 = Linear(in_channels * 2, hidden_channels)
        self.lin2 = Linear(hidden_channels, out_channels)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, z, edge_index):
        # z: [num_nodes, embedding_dim]
        # edge_index: [2, num_edges] for link prediction
        
        row, col = edge_index
        z_u = z[row]  # Source node embeddings
        z_v = z[col]  # Target node embeddings
        
        # Concatenate embeddings
        x = torch.cat([z_u, z_v], dim=-1)
        x = self.lin1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.lin2(x)
        
        return x
