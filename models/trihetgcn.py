import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, degree
from torch_scatter import scatter_add
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, accuracy_score, f1_score
from tqdm import tqdm
import numpy as np

def compute_anchor_features(edge_index, num_nodes, anchors=10):
    """Computes Anchor Features using shortest path distances."""
    from torch_geometric.utils import to_networkx
    from torch_geometric.data import Data
    import networkx as nx
    import random
    
    # Set random seeds for reproducibility
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    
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

class GraphConvolution(Module):
    """Simple GCN layer, similar to https://arxiv.org/abs/1609.02907"""
    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input, adj):
        support = torch.mm(input, self.weight)
        output = torch.spmm(adj, support)
        if self.bias is not None:
            return output + self.bias
        else:
            return output

class HetGCNConv(MessagePassing):
    def __init__(self, in_channels, out_channels, num_types, num_relations,
                 aggr='add', bias=True, **kwargs):
        super(HetGCNConv, self).__init__(aggr=aggr, **kwargs)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_types = num_types
        self.num_relations = num_relations
        
        # Type-specific transformations
        self.type_lin = nn.ModuleList([
            nn.Linear(in_channels, out_channels, bias=False)
            for _ in range(num_types)
        ])
        
        # Relation-specific transformations
        self.rel_lin = nn.ModuleList([
            nn.Linear(out_channels, out_channels, bias=False)
            for _ in range(num_relations)
        ])
        
        if bias:
            self.bias = Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()

    def reset_parameters(self):
        for lin in self.type_lin:
            nn.init.xavier_uniform_(lin.weight)
        for lin in self.rel_lin:
            nn.init.xavier_uniform_(lin.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x, edge_index, node_type, edge_type):
        # Apply type-specific transformations
        type_x = []
        for i in range(self.num_types):
            mask = node_type == i
            if mask.sum() > 0:
                type_x.append(self.type_lin[i](x[mask]))
            else:
                type_x.append(torch.empty(0, self.out_channels, device=x.device))
        
        # Reconstruct x with type-specific transformations
        x_transformed = torch.zeros(x.size(0), self.out_channels, device=x.device)
        start_idx = 0
        for i, tx in enumerate(type_x):
            if tx.size(0) > 0:
                mask = node_type == i
                x_transformed[mask] = tx
        
        return self.propagate(edge_index, x=x_transformed, edge_type=edge_type)

    def message(self, x_j, edge_type):
        # Apply relation-specific transformations
        out = torch.zeros_like(x_j)
        for i in range(self.num_relations):
            mask = edge_type == i
            if mask.sum() > 0:
                out[mask] = self.rel_lin[i](x_j[mask])
        return out

    def update(self, aggr_out):
        if self.bias is not None:
            aggr_out = aggr_out + self.bias
        return aggr_out

class TriHetGCN(nn.Module):
    """TriHetGCN: Heterogeneous Graph Convolutional Network with Triple attention mechanism"""
    def __init__(self, in_channels, hidden_channels, out_channels, num_anchors=10,
                 dropout=0.4, num_layers=2):
        super(TriHetGCN, self).__init__()
        self.num_anchors = num_anchors
        self.dropout = dropout
        self.num_layers = num_layers
        
        # Enhanced input features: original + structural features
        struct_dim = num_anchors + 2  # anchor features + CN/HI features
        enhanced_in_channels = in_channels + struct_dim
        
        # Feature preprocessor
        self.feature_preprocessor = nn.Sequential(
            nn.Linear(enhanced_in_channels, in_channels),
            nn.LayerNorm(in_channels),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5)
        )
        
        # Heterogeneous GCN layers
        self.convs = nn.ModuleList()
        
<<<<<<< HEAD
        # First layer
        self.convs.append(HetGCNConv(in_channels, hidden_channels,
                                   num_types=2, num_relations=2))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(HetGCNConv(hidden_channels, hidden_channels,
                                       num_types=2, num_relations=2))
        
        # Last layer
        if num_layers > 1:
            self.convs.append(HetGCNConv(hidden_channels, out_channels,
                                       num_types=2, num_relations=2))
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(out_channels, num_heads=4,
                                             dropout=dropout)
        
        # Normalization layers
        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden_channels if i < num_layers-1 else out_channels)
            for i in range(num_layers)
        ])
        
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        num_nodes = x.size(0)
=======
        # Dropout for regularization
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, x, edge_index):
        try:
            # First convolution
            x = self.conv1(x, edge_index)
            x = self.bn1(x)
            x = F.relu(x)
            x = self.dropout(x)
            
            # Second convolution
            x = self.conv2(x, edge_index)
            x = self.bn2(x)
            
            # Anchor-based attention mechanism
            attention_scores = self.attention(x)
            attention_weights = F.softmax(attention_scores, dim=1)
            
            # Weighted combination with anchors
            anchor_contribution = torch.mm(attention_weights, self.anchor_embeddings)
            x = x + 0.1 * anchor_contribution  # Small weight for anchor contribution
            
            return x
            
        except RuntimeError as e:
            print(f"❌ Runtime error in TriHetGCN forward pass: {e}")
            if "out of memory" in str(e):
                print("💡 Clearing CUDA cache...")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
            raise e

def train_one_epoch(model, predictor, data, optimizer, device):
    """Train for one epoch with error handling - FIXED VERSION"""
    try:
        model.train()
        predictor.train()
        optimizer.zero_grad()
>>>>>>> a26c64ba4e0c218e2e70a11b4b43289584bc49af
        
        # Compute structural features
        anchor_features = compute_anchor_features(edge_index, num_nodes, self.num_anchors)
        cn_hi_features = compute_cn_hi(edge_index, num_nodes)
        
        # Concatenate all features
        enhanced_x = torch.cat([x, anchor_features, cn_hi_features], dim=-1)
        
        # Preprocess features
        x = self.feature_preprocessor(enhanced_x)
        
        # Determine node types (assume bipartite: users=0, items=1)
        num_users = getattr(self, 'num_users', num_nodes // 2)
        node_type = torch.cat([
            torch.zeros(num_users, dtype=torch.long, device=x.device),
            torch.ones(num_nodes - num_users, dtype=torch.long, device=x.device)
        ])
        
        # Determine edge types (assume all edges are of type 0 for simplicity)
        edge_type = torch.zeros(edge_index.size(1), dtype=torch.long, device=x.device)
        
        # Apply GCN layers
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index, node_type, edge_type)
            x = self.norms[i](x)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = self.dropout_layer(x)
        
        # Apply attention mechanism
        x_reshaped = x.unsqueeze(1).transpose(0, 1)  # [1, num_nodes, out_channels]
        attn_output, _ = self.attention(x_reshaped, x_reshaped, x_reshaped)
        x = attn_output.squeeze(0)  # [num_nodes, out_channels]
        
        return x

def evaluate_model(encoder, predictor, data, device):
    """Evaluate model on given data with comprehensive metrics"""
    encoder.eval()
    predictor.eval()
    
    with torch.no_grad():
        # Get embeddings
        z = encoder(data.x, data.edge_index)
        
<<<<<<< HEAD
        # Positive edges
        pos_edge_index = data.edge_label_index[:, data.edge_label == 1]
        pos_pred = predictor(z, pos_edge_index).sigmoid()
        
        # Negative edges
        neg_edge_index = data.edge_label_index[:, data.edge_label == 0]
        neg_pred = predictor(z, neg_edge_index).sigmoid()
        
        # Combine predictions and labels
        pred = torch.cat([pos_pred, neg_pred], dim=0).cpu().numpy()
        y = torch.cat([
=======
        # FIXED: Handle both split_labels=True and split_labels=False cases
        if hasattr(data, 'pos_edge_label_index') and hasattr(data, 'neg_edge_label_index'):
            # Case 1: split_labels=True (separate positive and negative edges)
            pos_edge_index = data.pos_edge_label_index
            neg_edge_index = data.neg_edge_label_index
            
            # FIXED: Correct predictor call
            pos_pred = predictor(z, pos_edge_index)
            neg_pred = predictor(z, neg_edge_index)
            
        elif hasattr(data, 'edge_label_index') and hasattr(data, 'edge_label'):
            # Case 2: split_labels=False (combined edges with labels)
            edge_index = data.edge_label_index
            edge_labels = data.edge_label
            
            # Split edges based on labels
            pos_mask = edge_labels == 1
            neg_mask = edge_labels == 0
            
            pos_edge_index = edge_index[:, pos_mask]
            neg_edge_index = edge_index[:, neg_mask]
            
            # FIXED: Correct predictor call
            pos_pred = predictor(z, pos_edge_index)
            neg_pred = predictor(z, neg_edge_index)
            
        else:
            raise AttributeError("Data object must have either (pos_edge_label_index, neg_edge_label_index) or (edge_label_index, edge_label)")
        
        # Loss calculation
        pos_loss = F.binary_cross_entropy_with_logits(pos_pred, torch.ones_like(pos_pred))
        neg_loss = F.binary_cross_entropy_with_logits(neg_pred, torch.zeros_like(neg_pred))
        loss = pos_loss + neg_loss
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(predictor.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        return loss.item()
        
    except RuntimeError as e:
        print(f"❌ Error in training epoch: {e}")
        if "out of memory" in str(e):
            print("💡 Out of memory during training. Clearing cache...")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
        raise e

@torch.no_grad()
def evaluate(model, predictor, data, device):
    """Evaluate model with error handling - FIXED VERSION"""
    try:
        model.eval()
        predictor.eval()
        
        z = model(data.x, data.edge_index)
        
        # FIXED: Handle both split_labels=True and split_labels=False cases
        if hasattr(data, 'pos_edge_label_index') and hasattr(data, 'neg_edge_label_index'):
            # Case 1: split_labels=True (separate positive and negative edges)
            pos_edge_index = data.pos_edge_label_index
            neg_edge_index = data.neg_edge_label_index
            
            # FIXED: Correct predictor call
            pos_pred = predictor(z, pos_edge_index)
            neg_pred = predictor(z, neg_edge_index)
            
        elif hasattr(data, 'edge_label_index') and hasattr(data, 'edge_label'):
            # Case 2: split_labels=False (combined edges with labels)
            edge_index = data.edge_label_index
            edge_labels = data.edge_label
            
            # Split edges based on labels
            pos_mask = edge_labels == 1
            neg_mask = edge_labels == 0
            
            pos_edge_index = edge_index[:, pos_mask]
            neg_edge_index = edge_index[:, neg_mask]
            
            # FIXED: Correct predictor call
            pos_pred = predictor(z, pos_edge_index)
            neg_pred = predictor(z, neg_edge_index)
            
        else:
            raise AttributeError("Data object must have either (pos_edge_label_index, neg_edge_label_index) or (edge_label_index, edge_label)")
        
        pred = torch.cat([pos_pred, neg_pred], dim=0).cpu()
        y_true = torch.cat([
>>>>>>> a26c64ba4e0c218e2e70a11b4b43289584bc49af
            torch.ones(pos_pred.size(0)),
            torch.zeros(neg_pred.size(0))
        ], dim=0).cpu().numpy()
        
        # Calculate AUC and AP
        auc = roc_auc_score(y, pred)
        ap = average_precision_score(y, pred)
        
        # Calculate precision, recall, accuracy, and F1-score (using 0.5 threshold)
        pred_binary = (pred >= 0.5).astype(int)
        precision = precision_score(y, pred_binary) * 100
        recall = recall_score(y, pred_binary) * 100
        accuracy = accuracy_score(y, pred_binary) * 100
        f1 = f1_score(y, pred_binary) * 100
        
        return {
            'auc': auc,
            'ap': ap,
            'precision': precision,
            'recall': recall,
            'accuracy': accuracy,
            'f1_score': f1
        }

def run_experiment(model_name, encoder, predictor, train_data, val_data, test_data,
<<<<<<< HEAD
                  device, params, num_epochs):
    """Run training experiment for a model"""
    
    # Set num_users for TriHetGCN if available
    if hasattr(train_data, 'num_users') and hasattr(encoder, 'num_users'):
        encoder.num_users = train_data.num_users
=======
                  device, params, num_epochs=30):
    """Run training experiment with comprehensive error handling - FIXED VERSION"""
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")
    print(f"⚙️ Learning rate: {params['lr']}")
    print(f"⚙️ Weight decay: {params['weight_decay']}")
    if 'num_anchors' in params:
        print(f"⚙️ Number of anchors: {params['num_anchors']}")
    print(f"⚙️ Epochs: {num_epochs}")
    print(f"⚙️ Device: {device}")
>>>>>>> a26c64ba4e0c218e2e70a11b4b43289584bc49af
    
    # Optimizer
    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(predictor.parameters()),
        lr=params['lr'],
        weight_decay=params['weight_decay']
    )
    
<<<<<<< HEAD
    # Loss function
    criterion = nn.BCEWithLogitsLoss()
    
    # Training loop
=======
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5, verbose=True
    )
    
    best_val_auc = 0
    best_model_state = None
    patience_counter = 0
    max_patience = 10
>>>>>>> a26c64ba4e0c218e2e70a11b4b43289584bc49af
    loss_history = []
    best_val_auc = 0
    
    pbar = tqdm(range(num_epochs), desc=f"{model_name} Training")
    
    for epoch in pbar:
        encoder.train()
        predictor.train()
        optimizer.zero_grad()
        
        # Forward pass
        z = encoder(train_data.x, train_data.edge_index)
        pred = predictor(z, train_data.edge_label_index).squeeze()
        
        # Compute loss
        loss = criterion(pred, train_data.edge_label.float())
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        loss_history.append(loss.item())
        
        # Validation evaluation (every 10 epochs)
        if (epoch + 1) % 10 == 0:
            val_metrics = evaluate_model(encoder, predictor, val_data, device)
            val_auc = val_metrics['auc']
            val_ap = val_metrics['ap']
            
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                # Save best model state
                best_encoder_state = encoder.state_dict()
                best_predictor_state = predictor.state_dict()
            
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Val AUC': f'{val_auc:.4f}',
                'Val AP': f'{val_ap:.4f}'
            })
    
    # Load best model and evaluate on test set
    encoder.load_state_dict(best_encoder_state)
    predictor.load_state_dict(best_predictor_state)
    
    test_metrics = evaluate_model(encoder, predictor, test_data, device)
    
    # Create combined model for saving
    class CombinedModel(nn.Module):
        def __init__(self, encoder, predictor):
            super().__init__()
            self.encoder = encoder
            self.predictor = predictor
        
        def forward(self, x, edge_index, edge_label_index):
            z = self.encoder(x, edge_index)
            return self.predictor(z, edge_label_index)
    
    combined_model = CombinedModel(encoder, predictor)
    
    return {
        'model': combined_model,
        'test_auc': test_metrics['auc'],
        'test_ap': test_metrics['ap'],
        'test_precision': test_metrics['precision'],
        'test_recall': test_metrics['recall'],
        'test_accuracy': test_metrics['accuracy'],
        'test_f1': test_metrics['f1_score'],
        'loss_history': loss_history,
        'best_val_auc': best_val_auc
    }
