import torch
import pandas as pd
import numpy as np
from torch_geometric.data import Data
from torch_geometric.transforms import RandomLinkSplit

def load_ml1m_data_excel(train_file, test_file):
    """
    Loads MovieLens 1M data from Excel rating matrices (User x Item),
    converts to a bipartite graph, and performs link prediction split.
    """
    print(f"📂 Loading data from {train_file} and {test_file}...")
    
    try:
        print("   🔄 Reading Excel files...")
        df_train = pd.read_excel(train_file, header=None)
        df_test = pd.read_excel(test_file, header=None)
        
        num_users = df_train.shape[0]
        num_items = df_train.shape[1]
        num_nodes = num_users + num_items
        
        print(f"   📊 Dataset info: {num_users} users, {num_items} items")
        print(f"   📊 Total nodes: {num_nodes}")
        
    except FileNotFoundError as e:
        print(f"❌ File not found: {e}")
        print("💡 Please ensure Excel files exist in the current directory")
        raise e
    except Exception as e:
        print(f"❌ Error reading Excel files: {e}")
        raise e
    
    def matrix_to_edge_list(df, offset, description):
        print(f"   🔄 Processing {description}...")
        rows, cols = np.where(df.values > 0)
        user_indices = rows
        item_indices = cols + offset
        
        full_edge_list = np.stack([
            np.concatenate([user_indices, item_indices]),
            np.concatenate([item_indices, user_indices])
        ], axis=0)
        
        return torch.tensor(full_edge_list, dtype=torch.long)
    
    train_edges = matrix_to_edge_list(df_train, num_users, "training edges")
    test_edges = matrix_to_edge_list(df_test, num_users, "test edges")
    
    print("   🔄 Combining edge data...")
    full_edge_index = torch.cat([train_edges, test_edges], dim=1)
    full_edge_index = torch.unique(full_edge_index, dim=1)
    
    print(f"   📊 Total unique edges: {full_edge_index.shape[1]}")
    
    print("   🔄 Creating node features...")
    x = torch.eye(num_nodes)
    
    data = Data(x=x, edge_index=full_edge_index, num_nodes=num_nodes)
    data.num_users = num_users
    data.num_items = num_items
    
    print("   🔄 Applying RandomLinkSplit for train/val/test splits...")
    transform = RandomLinkSplit(
        num_val=0.1,
        num_test=0.1,
        is_undirected=True,
        add_negative_train_samples=True,
        neg_sampling_ratio=1.0
    )
    
    train_data, val_data, test_data = transform(data)
    
    print("   ✅ Data loading completed successfully!")
    return train_data, val_data, test_data

def load_custom_dataset(dataset_name):
    """Legacy function for backward compatibility"""
    if dataset_name == "ml1m":
        return load_ml1m_data_excel('data/ml1m_train_d.xlsx', 'data/ml1m_test_d.xlsx')
    else:
        raise ValueError("Unknown dataset")
