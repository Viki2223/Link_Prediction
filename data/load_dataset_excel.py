import torch
import pandas as pd
import numpy as np
import os
from torch_geometric.data import Data
from torch_geometric.transforms import RandomLinkSplit

def get_possible_data_paths():
    """Get list of possible data paths - WSL compatible"""
    possible_paths = [
        # WSL path for Windows C: drive (PRIMARY PATH)
        '/mnt/c/Users/KIIT/Documents/Research_Machine_Learning/Paper_Under_N_Sangita_Mam/trihetgcn_comparison/data',
        # Native Linux paths (fallback)
        '/home/kiit/Documents/Research_Machine_Learning/Paper_Under_N_Sangita_Mam/trihetgcn_comparison/data',
        # Relative paths
        './data',
        '../data',
    ]
    return possible_paths

def find_excel_files():
    """Find Excel files in possible locations - returns 4 values"""
    possible_paths = get_possible_data_paths()
    
    for base_path in possible_paths:
        # Try both .xls and .csv extensions
        for ext in ['.xls', '.csv']:
            train_file = os.path.join(base_path, f'ml1m_train_d{ext}')
            test_file = os.path.join(base_path, f'ml1m_test_d{ext}')
            
            if os.path.exists(train_file) and os.path.exists(test_file):
                return True, train_file, test_file, base_path
                
    return False, None, None, None

def create_sample_movielens_data(save_path):
    """Create sample MovieLens data for testing - CSV format"""
    print("📊 Creating sample MovieLens data for testing...")
    np.random.seed(42)
    
    num_users = 500
    num_items = 300
    sparsity = 0.05
    
    print(f" 👥 Users: {num_users}")
    print(f" 🎬 Items: {num_items}")
    print(f" 📈 Sparsity: {sparsity*100}%")
    
    # Create training data
    train_matrix = np.zeros((num_users, num_items))
    num_train_ratings = int(num_users * num_items * sparsity * 0.8)
    
    for _ in range(num_train_ratings):
        user = np.random.randint(0, num_users)
        item = np.random.randint(0, num_items)
        rating = np.random.randint(1, 6)
        train_matrix[user, item] = rating
    
    # Create test data
    test_matrix = np.zeros((num_users, num_items))
    num_test_ratings = int(num_users * num_items * sparsity * 0.2)
    
    for _ in range(num_test_ratings):
        user = np.random.randint(0, num_users)
        item = np.random.randint(0, num_items)
        if train_matrix[user, item] == 0:  # Don't overlap with training
            rating = np.random.randint(1, 6)
            test_matrix[user, item] = rating
    
    # Save as CSV files
    os.makedirs(save_path, exist_ok=True)
    train_df = pd.DataFrame(train_matrix)
    test_df = pd.DataFrame(test_matrix)
    
    train_file = os.path.join(save_path, 'ml1m_train_d.csv')
    test_file = os.path.join(save_path, 'ml1m_test_d.csv')
    
    train_df.to_csv(train_file, index=False, header=False)
    test_df.to_csv(test_file, index=False, header=False)
    
    print(f" 💾 Sample training data saved to: {train_file}")
    print(f" 💾 Sample test data saved to: {test_file}")
    
    return train_df, test_df

def load_ml1m_data_excel_actual(train_file=None, test_file=None):
    """
    Loads MovieLens 1M data from rating matrices (User x Item)
    WSL compatible - searches WSL paths first
    """
    # Try specified files first
    if train_file and test_file:
        if os.path.exists(train_file) and os.path.exists(test_file):
            print(f"📂 Loading data from specified files...")
            print(f" 📄 Train file: {train_file}")
            print(f" 📄 Test file: {test_file}")
        else:
            print(f"⚠️ Specified files not found, searching alternative paths...")
            train_file, test_file = None, None
    
    # Search for files
    if not train_file or not test_file:
        files_exist, train_file, test_file, found_path = find_excel_files()
        
        if files_exist:
            print(f"✅ Found dataset files at: {found_path}")
            print(f" 📄 Train file: {train_file}")
            print(f" 📄 Test file: {test_file}")
        else:
            print("❌ Dataset files not found in any standard location")
            print("📄 Creating sample data for testing...")
            
            possible_paths = get_possible_data_paths()
            # Try to create in first writable path
            sample_path = None
            for path in possible_paths:
                try:
                    os.makedirs(path, exist_ok=True)
                    sample_path = path
                    break
                except:
                    continue
            
            if sample_path is None:
                sample_path = './data'
                os.makedirs(sample_path, exist_ok=True)
            
            df_train, df_test = create_sample_movielens_data(sample_path)
            train_file = os.path.join(sample_path, 'ml1m_train_d.csv')
            test_file = os.path.join(sample_path, 'ml1m_test_d.csv')
            print("✅ Sample data created successfully!")
    
    # Load the files
    try:
        print(" 📄 Reading data files...")
        
<<<<<<< HEAD
        # Detect file format
        if train_file.endswith('.xls'):
            print("  📄 Reading Excel files (.xls format with xlrd engine)...")
=======
        # Detect file format and read accordingly
        if train_file.endswith('.csv'):
            print(" 📄 Reading CSV files...")
            df_train = pd.read_csv(train_file, header=None)
            df_test = pd.read_csv(test_file, header=None)
        elif train_file.endswith('.xls'):
            print(" 📄 Reading Excel files (.xls format with xlrd engine)...")
>>>>>>> a26c64ba4e0c218e2e70a11b4b43289584bc49af
            df_train = pd.read_excel(train_file, header=None, engine='xlrd')
            df_test = pd.read_excel(test_file, header=None, engine='xlrd')
        elif train_file.endswith('.xlsx'):
            print(" 📄 Reading Excel files (.xlsx format)...")
            df_train = pd.read_excel(train_file, header=None, engine='openpyxl')
            df_test = pd.read_excel(test_file, header=None, engine='openpyxl')
        elif train_file.endswith('.csv'):
            print("  📄 Reading CSV files...")
            df_train = pd.read_csv(train_file, header=None)
            df_test = pd.read_csv(test_file, header=None)
        else:
            raise ValueError(f"Unsupported file format: {train_file}")
            
        print(" ✅ Files loaded successfully!")
        
        if df_train.empty or df_test.empty:
            raise ValueError("One or both files are empty")
            
        print(f" 📊 Training data shape: {df_train.shape}")
        print(f" 📊 Test data shape: {df_test.shape}")
        
    except Exception as e:
        print(f" ❌ Error reading files: {e}")
        raise e
    
    # Process the data
    num_users = df_train.shape[0]
    num_items = df_train.shape[1]
    num_nodes = num_users + num_items
    
    print(f" 📊 Dataset info: {num_users} users, {num_items} items")
    print(f" 📊 Total nodes: {num_nodes}")
    
    # Check sparsity
    train_ratings = np.count_nonzero(df_train.values)
    test_ratings = np.count_nonzero(df_test.values)
    train_sparsity = (train_ratings / (num_users * num_items)) * 100
    test_sparsity = (test_ratings / (num_users * num_items)) * 100
    
    print(f" 📈 Training ratings: {train_ratings} ({train_sparsity:.2f}% density)")
    print(f" 📈 Test ratings: {test_ratings} ({test_sparsity:.2f}% density)")
    
    def matrix_to_edge_list(df, offset, description):
        print(f" 📄 Processing {description}...")
        rows, cols = np.where(df.values > 0)
        
        # User indices
        user_indices = rows
        # Item indices (offset by num_users to create bipartite graph)
        item_indices = cols + offset
        
        # Create bidirectional edges
        full_edge_list = np.stack([
            np.concatenate([user_indices, item_indices]),
            np.concatenate([item_indices, user_indices])
        ], axis=0)
        
        return torch.tensor(full_edge_list, dtype=torch.long)
    
    # Convert to edge lists
    train_edges = matrix_to_edge_list(df_train, num_users, "training edges")
    test_edges = matrix_to_edge_list(df_test, num_users, "test edges")
    
    print(" 📄 Combining edge data...")
    full_edge_index = torch.cat([train_edges, test_edges], dim=1)
    
    # Remove duplicate edges
    full_edge_index = torch.unique(full_edge_index, dim=1)
    print(f" 📊 Total unique edges: {full_edge_index.shape[1]}")
    
    # Create node features
    print(" 📄 Creating node features...")
    x = torch.eye(num_nodes)  # Identity matrix as features
    
    # Create the data object
    data = Data(x=x, edge_index=full_edge_index, num_nodes=num_nodes)
    data.num_users = num_users
    data.num_items = num_items
    
    print(" 📄 Applying RandomLinkSplit...")
    # FIXED: Set split_labels=True to create pos_edge_label_index and neg_edge_label_index
    transform = RandomLinkSplit(
        num_val=0.1, 
        num_test=0.1, 
        is_undirected=True,
        add_negative_train_samples=True,
        neg_sampling_ratio=1.0,
        split_labels=True  # THIS IS THE FIX!
    )
    
    train_data, val_data, test_data = transform(data)
    
    print(" ✅ Data loading completed successfully!")
    return train_data, val_data, test_data

def load_custom_dataset(dataset_name):
    """Legacy function for backward compatibility"""
    if dataset_name == "ml1m":
        return load_ml1m_data_excel_actual()
    else:
        raise ValueError("Unknown dataset")