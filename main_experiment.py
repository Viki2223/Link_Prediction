import os
import torch
import numpy as np
import random
import warnings
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
from tabulate import tabulate
import time

# Imports for models
from models.gnn import GCNEncoder, LinkPredictor
from models.trihetgcn import TriHetGCN, run_experiment
from utils.utils import save_and_plot_results_table, plot_loss_curves, save_model
from data.load_dataset_excel import load_ml1m_data_excel

# --- Setup ---
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
warnings.filterwarnings("ignore")

def print_banner(text, char='=', width=70):
    """Print a formatted banner"""
    print(f"\n{char * width}")
    print(f"{text.center(width)}")
    print(f"{char * width}")

def print_progress_bar(iteration, total, prefix='', suffix='', decimals=1, length=50):
    """Print iterations progress in terminal"""
    percent = ("{0:." + str(decimals) + "f}").format(100 * (iteration / float(total)))
    filled_length = int(length * iteration // total)
    bar = '█' * filled_length + '-' * (length - filled_length)
    print(f'\r{prefix} |{bar}| {percent}% {suffix}', end='\r')
    if iteration == total: 
        print()

def main():
    print_banner("🚀 GNN vs TriHetGCN Comparison System")
    print(f"🖥️  Using device: {device}")
    
    # Configuration
    DATASET_NAME = "ml1m"
    RESULTS_DIR = f"results/{DATASET_NAME}"
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Hyperparameters
    HIDDEN_CHANNELS = 64
    OUT_CHANNELS = 32
    NUM_EPOCHS = 100
    
    params = {
        "GCN": {"lr": 0.005, "weight_decay": 5e-4},
        "TriHetGCN": {"lr": 0.001, "weight_decay": 1e-4, "num_anchors": 10},
    }
    
    # Data Loading with progress bar
    print("\n📁 Loading Excel datasets...")
    try:
        print_progress_bar(0, 3, prefix='Loading:', suffix='Starting...')
        train_data, val_data, test_data = load_ml1m_data_excel('data/ml1m_train_d.xlsx', 'data/ml1m_test_d.xlsx')
        print_progress_bar(3, 3, prefix='Loading:', suffix='Complete!')
        
        in_channels = train_data.x.shape[1]
        print(f"✅ Dataset loaded successfully! Feature dimension: {in_channels}")
        print(f"   📊 Train edges: {train_data.edge_index.shape[1]}")
        print(f"   📊 Validation edges: {val_data.edge_index.shape[1]}")
        print(f"   📊 Test edges: {test_data.edge_index.shape[1]}")
        
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        print("💡 Please ensure 'ml1m_train_d.xlsx' and 'ml1m_test_d.xlsx' files exist in data/ directory")
        return
    
    # Move data to device
    train_data = train_data.to(device)
    val_data = val_data.to(device)
    test_data = test_data.to(device)
    
    # Model Initialization
    print("\n🔧 Initializing models...")
    gcn_encoder = GCNEncoder(
        in_channels=in_channels,
        hidden_channels=HIDDEN_CHANNELS,
        out_channels=OUT_CHANNELS
    ).to(device)
    
    trihetgcn_encoder = TriHetGCN(
        in_channels=in_channels,
        hidden_channels=HIDDEN_CHANNELS,
        out_channels=OUT_CHANNELS,
        num_anchors=params['TriHetGCN']['num_anchors']
    ).to(device)
    
    models_to_run = {
        "GCN": (gcn_encoder, params["GCN"]),
        "TriHetGCN": (trihetgcn_encoder, params["TriHetGCN"])
    }
    
    print(f"✅ Models initialized successfully!")
    
    # Training with progress tracking
    final_results = {}
    
    for i, (model_name, (encoder, model_params)) in enumerate(models_to_run.items()):
        print_banner(f"🎯 Training {model_name} Model", char='-', width=50)
        
        # Create a fresh link predictor for each model
        link_predictor = LinkPredictor(
            in_channels=OUT_CHANNELS,
            hidden_channels=HIDDEN_CHANNELS,
            out_channels=1
        ).to(device)
        
        result = run_experiment(
            model_name=model_name,
            encoder=encoder,
            predictor=link_predictor,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            device=device,
            params=model_params,
            num_epochs=NUM_EPOCHS
        )
        
        final_results[model_name] = {
            'test_auc': result['test_auc'],
            'test_ap': result['test_ap'],
            'loss_history': result['loss_history']
        }
        
        # Save model
        checkpoint_dir = f"{RESULTS_DIR}/checkpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)
        save_path = f"{checkpoint_dir}/{DATASET_NAME}_{model_name}.pt"
        save_model(result['model'], save_path)
        
        print(f"✅ {model_name} training completed!")
        print(f"   🎯 Test AUC: {result['test_auc']*100:.2f}%")
        print(f"   🎯 Test AP: {result['test_ap']*100:.2f}%")
    
    # Results presentation
    print_banner("📊 FINAL MODEL COMPARISON RESULTS")
    
    # Create results table
    results_data = []
    for model_name, res in final_results.items():
        results_data.append([
            model_name,
            f"{res['test_auc']*100:.2f}%",
            f"{res['test_ap']*100:.2f}%"
        ])
    
    # Terminal table display
    headers = ["Model", "AUC (%)", "AP (%)"]
    print("\n" + tabulate(results_data, headers=headers, tablefmt="grid"))
    
    # Performance comparison
    gcn_auc = final_results['GCN']['test_auc'] * 100
    tri_auc = final_results['TriHetGCN']['test_auc'] * 100
    gcn_ap = final_results['GCN']['test_ap'] * 100
    tri_ap = final_results['TriHetGCN']['test_ap'] * 100
    
    print("\n🏆 Performance Analysis:")
    if tri_auc > gcn_auc:
        improvement_auc = tri_auc - gcn_auc
        print(f"   📈 TriHetGCN outperforms GCN by {improvement_auc:.2f}% in AUC")
    else:
        improvement_auc = gcn_auc - tri_auc
        print(f"   📈 GCN outperforms TriHetGCN by {improvement_auc:.2f}% in AUC")
    
    if tri_ap > gcn_ap:
        improvement_ap = tri_ap - gcn_ap
        print(f"   📈 TriHetGCN outperforms GCN by {improvement_ap:.2f}% in AP")
    else:
        improvement_ap = gcn_ap - tri_ap
        print(f"   📈 GCN outperforms TriHetGCN by {improvement_ap:.2f}% in AP")
    
    # Save results and generate plots
    df_results = save_and_plot_results_table(final_results, DATASET_NAME, RESULTS_DIR)
    plot_loss_curves(final_results, DATASET_NAME, RESULTS_DIR)
    
    print(f"\n✅ All experiments completed successfully!")
    print(f"📁 Results saved in: {RESULTS_DIR}")
    print("   📊 Results table (CSV)")
    print("   📈 Loss curves (PNG)")
    print("   📊 Metrics comparison bar chart (PNG)")
    print("   💾 Model checkpoints")

if __name__ == "__main__":
    main()
