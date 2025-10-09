import os
import torch
import numpy as np
import random
import warnings
import pandas as pd
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from tabulate import tabulate
import time

# Imports for models
from models.gnn import GCNEncoder, LinkPredictor
from models.trihetgcn import TriHetGCN, run_experiment
from utils.utils import save_and_plot_results_table, plot_loss_curves, save_model
from data.load_dataset_excel import load_ml1m_data_excel_actual, find_excel_files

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

def check_dataset_availability():
    """Check what kind of dataset is available - FIXED"""
    files_exist, train_file, test_file, found_path = find_excel_files()  # Now correctly receives 4 values
    
    if files_exist:
        return "actual", found_path
    else:
        return "sample", None

def main():
    print_banner("🚀 GNN vs TriHetGCN Comparison System (Windows)")
    print(f"🖥️ Using device: {device}")
    
    # Check for dataset availability
    dataset_type, found_path = check_dataset_availability()
    
    if dataset_type == "actual":
        print(f"✅ Actual dataset files found at: {found_path}")
        dataset_name = "ml1m_actual"
        dataset_description = "ACTUAL DATASET"
    else:
        print("⚠️ Actual dataset files not found in standard locations")
        print("📄 Will create sample dataset for testing...")
        dataset_name = "ml1m_sample"
        dataset_description = "SAMPLE DATASET (for testing)"
    
    # Configuration
    RESULTS_DIR = f"results/{dataset_name}"
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Hyperparameters
    HIDDEN_CHANNELS = 64
    OUT_CHANNELS = 32
    NUM_EPOCHS = 100 if dataset_type == "actual" else 50  # Fewer epochs for sample data
    
    params = {
        "GCN": {"lr": 0.005, "weight_decay": 5e-4},
        "TriHetGCN": {"lr": 0.001, "weight_decay": 1e-4, "num_anchors": 10},
    }
    
    # Data Loading with progress bar
    print(f"\n📁 Loading {dataset_description}...")
    try:
        print_progress_bar(0, 3, prefix='Loading:', suffix='Starting...')
        train_data, val_data, test_data = load_ml1m_data_excel_actual()
        print_progress_bar(3, 3, prefix='Loading:', suffix='Complete!')
        
        in_channels = train_data.x.shape[1]
        print(f"✅ Dataset loaded successfully! Feature dimension: {in_channels}")
        print(f"  📊 Train edges: {train_data.edge_index.shape[1]}")
        print(f"  📊 Validation edges: {val_data.edge_index.shape[1]}")
        print(f"  📊 Test edges: {test_data.edge_index.shape[1]}")
        
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return
    
    # Move data to device
    train_data = train_data.to(device)
    val_data = val_data.to(device)
    test_data = test_data.to(device)
    
    # Model Initialization
    print(f"\n🔧 Initializing models for {dataset_description}...")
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
        print_banner(f"🎯 Training {model_name} Model on {dataset_description}", char='-', width=70)
        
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
            'test_precision': result['test_precision'],
            'test_recall': result['test_recall'],
            'test_accuracy': result['test_accuracy'],
            'test_f1': result['test_f1'],
            'loss_history': result['loss_history']
        }
        
        # Save model
        checkpoint_dir = f"{RESULTS_DIR}/checkpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)
        save_path = f"{checkpoint_dir}/{dataset_name}_{model_name}.pt"
        save_model(result['model'], save_path)
        
        print(f"✅ {model_name} training completed!")
        print(f"  🎯 Test AUC: {result['test_auc']*100:.2f}%")
        print(f"  🎯 Test AP: {result['test_ap']*100:.2f}%")
        print(f"  🎯 Test Precision: {result['test_precision']:.2f}%")
        print(f"  🎯 Test Recall: {result['test_recall']:.2f}%")
        print(f"  🎯 Test Accuracy: {result['test_accuracy']:.2f}%")
        print(f"  🎯 Test F1-Score: {result['test_f1']:.2f}%")
    
    # Results presentation
    print_banner(f"📊 FINAL MODEL COMPARISON RESULTS ({dataset_description})")
    
    # Create results table
    results_data = []
    for model_name, res in final_results.items():
        results_data.append([
            model_name,
            f"{res['test_auc']*100:.2f}%",
            f"{res['test_ap']*100:.2f}%",
            f"{res['test_precision']:.2f}%",
            f"{res['test_recall']:.2f}%",
            f"{res['test_accuracy']:.2f}%",
            f"{res['test_f1']:.2f}%"
        ])
    
    # Terminal table display
    headers = ["Model", "AUC (%)", "AP (%)", "Precision (%)", "Recall (%)", "Accuracy (%)", "F1-Score (%)"]
    print("\n" + tabulate(results_data, headers=headers, tablefmt="grid"))
    
    # Performance comparison
    gcn_auc = final_results['GCN']['test_auc'] * 100
    tri_auc = final_results['TriHetGCN']['test_auc'] * 100
    gcn_ap = final_results['GCN']['test_ap'] * 100
    tri_ap = final_results['TriHetGCN']['test_ap'] * 100
    gcn_precision = final_results['GCN']['test_precision']
    tri_precision = final_results['TriHetGCN']['test_precision']
    gcn_recall = final_results['GCN']['test_recall']
    tri_recall = final_results['TriHetGCN']['test_recall']
    
    print(f"\n🏆 Performance Analysis on {dataset_description}:")
    
    # Comprehensive comparison
    metrics_comparison = [
        ("AUC", gcn_auc, tri_auc),
        ("AP", gcn_ap, tri_ap),
        ("Precision", gcn_precision, tri_precision),
        ("Recall", gcn_recall, tri_recall)
    ]
    
    tri_wins = 0
    gcn_wins = 0
    
    for metric_name, gcn_val, tri_val in metrics_comparison:
        if tri_val > gcn_val:
            improvement = tri_val - gcn_val
            print(f"  📈 TriHetGCN outperforms GCN by {improvement:.2f}% in {metric_name}")
            tri_wins += 1
        else:
            improvement = gcn_val - tri_val
            print(f"  📈 GCN outperforms TriHetGCN by {improvement:.2f}% in {metric_name}")
            gcn_wins += 1
    
    print(f"\n🥇 Overall Winner ({dataset_description}):")
    if tri_wins > gcn_wins:
        print(f"  🏆 TriHetGCN is the better model (wins in {tri_wins}/4 metrics)")
    elif gcn_wins > tri_wins:
        print(f"  🏆 GCN is the better model (wins in {gcn_wins}/4 metrics)")
    else:
        print(f"  🤝 It's a tie! Both models perform equally well")
    
    # Save results and generate plots
    df_results = save_and_plot_results_table(final_results, dataset_name, RESULTS_DIR)
    plot_loss_curves(final_results, dataset_name, RESULTS_DIR)
    
    print(f"\n✅ All experiments completed successfully!")
    print(f"📁 Results saved in: {os.path.abspath(RESULTS_DIR)}")
    print("  📊 Results table (CSV)")
    print("  📈 Loss curves (PNG)")
    print("  📊 Comprehensive metrics comparison chart (PNG)")
    print("  💾 Model checkpoints")
    
    if dataset_type == "sample":
        print(f"\n💡 Note: Results are from SAMPLE data for testing purposes.")
        print(f"   To use actual data, place your .xls files in:")
        print(f"   C:\\Users\\KIIT\\Documents\\Research_Machine_Learning\\Paper_Under_N_Sangita_Mam\\trihetgcn_comparison\\data")

if __name__ == "__main__":
    main()