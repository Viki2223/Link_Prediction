import matplotlib.pyplot as plt
import pandas as pd
import os
import numpy as np
import torch

def save_model(model, path):
    """Saves the model state dictionary."""
    torch.save(model.state_dict(), path)

def plot_loss_curves(results, dataset_name, results_dir):
    """Plots the training loss curves for all models."""
    plt.figure(figsize=(10, 6))
    
    for model_name, res in results.items():
        if 'loss_history' in res:
            plt.plot(res['loss_history'], label=f'{model_name} Loss', linewidth=2)
    
    plt.title(f'{dataset_name.upper()} Link Prediction Training Loss', fontsize=16)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('BCEWithLogitsLoss', fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    save_path = f"{results_dir}/{dataset_name.upper()}_Loss_Curve.png"
    plt.savefig(save_path)
    print(f"💾 Saved loss plot to {save_path}")
    plt.close()

def save_and_plot_results_table(results, dataset_name, results_dir):
    """Saves results to CSV and creates a comparison bar chart."""
    
    # Create results DataFrame
    data = []
    for model_name, res in results.items():
        data.append({
            'Model': model_name,
            'Test_AUC': res['test_auc'],
            'Test_AP': res['test_ap'],
            'AUC_Percentage': f"{res['test_auc']*100:.2f}%",
            'AP_Percentage': f"{res['test_ap']*100:.2f}%"
        })
    
    df = pd.DataFrame(data)
    
    # Save CSV
    csv_path = f"{results_dir}/{dataset_name.upper()}_Results_Table.csv"
    df.to_csv(csv_path, index=False)
    print(f"💾 Saved results table to {csv_path}")
    
    # Create bar chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    models = df['Model']
    auc_scores = df['Test_AUC'] * 100
    ap_scores = df['Test_AP'] * 100
    
    # AUC Bar Chart
    bars1 = ax1.bar(models, auc_scores, color=['#1f77b4', '#ff7f0e'], alpha=0.8)
    ax1.set_title('AUC Scores (%)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('AUC (%)', fontsize=12)
    ax1.set_ylim([0, 100])
    
    # Add value labels on bars
    for bar, score in zip(bars1, auc_scores):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{score:.2f}%', ha='center', va='bottom', fontweight='bold')
    
    # AP Bar Chart
    bars2 = ax2.bar(models, ap_scores, color=['#2ca02c', '#d62728'], alpha=0.8)
    ax2.set_title('AP Scores (%)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('AP (%)', fontsize=12)
    ax2.set_ylim([0, 100])
    
    # Add value labels on bars
    for bar, score in zip(bars2, ap_scores):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{score:.2f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    chart_path = f"{results_dir}/{dataset_name.upper()}_Metrics_Comparison_Bar.png"
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    print(f"💾 Saved metrics comparison chart to {chart_path}")
    plt.close()
    
    return df
