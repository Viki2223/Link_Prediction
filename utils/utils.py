import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for Ubuntu terminal
import matplotlib.pyplot as plt
import pandas as pd
import os
import numpy as np
import torch
from sklearn.metrics import precision_score, recall_score, accuracy_score, f1_score

def save_model(model, path):
    """Saves the model state dictionary."""
    torch.save(model.state_dict(), path)

def compute_additional_metrics(pred_scores, true_labels, threshold=0.5):
    """Compute precision, recall, accuracy, and F1-score"""
    pred_binary = (pred_scores >= threshold).astype(int)
    
    precision = precision_score(true_labels, pred_binary) * 100
    recall = recall_score(true_labels, pred_binary) * 100
    accuracy = accuracy_score(true_labels, pred_binary) * 100
    f1 = f1_score(true_labels, pred_binary) * 100
    
    return {
        'precision': precision,
        'recall': recall,
        'accuracy': accuracy,
        'f1_score': f1
    }

def plot_loss_curves(results, dataset_name, results_dir):
    """Plots the training loss curves for all models."""
    plt.figure(figsize=(10, 6))
    
    for model_name, res in results.items():
        if 'loss_history' in res:
            plt.plot(res['loss_history'], label=f'{model_name} Loss', linewidth=2)
    
    plt.title(f'{dataset_name.upper()} Link Prediction Training Loss (Actual Data)', fontsize=16)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('BCEWithLogitsLoss', fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    save_path = f"{results_dir}/{dataset_name.upper()}_Loss_Curve_Actual.png"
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
            'Test_Precision': res.get('test_precision', 0),
            'Test_Recall': res.get('test_recall', 0),
            'Test_Accuracy': res.get('test_accuracy', 0),
            'Test_F1': res.get('test_f1', 0),
            'AUC_Percentage': f"{res['test_auc']*100:.2f}%",
            'AP_Percentage': f"{res['test_ap']*100:.2f}%",
            'Precision_Percentage': f"{res.get('test_precision', 0):.2f}%",
            'Recall_Percentage': f"{res.get('test_recall', 0):.2f}%",
            'Accuracy_Percentage': f"{res.get('test_accuracy', 0):.2f}%",
            'F1_Percentage': f"{res.get('test_f1', 0):.2f}%"
        })
    
    df = pd.DataFrame(data)
    
    # Save CSV
    csv_path = f"{results_dir}/{dataset_name.upper()}_Results_Table_Actual.csv"
    df.to_csv(csv_path, index=False)
    print(f"💾 Saved results table to {csv_path}")
    
    # Create comprehensive bar chart
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    models = df['Model']
    auc_scores = df['Test_AUC'] * 100
    ap_scores = df['Test_AP'] * 100
    precision_scores = df['Test_Precision']
    recall_scores = df['Test_Recall']
    
    # AUC Bar Chart
    bars1 = axes[0,0].bar(models, auc_scores, color=['#1f77b4', '#ff7f0e'], alpha=0.8)
    axes[0,0].set_title('AUC Scores (%) - Actual Dataset', fontsize=14, fontweight='bold')
    axes[0,0].set_ylabel('AUC (%)', fontsize=12)
    axes[0,0].set_ylim([0, 100])
    
    # Add value labels on bars
    for bar, score in zip(bars1, auc_scores):
        height = bar.get_height()
        axes[0,0].text(bar.get_x() + bar.get_width()/2., height + 1,
                      f'{score:.2f}%', ha='center', va='bottom', fontweight='bold')
    
    # AP Bar Chart
    bars2 = axes[0,1].bar(models, ap_scores, color=['#2ca02c', '#d62728'], alpha=0.8)
    axes[0,1].set_title('AP Scores (%) - Actual Dataset', fontsize=14, fontweight='bold')
    axes[0,1].set_ylabel('AP (%)', fontsize=12)
    axes[0,1].set_ylim([0, 100])
    
    # Add value labels on bars
    for bar, score in zip(bars2, ap_scores):
        height = bar.get_height()
        axes[0,1].text(bar.get_x() + bar.get_width()/2., height + 1,
                      f'{score:.2f}%', ha='center', va='bottom', fontweight='bold')
    
    # Precision Bar Chart
    bars3 = axes[1,0].bar(models, precision_scores, color=['#9467bd', '#8c564b'], alpha=0.8)
    axes[1,0].set_title('Precision Scores (%) - Actual Dataset', fontsize=14, fontweight='bold')
    axes[1,0].set_ylabel('Precision (%)', fontsize=12)
    axes[1,0].set_ylim([0, 100])
    
    # Add value labels on bars
    for bar, score in zip(bars3, precision_scores):
        height = bar.get_height()
        axes[1,0].text(bar.get_x() + bar.get_width()/2., height + 1,
                      f'{score:.2f}%', ha='center', va='bottom', fontweight='bold')
    
    # Recall Bar Chart
    bars4 = axes[1,1].bar(models, recall_scores, color=['#e377c2', '#7f7f7f'], alpha=0.8)
    axes[1,1].set_title('Recall Scores (%) - Actual Dataset', fontsize=14, fontweight='bold')
    axes[1,1].set_ylabel('Recall (%)', fontsize=12)
    axes[1,1].set_ylim([0, 100])
    
    # Add value labels on bars
    for bar, score in zip(bars4, recall_scores):
        height = bar.get_height()
        axes[1,1].text(bar.get_x() + bar.get_width()/2., height + 1,
                      f'{score:.2f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    chart_path = f"{results_dir}/{dataset_name.upper()}_Comprehensive_Metrics_Comparison_Actual.png"
    plt.savefig(chart_path, dpi=300, bbox_inches='tight')
    print(f"💾 Saved comprehensive metrics comparison chart to {chart_path}")
    plt.close()
    
    return df
