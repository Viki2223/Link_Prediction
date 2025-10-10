import streamlit as st
import pandas as pd
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import time
import gc
from datetime import datetime

# Set page config
st.set_page_config(
    page_title="GNN vs TriHetGCN Comparison", 
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced CSS with black text for metric cards
st.markdown("""
<style>
    .main > div {
        padding-top: 2rem;
    }
    
    .stMetric {
        background-color: #ffffff !important;
        border: 2px solid #e1e5e9 !important;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .stMetric > div {
        color: #000000 !important;
    }
    
    .stMetric label {
        color: #000000 !important;
        font-weight: bold !important;
        font-size: 0.9rem !important;
    }
    
    .stMetric [data-testid="metric-value"] {
        color: #000000 !important;
        font-size: 1.5rem !important;
        font-weight: bold !important;
    }
    
    .stMetric [data-testid="metric-delta"] {
        color: #2e7d32 !important;
    }
    
    .training-results * {
        color: #000000 !important;
    }
    
    .training-results h2, .training-results h3 {
        color: #000000 !important;
        font-weight: bold !important;
    }
    
    .stError {
        background-color: #fee2e2 !important;
        border: 2px solid #ef4444 !important;
        color: #991b1b !important;
    }
    
    .stInfo {
        background-color: #dbeafe !important;
        border: 2px solid #3b82f6 !important;
        color: #1e3a8a !important;
    }
</style>
""", unsafe_allow_html=True)

def log_memory_usage(stage=""):
    """Log memory usage for debugging"""
    try:
        import psutil
        process = psutil.Process()
        memory_info = process.memory_info()
        memory_mb = memory_info.rss / 1024 / 1024
        st.write(f"🧠 Memory ({stage}): {memory_mb:.2f} MB")
        return memory_mb
    except:
        return 0

def clear_memory():
    """Clear memory cache"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def load_models_and_run():
    """Load models and run experiments"""
    try:
        from models.gnn import GCNEncoder, LinkPredictor
        from models.trihetgcn import TriHetGCN, run_experiment
        from data.load_dataset_excel import load_ml1m_data_excel_actual
        from utils.utils import save_model
        return True
    except ImportError as e:
        st.error(f"Error importing modules: {e}")
        return False

def check_actual_dataset_files():
    """Check if actual dataset files exist - Streamlit Cloud compatible"""
    possible_paths = [
        './data',
        'data',
        os.path.join(os.path.dirname(__file__), 'data'),
    ]
    
    for base_path in possible_paths:
        for ext in ['.csv', '.xls', '.xlsx']:
            train_file = os.path.join(base_path, f'ml1m_train_d{ext}')
            test_file = os.path.join(base_path, f'ml1m_test_d{ext}')
            
            if os.path.exists(train_file) and os.path.exists(test_file):
                return True, train_file, test_file, base_path
    
    return False, None, None, None

def create_comparison_chart(results):
    """Create interactive comparison charts"""
    models = list(results.keys())
    auc_scores = [results[model]['test_auc'] * 100 for model in models]
    ap_scores = [results[model]['test_ap'] * 100 for model in models]
    precision_scores = [results[model]['test_precision'] for model in models]
    recall_scores = [results[model]['test_recall'] for model in models]
    accuracy_scores = [results[model]['test_accuracy'] for model in models]
    f1_scores = [results[model]['test_f1'] for model in models]
    
    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=('AUC Scores (%)', 'AP Scores (%)', 'Precision (%)', 
                       'Recall (%)', 'Accuracy (%)', 'F1-Score (%)'),
        specs=[[{"type": "bar"}, {"type": "bar"}, {"type": "bar"}],
               [{"type": "bar"}, {"type": "bar"}, {"type": "bar"}]]
    )
    
    colors = ['#1f77b4', '#ff7f0e']
    
    traces_data = [
        (auc_scores, colors[0], 1, 1, 'AUC'),
        (ap_scores, colors[1], 1, 2, 'AP'),
        (precision_scores, '#2ca02c', 1, 3, 'Precision'),
        (recall_scores, '#d62728', 2, 1, 'Recall'),
        (accuracy_scores, '#9467bd', 2, 2, 'Accuracy'),
        (f1_scores, '#8c564b', 2, 3, 'F1-Score')
    ]
    
    for scores, color, row, col, name in traces_data:
        fig.add_trace(
            go.Bar(x=models, y=scores, name=name,
                   marker_color=color,
                   text=[f'{score:.2f}%' for score in scores],
                   textposition='outside'),
            row=row, col=col
        )
    
    fig.update_layout(
        title_text="Comprehensive Model Performance Comparison",
        title_x=0.5,
        height=600,
        showlegend=False
    )
    
    return fig

def create_loss_curve(results):
    """Create interactive loss curves"""
    fig = go.Figure()
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for i, (model_name, res) in enumerate(results.items()):
        if 'loss_history' in res:
            fig.add_trace(go.Scatter(
                x=list(range(len(res['loss_history']))),
                y=res['loss_history'],
                mode='lines',
                name=f'{model_name} Loss',
                line=dict(color=colors[i % len(colors)], width=2)
            ))
    
    fig.update_layout(
        title="Training Loss Curves",
        xaxis_title="Epoch",
        yaxis_title="Loss", 
        height=400,
        hovermode='x unified'
    )
    
    return fig

def run_training_experiment():
    """Run the actual training experiment on real dataset"""
    progress_bar = st.progress(0)
    status_text = st.empty()
    memory_text = st.empty()
    
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        SEED = 42
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        
        status_text.text("🔧 Setting up experiment...")
        progress_bar.progress(10)
        
        files_exist, train_file, test_file, found_path = check_actual_dataset_files()
        
        if not files_exist:
            st.error("""
            ❌ **Dataset files not found!**
            
            Please ensure your dataset files are in the repository's `data` folder:
            - `data/ml1m_train_d.csv` (or .xls/.xlsx)
            - `data/ml1m_test_d.csv` (or .xls/.xlsx)
            
            The app will create sample data for demonstration.
            """)
        
        # Log initial memory
        log_memory_usage("Initial")
        
        status_text.text(f"📂 Loading dataset from: {found_path if files_exist else 'Creating sample data'}...")
        try:
            from data.load_dataset_excel import load_ml1m_data_excel_actual
            train_data, val_data, test_data = load_ml1m_data_excel_actual()
            progress_bar.progress(30)
            
            # Log memory after data loading
            log_memory_usage("After data loading")
            
            train_data = train_data.to(device)
            val_data = val_data.to(device) 
            test_data = test_data.to(device)
            
            if files_exist:
                st.success(f"✅ Successfully loaded dataset from {found_path}!")
            else:
                st.warning("⚠️ Using sample dataset for demonstration")
            
        except FileNotFoundError as e:
            st.error(f"❌ Dataset files not found: {str(e)}")
            return None
            
        except Exception as e:
            st.error(f"❌ Error loading dataset: {str(e)}")
            import traceback
            st.error(traceback.format_exc())
            return None
        
        status_text.text("🧠 Initializing models...")
        from models.gnn import GCNEncoder, LinkPredictor
        from models.trihetgcn import TriHetGCN, run_experiment
        
        in_channels = train_data.x.shape[1]
        HIDDEN_CHANNELS = 64
        OUT_CHANNELS = 32
        NUM_EPOCHS = 30  # Reduced for faster training
        
        # REDUCED PARAMETERS FOR MEMORY EFFICIENCY
        params = {
            "GCN": {"lr": 0.005, "weight_decay": 5e-4},
            "TriHetGCN": {"lr": 0.001, "weight_decay": 1e-4, "num_anchors": 5},  # Reduced from 10
        }
        
        progress_bar.progress(40)
        
        gcn_encoder = GCNEncoder(in_channels, HIDDEN_CHANNELS, OUT_CHANNELS).to(device)
        trihetgcn_encoder = TriHetGCN(in_channels, HIDDEN_CHANNELS, OUT_CHANNELS, num_anchors=5).to(device)
        
        # Log memory after model initialization
        log_memory_usage("After model init")
        
        models_to_run = {
            "GCN": (gcn_encoder, params["GCN"]),
            "TriHetGCN": (trihetgcn_encoder, params["TriHetGCN"])
        }
        
        final_results = {}
        
        for i, (model_name, (encoder, model_params)) in enumerate(models_to_run.items()):
            status_text.text(f"🎯 Training {model_name}... (This may take several minutes)")
            progress_bar.progress(50 + i * 25)
            
            # Clear memory before each model
            clear_memory()
            log_memory_usage(f"Before {model_name} training")
            
            link_predictor = LinkPredictor(OUT_CHANNELS, HIDDEN_CHANNELS, 1).to(device)
            
            try:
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
                
                log_memory_usage(f"After {model_name} training")
                
            except RuntimeError as e:
                if "out of memory" in str(e):
                    st.error(f"❌ Out of memory while training {model_name}. Try reducing model size.")
                    st.info("💡 Suggestions: Reduce num_anchors or hidden_channels")
                else:
                    st.error(f"❌ Runtime error in {model_name}: {str(e)}")
                import traceback
                st.error(traceback.format_exc())
                return None
                
            except Exception as e:
                st.error(f"❌ Error training {model_name}: {str(e)}")
                import traceback
                st.error(traceback.format_exc())
                return None
        
        status_text.text("✅ Training completed!")
        progress_bar.progress(100)
        time.sleep(1)
        status_text.empty()
        progress_bar.empty()
        memory_text.empty()
        
        return final_results
        
    except Exception as e:
        st.error(f"❌ Error during training: {str(e)}")
        import traceback
        st.error(traceback.format_exc())
        return None

def main():
    st.markdown("""
    <div style='text-align: center'>
        <h1>🧠 GNN vs TriHetGCN Comparison Dashboard</h1>
        <p>Interactive comparison of Graph Neural Networks for Link Prediction on <strong>MovieLens Dataset</strong></p>
    </div>
    """, unsafe_allow_html=True)
    
    st.sidebar.title("🎛️ Controls")
    
    files_exist, train_file, test_file, found_path = check_actual_dataset_files()
    
    if not files_exist:
        st.sidebar.warning("⚠️ Using Sample Dataset")
        st.sidebar.markdown("""
        **Dataset Status:**
        Dataset files not found in repository.
        
        The app will create sample data automatically.
        
        **To use your own data:**
        Add these files to the `data` folder in your repo:
        - `ml1m_train_d.csv`
        - `ml1m_test_d.csv`
        """)
    else:
        st.sidebar.success("✅ Dataset Found")
        st.sidebar.markdown(f"""
        **Location:** {found_path}
        **Files:**
        - ✓ {os.path.basename(train_file)}
        - ✓ {os.path.basename(test_file)}
        """)
    
    if not load_models_and_run():
        st.stop()
    
    st.sidebar.subheader("🚀 Training")
    
    if st.sidebar.button("▶️ Start Training", type="primary"):
        st.session_state.training_results = None
        
        with st.spinner("Training models... This may take several minutes"):
            results = run_training_experiment()
            
        if results:
            st.session_state.training_results = results
            st.success("✅ Training completed successfully!")
        else:
            st.error("❌ Training failed!")
    
    if st.sidebar.button("🗑️ Clear Results"):
        st.session_state.training_results = None
        st.rerun()
    
    if hasattr(st.session_state, 'training_results') and st.session_state.training_results:
        results = st.session_state.training_results
        
        st.markdown("---")
        st.markdown('<div class="training-results">', unsafe_allow_html=True)
        st.markdown("## 📊 Training Results")
        
        dataset_type = "your dataset" if files_exist else "sample dataset"
        st.info(f"🎯 **Results from training on {dataset_type}**")
        
        col1, col2, col3, col4, col5, col6 = st.columns(6)
        
        gcn_results = results['GCN']
        tri_results = results['TriHetGCN']
        
        metrics = [
            ("AUC", gcn_results['test_auc']*100, tri_results['test_auc']*100),
            ("AP", gcn_results['test_ap']*100, tri_results['test_ap']*100),
            ("Precision", gcn_results['test_precision'], tri_results['test_precision']),
            ("Recall", gcn_results['test_recall'], tri_results['test_recall']),
            ("Accuracy", gcn_results['test_accuracy'], tri_results['test_accuracy']),
            ("F1-Score", gcn_results['test_f1'], tri_results['test_f1'])
        ]
        
        columns = [col1, col2, col3, col4, col5, col6]
        
        for (metric_name, gcn_val, tri_val), col in zip(metrics, columns):
            with col:
                st.markdown(f"""
                <div style="background-color: white; border: 2px solid #1f77b4; border-radius: 8px; padding: 1rem; margin: 0.5rem 0;">
                    <p style="color: black; font-weight: bold; margin: 0; font-size: 0.9rem;">GCN {metric_name}</p>
                    <p style="color: black; font-weight: bold; font-size: 1.5rem; margin: 0;">{gcn_val:.2f}%</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown(f"""
                <div style="background-color: white; border: 2px solid #ff7f0e; border-radius: 8px; padding: 1rem; margin: 0.5rem 0;">
                    <p style="color: black; font-weight: bold; margin: 0; font-size: 0.9rem;">TriHetGCN {metric_name}</p>
                    <p style="color: black; font-weight: bold; font-size: 1.5rem; margin: 0;">{tri_val:.2f}%</p>
                </div>
                """, unsafe_allow_html=True)
        
        st.markdown("### 📈 Performance Comparison")
        comparison_chart = create_comparison_chart(results)
        st.plotly_chart(comparison_chart, use_container_width=True)
        
        st.markdown("### 📉 Training Loss Curves")
        loss_chart = create_loss_curve(results)
        st.plotly_chart(loss_chart, use_container_width=True)
        
        st.markdown("### 📋 Detailed Results")
        results_df = pd.DataFrame([
            {
                'Model': '🔵 GCN',
                'AUC (%)': f"{gcn_results['test_auc']*100:.2f}%",
                'AP (%)': f"{gcn_results['test_ap']*100:.2f}%",
                'Precision (%)': f"{gcn_results['test_precision']:.2f}%",
                'Recall (%)': f"{gcn_results['test_recall']:.2f}%",
                'Accuracy (%)': f"{gcn_results['test_accuracy']:.2f}%",
                'F1-Score (%)': f"{gcn_results['test_f1']:.2f}%"
            },
            {
                'Model': '🟢 TriHetGCN', 
                'AUC (%)': f"{tri_results['test_auc']*100:.2f}%",
                'AP (%)': f"{tri_results['test_ap']*100:.2f}%",
                'Precision (%)': f"{tri_results['test_precision']:.2f}%",
                'Recall (%)': f"{tri_results['test_recall']:.2f}%",
                'Accuracy (%)': f"{tri_results['test_accuracy']:.2f}%",
                'F1-Score (%)': f"{tri_results['test_f1']:.2f}%"
            }
        ])
        
        st.dataframe(results_df, use_container_width=True, hide_index=True)
        
        st.markdown("### 🏆 Winner Analysis")
        
        gcn_wins = 0
        tri_wins = 0
        metrics_list = ['test_auc', 'test_ap', 'test_precision', 'test_recall', 'test_accuracy', 'test_f1']
        metric_names = ['AUC', 'AP', 'Precision', 'Recall', 'Accuracy', 'F1-Score']
        
        winner_data = []
        for metric, name in zip(metrics_list, metric_names):
            gcn_val = gcn_results[metric] if metric in ['test_precision', 'test_recall', 'test_accuracy', 'test_f1'] else gcn_results[metric] * 100
            tri_val = tri_results[metric] if metric in ['test_precision', 'test_recall', 'test_accuracy', 'test_f1'] else tri_results[metric] * 100
            
            if tri_val > gcn_val:
                winner = "🟢 TriHetGCN"
                winner_emoji = "🎯"
                tri_wins += 1
                improvement = tri_val - gcn_val
            elif gcn_val > tri_val:
                winner = "🔵 GCN"
                winner_emoji = "🎯"
                gcn_wins += 1
                improvement = gcn_val - tri_val
            else:
                winner = "🤝 Tie"
                winner_emoji = "⚖️"
                improvement = 0
            
            winner_data.append({
                'Metric': f"{winner_emoji} {name}",
                'GCN': f"{gcn_val:.2f}%",
                'TriHetGCN': f"{tri_val:.2f}%",
                'Winner': winner,
                'Improvement': f"+{improvement:.2f}%" if improvement > 0 else "0.00%"
            })
        
        winner_df = pd.DataFrame(winner_data)
        st.dataframe(winner_df, use_container_width=True, hide_index=True)
        
        if tri_wins > gcn_wins:
            st.success(f"🏆 **Overall Winner: TriHetGCN** (wins in {tri_wins}/{len(metrics_list)} metrics)")
        elif gcn_wins > tri_wins:
            st.success(f"🏆 **Overall Winner: GCN** (wins in {gcn_wins}/{len(metrics_list)} metrics)")
        else:
            st.info("🤝 **It's a tie!** Both models perform equally well")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    else:
        st.info("👈 Click 'Start Training' in the sidebar to begin the experiment")
        
        st.markdown("## ℹ️ Project Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            ### 🎯 Features
            - Dataset loading from repository
            - Real-time training progress tracking
            - Interactive visualizations
            - Comprehensive metrics comparison
            - Model performance analysis
            - Streamlit Cloud optimized
            - Memory-efficient training
            """)
        
        with col2:
            st.markdown("""
            ### 📊 Evaluation Metrics  
            - **AUC**: Area Under ROC Curve (0-100%)
            - **AP**: Average Precision (0-100%)
            - **Precision**: Positive prediction accuracy (0-100%)
            - **Recall**: True positive detection rate (0-100%)
            - **Accuracy**: Overall prediction accuracy (0-100%)
            - **F1-Score**: Harmonic mean (0-100%)
            """)
        
        st.markdown("### 📝 How to Use")
        st.markdown("""
        1. **With Your Own Data**: Place `ml1m_train_d.csv` and `ml1m_test_d.csv` in the `data` folder of your repository
        2. **Without Data**: The app will automatically create sample data for demonstration
        3. Click **"Start Training"** in the sidebar to begin the experiment
        4. View comprehensive results including charts, metrics, and winner analysis
        
        **Note**: Training has been optimized for Streamlit Cloud with reduced epochs (30) and anchors (5) for memory efficiency.
        """)

if __name__ == "__main__":
    main()
