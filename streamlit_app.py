import streamlit as st
import pandas as pd
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import sys
import time

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Set page config
st.set_page_config(
    page_title="GNN vs TriHetGCN Comparison", 
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced CSS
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
    
    .training-results * {
        color: #000000 !important;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models_and_imports():
    """Load models and imports (cached)"""
    try:
        from models.gnn import GCNEncoder, LinkPredictor
        from models.trihetgcn import TriHetGCN, run_experiment
        from data.load_dataset_excel import load_ml1m_data_excel_actual, find_excel_files
        from utils.utils import save_model
        return True, {
            'GCNEncoder': GCNEncoder,
            'LinkPredictor': LinkPredictor,
            'TriHetGCN': TriHetGCN,
            'run_experiment': run_experiment,
            'load_ml1m_data_excel_actual': load_ml1m_data_excel_actual,
            'find_excel_files': find_excel_files,
            'save_model': save_model
        }
    except ImportError as e:
        return False, str(e)

def check_dataset_files():
    """Check if dataset files exist"""
    success, imports = load_models_and_imports()
    if not success:
        return False, None, None, None
    
    find_excel_files = imports['find_excel_files']
    return find_excel_files()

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
    
    colors = ['#1f77b4', '#ff7f0e']
    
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
    """Run the actual training experiment"""
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        # Load imports
        success, imports = load_models_and_imports()
        if not success:
            st.error(f"❌ Error loading modules: {imports}")
            return None
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        SEED = 42
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        
        status_text.text("🔧 Setting up experiment...")
        progress_bar.progress(10)
        
        # Load data
        status_text.text("📂 Loading dataset...")
        load_ml1m_data_excel_actual = imports['load_ml1m_data_excel_actual']
        
        try:
            train_data, val_data, test_data = load_ml1m_data_excel_actual()
            progress_bar.progress(30)
            
            train_data = train_data.to(device)
            val_data = val_data.to(device) 
            test_data = test_data.to(device)
            
            st.success("✅ Successfully loaded dataset!")
            
        except Exception as e:
            st.error(f"❌ Error loading dataset: {str(e)}")
            return None
        
        # Initialize models
        status_text.text("🧠 Initializing models...")
        GCNEncoder = imports['GCNEncoder']
        LinkPredictor = imports['LinkPredictor']
        TriHetGCN = imports['TriHetGCN']
        run_experiment = imports['run_experiment']
        
        in_channels = train_data.x.shape[1]
        HIDDEN_CHANNELS = 64
        OUT_CHANNELS = 32
        NUM_EPOCHS = 50
        
        params = {
            "GCN": {"lr": 0.005, "weight_decay": 5e-4},
            "TriHetGCN": {"lr": 0.001, "weight_decay": 1e-4, "num_anchors": 10},
        }
        
        progress_bar.progress(40)
        
        gcn_encoder = GCNEncoder(in_channels, HIDDEN_CHANNELS, OUT_CHANNELS).to(device)
        trihetgcn_encoder = TriHetGCN(in_channels, HIDDEN_CHANNELS, OUT_CHANNELS, num_anchors=10).to(device)
        
        models_to_run = {
            "GCN": (gcn_encoder, params["GCN"]),
            "TriHetGCN": (trihetgcn_encoder, params["TriHetGCN"])
        }
        
        final_results = {}
        
        # Train models
        for i, (model_name, (encoder, model_params)) in enumerate(models_to_run.items()):
            status_text.text(f"🎯 Training {model_name}... (This may take several minutes)")
            progress_bar.progress(50 + i * 25)
            
            link_predictor = LinkPredictor(OUT_CHANNELS, HIDDEN_CHANNELS, 1).to(device)
            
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
        
        status_text.text("✅ Training completed!")
        progress_bar.progress(100)
        time.sleep(1)
        status_text.empty()
        progress_bar.empty()
        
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
        <p>Interactive comparison of Graph Neural Networks for Link Prediction</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.sidebar.title("🎛️ Controls")
    
    # Check for dataset
    files_exist, train_file, test_file, found_path = check_dataset_files()
    
    if files_exist:
        st.sidebar.success("✅ Dataset Files Found")
        st.sidebar.markdown(f"**Location:** {found_path}")
    else:
        st.sidebar.info("ℹ️ No dataset found - will use sample data")
    
    # Load models check
    success, imports = load_models_and_imports()
    if not success:
        st.error(f"❌ Error loading required modules: {imports}")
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
    
    # Display results
    if hasattr(st.session_state, 'training_results') and st.session_state.training_results:
        results = st.session_state.training_results
        
        st.markdown("---")
        st.markdown('<div class="training-results">', unsafe_allow_html=True)
        st.markdown("## 📊 Training Results")
        
        # Metrics display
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
        
        # Charts
        st.markdown("### 📈 Performance Comparison")
        comparison_chart = create_comparison_chart(results)
        st.plotly_chart(comparison_chart, use_container_width=True)
        
        st.markdown("### 📉 Training Loss Curves")
        loss_chart = create_loss_curve(results)
        st.plotly_chart(loss_chart, use_container_width=True)
        
        # Detailed results table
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
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    else:
        st.info("👈 Click 'Start Training' in the sidebar to begin the experiment")
        
        st.markdown("## ℹ️ Project Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            ### 🎯 Features
            - Automatic dataset detection
            - Sample data generation if needed
            - Real-time training progress
            - Interactive visualizations
            - Comprehensive metrics comparison
            - Cloud deployment ready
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

if __name__ == "__main__":
    main()