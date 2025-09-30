import streamlit as st
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import time
from datetime import datetime

# Set page config
st.set_page_config(
    page_title="GNN vs TriHetGCN Comparison",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    
    .success-card {
        background-color: #d4edda;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #28a745;
    }
    
    .info-card {
        background-color: #d1ecf1;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #17a2b8;
    }
</style>
""", unsafe_allow_html=True)

def load_models_and_run():
    """Load models and run experiments"""
    try:
        # Import your modules
        from models.gnn import GCNEncoder, LinkPredictor
        from models.trihetgcn import TriHetGCN, run_experiment
        from data.load_dataset_excel import load_ml1m_data_excel
        from utils.utils import save_model
        
        return True
    except ImportError as e:
        st.error(f"Error importing modules: {e}")
        return False

def create_comparison_chart(results):
    """Create interactive comparison charts"""
    # Prepare data
    models = list(results.keys())
    auc_scores = [results[model]['test_auc'] * 100 for model in models]
    ap_scores = [results[model]['test_ap'] * 100 for model in models]
    
    # Create subplots
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('AUC Scores (%)', 'AP Scores (%)'),
        specs=[[{"type": "bar"}, {"type": "bar"}]]
    )
    
    # AUC chart
    fig.add_trace(
        go.Bar(x=models, y=auc_scores, name='AUC', 
               marker_color='#1f77b4', text=[f'{score:.2f}%' for score in auc_scores],
               textposition='outside'),
        row=1, col=1
    )
    
    # AP chart
    fig.add_trace(
        go.Bar(x=models, y=ap_scores, name='AP',
               marker_color='#ff7f0e', text=[f'{score:.2f}%' for score in ap_scores],
               textposition='outside'),
        row=1, col=2
    )
    
    fig.update_layout(
        title_text="Model Performance Comparison",
        title_x=0.5,
        height=500,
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
    """Run the actual training experiment"""
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        # Setup
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        SEED = 42
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        
        status_text.text("🔧 Setting up experiment...")
        progress_bar.progress(10)
        
        # Load data
        status_text.text("📂 Loading Excel datasets...")
        from data.load_dataset_excel import load_ml1m_data_excel
        
        try:
            train_data, val_data, test_data = load_ml1m_data_excel('data/ml1m_train_d.xlsx', 'data/ml1m_test_d.xlsx')
            progress_bar.progress(30)
            
            train_data = train_data.to(device)
            val_data = val_data.to(device) 
            test_data = test_data.to(device)
            
        except FileNotFoundError:
            st.error("❌ Excel files 'ml1m_train_d.xlsx' and 'ml1m_test_d.xlsx' not found in data/ directory!")
            st.info("Please upload the required Excel files or run create_sample_data.py")
            return None
        
        # Model setup
        status_text.text("🧠 Initializing models...")
        from models.gnn import GCNEncoder, LinkPredictor
        from models.trihetgcn import TriHetGCN, run_experiment
        
        in_channels = train_data.x.shape[1]
        HIDDEN_CHANNELS = 64
        OUT_CHANNELS = 32
        NUM_EPOCHS = 50  # Reduced for demo
        
        params = {
            "GCN": {"lr": 0.005, "weight_decay": 5e-4},
            "TriHetGCN": {"lr": 0.001, "weight_decay": 1e-4, "num_anchors": 10},
        }
        
        progress_bar.progress(40)
        
        # Initialize models
        gcn_encoder = GCNEncoder(in_channels, HIDDEN_CHANNELS, OUT_CHANNELS).to(device)
        trihetgcn_encoder = TriHetGCN(in_channels, HIDDEN_CHANNELS, OUT_CHANNELS, 
                                      num_anchors=10).to(device)
        
        models_to_run = {
            "GCN": (gcn_encoder, params["GCN"]),
            "TriHetGCN": (trihetgcn_encoder, params["TriHetGCN"])
        }
        
        final_results = {}
        
        # Train models
        for i, (model_name, (encoder, model_params)) in enumerate(models_to_run.items()):
            status_text.text(f"🎯 Training {model_name} model...")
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
        return None

def main():
    # Header
    st.markdown('<h1 class="main-header">🧠 GNN vs TriHetGCN Comparison Dashboard</h1>', 
                unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.header("🎮 Control Panel")
    
    # File upload section
    st.sidebar.subheader("📁 Dataset Files")
    train_file = st.sidebar.file_uploader("Upload training Excel file", type=['xlsx'], key="train")
    test_file = st.sidebar.file_uploader("Upload test Excel file", type=['xlsx'], key="test")
    
    if train_file and test_file:
        # Create data directory if it doesn't exist
        os.makedirs('data', exist_ok=True)
        
        # Save uploaded files
        with open("data/ml1m_train_d.xlsx", "wb") as f:
            f.write(train_file.read())
        with open("data/ml1m_test_d.xlsx", "wb") as f:
            f.write(test_file.read())
        
        st.sidebar.success("✅ Files uploaded successfully!")
    
    # Main content
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        if st.button("🚀 Start Model Training", type="primary", use_container_width=True):
            if not (os.path.exists("data/ml1m_train_d.xlsx") and os.path.exists("data/ml1m_test_d.xlsx")):
                st.error("❌ Please upload the required Excel files first or run create_sample_data.py!")
                return
                
            st.markdown("---")
            
            # Run experiment
            with st.spinner("Training models... This may take a few minutes."):
                results = run_training_experiment()
            
            if results:
                st.success("🎉 Training completed successfully!")
                
                # Display results
                st.markdown("## 📊 Results Summary")
                
                # Metrics cards
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.markdown("### 🎯 GCN Results")
                    st.metric("AUC", f"{results['GCN']['test_auc']*100:.2f}%")
                    st.metric("AP", f"{results['GCN']['test_ap']*100:.2f}%")
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with col2:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.markdown("### 🚀 TriHetGCN Results")
                    st.metric("AUC", f"{results['TriHetGCN']['test_auc']*100:.2f}%")
                    st.metric("AP", f"{results['TriHetGCN']['test_ap']*100:.2f}%")
                    st.markdown('</div>', unsafe_allow_html=True)
                
                # Performance comparison
                st.markdown("## 📈 Performance Analysis")
                
                gcn_auc = results['GCN']['test_auc'] * 100
                tri_auc = results['TriHetGCN']['test_auc'] * 100
                gcn_ap = results['GCN']['test_ap'] * 100
                tri_ap = results['TriHetGCN']['test_ap'] * 100
                
                if tri_auc > gcn_auc:
                    improvement = tri_auc - gcn_auc
                    st.markdown(f'<div class="success-card">🏆 TriHetGCN outperforms GCN by <strong>{improvement:.2f}%</strong> in AUC</div>', 
                              unsafe_allow_html=True)
                else:
                    improvement = gcn_auc - tri_auc
                    st.markdown(f'<div class="success-card">🏆 GCN outperforms TriHetGCN by <strong>{improvement:.2f}%</strong> in AUC</div>', 
                              unsafe_allow_html=True)
                
                # Charts
                st.markdown("## 📊 Visual Comparison")
                
                # Bar charts
                fig_comparison = create_comparison_chart(results)
                st.plotly_chart(fig_comparison, use_container_width=True)
                
                # Loss curves
                fig_loss = create_loss_curve(results)
                st.plotly_chart(fig_loss, use_container_width=True)
                
                # Results table
                st.markdown("## 📋 Detailed Results Table")
                
                results_df = pd.DataFrame({
                    'Model': ['GCN', 'TriHetGCN'],
                    'AUC (%)': [f"{results['GCN']['test_auc']*100:.2f}", 
                               f"{results['TriHetGCN']['test_auc']*100:.2f}"],
                    'AP (%)': [f"{results['GCN']['test_ap']*100:.2f}", 
                              f"{results['TriHetGCN']['test_ap']*100:.2f}"]
                })
                
                st.dataframe(results_df, use_container_width=True)
                
                # Download results
                csv = results_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results as CSV",
                    data=csv,
                    file_name=f"model_comparison_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime='text/csv'
                )
    
    # Info section
    st.markdown("---")
    st.markdown("## ℹ️ About This Application")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🎯 What it does:
        - Loads Excel datasets (ml1m format)
        - Trains GCN and TriHetGCN models
        - Compares performance metrics
        - Visualizes results with interactive charts
        """)
    
    with col2:
        st.markdown("""
        ### 📊 Metrics Explained:
        - **AUC**: Area Under ROC Curve (higher is better)
        - **AP**: Average Precision (higher is better)
        - Both metrics range from 0-100%
        """)

if __name__ == "__main__":
    main()
