#!/usr/bin/env python3
"""
Universal Run Script for GNN vs TriHetGCN Comparison
This script provides easy access to all project functionalities
"""

import os
import sys
import subprocess
import argparse

def print_banner():
    banner = """
    ╔═══════════════════════════════════════════════════════╗
    ║          🧠 GNN vs TriHetGCN Comparison Tool          ║
    ║                                                       ║
    ║  Compare Graph Neural Network models on link         ║
    ║  prediction tasks with interactive visualizations    ║
    ╚═══════════════════════════════════════════════════════╝
    """
    print(banner)

def check_files():
    """Check if required files exist"""
    required_files = [
        'models/gnn.py', 'models/trihetgcn.py', 'utils/utils.py', 
        'data/structural_features.py', 'data/load_dataset_excel.py', 
        'main_experiment.py', 'streamlit_app.py'
    ]
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        print(f"❌ Missing required files: {', '.join(missing_files)}")
        return False
    
    return True

def check_data_files():
    """Check if data files exist"""
    data_files = ['data/ml1m_train_d.xlsx', 'data/ml1m_test_d.xlsx']
    
    for file in data_files:
        if not os.path.exists(file):
            return False
    
    return True

def generate_sample_data():
    """Generate sample data"""
    print("📊 Generating sample data...")
    try:
        subprocess.run([sys.executable, 'create_sample_data.py'], check=True)
        print("✅ Sample data generated successfully!")
        return True
    except subprocess.CalledProcessError:
        print("❌ Failed to generate sample data")
        return False

def run_terminal_version():
    """Run the terminal-based training"""
    print("🚀 Starting terminal-based training...")
    try:
        subprocess.run([sys.executable, 'main_experiment.py'], check=True)
    except subprocess.CalledProcessError:
        print("❌ Training failed")
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user")

def run_streamlit_app():
    """Run the Streamlit dashboard"""
    print("🌐 Starting Streamlit dashboard...")
    print("   📱 The app will open in your default web browser")
    print("   🔗 Usually available at: http://localhost:8501")
    print("   ⚠️  Press Ctrl+C to stop the server")
    
    try:
        subprocess.run(['streamlit', 'run', 'streamlit_app.py'], check=True)
    except subprocess.CalledProcessError:
        print("❌ Failed to start Streamlit app")
        print("💡 Make sure Streamlit is installed: pip install streamlit")
    except KeyboardInterrupt:
        print("\n⚠️ Streamlit server stopped")

def interactive_menu():
    """Show interactive menu"""
    while True:
        print("\n" + "="*50)
        print("🎮 What would you like to do?")
        print("="*50)
        print("1. 📊 Generate sample data")
        print("2. 🖥️  Run terminal training")
        print("3. 🌐 Launch Streamlit dashboard")
        print("4. ℹ️  Show project info")
        print("5. 🚪 Exit")
        print("="*50)
        
        try:
            choice = input("\nEnter your choice (1-5): ").strip()
            
            if choice == '1':
                generate_sample_data()
            elif choice == '2':
                if not check_data_files():
                    print("⚠️ Data files not found. Generate sample data first (option 1)")
                    continue
                run_terminal_version()
            elif choice == '3':
                run_streamlit_app()
            elif choice == '4':
                show_project_info()
            elif choice == '5':
                print("👋 Goodbye!")
                break
            else:
                print("❌ Invalid choice. Please enter 1-5")
                
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break

def show_project_info():
    """Show project information"""
    info = """
    ℹ️ Project Information:
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    📋 Description:
       This project compares GCN and TriHetGCN models for link prediction
       on MovieLens 1M dataset with comprehensive evaluation metrics.
    
    🎯 Features:
       • Excel data loading (ml1m_train_d.xlsx, ml1m_test_d.xlsx)
       • Progress tracking with loading bars
       • Terminal results with formatted tables
       • Interactive Streamlit dashboard
       • Performance comparison with percentages
       • Visual analytics (loss curves, bar charts)
    
    📊 Metrics:
       • AUC (Area Under ROC Curve): 0-100%
       • AP (Average Precision): 0-100%
       • Training loss visualization
    
    📁 Data Requirements:
       • data/ml1m_train_d.xlsx: Training rating matrix
       • data/ml1m_test_d.xlsx: Test rating matrix
       • Or generate sample data with option 1
    
    🛠️ Models:
       • GCN: Standard Graph Convolutional Network
       • TriHetGCN: Enhanced Heterogeneous GCN with structural features
    
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    """
    print(info)

def main():
    """Main function"""
    print_banner()
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='GNN vs TriHetGCN Comparison Tool')
    parser.add_argument('--mode', choices=['terminal', 'streamlit', 'data', 'interactive'], 
                       default='interactive',
                       help='Run mode (default: interactive)')
    
    args = parser.parse_args()
    
    # Check if required files exist
    if not check_files():
        print("\n💡 Please ensure all project files are in the current directory")
        return
    
    print("✅ All required files found!")
    
    # Execute based on mode
    if args.mode == 'data':
        generate_sample_data()
    elif args.mode == 'terminal':
        if not check_data_files():
            print("⚠️ Data files not found. Generating sample data...")
            if generate_sample_data():
                run_terminal_version()
        else:
            run_terminal_version()
    elif args.mode == 'streamlit':
        run_streamlit_app()
    else:
        interactive_menu()

if __name__ == "__main__":
    main()
