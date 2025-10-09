#!/usr/bin/env python3

"""
Universal Run Script for GNN vs TriHetGCN Comparison (Windows)
This script provides easy access to all project functionalities
"""

import os
import sys
import subprocess
import argparse

def print_banner():
    banner = """
╔═══════════════════════════════════════════════════════╗
║               🧠 GNN vs TriHetGCN Comparison Tool      ║
║                       (WINDOWS)                       ║
║    Compare Graph Neural Networks on your real data    ║
╚═══════════════════════════════════════════════════════╝
"""
    print(banner)

def get_possible_data_paths():
    """Get list of possible data paths to check (Windows)"""
    possible_paths = [
        # Windows path - YOUR ACTUAL PATH
        r'C:\Users\KIIT\Documents\Research_Machine_Learning\Paper_Under_N_Sangita_Mam\trihetgcn_comparison\data',
        # Alternative Windows paths
        r'C:\Users\KIIT\trihetgcn_comparison\data',
        r'C:\Users\KIIT\Documents\trihetgcn_comparison\data',
        # Current directory relative paths
        './data',
        '../data',
        # Generic user paths
        os.path.join(os.path.expanduser('~'), 'Documents', 'Research_Machine_Learning', 
                     'Paper_Under_N_Sangita_Mam', 'trihetgcn_comparison', 'data'),
    ]
    return possible_paths

def find_excel_files():
    """Find Excel files in possible locations"""
    possible_paths = get_possible_data_paths()
    
    for base_path in possible_paths:
        train_file = os.path.join(base_path, 'ml1m_train_d.xls')
        test_file = os.path.join(base_path, 'ml1m_test_d.xls')
        
        if os.path.exists(train_file) and os.path.exists(test_file):
            return True, train_file, test_file, base_path
    
    return False, None, None, None

def check_actual_dataset_files():
    """Check if actual dataset files exist at any Windows path"""
    files_exist, train_file, test_file, found_path = find_excel_files()
    
    print(f"📂 Searching for dataset files in multiple locations...")
    
    if files_exist:
        print(f"  ✅ Files found at: {found_path}")
        print(f"  📄 ml1m_train_d.xls: ✅ Found")
        print(f"  📄 ml1m_test_d.xls: ✅ Found")
        print("  🎉 Dataset files located successfully!")
        return True
    else:
        print("  ❌ Files not found in any standard location")
        print("  📍 Searched paths:")
        for path in get_possible_data_paths():
            exists = "✅" if os.path.exists(path) else "❌"
            print(f"    {exists} {path}")
        print("  💡 Will create sample data for testing if training is started")
        return False

def create_directory_structure():
    """Create necessary directories"""
    directories = ['data', 'models', 'utils', 'results']
    for dir_name in directories:
        os.makedirs(dir_name, exist_ok=True)
    
    # Also create the primary data directory
    primary_path = get_possible_data_paths()[0]
    os.makedirs(primary_path, exist_ok=True)
    print(f"✅ Directory structure created (including {primary_path})")

def run_terminal_version():
    """Run the terminal-based training"""
    files_exist = check_actual_dataset_files()
    
    if files_exist:
        print("🚀 Starting terminal-based training on ACTUAL dataset...")
        print("📊 Using your actual .xls files")
    else:
        print("🚀 Starting terminal-based training with SAMPLE dataset...")
        print("📊 Will create sample data for testing (actual files not found)")
        print("⚠️ To use your actual data, place .xls files in one of the searched paths")
    
    try:
        subprocess.run([sys.executable, 'main_experiment.py'], check=True)
    except subprocess.CalledProcessError:
        print("❌ Training failed")
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user")

def run_streamlit_app():
    """Run the Streamlit dashboard"""
    print("🌐 Starting Streamlit dashboard...")
    print("  📱 The app will open in your default web browser")
    print("  🔗 Usually available at: http://localhost:8501")
    print("  ⚠️ Press Ctrl+C to stop the server")
    
    try:
        subprocess.run(['streamlit', 'run', 'streamlit_app.py'], check=True)
    except subprocess.CalledProcessError:
        print("❌ Failed to start Streamlit app")
        print("💡 Make sure Streamlit is installed: pip install streamlit")
    except KeyboardInterrupt:
        print("\n⚠️ Streamlit server stopped")

def show_file_locations():
    """Show information about file locations"""
    print("📁 Dataset File Locations (Windows):")
    print("=" * 50)
    
    possible_paths = get_possible_data_paths()
    
    print(f"🎯 Searching for Excel files in these locations:")
    
    files_found = False
    for i, path in enumerate(possible_paths, 1):
        train_file = os.path.join(path, 'ml1m_train_d.xls')
        test_file = os.path.join(path, 'ml1m_test_d.xls')
        
        path_exists = os.path.exists(path)
        train_exists = os.path.exists(train_file)
        test_exists = os.path.exists(test_file)
        
        if train_exists and test_exists:
            status = "✅ FOUND - Ready for training!"
            files_found = True
        elif path_exists:
            status = "📁 Directory exists, but Excel files missing"
        else:
            status = "❌ Directory doesn't exist"
        
        print(f"\n{i}. {path}")
        print(f"   Status: {status}")
        if path_exists:
            print(f"   Train file: {'✅' if train_exists else '❌'} ml1m_train_d.xls")
            print(f"   Test file: {'✅' if test_exists else '❌'} ml1m_test_d.xls")
    
    print(f"\n📋 Summary:")
    if files_found:
        print("✅ Dataset files found! Ready for training with actual data.")
    else:
        print("❌ No dataset files found in standard locations.")
        print("💡 Training will use sample data for testing.")
        
        print(f"\n🛠️ To use your actual data:")
        primary_path = possible_paths[0]
        print(f"1. Create directory (if needed):")
        print(f'   mkdir "{primary_path}"')
        print(f"2. Copy your files:")
        print(f'   copy "your\\path\\ml1m_train_d.xls" "{primary_path}\\"')
        print(f'   copy "your\\path\\ml1m_test_d.xls" "{primary_path}\\"')
        print(f"3. Files should be User×Item rating matrices")

def interactive_menu():
    """Show interactive menu"""
    while True:
        print("\n" + "="*60)
        print("🎮 GNN vs TriHetGCN Comparison - Windows Menu")
        print("="*60)
        print("1. 🖥️  Run terminal training (will use available data)")
        print("2. 🌐 Launch Streamlit dashboard")
        print("3. 📁 Show file locations and status")
        print("4. ℹ️  Show project information")
        print("5. 🚪 Exit")
        print("="*60)
        
        try:
            choice = input("\nEnter your choice (1-5): ").strip()
            
            if choice == '1':
                print("\n🚀 Starting Training...")
                run_terminal_version()
                
            elif choice == '2':
                print("\n🌐 Launching Dashboard...")
                run_streamlit_app()
                
            elif choice == '3':
                print("\n📁 File Status...")
                show_file_locations()
                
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
ℹ️  Project Information (Windows Version):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📋 Description:
This project compares GCN and TriHetGCN models for link prediction.
It automatically searches for your actual dataset or creates sample data.

🎯 Key Features:
- SMART dataset detection - searches multiple Windows paths
- Automatic sample data creation if actual files not found
- Excel (.xls) format support with xlrd engine
- Windows optimized with non-interactive matplotlib backend
- Comprehensive metrics: AUC, AP, Precision, Recall, Accuracy, F1
- Progress tracking with visual progress bars
- Interactive Streamlit dashboard with real-time charts
- Terminal results with formatted tables

📊 Evaluation Metrics (all displayed as percentages):
- AUC (Area Under ROC Curve): 0-100%
- AP (Average Precision): 0-100%
- Precision: Positive prediction accuracy (0-100%)
- Recall: True positive detection rate (0-100%)
- Accuracy: Overall prediction accuracy (0-100%)
- F1-Score: Harmonic mean of precision and recall (0-100%)

📁 Data Handling:
- SMART SEARCH: Checks multiple common Windows paths
- AUTO-FALLBACK: Creates sample data if actual files not found
- Format: User-Item rating matrices (Users=rows, Items=columns)

🛠️  Models:
- GCN: Standard Graph Convolutional Network
- TriHetGCN: Enhanced Heterogeneous GCN with:
  - Structural features (anchor features, common neighbors)
  - Multi-head attention mechanism
  - Type-specific transformations for users/items

📂 Searched Paths (in order):"""

    for i, path in enumerate(get_possible_data_paths(), 1):
        info += f"\n{i}. {path}"
    
    info += f"""

🚀 Quick Start (Windows):
1. Install requirements: pip install -r requirements.txt
2. Run: python run_project.py
3. Choose option 1 to start training
4. System will find your data or create sample data automatically

📋 Windows Commands:
- python main_experiment.py       # Direct training
- python run_project.py          # Interactive menu
- streamlit run streamlit_app.py  # Launch dashboard

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
    print(info)

def main():
    """Main function"""
    print_banner()
    create_directory_structure()
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='GNN vs TriHetGCN Comparison Tool (Windows)')
    parser.add_argument('--mode', choices=['terminal', 'streamlit', 'interactive', 'info'],
                       default='interactive',
                       help='Run mode (default: interactive)')
    parser.add_argument('--check-files', action='store_true',
                       help='Check file locations and exit')
    
    args = parser.parse_args()
    
    # Handle command line options
    if args.check_files:
        show_file_locations()
        return
    
    # Execute based on mode
    if args.mode == 'terminal':
        run_terminal_version()
    elif args.mode == 'streamlit':
        run_streamlit_app()
    elif args.mode == 'info':
        show_project_info()
    else:
        interactive_menu()

if __name__ == "__main__":
    main()