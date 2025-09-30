import pandas as pd
import numpy as np
import os

def create_sample_ml1m_data():
    """
    Creates sample MovieLens 1M-style data in Excel format for testing
    """
    print("📊 Generating sample ML1M dataset...")
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Parameters for sample data
    num_users = 500  # Reduced for demo
    num_items = 300  # Reduced for demo
    sparsity = 0.05  # 5% of entries will have ratings
    
    print(f"   👥 Users: {num_users}")
    print(f"   🎬 Items: {num_items}")
    print(f"   📈 Sparsity: {sparsity*100}%")
    
    # Create training data (80% of total ratings)
    train_matrix = np.zeros((num_users, num_items))
    
    # Generate random ratings (1-5 scale, but we'll use binary for link prediction)
    num_train_ratings = int(num_users * num_items * sparsity * 0.8)
    
    for _ in range(num_train_ratings):
        user = np.random.randint(0, num_users)
        item = np.random.randint(0, num_items)
        rating = np.random.randint(1, 6)  # 1-5 ratings
        train_matrix[user, item] = rating
    
    # Create test data (20% of total ratings)
    test_matrix = np.zeros((num_users, num_items))
    num_test_ratings = int(num_users * num_items * sparsity * 0.2)
    
    for _ in range(num_test_ratings):
        user = np.random.randint(0, num_users)
        item = np.random.randint(0, num_items)
        # Make sure we don't overlap with training data
        if train_matrix[user, item] == 0:
            rating = np.random.randint(1, 6)
            test_matrix[user, item] = rating
    
    # Convert to DataFrames
    train_df = pd.DataFrame(train_matrix)
    test_df = pd.DataFrame(test_matrix)
    
    # Create data directory if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    # Save as Excel files
    train_df.to_excel('data/ml1m_train_d.xlsx', index=False, header=False)
    test_df.to_excel('data/ml1m_test_d.xlsx', index=False, header=False)
    
    print("   ✅ Training data saved to 'data/ml1m_train_d.xlsx'")
    print("   ✅ Test data saved to 'data/ml1m_test_d.xlsx'")
    
    # Print statistics
    train_nonzero = np.count_nonzero(train_matrix)
    test_nonzero = np.count_nonzero(test_matrix)
    
    print(f"\n📊 Dataset Statistics:")
    print(f"   🎯 Training ratings: {train_nonzero}")
    print(f"   🎯 Test ratings: {test_nonzero}")
    print(f"   📈 Training sparsity: {(train_nonzero / (num_users * num_items)) * 100:.2f}%")
    print(f"   📈 Test sparsity: {(test_nonzero / (num_users * num_items)) * 100:.2f}%")

if __name__ == "__main__":
    create_sample_ml1m_data()
