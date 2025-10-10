import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, accuracy_score, f1_score
from tqdm import tqdm
import gc

class TriHetGCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_anchors=5):
        super(TriHetGCN, self).__init__()
        self.num_anchors = num_anchors
        
        # Graph convolution layers
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        
        # Anchor-based attention
        self.anchor_embeddings = nn.Parameter(torch.randn(num_anchors, out_channels))
        self.attention = nn.Linear(out_channels, num_anchors)
        
        # Batch normalization for stability
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, x, edge_index):
        try:
            # First convolution
            x = self.conv1(x, edge_index)
            x = self.bn1(x)
            x = F.relu(x)
            x = self.dropout(x)
            
            # Second convolution
            x = self.conv2(x, edge_index)
            x = self.bn2(x)
            
            # Anchor-based attention mechanism
            attention_scores = self.attention(x)
            attention_weights = F.softmax(attention_scores, dim=1)
            
            # Weighted combination with anchors
            anchor_contribution = torch.mm(attention_weights, self.anchor_embeddings)
            x = x + 0.1 * anchor_contribution  # Small weight for anchor contribution
            
            return x
            
        except RuntimeError as e:
            print(f"❌ Runtime error in TriHetGCN forward pass: {e}")
            if "out of memory" in str(e):
                print("💡 Clearing CUDA cache...")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
            raise e

def train_one_epoch(model, predictor, data, optimizer, device):
    """Train for one epoch with error handling - FIXED VERSION"""
    try:
        model.train()
        predictor.train()
        optimizer.zero_grad()
        
        # Forward pass
        z = model(data.x, data.edge_index)
        
        # FIXED: Handle both split_labels=True and split_labels=False cases
        if hasattr(data, 'pos_edge_label_index') and hasattr(data, 'neg_edge_label_index'):
            # Case 1: split_labels=True (separate positive and negative edges)
            pos_edge_index = data.pos_edge_label_index
            neg_edge_index = data.neg_edge_label_index
            
            pos_pred = predictor(z[pos_edge_index[0]], z[pos_edge_index[1]])
            neg_pred = predictor(z[neg_edge_index[0]], z[neg_edge_index[1]])
            
        elif hasattr(data, 'edge_label_index') and hasattr(data, 'edge_label'):
            # Case 2: split_labels=False (combined edges with labels)
            edge_index = data.edge_label_index
            edge_labels = data.edge_label
            
            # Split edges based on labels
            pos_mask = edge_labels == 1
            neg_mask = edge_labels == 0
            
            pos_edge_index = edge_index[:, pos_mask]
            neg_edge_index = edge_index[:, neg_mask]
            
            pos_pred = predictor(z[pos_edge_index[0]], z[pos_edge_index[1]])
            neg_pred = predictor(z[neg_edge_index[0]], z[neg_edge_index[1]])
            
        else:
            raise AttributeError("Data object must have either (pos_edge_label_index, neg_edge_label_index) or (edge_label_index, edge_label)")
        
        # Loss calculation
        pos_loss = F.binary_cross_entropy_with_logits(pos_pred, torch.ones_like(pos_pred))
        neg_loss = F.binary_cross_entropy_with_logits(neg_pred, torch.zeros_like(neg_pred))
        loss = pos_loss + neg_loss
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(predictor.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        return loss.item()
        
    except RuntimeError as e:
        print(f"❌ Error in training epoch: {e}")
        if "out of memory" in str(e):
            print("💡 Out of memory during training. Clearing cache...")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
        raise e

@torch.no_grad()
def evaluate(model, predictor, data, device):
    """Evaluate model with error handling - FIXED VERSION"""
    try:
        model.eval()
        predictor.eval()
        
        z = model(data.x, data.edge_index)
        
        # FIXED: Handle both split_labels=True and split_labels=False cases
        if hasattr(data, 'pos_edge_label_index') and hasattr(data, 'neg_edge_label_index'):
            # Case 1: split_labels=True (separate positive and negative edges)
            pos_edge_index = data.pos_edge_label_index
            neg_edge_index = data.neg_edge_label_index
            
            pos_pred = predictor(z[pos_edge_index[0]], z[pos_edge_index[1]])
            neg_pred = predictor(z[neg_edge_index[0]], z[neg_edge_index[1]])
            
        elif hasattr(data, 'edge_label_index') and hasattr(data, 'edge_label'):
            # Case 2: split_labels=False (combined edges with labels)
            edge_index = data.edge_label_index
            edge_labels = data.edge_label
            
            # Split edges based on labels
            pos_mask = edge_labels == 1
            neg_mask = edge_labels == 0
            
            pos_edge_index = edge_index[:, pos_mask]
            neg_edge_index = edge_index[:, neg_mask]
            
            pos_pred = predictor(z[pos_edge_index[0]], z[pos_edge_index[1]])
            neg_pred = predictor(z[neg_edge_index[0]], z[neg_edge_index[1]])
            
        else:
            raise AttributeError("Data object must have either (pos_edge_label_index, neg_edge_label_index) or (edge_label_index, edge_label)")
        
        pred = torch.cat([pos_pred, neg_pred], dim=0).cpu()
        y_true = torch.cat([
            torch.ones(pos_pred.size(0)),
            torch.zeros(neg_pred.size(0))
        ], dim=0).cpu()
        
        # Convert predictions to probabilities
        pred_probs = torch.sigmoid(pred).numpy()
        pred_binary = (pred_probs > 0.5).astype(int)
        y_true_np = y_true.numpy()
        
        # Calculate metrics
        auc = roc_auc_score(y_true_np, pred_probs)
        ap = average_precision_score(y_true_np, pred_probs)
        precision = precision_score(y_true_np, pred_binary, zero_division=0) * 100
        recall = recall_score(y_true_np, pred_binary, zero_division=0) * 100
        accuracy = accuracy_score(y_true_np, pred_binary) * 100
        f1 = f1_score(y_true_np, pred_binary, zero_division=0) * 100
        
        return auc, ap, precision, recall, accuracy, f1
        
    except RuntimeError as e:
        print(f"❌ Error during evaluation: {e}")
        if "out of memory" in str(e):
            print("💡 Out of memory during evaluation. Clearing cache...")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
        raise e

def run_experiment(model_name, encoder, predictor, train_data, val_data, test_data,
                  device, params, num_epochs=30):
    """Run training experiment with comprehensive error handling - FIXED VERSION"""
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")
    print(f"⚙️ Learning rate: {params['lr']}")
    print(f"⚙️ Weight decay: {params['weight_decay']}")
    if 'num_anchors' in params:
        print(f"⚙️ Number of anchors: {params['num_anchors']}")
    print(f"⚙️ Epochs: {num_epochs}")
    print(f"⚙️ Device: {device}")
    
    # Optimizer
    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(predictor.parameters()),
        lr=params['lr'],
        weight_decay=params['weight_decay']
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5, verbose=True
    )
    
    best_val_auc = 0
    best_model_state = None
    patience_counter = 0
    max_patience = 10
    loss_history = []
    
    try:
        progress_bar = tqdm(range(num_epochs), desc=f"{model_name} Training")
        
        for epoch in progress_bar:
            try:
                # Clear cache before each epoch
                if torch.cuda.is_available() and epoch % 5 == 0:
                    torch.cuda.empty_cache()
                
                # Training
                loss = train_one_epoch(encoder, predictor, train_data, optimizer, device)
                loss_history.append(loss)
                
                # Validation
                val_auc, val_ap, val_precision, val_recall, val_accuracy, val_f1 = evaluate(
                    encoder, predictor, val_data, device
                )
                
                # Update progress bar
                progress_bar.set_postfix({
                    'Loss': f'{loss:.4f}',
                    'Val AUC': f'{val_auc:.4f}',
                    'Val AP': f'{val_ap:.4f}'
                })
                
                # Learning rate scheduling
                scheduler.step(val_auc)
                
                # Save best model
                if val_auc > best_val_auc:
                    best_val_auc = val_auc
                    best_model_state = {
                        'encoder': encoder.state_dict(),
                        'predictor': predictor.state_dict()
                    }
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                # Early stopping
                if patience_counter >= max_patience:
                    print(f"\n⏹️ Early stopping at epoch {epoch+1}")
                    break
                    
            except RuntimeError as e:
                print(f"\n❌ Error in epoch {epoch+1}: {e}")
                if "out of memory" in str(e):
                    print("💡 Out of memory. Try reducing batch size or model size.")
                    # Try to recover
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()
                    raise e
                else:
                    raise e
        
        # Load best model
        if best_model_state is not None:
            encoder.load_state_dict(best_model_state['encoder'])
            predictor.load_state_dict(best_model_state['predictor'])
            print(f"✅ Loaded best model from validation (AUC: {best_val_auc:.4f})")
        
        # Final test evaluation
        print(f"\n📊 Evaluating on test set...")
        test_auc, test_ap, test_precision, test_recall, test_accuracy, test_f1 = evaluate(
            encoder, predictor, test_data, device
        )
        
        print(f"\n{'='*60}")
        print(f"{model_name} - Final Test Results")
        print(f"{'='*60}")
        print(f"🎯 Test AUC: {test_auc*100:.2f}%")
        print(f"🎯 Test AP: {test_ap*100:.2f}%")
        print(f"🎯 Test Precision: {test_precision:.2f}%")
        print(f"🎯 Test Recall: {test_recall:.2f}%")
        print(f"🎯 Test Accuracy: {test_accuracy:.2f}%")
        print(f"🎯 Test F1-Score: {test_f1:.2f}%")
        print(f"{'='*60}\n")
        
        # Clear memory after training
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
        return {
            'model': {'encoder': encoder, 'predictor': predictor},
            'test_auc': test_auc,
            'test_ap': test_ap,
            'test_precision': test_precision,
            'test_recall': test_recall,
            'test_accuracy': test_accuracy,
            'test_f1': test_f1,
            'loss_history': loss_history,
            'best_val_auc': best_val_auc
        }
        
    except Exception as e:
        print(f"\n❌ Training failed for {model_name}: {e}")
        import traceback
        traceback.print_exc()
        
        # Clean up
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
        raise e
