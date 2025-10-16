import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
import argparse
import time
import os
import json
from sklearn.model_selection import train_test_split

from src.utils import compute_metrics, load_config
from src.encryption import CKKSContext, HomomorphicOperations


# Reference model - CKKS compatible
class ConvNet(nn.Module):
    def __init__(self, hidden=64, output=10):
        super(ConvNet, self).__init__()        
        self.conv1 = nn.Conv2d(1, 4, kernel_size=2, padding=0, stride=2)
        self.fc1 = nn.Linear(40, hidden)
        self.fc2 = nn.Linear(hidden, output)

    def forward(self, x):
        x = self.conv1(x)
        x = x * x  # Square activation (degree 2)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = x * x  # Square activation (degree 2)
        x = self.fc2(x)
        return x


class Trainer:
    """Train CNN on plaintext or encrypted data"""
    
    def __init__(self, config: dict, encrypted: bool = False):
        self.config = config
        self.encrypted = encrypted
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize model
        self.model = ConvNet(
            hidden=config['model']['hidden'],
            output=config['model']['num_classes']
        ).to(self.device)
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(), 
            lr=config['training']['learning_rate']
        )
        
        self.criterion = nn.CrossEntropyLoss()
        
        # CKKS context for encrypted mode
        self.ckks = None
        if encrypted:
            print("\n*** ENCRYPTED MODE ***")
            print("Using x^2 activation (degree 2)")
            self.ckks = CKKSContext(
                poly_modulus_degree=config['ckks']['poly_modulus_degree'],
                coeff_mod_bit_sizes=config['ckks']['coeff_mod_bit_sizes'],
                scale=2**config['ckks']['scale_bits']
            )
        
        self.history = {
            'train_loss': [], 
            'val_loss': [], 
            'val_acc': []
        }
        self.best_val_acc = 0
    
    def train_epoch(self, dataloader: DataLoader) -> float:
        """Train one epoch"""
        self.model.train()
        total_loss = 0
        
        for data, target in dataloader:
            data, target = data.to(self.device), target.to(self.device)
            
            self.optimizer.zero_grad()
            output = self.model(data)
            target = target.long()
            loss = self.criterion(output, target)
            
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(dataloader)
        return avg_loss
    
    def validate(self, dataloader: DataLoader) -> tuple:
        """Validate model"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for data, target in dataloader:
                data, target = data.to(self.device), target.to(self.device)
                
                output = self.model(data)
                target = target.long()
                loss = self.criterion(output, target)
                total_loss += loss.item()
                
                _, predicted = torch.max(output, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
        
        avg_loss = total_loss / len(dataloader)
        accuracy = correct / total
        
        metrics = compute_metrics(np.array(all_targets), np.array(all_preds))
        
        return avg_loss, accuracy, metrics
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader, epochs: int):
        """Full training loop following reference code"""
        print(f"\n{'='*70}")
        print(f"Training {'ENCRYPTED' if self.encrypted else 'PLAINTEXT'} model")
        print(f"Device: {self.device}")
        print(f"Epochs: {epochs}")
        print(f"{'='*70}")
        
        start_time = time.time()
        
        for epoch in range(1, epochs + 1):
            # Train
            train_loss = self.train_epoch(train_loader)
            
            # Validate
            val_loss, val_acc, val_metrics = self.validate(val_loader)
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # Track best
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
            
            # Print progress
            if epoch % 10 == 0:
                print(f'Epoch: {epoch}/{epochs} \t'
                      f'Train Loss: {train_loss:.6f} \t'
                      f'Val Loss: {val_loss:.6f} \t'
                      f'Val Acc: {val_acc:.4f}')
        
        total_time = time.time() - start_time
        
        print(f"\n{'='*70}")
        print(f"Training completed in {total_time:.2f}s ({total_time/60:.2f}m)")
        print(f"Best Validation Accuracy: {self.best_val_acc:.4f}")
        print(f"{'='*70}")
        
        return self.history
    
    def test(self, test_loader: DataLoader):
        """Test model"""
        self.model.eval()
        correct = 0
        total = 0
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                output = self.model(data)
                _, predicted = torch.max(output, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
        
        test_acc = correct / total
        metrics = compute_metrics(np.array(all_targets), np.array(all_preds))
        
        print(f"\n{'='*70}")
        print(f"TEST RESULTS")
        print(f"{'='*70}")
        print(f"Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
        print(f"Test Precision: {metrics['precision']:.4f}")
        print(f"Test Recall: {metrics['recall']:.4f}")
        print(f"Test F1: {metrics['f1']:.4f}")
        print(f"{'='*70}")
        
        return test_acc, metrics
    
    def save_model(self, save_path: str):
        """Save model checkpoint"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
            'config': self.config,
            'best_val_acc': self.best_val_acc
        }, save_path)
        print(f"\nModel saved to: {save_path}")


def load_dataset(dataset_name: str):
    """Load dataset (audiomnist or musical)"""
    
    if dataset_name == 'audiomnist':
        print("Loading audioMNIST dataset...")
        X = np.load("data/processed/audiomnist_features.npy")
        Y = np.load("data/processed/audiomnist_labels.npy")
        with open("data/processed/audiomnist_metadata.json", 'r') as f:
            metadata = json.load(f)
    
    elif dataset_name == 'musical':
        print("Loading musical instrument dataset...")
        X = np.load("data/processed/musical_features.npy")
        Y = np.load("data/processed/musical_labels.npy")
        with open("data/processed/musical_metadata.json", 'r') as f:
            metadata = json.load(f)
    
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    print(f"Dataset loaded:")
    print(f"  Name: {dataset_name}")
    print(f"  Samples: {len(X)}")
    print(f"  Features shape: {X.shape}")
    print(f"  Labels shape: {Y.shape}")
    print(f"  Classes: {metadata.get('n_classes', len(np.unique(Y)))}")
    
    return X, Y, metadata


def main(args):
    """Main training function"""
    
    # Load config
    config = load_config(args.config)
    
    # Load dataset
    X, Y, metadata = load_dataset(args.dataset)
    
    # Split data: 80% train, 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )
    
    print(f"\nData split:")
    print(f"  Train: {X_train.shape}")
    print(f"  Test: {X_test.shape}")
    
    # Convert to PyTorch tensors
    X_train_tensor = torch.Tensor(X_train).view(-1, 1, 10, 4)
    y_train_tensor = torch.LongTensor(y_train)
    
    X_test_tensor = torch.Tensor(X_test).view(-1, 1, 10, 4)
    y_test_tensor = torch.LongTensor(y_test)
    
    # Create datasets
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    
    # Split train into train/val (80/20 of train)
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    sub_train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])
    
    # Create DataLoaders
    batch_size = config['training']['batch_size']
    
    train_loader = DataLoader(sub_train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"\nDataLoaders created:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")
    
    # Initialize trainer
    trainer = Trainer(config, encrypted=args.encrypted)
    
    # Train
    history = trainer.train(
        train_loader, 
        val_loader,
        epochs=config['training']['epochs']
    )
    
    # Test
    test_acc, test_metrics = trainer.test(test_loader)
    
    # Save results
    save_dir = "models"
    os.makedirs(save_dir, exist_ok=True)
    
    model_name = f"{args.dataset}_{'encrypted' if args.encrypted else 'plaintext'}"
    
    # Save model
    save_path = os.path.join(save_dir, f"{model_name}.pt")
    trainer.save_model(save_path)
    
    # Save history
    history['test_acc'] = test_acc
    history['test_metrics'] = test_metrics
    
    history_path = os.path.join(save_dir, f"{model_name}_history.json")
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\nResults saved:")
    print(f"  Model: {save_path}")
    print(f"  History: {history_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train audio classification model')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Path to config file')
    parser.add_argument('--dataset', type=str, choices=['audiomnist', 'musical'],
                        default='audiomnist', help='Dataset to use')
    parser.add_argument('--encrypted', action='store_true',
                        help='Train with CKKS encryption')
    
    args = parser.parse_args()
    
    main(args)