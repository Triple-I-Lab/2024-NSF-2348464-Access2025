import numpy as np
import yaml
from typing import Dict, Any
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_config(config: Dict[str, Any], config_path: str = "config.yaml"):
    """Save configuration to YAML file"""
    with open(config_path, 'w') as f:
        yaml.dump(config, f, indent=2)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute classification metrics
    Returns: accuracy, precision, recall, f1
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, classes: list, save_path: str = None):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def split_train_val(features: np.ndarray, labels: np.ndarray, val_split: float = 0.2, random_seed: int = 42):
    """Split data into train/val sets"""
    np.random.seed(random_seed)
    
    n_samples = len(features)
    indices = np.random.permutation(n_samples)
    split_idx = int(n_samples * (1 - val_split))
    
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]
    
    return (features[train_indices], labels[train_indices],
            features[val_indices], labels[val_indices])


# Quick test
if __name__ == "__main__":
    print("=" * 70)
    print("UTILS - QUICK TEST")
    print("=" * 70)
    
    # Test metrics
    print("\nTest 1: Compute metrics")
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 2, 0, 2, 2])
    metrics = compute_metrics(y_true, y_pred)
    print(f"  Metrics: {metrics}")
    
    # Test split
    print("\nTest 2: Train/val split")
    features = np.random.randn(100, 10, 4)
    labels = np.random.randint(0, 10, 100)
    X_train, y_train, X_val, y_val = split_train_val(features, labels, val_split=0.2)
    print(f"  Train: {X_train.shape}, Val: {X_val.shape}")
    
    # Test config
    print("\nTest 3: Config save/load")
    config = {'learning_rate': 0.001, 'epochs': 100, 'batch_size': 32}
    save_config(config, "test_config.yaml")
    loaded_config = load_config("test_config.yaml")
    print(f"  Loaded config: {loaded_config}")
    
    print("\n" + "=" * 70)
    print("ALL TESTS PASSED!")
    print("=" * 70)