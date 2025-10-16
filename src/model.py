import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# model.py - CKKS-Compatible Wider Model
# model.py - Balanced: Better capacity + CKKS-compatible
import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN(nn.Module):
    """
    Improved CKKS-compatible CNN
    Balance: More capacity but still shallow depth
    """
    
    def __init__(self, hidden=128, num_classes=10, activation='square', use_dropout=True):
        super().__init__()
        self.activation_type = activation
        self.use_dropout = use_dropout
        
        # Deeper channels but same depth: 1 -> 16 -> 32
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1, stride=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1, stride=1)
        self.pool = nn.MaxPool2d(2, 2)  # Single pooling
        
        # After conv1 (16,10,4) -> pool (16,5,2) -> conv2 (32,5,2) -> pool (32,2,1) = 64
        self.fc1 = nn.Linear(64, hidden)
        self.fc2 = nn.Linear(hidden, 64)
        self.fc3 = nn.Linear(64, num_classes)
        
        self.dropout = nn.Dropout(0.3)
        
        print(f"Improved CNN: hidden={hidden}, activation={activation}, dropout={use_dropout}")
    
    def activation(self, x):
        if self.activation_type == 'square':
            return x * x
        elif self.activation_type == 'relu':
            return F.relu(x)
        else:
            return x * x
    
    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        # Conv block 1
        x = self.conv1(x)
        x = self.activation(x)
        x = self.pool(x)
        
        # Conv block 2
        x = self.conv2(x)
        x = self.activation(x)
        x = self.pool(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # FC layers with dropout
        x = self.fc1(x)
        x = self.activation(x)
        if self.use_dropout:
            x = self.dropout(x)
        
        x = self.fc2(x)
        x = self.activation(x)
        if self.use_dropout:
            x = self.dropout(x)
        
        x = self.fc3(x)
        
        return x

# Quick test
if __name__ == "__main__":
    print("=" * 70)
    print("CNN MODEL - QUICK TEST")
    print("=" * 70)
    
    # Test different activations
    for activation in ['relu', 'sigmoid', 'square']:
        print(f"\nTesting with {activation} activation:")
        model = CNN(num_classes=10, activation=activation)
        
        # Dummy input: batch_size=4, shape=(10, 4)
        x = torch.randn(4, 10, 4)
        output = model(x)
        
        print(f"  Input shape: {x.shape}")
        print(f"  Output shape: {output.shape}")
        print(f"  Output sample: {output[0]}")
    
    print("\n" + "=" * 70)
    print("TEST PASSED!")
    print("=" * 70)