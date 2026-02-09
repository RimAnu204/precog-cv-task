"""
SimpleCNN Model Definition
Extracted from the Precog codebase - A CNN architecture for Colored MNIST classification.
"""

import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """
    Simple CNN for colored MNIST classification.
    
    Architecture:
        - Conv1: 3->16 channels (5x5 kernel), ReLU, MaxPool(2)
        - Conv2: 16->32 channels (5x5 kernel), ReLU, MaxPool(2)
        - AdaptiveAvgPool to 4x4
        - FC: Flatten, Dropout(0.4), Linear(32*4*4 -> 10)
    
    Input: (batch, 3, 28, 28) RGB images
    Output: (batch, 10) class logits
    """
    
    def __init__(self):
        super().__init__()
        
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        self.pool = nn.AdaptiveAvgPool2d(4)
        
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.4),
            nn.Linear(32 * 4 * 4, 10)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.pool(x)
        return self.fc(x)
    
    def get_layer_names(self):
        """Return hookable layer names for visualization"""
        return {
            'conv1': 'First convolutional block (16 channels)',
            'conv2': 'Second convolutional block (32 channels)',
            'fc': 'Fully connected classifier'
        }
