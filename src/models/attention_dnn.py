"""
Attention-Enhanced Deep Neural Network (AEDNN) for diabetes prediction.
Implements feature-wise attention mechanism + deep feed-forward layers.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class FeatureAttention(nn.Module):
    """
    Feature-wise attention mechanism that learns importance weights for input features.
    """
    
    def __init__(self, input_dim: int, attention_dim: int = 64):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, input_dim),
            nn.Softmax(dim=1),
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Tuple of (attention_weighted_features, attention_weights)
        """
        attention_weights = self.attention(x)
        weighted_features = x * attention_weights
        return weighted_features, attention_weights


class AttentionDNN(nn.Module):
    """
    Deep neural network with attention-based feature weighting.
    
    Architecture:
        Input → Attention Layer → Dense(128) + BN + ReLU + Dropout
        → Dense(64) + BN + ReLU + Dropout → Dense(32) + BN + ReLU + Dropout
        → Dense(16) + ReLU → Output (Sigmoid)
    """
    
    def __init__(
        self,
        input_dim: int,
        attention_dim: int = 64,
        hidden_dims: list[int] = [128, 64, 32, 16],
        dropout_rates: list[float] = [0.3, 0.3, 0.2, 0.0],
    ):
        super().__init__()
        
        self.attention = FeatureAttention(input_dim, attention_dim)
        
        # Build hidden layers dynamically
        layers = []
        prev_dim = input_dim
        
        for i, (hidden_dim, dropout_rate) in enumerate(zip(hidden_dims, dropout_rates)):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            
            # BatchNorm for all but last hidden layer
            if i < len(hidden_dims) - 1:
                layers.append(nn.BatchNorm1d(hidden_dim))
            
            layers.append(nn.ReLU())
            
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            
            prev_dim = hidden_dim
        
        self.hidden_layers = nn.Sequential(*layers)
        self.output_layer = nn.Linear(prev_dim, 1)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Tuple of (predictions, attention_weights)
        """
        # Apply attention
        x_weighted, attention_weights = self.attention(x)
        
        # Pass through hidden layers
        x_hidden = self.hidden_layers(x_weighted)
        
        # Output layer with sigmoid activation
        logits = self.output_layer(x_hidden)
        predictions = torch.sigmoid(logits)
        
        return predictions, attention_weights
    
    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """
        Predict class labels (0 or 1) from input.
        
        Args:
            x: Input tensor
            threshold: Classification threshold
            
        Returns:
            Binary predictions
        """
        with torch.no_grad():
            probs, _ = self.forward(x)
            return (probs >= threshold).int().squeeze()
    
    def get_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract attention weights for interpretability.
        
        Args:
            x: Input tensor
            
        Returns:
            Attention weights of shape (batch_size, input_dim)
        """
        with torch.no_grad():
            _, attention_weights = self.attention(x)
            return attention_weights


def create_model(input_dim: int, device: str = "cpu") -> AttentionDNN:
    """
    Factory function to create and initialize the attention-based model.
    
    Args:
        input_dim: Number of input features
        device: Device to place model on ("cpu" or "cuda")
        
    Returns:
        Initialized AttentionDNN model
    """
    model = AttentionDNN(
        input_dim=input_dim,
        attention_dim=64,
        hidden_dims=[128, 64, 32, 16],
        dropout_rates=[0.3, 0.3, 0.2, 0.0],
    )
    model.to(device)
    return model


def main() -> None:
    """Test model architecture with dummy data."""
    # Create dummy data
    batch_size = 32
    input_dim = 25  # Original 21 + 4 synthetic features
    
    x_dummy = torch.randn(batch_size, input_dim)
    
    # Initialize model
    model = create_model(input_dim)
    model.eval()
    
    # Forward pass
    predictions, attention_weights = model(x_dummy)
    
    print("=== Attention-Enhanced DNN Architecture ===")
    print(model)
    print(f"\nInput shape: {x_dummy.shape}")
    print(f"Output shape: {predictions.shape}")
    print(f"Attention weights shape: {attention_weights.shape}")
    print(f"\nSample attention weights (first instance):")
    print(attention_weights[0, :10].detach().numpy())
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")


if __name__ == "__main__":
    main()
