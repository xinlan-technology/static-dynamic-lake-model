"""
Neural network model for Minnesota lake temperature prediction
Handles 30-day meteorological data, static features, and satellite embeddings
Predicts temperature profiles for 57 depth layers
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional


class LSTMEncoder(nn.Module):
    """LSTM encoder for meteorological time series"""
    
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int,
                 dropout: float = 0.1, bidirectional: bool = True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # Output dimension depends on bidirectional
        self.output_dim = hidden_dim * (2 if bidirectional else 1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_len=30, input_dim=7]
        Returns:
            encoded: [batch_size, output_dim]
        """
        # LSTM forward pass
        output, (hidden, cell) = self.lstm(x)
        
        # Extract final hidden state
        if self.bidirectional:
            # Concatenate forward and backward final hidden states
            forward_hidden = hidden[-2, :, :]
            backward_hidden = hidden[-1, :, :]
            encoded = torch.cat([forward_hidden, backward_hidden], dim=1)
        else:
            encoded = hidden[-1, :, :]
        
        return encoded


class FeatureFusion(nn.Module):
    """Fuse meteorological, static, and embedding features"""
    
    def __init__(self, lstm_dim: int, static_dim: int, embedding_dim: int,
                 fusion_dim: int, dropout: float = 0.1, activation: str = 'relu'):
        super().__init__()
        
        # Project each feature type
        self.lstm_proj = nn.Sequential(
            nn.Linear(lstm_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            self._get_activation(activation),
            nn.Dropout(dropout)
        )
        
        # Projection for 13 static features
        self.static_proj = nn.Sequential(
            nn.Linear(static_dim, fusion_dim // 2), 
            nn.LayerNorm(fusion_dim // 2),
            self._get_activation(activation),
            nn.Dropout(dropout)
        )
        
        # Projection for embedding
        self.embedding_proj = nn.Sequential(
            nn.Linear(embedding_dim, fusion_dim // 2),
            nn.LayerNorm(fusion_dim // 2),
            self._get_activation(activation),
            nn.Dropout(dropout)
        )
        
        # Fusion layers
        total_dim = fusion_dim + fusion_dim // 2 + fusion_dim // 2
        self.fusion = nn.Sequential(
            nn.Linear(total_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            self._get_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            self._get_activation(activation)
        )
        
        self.output_dim = fusion_dim
        
    def _get_activation(self, activation: str):
        """Get activation function"""
        if activation == 'relu':
            return nn.ReLU()
        elif activation == 'gelu':
            return nn.GELU()
        elif activation == 'elu':
            return nn.ELU()
        else:
            return nn.ReLU()
    
    def forward(self, lstm_feat: torch.Tensor, static_feat: torch.Tensor,
                embedding_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            lstm_feat: [batch_size, lstm_dim]
            static_feat: [batch_size, 13]
            embedding_feat: [batch_size, 64]
        Returns:
            fused: [batch_size, fusion_dim]
        """
        # Project features
        lstm_proj = self.lstm_proj(lstm_feat)
        static_proj = self.static_proj(static_feat)
        embedding_proj = self.embedding_proj(embedding_feat)
        
        # Concatenate and fuse
        combined = torch.cat([lstm_proj, static_proj, embedding_proj], dim=1)
        fused = self.fusion(combined)
        
        return fused


class DepthDecoder(nn.Module):
    """Decode fused features to temperature profiles"""
    
    def __init__(self, input_dim: int, n_depths: int, hidden_dim: int,
                 dropout: float = 0.1, activation: str = 'relu'):
        super().__init__()
        self.n_depths = n_depths
        
        # Decode to temperature profiles
        self.decoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            self._get_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            self._get_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_depths)
        )
        
    def _get_activation(self, activation: str):
        if activation == 'relu':
            return nn.ReLU()
        elif activation == 'gelu':
            return nn.GELU()
        elif activation == 'elu':
            return nn.ELU()
        else:
            return nn.ReLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, input_dim]
        Returns:
            predictions: [batch_size, n_depths=57]
        """
        return self.decoder(x)


class LakeTemperatureModel(nn.Module):
    """Lake-aware temperature prediction model with attention"""
    
    def __init__(self, config: Dict):
        super().__init__()
        
        self.n_depths = config['n_depths']  # 57
        
        # Phase 1: Lake Type Identification
        self.lake_identifier = nn.Sequential(
            nn.Linear(config['static_dim'] + config['embedding_dim'], 128),  # 13+64 -> 128
            nn.ReLU(),
            nn.Dropout(config['dropout']),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32)  # Lake type encoding
        )
        
        # Phase 2: Weather Processing
        self.lstm_encoder = LSTMEncoder(
            input_dim=config['met_input_dim'],
            hidden_dim=config['lstm_hidden_dim'],
            num_layers=config['lstm_num_layers'],
            dropout=config['dropout'],
            bidirectional=config['bidirectional']
        )
        lstm_output_dim = config['lstm_hidden_dim'] * (2 if config['bidirectional'] else 1)
        
        # Phase 3: Lake-specific Modulation
        self.modulation_gamma = nn.Linear(32, lstm_output_dim)  # Scale
        self.modulation_beta = nn.Linear(32, lstm_output_dim)   # Shift
        
        # Phase 4: Adaptive Fusion
        self.fusion_layer = nn.Sequential(
            nn.Linear(lstm_output_dim + 32, config['fusion_dim']),  # weather + lake_type
            nn.LayerNorm(config['fusion_dim']),
            nn.ReLU(),
            nn.Dropout(config['dropout']),
            nn.Linear(config['fusion_dim'], config['fusion_dim']),
            nn.ReLU()
        )
        
        # Phase 5: Depth Prediction
        self.depth_decoder = DepthDecoder(
            input_dim=config['fusion_dim'],
            n_depths=self.n_depths,
            hidden_dim=config['decoder_hidden_dim'],
            dropout=config['dropout'],
            activation=config.get('activation', 'relu')
        )
        
        self._initialize_weights()
    
    def forward(self, batch: Dict) -> torch.Tensor:

        # Identify lake type
        lake_features = torch.cat([
            batch['static_features'],
            batch['embedding']
        ], dim=-1)
        lake_type = self.lake_identifier(lake_features)  # [batch, 32]
        
        # Process weather data
        weather_features = self.lstm_encoder(batch['met_features'])  # [batch, lstm_dim]
        
        # Apply lake-specific modulation (FiLM)
        gamma = 1 + torch.tanh(self.modulation_gamma(lake_type)) * 0.5  # Scale between 0.5 and 1.5
        beta = self.modulation_beta(lake_type)
        modulated_weather = gamma * weather_features + beta
        
        # Fuse modulated weather with lake type
        combined = torch.cat([modulated_weather, lake_type], dim=-1)
        fused_features = self.fusion_layer(combined)
        
        # Predict temperature profile
        predictions = self.depth_decoder(fused_features)

        return predictions
    
    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if 'weight' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)

class MaskedMSELoss(nn.Module):
    """MSE loss that handles missing values using mask"""
    
    def __init__(self, min_valid_points: int = 3):
        super().__init__()
        self.min_valid_points = min_valid_points
        
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            predictions: [batch_size, n_depths]
            targets: [batch_size, n_depths]
            mask: [batch_size, n_depths] - True for valid positions
        Returns:
            loss: scalar
        """
        # Only compute loss on valid positions
        valid_mask = mask.float()
        n_valid = valid_mask.sum()
        
        if n_valid < self.min_valid_points:
            # Return small loss if too few valid points
            return torch.tensor(0.0, device=predictions.device, requires_grad=True)
        
        # Compute squared error only at valid positions
        squared_error = (predictions - targets) ** 2
        masked_error = squared_error * valid_mask
        
        # Mean over valid positions
        loss = masked_error.sum() / n_valid
        
        return loss


# Test the model
if __name__ == "__main__":
    from config import Config
    
    # Create config and model
    config = Config()
    model_config = config.get_model_config()
    model = LakeTemperatureModel(model_config)
    
    # Create dummy batch
    batch_size = 4
    dummy_batch = {
        'met_features': torch.randn(batch_size, 30, 7),
        'static_features': torch.randn(batch_size, 13),
        'embedding': torch.randn(batch_size, 64),
        'target_temps': torch.randn(batch_size, 57),
        'temp_mask': torch.ones(batch_size, 57, dtype=torch.bool)
    }
    
    # Forward pass
    predictions = model(dummy_batch)
    print(f"Model output shape: {predictions.shape}")
    print(f"Expected shape: [batch_size={batch_size}, n_depths=57]")
    
    # Test loss
    criterion = MaskedMSELoss()
    loss = criterion(predictions, dummy_batch['target_temps'], dummy_batch['temp_mask'])
    print(f"Loss: {loss.item():.4f}")
    
    # Model parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")