"""
Neural network model for lake temperature prediction
Handles meteorological data, static features, and satellite embeddings
Predicts temperature profiles for variable depth layers (up to 47)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional

class LSTMEncoder(nn.Module):
    """
    LSTM encoder with 3 stacked layers and BatchNorm
    """
    def __init__(self, input_dim: int, hidden_dim: int,
                 dropout: float = 0.1, bidirectional: bool = False):
        super().__init__()
        
        # Calculate hidden sizes for 3 layers
        # hidden_dim is the base size, divide by 2 and 4 for subsequent layers
        hidden_size1 = hidden_dim
        hidden_size2 = hidden_dim // 2
        hidden_size3 = hidden_dim // 4
        
        # First LSTM layer and its auxiliary layers
        self.lstm1 = nn.LSTM(input_dim, hidden_size1, batch_first=True)
        self.bn1 = nn.BatchNorm1d(hidden_size1)
        self.dropout1 = nn.Dropout(dropout)
        
        # Second LSTM layer and its auxiliary layers
        self.lstm2 = nn.LSTM(hidden_size1, hidden_size2, batch_first=True)
        self.bn2 = nn.BatchNorm1d(hidden_size2)
        self.dropout2 = nn.Dropout(dropout)
        
        # Third LSTM layer and its auxiliary layers
        self.lstm3 = nn.LSTM(hidden_size2, hidden_size3, batch_first=True)
        self.bn3 = nn.BatchNorm1d(hidden_size3)
        self.dropout3 = nn.Dropout(dropout)
        
        # Output dimension (last LSTM layer output)
        self.output_dim = hidden_size3
        
    def _process_lstm_layer(self, x, lstm_layer, bn_layer, dropout_layer):
        """Helper method to process data through one LSTM layer"""
        x, _ = lstm_layer(x)
        x = x.permute(0, 2, 1)
        x = bn_layer(x)
        x = x.permute(0, 2, 1)
        x = dropout_layer(x)
        return x
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_len=30, input_dim=7]
        Returns:
            encoded: [batch_size, output_dim]
        """
        # Process through 3 LSTM layers
        x = self._process_lstm_layer(x, self.lstm1, self.bn1, self.dropout1)
        x = self._process_lstm_layer(x, self.lstm2, self.bn2, self.dropout2)
        x = self._process_lstm_layer(x, self.lstm3, self.bn3, self.dropout3)
        
        # Select the output of the last time step
        encoded = x[:, -1, :]
        
        return encoded


class PositionalEncoding(nn.Module):
    """Positional encoding using sinusoidal functions"""
    def __init__(self, d_model, dropout, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerEncoder(nn.Module):
    """
    Transformer encoder for meteorological sequences
    """
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int,
                 dropout: float = 0.1):
        super().__init__()

        # Use hidden_dim as d_model
        d_model = hidden_dim
        
        # Project input features to d_model dimensions
        self.input_projection = nn.Linear(input_dim, d_model)

        # Add positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len=500)

        # Transformer encoder layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )

        # Stack encoder layers
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # Final normalization and dropout
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # Output dimension
        self.output_dim = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, 30, input_dim=7]
        Returns:
            [batch_size, output_dim]
        """
        # Project input to d_model
        x = self.input_projection(x)

        # Add positional encoding
        x = self.pos_encoder(x)

        # Pass through Transformer encoder
        x = self.transformer_encoder(x)

        # Final normalization and dropout
        x = self.layer_norm(x)
        x = self.dropout(x)

        # Select the last time step as output
        encoded = x[:, -1, :]

        return encoded

class CNN_LSTMEncoder(nn.Module):
    """
    CNN-LSTM encoder: 3 CNN layers + 3 LSTM layers with BatchNorm
    """
    def __init__(self, input_dim: int, hidden_dim: int,
                 dropout: float = 0.1):
        super().__init__()
        
        # Calculate hidden sizes
        hidden_size1 = hidden_dim
        hidden_size2 = hidden_dim // 2
        hidden_size3 = hidden_dim // 4
        
        # CNN filter sizes
        num_filters_l1 = 32
        num_filters_l2 = 64
        num_filters_l3 = 128
        kernel_size = 3
        
        # CNN layers for feature extraction
        self.conv1 = nn.Conv1d(
            in_channels=input_dim, 
            out_channels=num_filters_l1,
            kernel_size=kernel_size, 
            padding='same'
        )
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=1, padding=1)
        self.dropout_cnn1 = nn.Dropout(dropout)
        
        self.conv2 = nn.Conv1d(
            in_channels=num_filters_l1,
            out_channels=num_filters_l2,
            kernel_size=kernel_size,
            padding='same'
        )
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=1, padding=1)
        self.dropout_cnn2 = nn.Dropout(dropout)
        
        self.conv3 = nn.Conv1d(
            in_channels=num_filters_l2,
            out_channels=num_filters_l3,
            kernel_size=kernel_size,
            padding='same'
        )
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=1, padding=1)
        self.dropout_cnn3 = nn.Dropout(dropout)
        
        # First LSTM layer and its auxiliary layers
        self.lstm1 = nn.LSTM(num_filters_l3, hidden_size1, batch_first=True)
        self.bn1 = nn.BatchNorm1d(hidden_size1)
        self.dropout1 = nn.Dropout(dropout)
        
        # Second LSTM layer and its auxiliary layers
        self.lstm2 = nn.LSTM(hidden_size1, hidden_size2, batch_first=True)
        self.bn2 = nn.BatchNorm1d(hidden_size2)
        self.dropout2 = nn.Dropout(dropout)
        
        # Third LSTM layer and its auxiliary layers
        self.lstm3 = nn.LSTM(hidden_size2, hidden_size3, batch_first=True)
        self.bn3 = nn.BatchNorm1d(hidden_size3)
        self.dropout3 = nn.Dropout(dropout)
        
        # Output dimension
        self.output_dim = hidden_size3
    
    def _process_lstm_layer(self, x, lstm_layer, bn_layer, dropout_layer):
        """Helper method to process data through one LSTM layer"""
        x, _ = lstm_layer(x)
        x = x.permute(0, 2, 1)
        x = bn_layer(x)
        x = x.permute(0, 2, 1)
        x = dropout_layer(x)
        return x
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, 30, input_dim=7]
        Returns:
            [batch_size, output_dim]
        """
        # Process through CNN layers
        x_cnn = x.permute(0, 2, 1)  # [B, input_dim, 30]
        
        # Apply 3 CNN layers with pooling
        x_cnn = F.relu(self.conv1(x_cnn))
        x_cnn = self.pool1(x_cnn)
        x_cnn = self.dropout_cnn1(x_cnn)
        
        x_cnn = F.relu(self.conv2(x_cnn))
        x_cnn = self.pool2(x_cnn)
        x_cnn = self.dropout_cnn2(x_cnn)
        
        x_cnn = F.relu(self.conv3(x_cnn))
        x_cnn = self.pool3(x_cnn)
        x_cnn = self.dropout_cnn3(x_cnn)
        
        # Reshape back for LSTM
        x_cnn = x_cnn.permute(0, 2, 1)  # [B, seq_len, num_filters_l3]
        
        # Process through 3 LSTM layers
        x = self._process_lstm_layer(x_cnn, self.lstm1, self.bn1, self.dropout1)
        x = self._process_lstm_layer(x, self.lstm2, self.bn2, self.dropout2)
        x = self._process_lstm_layer(x, self.lstm3, self.bn3, self.dropout3)
        
        # Select the output of the last time step
        encoded = x[:, -1, :]
        
        return encoded

class AttentionMechanism(nn.Module):
    """
    Attention mechanism implementation
    """
    def __init__(self, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        
        # Attention layers
        self.attn_hidden = nn.Linear(hidden_size * 2, hidden_size)
        self.attn_score = nn.Linear(hidden_size, 1, bias=False)
        
    def forward(self, hidden, encoder_outputs):
        """
        Args:
            hidden: [batch_size, hidden_size]
            encoder_outputs: [batch_size, seq_len, hidden_size]
        Returns:
            context_vector: [batch_size, hidden_size]
            attention_weights: [batch_size, seq_len]
        """
        seq_len = encoder_outputs.size(1)
        
        # Expand hidden state to match encoder_outputs time steps
        hidden_expanded = hidden.unsqueeze(1).expand(-1, seq_len, -1)
        
        # Concatenate encoder outputs and hidden state
        attn_input = torch.cat((encoder_outputs, hidden_expanded), dim=2)
        
        # Calculate attention scores
        attn_hidden = torch.tanh(self.attn_hidden(attn_input))
        score = self.attn_score(attn_hidden)
        attention_weights = F.softmax(score.squeeze(2), dim=1)
        
        # Create context vector
        context_vector = torch.bmm(attention_weights.unsqueeze(1), encoder_outputs)
        context_vector = context_vector.squeeze(1)
        
        return context_vector, attention_weights


class AttentionLSTMEncoder(nn.Module):
    """
    Attention-LSTM encoder: 3 LSTM layers + Attention mechanism
    """
    def __init__(self, input_dim: int, hidden_dim: int,
                 dropout: float = 0.1):
        super().__init__()
        
        # Calculate hidden sizes
        hidden_size1 = hidden_dim
        hidden_size2 = hidden_dim // 2
        hidden_size3 = hidden_dim // 4
        
        # First LSTM layer and its auxiliary layers
        self.lstm1 = nn.LSTM(input_dim, hidden_size1, batch_first=True)
        self.bn1 = nn.BatchNorm1d(hidden_size1)
        self.dropout1 = nn.Dropout(dropout)
        
        # Second LSTM layer and its auxiliary layers
        self.lstm2 = nn.LSTM(hidden_size1, hidden_size2, batch_first=True)
        self.bn2 = nn.BatchNorm1d(hidden_size2)
        self.dropout2 = nn.Dropout(dropout)
        
        # Third LSTM layer and its auxiliary layers
        self.lstm3 = nn.LSTM(hidden_size2, hidden_size3, batch_first=True)
        self.bn3 = nn.BatchNorm1d(hidden_size3)
        self.dropout3 = nn.Dropout(dropout)
        
        # Attention mechanism
        self.attention = AttentionMechanism(hidden_size3)
        
        # Output dimension
        self.output_dim = hidden_size3
    
    def _process_lstm_layer(self, x, lstm_layer, bn_layer, dropout_layer):
        """Helper method to process data through one LSTM layer"""
        x, _ = lstm_layer(x)
        x = x.permute(0, 2, 1)
        x = bn_layer(x)
        x = x.permute(0, 2, 1)
        x = dropout_layer(x)
        return x
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, 30, input_dim=7]
        Returns:
            [batch_size, output_dim]
        """
        # Process through 3 LSTM layers
        x = self._process_lstm_layer(x, self.lstm1, self.bn1, self.dropout1)
        x = self._process_lstm_layer(x, self.lstm2, self.bn2, self.dropout2)
        encoded_sequence = self._process_lstm_layer(x, self.lstm3, self.bn3, self.dropout3)
        
        # Get the last hidden state
        decoder_hidden = encoded_sequence[:, -1, :]
        
        # Apply attention
        context_vector, _ = self.attention(decoder_hidden, encoded_sequence)
        
        return context_vector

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
            predictions: [batch_size, n_depths]
        """
        return self.decoder(x)


class LakeTemperatureModel(nn.Module):
    """Lake-aware temperature prediction model with FiLM modulation"""
    
    def __init__(self, config: Dict, encoder_type: str = 'lstm'):
        super().__init__()
        
        self.n_depths = config['n_depths']  # Variable depths (up to 47)
        self.num_lake_types = config.get('num_lake_types', 11)  # Default to 11 lake types
        
        # Phase 1: Lake Type Classification (based on static + embedding only)
        self.lake_classifier = nn.Sequential(
            nn.Linear(config['static_dim'] + config['embedding_dim'], 128),  # 13+64 -> 128
            nn.ReLU(),
            nn.Dropout(config['dropout']),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, self.num_lake_types)  # Output 11 lake type logits
        )
        
        # Phase 2: Weather Processing
        if encoder_type == 'lstm':
            self.weather_encoder = LSTMEncoder(
                input_dim=config['met_input_dim'],
                hidden_dim=config['lstm_hidden_dim'],
                dropout=config['dropout'],
                bidirectional=config['bidirectional']
            )
        elif encoder_type == 'transformer':
            self.weather_encoder = TransformerEncoder(
                input_dim=config['met_input_dim'],
                hidden_dim=config['lstm_hidden_dim'],
                num_layers=config['lstm_num_layers'],
                dropout=config['dropout']
            )
        elif encoder_type == 'cnn_lstm':
            self.weather_encoder = CNN_LSTMEncoder(
                input_dim=config['met_input_dim'],
                hidden_dim=config['lstm_hidden_dim'],
                dropout=config['dropout']
            )
        elif encoder_type == 'attention_lstm':
            self.weather_encoder = AttentionLSTMEncoder(
                input_dim=config['met_input_dim'],
                hidden_dim=config['lstm_hidden_dim'],
                dropout=config['dropout']
            )
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}")
        
        encoder_output_dim = self.weather_encoder.output_dim
        
        # Phase 3: Lake-specific FiLM Modulation (based on lake type probabilities)
        self.modulation_gamma = nn.Linear(self.num_lake_types, encoder_output_dim)
        self.modulation_beta = nn.Linear(self.num_lake_types, encoder_output_dim)
        
        # Phase 4: Adaptive Fusion (only modulated weather)
        self.fusion_layer = nn.Sequential(
            nn.Linear(encoder_output_dim, config['fusion_dim']),  # Only modulated weather features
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

        # Identify lake type (based on static features + satellite embedding)
        lake_features = torch.cat([
            batch['static_features'],
            batch['embedding']
        ], dim=-1)

        # Classify lake type
        lake_type_logits = self.lake_classifier(lake_features)  # [batch, 11]
        lake_type_probs = F.softmax(lake_type_logits, dim=-1)   # [batch, 11] probability distribution
        
        # Process weather data
        weather_features = self.weather_encoder(batch['met_features'])  # [batch, encoder_output_dim]
        
        # Apply lake-specific modulation (FiLM) using lake type probabilities
        gamma = 1 + torch.tanh(self.modulation_gamma(lake_type_probs)) * 0.5  # Scale between 0.5 and 1.5
        beta = self.modulation_beta(lake_type_probs)
        modulated_weather = gamma * weather_features + beta
        
        # Use only modulated weather features
        fused_features = self.fusion_layer(modulated_weather)
        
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
