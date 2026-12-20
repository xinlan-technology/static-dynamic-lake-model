"""Encoders, decoder and loss of the lake temperature profile model."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict

TRANSFORMER_LAYERS = 2
NUM_LAKE_TYPES = 11  # learned classes of the conditioning network (not the HydroLAKES Lake_type classes)
MIN_VALID_POINTS = 3


class _LSTMStack(nn.Module):
    """Three LSTM layers (hidden, hidden/2, hidden/4), each followed by BatchNorm and dropout."""
    def _add_lstm_stack(self, input_dim: int, hidden_dim: int, dropout: float) -> int:
        """Add lstm{i}, bn{i} and dropout{i} for i = 1, 2, 3, in that order, and return the output size.

        The names and the order matter; see LakeTemperatureModel.
        """
        sizes = (input_dim, hidden_dim, hidden_dim // 2, hidden_dim // 4)
        for i in (1, 2, 3):
            setattr(self, f'lstm{i}', nn.LSTM(sizes[i - 1], sizes[i], batch_first=True))
            setattr(self, f'bn{i}', nn.BatchNorm1d(sizes[i]))
            setattr(self, f'dropout{i}', nn.Dropout(dropout))
        return sizes[3]

    def _lstm_block(self, x: torch.Tensor) -> torch.Tensor:
        """[batch, seq_len, features] -> [batch, seq_len, output_dim]"""
        for i in (1, 2, 3):
            x, _ = getattr(self, f'lstm{i}')(x)
            x = getattr(self, f'bn{i}')(x.permute(0, 2, 1)).permute(0, 2, 1)
            x = getattr(self, f'dropout{i}')(x)
        return x


class LSTMEncoder(_LSTMStack):
    """LSTM encoder with 3 stacked layers and BatchNorm."""
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.output_dim = self._add_lstm_stack(input_dim, hidden_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[batch, seq_len, input_dim] -> [batch, output_dim] (last time step)"""
        return self._lstm_block(x)[:, -1, :]


class PositionalEncoding(nn.Module):
    """Positional encoding using sinusoidal functions."""
    def __init__(self, d_model, dropout, max_len):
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
        """[batch, seq_len, d_model] -> same shape, with the position encodings added, then dropout"""
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerEncoder(nn.Module):
    """Transformer encoder for meteorological sequences."""
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()

        d_model = hidden_dim

        self.input_projection = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len=500)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=TRANSFORMER_LAYERS
        )

        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.output_dim = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[batch, seq_len, input_dim] -> [batch, output_dim] (last time step)"""
        x = self.input_projection(x)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        x = self.layer_norm(x)
        x = self.dropout(x)

        encoded = x[:, -1, :]

        return encoded


class CNN_LSTMEncoder(_LSTMStack):
    """CNN-LSTM encoder: 3 CNN layers + 3 LSTM layers with BatchNorm."""
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()

        num_filters_l1 = 32
        num_filters_l2 = 64
        num_filters_l3 = 128
        kernel_size = 3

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

        self.output_dim = self._add_lstm_stack(num_filters_l3, hidden_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[batch, seq_len, input_dim] -> [batch, output_dim] (last time step)"""
        x_cnn = x.permute(0, 2, 1)  # [batch, input_dim, seq_len]

        x_cnn = F.relu(self.conv1(x_cnn))
        x_cnn = self.pool1(x_cnn)
        x_cnn = self.dropout_cnn1(x_cnn)

        x_cnn = F.relu(self.conv2(x_cnn))
        x_cnn = self.pool2(x_cnn)
        x_cnn = self.dropout_cnn2(x_cnn)

        x_cnn = F.relu(self.conv3(x_cnn))
        x_cnn = self.pool3(x_cnn)
        x_cnn = self.dropout_cnn3(x_cnn)

        x_cnn = x_cnn.permute(0, 2, 1)  # [batch, seq_len + 3, num_filters_l3]; each pooling adds one step

        return self._lstm_block(x_cnn)[:, -1, :]


class AttentionMechanism(nn.Module):
    """Additive attention over a sequence, queried by one hidden state."""
    def __init__(self, hidden_size):
        super().__init__()

        self.attn_hidden = nn.Linear(hidden_size * 2, hidden_size)
        self.attn_score = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, hidden, encoder_outputs):
        """hidden [batch, size], encoder_outputs [batch, seq_len, size] -> context vector [batch, size]"""
        seq_len = encoder_outputs.size(1)

        hidden_expanded = hidden.unsqueeze(1).expand(-1, seq_len, -1)
        attn_input = torch.cat((encoder_outputs, hidden_expanded), dim=2)

        attn_hidden = torch.tanh(self.attn_hidden(attn_input))
        score = self.attn_score(attn_hidden)
        attention_weights = F.softmax(score.squeeze(2), dim=1)

        context_vector = torch.bmm(attention_weights.unsqueeze(1), encoder_outputs)
        context_vector = context_vector.squeeze(1)

        return context_vector


class AttentionLSTMEncoder(_LSTMStack):
    """Attention-LSTM encoder: 3 LSTM layers + attention mechanism."""
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.output_dim = self._add_lstm_stack(input_dim, hidden_dim, dropout)
        self.attention = AttentionMechanism(self.output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[batch, seq_len, input_dim] -> [batch, output_dim]"""
        encoded_sequence = self._lstm_block(x)
        # The last time step is the attention query
        return self.attention(encoded_sequence[:, -1, :], encoded_sequence)


class DepthDecoder(nn.Module):
    """Decode fused features to temperature profiles."""

    def __init__(self, input_dim: int, n_depths: int, hidden_dim: int, dropout: float):
        super().__init__()

        self.decoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_depths)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[batch, input_dim] -> [batch, n_depths]"""
        return self.decoder(x)


ENCODERS = {
    'lstm': LSTMEncoder,
    'transformer': TransformerEncoder,
    'cnn_lstm': CNN_LSTMEncoder,
    'attention_lstm': AttentionLSTMEncoder,
}


class LakeTemperatureModel(nn.Module):
    """Weather encoder with FiLM modulation by lake-type probabilities from static features and embedding.

    Submodule names are part of the checkpoint keys, and the order in which submodules are created
    fixes the random initialization draws.
    """

    def __init__(self, config: Dict, encoder_type: str):
        super().__init__()

        self.lake_classifier = nn.Sequential(
            nn.Linear(config['static_dim'] + config['embedding_dim'], 128),
            nn.ReLU(),
            nn.Dropout(config['dropout']),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, NUM_LAKE_TYPES)
        )

        self.weather_encoder = ENCODERS[encoder_type](
            input_dim=config['met_input_dim'],
            hidden_dim=config['lstm_hidden_dim'],
            dropout=config['dropout']
        )

        encoder_output_dim = self.weather_encoder.output_dim

        self.modulation_gamma = nn.Linear(NUM_LAKE_TYPES, encoder_output_dim)
        self.modulation_beta = nn.Linear(NUM_LAKE_TYPES, encoder_output_dim)

        self.fusion_layer = nn.Sequential(
            nn.Linear(encoder_output_dim, config['fusion_dim']),
            nn.LayerNorm(config['fusion_dim']),
            nn.ReLU(),
            nn.Dropout(config['dropout']),
            nn.Linear(config['fusion_dim'], config['fusion_dim']),
            nn.ReLU()
        )

        self.depth_decoder = DepthDecoder(
            input_dim=config['fusion_dim'],
            n_depths=config['n_depths'],
            hidden_dim=config['decoder_hidden_dim'],
            dropout=config['dropout']
        )

        self._initialize_weights()

    def forward(self, batch: Dict) -> torch.Tensor:
        """Return temperatures [batch, n_depths].

        batch: met_features [batch, seq_len, met_input_dim], static_features [batch, static_dim] and
        embedding [batch, embedding_dim].
        """
        lake_features = torch.cat([
            batch['static_features'],
            batch['embedding']
        ], dim=-1)

        lake_type_logits = self.lake_classifier(lake_features)  # [batch, NUM_LAKE_TYPES]
        lake_type_probs = F.softmax(lake_type_logits, dim=-1)

        weather_features = self.weather_encoder(batch['met_features'])  # [batch, encoder_output_dim]

        gamma = 1 + torch.tanh(self.modulation_gamma(lake_type_probs)) * 0.5  # scale between 0.5 and 1.5
        beta = self.modulation_beta(lake_type_probs)
        modulated_weather = gamma * weather_features + beta

        fused_features = self.fusion_layer(modulated_weather)

        predictions = self.depth_decoder(fused_features)

        return predictions

    def _initialize_weights(self):
        """Draw Xavier-uniform weights and zero the biases of every Linear and LSTM layer, in module order.

        All other parameters keep the PyTorch default initialization: the Conv1d, BatchNorm1d and LayerNorm
        layers and the packed query, key and value projection of the Transformer self-attention.
        """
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
    """Mean squared error over the valid positions."""

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """predictions, targets, mask: [batch, n_depths]; mask is True at valid positions"""
        valid_mask = mask.float()
        n_valid = valid_mask.sum()

        if n_valid < MIN_VALID_POINTS:
            # A zero loss marks a batch with too few valid points; the trainer skips its update
            return torch.tensor(0.0, device=predictions.device, requires_grad=True)

        squared_error = (predictions - targets) ** 2
        masked_error = squared_error * valid_mask

        loss = masked_error.sum() / n_valid

        return loss
