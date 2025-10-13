import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):  # x: (B, T, d_model)
        x = x + self.pe[:, : x.size(1)]
        return x


class PredictionTransformer(nn.Module):
    def __init__(self, feat_dim=8, d_model=128, nhead=4, nlayers=3, dim_feedforward=256, dropout=0.1):
        super().__init__()
        self.feat_dim = feat_dim
        self.input_proj = nn.Linear(feat_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        encoder_layer = TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout, batch_first=True
        )
        self.transformer = TransformerEncoder(encoder_layer, nlayers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, feat_dim),
        )

    def forward(self, x):  # x: (B, T, F)
        x = self.input_proj(x)      # (B, T, d_model)
        x = self.pos_enc(x)         # add positional encoding
        x = self.transformer(x)     # (B, T, d_model)
        last = x[:, -1, :]          # last time-step representation
        out = self.head(last)       # (B, F) next-step prediction
        return out
