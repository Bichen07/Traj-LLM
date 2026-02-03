import torch
import torch.nn as nn
from dataclasses import dataclass


@dataclass
class TrajectoryEncoderConfig:
    input_dim: int = 2
    model_dim: int = 256
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.1
    max_len: int = 256
    pool: str = "mean"  # mean | max
    pad_value: float = -100.0


class TrajectoryEncoder(nn.Module):
    """
    Encodes raw trajectories into fixed-size embeddings.

    Inputs:
        x: (B, T, F) or (B, N, T, F)
        lengths: Optional[int tensor], shape (B,) or (B, N)
    Output:
        (B, D) if input is (B, T, F)
        (B, N, D) if input is (B, N, T, F)
    """
    def __init__(self, cfg: TrajectoryEncoderConfig):
        super().__init__()
        self.cfg = cfg
        self.input_proj = nn.Linear(cfg.input_dim, cfg.model_dim)
        self.pos_emb = nn.Parameter(torch.zeros(cfg.max_len, cfg.model_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.model_dim,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.model_dim * 4,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=cfg.num_layers)
        self.norm = nn.LayerNorm(cfg.model_dim)

    def _build_padding_mask(self, x, lengths):
        # Returns mask of shape (B, T) with True for padding positions
        if lengths is not None:
            device = x.device
            if lengths.dim() == 2:
                # flatten handled by caller
                lengths = lengths.reshape(-1)
            max_t = x.shape[1]
            range_t = torch.arange(max_t, device=device)[None, :]
            return range_t >= lengths[:, None]
        # fallback: pad_value-based mask
        return torch.all(x == self.cfg.pad_value, dim=-1)

    def _pool(self, h, padding_mask):
        # h: (B, T, D), padding_mask: (B, T)
        if padding_mask is None:
            if self.cfg.pool == "max":
                return h.max(dim=1)[0]
            return h.mean(dim=1)

        valid = ~padding_mask
        if self.cfg.pool == "max":
            masked = h.masked_fill(~valid[:, :, None], float("-inf"))
            return masked.max(dim=1)[0]

        valid_counts = valid.sum(dim=1).clamp(min=1).unsqueeze(-1)
        masked = h * valid[:, :, None]
        return masked.sum(dim=1) / valid_counts

    def forward(self, x, lengths=None):
        original_shape = x.shape
        if x.dim() == 4:
            b, n, t, f = x.shape
            x = x.reshape(b * n, t, f)
            if lengths is not None and lengths.dim() == 2:
                lengths = lengths.reshape(b * n)
        elif x.dim() == 3:
            b, t, f = x.shape
        else:
            raise ValueError(f"Expected x with 3 or 4 dims, got {x.shape}")

        if x.shape[-1] != self.cfg.input_dim:
            raise ValueError(f"input_dim mismatch: expected {self.cfg.input_dim}, got {x.shape[-1]}")

        t = x.shape[1]
        if t > self.cfg.max_len:
            x = x[:, : self.cfg.max_len, :]
            t = self.cfg.max_len
            if lengths is not None:
                lengths = torch.clamp(lengths, max=self.cfg.max_len)

        h = self.input_proj(x)
        h = h + self.pos_emb[:t, :][None, :, :]
        padding_mask = self._build_padding_mask(x, lengths)
        h = self.encoder(h, src_key_padding_mask=padding_mask)
        h = self.norm(h)
        pooled = self._pool(h, padding_mask)

        if len(original_shape) == 4:
            pooled = pooled.reshape(original_shape[0], original_shape[1], -1)
        return pooled
