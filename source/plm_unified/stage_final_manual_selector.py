"""Frozen winner classifier; architecture matches train_model_selection_mlp.ResidualMLP."""
import hashlib
from pathlib import Path
import torch
from torch import nn

CLASS_MAPPING = {'1': 'stage_MOE_PT', '2': 'stage_MOE_consis', '3': 'stage_final'}
FEATURE_LAYOUT = 'mean(HLA)[960] + mean(peptide)[960] + mean(TCR)[768]'

class ResidualMLP(nn.Module):
    def __init__(self, input_dim: int = 2688, dropout: float = 0.3, num_classes: int = 3):
        super().__init__()
        self.input_layer = nn.Linear(input_dim, 1024)
        self.input_norm = nn.LayerNorm(1024)
        self.residual_norm = nn.LayerNorm(1024)
        self.residual_fc1 = nn.Linear(1024, 1024)
        self.residual_fc2 = nn.Linear(1024, 1024)
        self.residual_dropout = nn.Dropout(dropout)
        self.norm_512 = nn.LayerNorm(512)
        self.fc_512 = nn.Linear(1024, 512)
        self.dropout_512 = nn.Dropout(dropout)
        self.norm_256 = nn.LayerNorm(256)
        self.fc_256 = nn.Linear(512, 256)
        self.dropout_256 = nn.Dropout(dropout)
        self.norm_128 = nn.LayerNorm(128)
        self.fc_128 = nn.Linear(256, 128)
        self.dropout_128 = nn.Dropout(dropout)
        self.norm_64 = nn.LayerNorm(64)
        self.fc_64 = nn.Linear(128, 64)
        self.dropout_64 = nn.Dropout(dropout)
        self.norm_32 = nn.LayerNorm(32)
        self.fc_32 = nn.Linear(64, 32)
        self.dropout_32 = nn.Dropout(dropout)
        self.output = nn.Linear(32, num_classes)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.activation(self.input_norm(self.input_layer(x)))
        residual = self.residual_norm(hidden)
        residual = self.activation(self.residual_fc1(residual))
        residual = self.residual_dropout(residual)
        residual = self.residual_fc2(residual)
        hidden = self.activation(hidden + self.residual_dropout(residual))
        hidden = self.dropout_512(self.activation(self.norm_512(self.fc_512(hidden))))
        hidden = self.dropout_256(self.activation(self.norm_256(self.fc_256(hidden))))
        hidden = self.dropout_128(self.activation(self.norm_128(self.fc_128(hidden))))
        hidden = self.dropout_64(self.activation(self.norm_64(self.fc_64(hidden))))
        hidden = self.dropout_32(self.activation(self.norm_32(self.fc_32(hidden))))
        return self.output(hidden)


class FrozenSelector(nn.Module):
    def __init__(self, checkpoint=None):
        super().__init__()
        self.network = ResidualMLP()
        self.register_buffer('mean', torch.zeros(2688))
        self.register_buffer('scale', torch.ones(2688))
        self.register_buffer('source_sha256', torch.zeros(32, dtype=torch.uint8))
        if checkpoint is not None:
            path = Path(checkpoint)
            payload = torch.load(path, map_location='cpu', weights_only=False)
            if (payload.get('input_dim') != 2688 or payload.get('num_classes') != 3
                    or payload.get('class_mapping') != CLASS_MAPPING
                    or payload.get('feature_layout') != FEATURE_LAYOUT
                    or payload.get('hidden_dims') != [1024, 512, 256, 128, 64, 32]
                    or payload.get('residual_block_dim') != 1024):
                raise ValueError('Unsupported selector architecture, feature layout or class mapping')
            self.network.load_state_dict(payload['model_state_dict'], strict=True)
            for name, key in (('mean', 'feature_mean'), ('scale', 'feature_scale')):
                value = torch.as_tensor(payload[key], dtype=torch.float32)
                if value.shape != (2688,) or not torch.isfinite(value).all():
                    raise ValueError('Invalid selector ' + key)
                if name == 'scale' and (value <= 0).any():
                    raise ValueError('Selector scales must be positive')
                getattr(self, name).copy_(value)
            self.source_sha256.copy_(torch.tensor(list(hashlib.sha256(path.read_bytes()).digest()), dtype=torch.uint8))
            if any(not torch.isfinite(v).all() for v in self.network.state_dict().values()):
                raise ValueError('Non-finite selector weights')
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    def features(self, peptide, pmask, hla, hmask, tcr, tmask):
        pooled = []
        for hidden, mask, dim in ((hla, hmask, 960), (peptide, pmask, 960), (tcr, tmask, 768)):
            if hidden.shape[-1] != dim or hidden.shape[:2] != mask.shape or not mask.bool().any(1).all():
                raise ValueError('Selector requires complete HLA/peptide/TCR embeddings and valid masks')
            valid = mask.bool().unsqueeze(-1)
            value = hidden.float().masked_fill(~valid, 0).sum(1) / valid.sum(1)
            pooled.append(value)
        x = torch.cat(pooled, -1).half().float()
        x = (x - self.mean) / self.scale
        if not torch.isfinite(x).all():
            raise ValueError('Non-finite selector features')
        return x

    @torch.no_grad()
    def forward(self, peptide, pmask, hla, hmask, tcr, tmask):
        with torch.autocast(device_type=peptide.device.type, enabled=False):
            logits = self.network(self.features(peptide, pmask, hla, hmask, tcr, tmask))
            if not torch.isfinite(logits).all():
                raise ValueError('Non-finite selector logits')
            return logits.argmax(-1) + 1
