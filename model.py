import torch
import torch.nn as nn
import torch.nn.functional as F

class Testmodel(nn.Module):
    def __init__(self, emb_dim1, emb_dim2, channel_sizes, kernel_sizes, dropout_rate, max_len=800):
        super().__init__()
        self.emb_dim1 = emb_dim1
        self.emb_dim2 = emb_dim2
        self.convs = nn.ModuleList([
            nn.Conv1d(emb_dim1, c, k, padding=k // 2) 
            for c, k in zip(channel_sizes, kernel_sizes)
        ])
        
        total_channels = sum(channel_sizes)  # 384
        self.esmc_encoder = nn.Sequential(
            nn.Linear(emb_dim2, total_channels),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        )
        self.cross_attn = nn.Sequential(
            nn.Linear(total_channels, total_channels // 2),
            nn.Tanh(),
            nn.Linear(total_channels // 2, 1)
        )
        
        self.dropout_rate = dropout_rate
        self.layernorm = nn.LayerNorm(total_channels)

        self.classifier = nn.Sequential(
            nn.Linear(total_channels, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 1)
        )

    def forward(self, x1, x2, return_attn_weights=False, **kwargs):
        B, L, D = x1.shape
        x1 = x1.transpose(1, 2)  # (B, D, L)
        conv_outs = [F.relu(conv(x1)) for conv in self.convs]
        pssm_features = torch.cat(conv_outs, dim=1)  # (B, 384, L)
        pssm_features = pssm_features.transpose(1, 2)
        
        esmc_features = self.esmc_encoder(x2)  # (B, 384)
        esmc_expanded = esmc_features.unsqueeze(1).expand(-1, L, -1)  # (B, L, 384)
        
        combined = pssm_features * esmc_expanded  # (B, L, 384)
 
        attn_scores = self.cross_attn(combined).squeeze(-1)  # (B, L)
        attn_weights = F.softmax(attn_scores, dim=1)  # (B, L)
        
        weighted_pssm = (pssm_features * attn_weights.unsqueeze(-1)).sum(dim=1)  # (B, 384)
        
        fused_features = weighted_pssm # (B, 384)
        logits = self.classifier(fused_features)
        
        if return_attn_weights:
            return torch.sigmoid(logits).view(-1), attn_scores
        else:
            return torch.sigmoid(logits).view(-1)