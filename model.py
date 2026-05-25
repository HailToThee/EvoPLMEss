import torch
import torch.nn as nn
import torch.nn.functional as F

class GlobalMaxPool1d(nn.Module):
    """全局最大池化"""
    def __init__(self):
        super().__init__()
    
    def forward(self, x):
        # x: (B, C, L) → (B, C)
        return F.max_pool1d(x, kernel_size=x.shape[2])


class OnewayPSSM(nn.Module):
    def __init__(self, emb_dim, channel_sizes, kernel_sizes, dropout_rate):
        super(OnewayPSSM, self).__init__()
        assert len(channel_sizes) == len(kernel_sizes)
        
        self.convs = nn.ModuleList([
            nn.Conv1d(emb_dim, c, k, padding=k // 2) for c, k in zip(channel_sizes, kernel_sizes)
        ])
        
        total_channels = sum(channel_sizes)
        num_heads = min(8, total_channels)
        if total_channels % num_heads != 0:
            num_heads = max([h for h in range(1, min(8, total_channels) + 1) if total_channels % h == 0])
        
        self.global_maxpool = GlobalMaxPool1d()
        
        self.attn = nn.MultiheadAttention(
            embed_dim=total_channels,
            num_heads=num_heads,
            dropout=dropout_rate,
            batch_first=False
        )
        
        # ✅ 修复：Classifier输入应该是 total_channels
        self.classifier = nn.Sequential(
            nn.Linear(total_channels, total_channels),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(total_channels, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 1)
        )
        self.dropout_rate = dropout_rate
        self.use_sigmoid = True

    def forward(self, x, sequence_lengths=None, return_attn_weights=False, **kwargs):
        B, L, _ = x.shape
        x = x.transpose(1, 2)  # (B, emb_dim, L)
        
        # CNN
        out = torch.cat([F.relu(conv(x)) for conv in self.convs], dim=1)  # (B, C, L)
        out = F.dropout(out, p=self.dropout_rate, training=self.training)
        out = out.permute(2, 0, 1)  # (L, B, C)

        attn_out, attn_weights = self.attn(out, out, out, key_padding_mask=None)
        
        # 使用全局最大池化
        attn_out_for_pool = attn_out.permute(1, 2, 0)  # (B, C, L)
        feat = self.global_maxpool(attn_out_for_pool)  # (B, C, 1)
        feat = feat.squeeze(-1)  # (B, C)

        # Classifier
        logits = self.classifier(feat)
        output = torch.sigmoid(logits) if self.use_sigmoid else logits

        if 'return_attn_output' in kwargs and kwargs['return_attn_output']:
            return output, attn_out

        if return_attn_weights:
            return output, attn_weights
        
        return output


class Mymodel(nn.Module):
    def __init__(self, emb_dim1, emb_dim2, channel_sizes, kernel_sizes, dropout_rate):
        super(Mymodel, self).__init__()
        assert len(channel_sizes) == len(kernel_sizes)
        
        # CNN分支
        self.convs1 = nn.ModuleList([
            nn.Conv1d(emb_dim1, c, k, padding=k//2) for c, k in zip(channel_sizes, kernel_sizes)
        ])
        self.convs2 = nn.ModuleList([
            nn.Conv1d(emb_dim2, c, k, padding=k//2) for c, k in zip(channel_sizes, kernel_sizes)
        ])

        total_channels = sum(channel_sizes)
        fused_embed_dim = total_channels * 2  # 768

        def get_num_heads(dim):
            num_heads = min(8, dim)
            if dim % num_heads != 0:
                num_heads = max([h for h in range(1, min(8, dim) + 1) if dim % h == 0])
            return num_heads

        self.global_maxpool = GlobalMaxPool1d()

        self.shared_attn = nn.MultiheadAttention(
            embed_dim=fused_embed_dim,
            num_heads=get_num_heads(fused_embed_dim),
            dropout=dropout_rate,
            batch_first=False
        )

        # ✅ 修复：Classifier输入应该是 fused_embed_dim (768)
        self.classifier = nn.Sequential(
            nn.Linear(fused_embed_dim, fused_embed_dim),  # ✅ 改为 fused_embed_dim
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(fused_embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 1)
        )
        self.dropout_rate = dropout_rate
        self.use_sigmoid = True

    def forward(self, x1, x2, sequence_lengths=None, return_attn_weights=False, **kwargs):
        B, L, _ = x1.shape
        
        # Branch 1 (CNNs)
        x1 = x1.transpose(1, 2)
        out1 = torch.cat([F.relu(conv(x1)) for conv in self.convs1], dim=1)
        out1 = F.dropout(out1, p=self.dropout_rate, training=self.training)
        out1 = out1.permute(2, 0, 1)  # (L, B, C)

        # Branch 2 (CNNs)
        x2 = x2.transpose(1, 2)
        out2 = torch.cat([F.relu(conv(x2)) for conv in self.convs2], dim=1)
        out2 = F.dropout(out2, p=self.dropout_rate, training=self.training)
        out2 = out2.permute(2, 0, 1)  # (L, B, C)
        
        # 融合
        fused_cnn_out = torch.cat([out1, out2], dim=-1)  # (L, B, 2C)

        # Attention
        shared_attn_out, shared_attn_weights = self.shared_attn(
            fused_cnn_out, fused_cnn_out, fused_cnn_out, 
            key_padding_mask=None
        )  # (L, B, 2C)

        # 全局最大池化
        attn_out_for_pool = shared_attn_out.permute(1, 2, 0)  # (B, 2C, L)
        final_feat = self.global_maxpool(attn_out_for_pool)  # (B, 2C, 1)
        final_feat = final_feat.squeeze(-1)  # (B, 2C)

        # Classifier
        logits = self.classifier(final_feat)
        output = torch.sigmoid(logits) if self.use_sigmoid else logits

        if 'return_attn_outputs' in kwargs and kwargs['return_attn_outputs']:
            return output, shared_attn_out
        
        if return_attn_weights:
            return output, shared_attn_weights
            
        return output


class OnewayESMC(OnewayPSSM):
    """与OnewayPSSM结构相同，仅名称不同以区分用途"""
    pass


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
        pssm_features = pssm_features.transpose(1, 2)  # (B, L, 384)
        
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
        

class OnlyPSSMModel(nn.Module):
    def __init__(self, emb_dim1, kernel_sizes, channel_sizes, dropout_rate):
        super().__init__()
        self.pooling = GlobalMaxPool1d()
        self.dropout = nn.Dropout(dropout_rate)
        self.convs = nn.ModuleList()
        for c, k in zip(channel_sizes, kernel_sizes):
            self.convs.append(nn.Conv1d(in_channels=emb_dim1, out_channels=c, kernel_size=k))
        self.decoder = nn.Sequential(
            nn.Linear(sum(channel_sizes), 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)
        # b,d,l->b,c,l-k-1->b,c,1->b,c->
        encoding = torch.cat([self.pooling(F.relu(conv(x))).squeeze(-1) for conv in self.convs], dim=1)
        outputs = self.decoder(self.dropout(encoding))
        return outputs.view(-1)


# ============ 消融实验2: 仅使用ESMC ============
class OnlyESMCModel(nn.Module):
    """消融实验：只使用ESMC全局特征，不使用PSSM"""
    def __init__(self, emb_dim2, dropout_rate):
        super().__init__()
        self.emb_dim2 = emb_dim2
        self.dropout_rate = dropout_rate
        
        # ESMC特征处理
        self.encoder = nn.Sequential(
            nn.Linear(emb_dim2, 384),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(384, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 1)
        )
    
    def forward(self, x, **kwargs):
        """
        x1: 忽略（保持接口一致）
        x2: (B, emb_dim2) - ESMC全局特征
        """
        # ESMC编码
        features = self.encoder(x)  # (B, 384)
        
        # 分类
        logits = self.classifier(features)
        return torch.sigmoid(logits).view(-1)


# ============ 消融实验3: 简单拼接（无注意力） ============
class SimpleConcatModel(nn.Module):
    """消融实验：简单拼接PSSM和ESMC，不使用跨模态注意力"""
    def __init__(self, emb_dim1, emb_dim2, channel_sizes, kernel_sizes, dropout_rate):
        super().__init__()
        self.emb_dim1 = emb_dim1
        self.emb_dim2 = emb_dim2
        
        # Multi-scale CNNs for PSSM
        self.convs = nn.ModuleList([
            nn.Conv1d(emb_dim1, c, k, padding=k // 2) 
            for c, k in zip(channel_sizes, kernel_sizes)
        ])
        
        total_channels = sum(channel_sizes)  # 384
        
        # ESMC编码器
        self.esmc_encoder = nn.Sequential(
            nn.Linear(emb_dim2, total_channels),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        )
        
        self.dropout_rate = dropout_rate
        
        # Classifier (输入维度为两个特征拼接: 384 + 384 = 768)
        self.classifier = nn.Sequential(
            nn.Linear(total_channels * 2, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 1)
        )
    
    def forward(self, x1, x2, **kwargs):
        """
        x1: (B, L, emb_dim1) - PSSM序列特征
        x2: (B, emb_dim2)    - ESMC全局特征
        """
        B, L, D = x1.shape
        
        # 1. PSSM经过多尺度CNN
        x1 = x1.transpose(1, 2)
        conv_outs = [F.relu(conv(x1)) for conv in self.convs]
        pssm_features = torch.cat(conv_outs, dim=1)  # (B, 384, L)
        
        # 全局平均池化
        pssm_pooled = pssm_features.mean(dim=2)  # (B, 384)
        
        # 2. ESMC编码
        esmc_features = self.esmc_encoder(x2)  # (B, 384)
        
        # 3. 简单拼接（无注意力）
        concat_features = torch.cat([pssm_pooled, esmc_features], dim=-1)  # (B, 768)
        
        # 4. 分类
        logits = self.classifier(concat_features)
        return torch.sigmoid(logits).view(-1)
