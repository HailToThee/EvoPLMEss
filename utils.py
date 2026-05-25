import torch
from torch.utils.data import Dataset
import torch.nn as nn
import numpy as np
from sklearn import metrics
import pickle
import torch.nn.functional as F

class ProteinFeatureDataset(Dataset):
    def __init__(self, X1_global, X2_global, y_global, indices):
        self.X1_global = X1_global      # shape: (N_total, L, D1)
        self.X2_global = X2_global      # shape: (N_total, L, D2)
        self.y_global = y_global        # shape: (N_total,)
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        global_idx = self.indices[idx]
        x1 = torch.from_numpy(self.X1_global[global_idx]).float()
        x2 = torch.from_numpy(self.X2_global[global_idx]).float()
        y = torch.tensor(self.y_global[global_idx], dtype=torch.float32)
        return x1, x2, y

def init_model_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Conv1d):
        nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.MultiheadAttention):
        nn.init.xavier_uniform_(m.in_proj_weight)
        if m.in_proj_bias is not None:
            nn.init.constant_(m.in_proj_bias, 0)
        nn.init.xavier_uniform_(m.out_proj.weight)
        if m.out_proj.bias is not None:
            nn.init.constant_(m.out_proj.bias, 0)


def compute_metrics(all_trues, all_scores, threshold=0.5):
    all_preds = (all_scores >= threshold)
    acc = metrics.accuracy_score(all_trues, all_preds)
    pre = metrics.precision_score(all_trues, all_preds)
    rec = metrics.recall_score(all_trues, all_preds)
    f1 = metrics.f1_score(all_trues, all_preds)
    mcc = metrics.matthews_corrcoef(all_trues, all_preds)
    fpr, tpr, _ = metrics.roc_curve(all_trues, all_scores)
    AUC = metrics.auc(fpr, tpr)
    p, r, _ = metrics.precision_recall_curve(all_trues, all_scores)
    AUPR = metrics.auc(r, p)
    return acc, f1, pre, rec, mcc, AUC, AUPR, fpr, tpr, p, r


class FocalLoss(nn.Module):
    def __init__(self, gamma=0, pos_weight=1, logits=False, reduction='sum', name='FocalLoss'):
        super(FocalLoss, self).__init__()
        self.name = name
        self.gamma = gamma
        self.weight = pos_weight
        self.logits = logits
        self.reduce = reduction
    
    def forward(self, inputs, targets):
        if self.logits:
            BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
            p = torch.sigmoid(inputs)
        else:
            BCE_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
            p = inputs
        pt = p * targets + (1 - p) * (1 - targets)
        focal_loss = BCE_loss * ((1 - pt) ** self.gamma)
        weight = self.weight * targets + 1 - targets
        focal_loss = weight * focal_loss
        if self.reduce == 'mean':
            return torch.mean(focal_loss)
        elif self.reduce == 'sum':
            return torch.sum(focal_loss)
        else:
            return focal_loss

def collate_fn_no_length(batch):
    x1_list, x2_list, y_list = zip(*batch)
    return (
        torch.stack(x1_list),
        torch.stack(x2_list),
        torch.stack(y_list)
    )

def load_feature_2(file1, file2):
    with open(file1, 'rb') as f:
        data1 = pickle.load(f)
    with open(file2, 'rb') as f:
        data2 = pickle.load(f)
    X_all1 = data1['X_all']
    y_all = data1['y_all']
    X_all2 = data2['X_all']
    return X_all1, X_all2, y_all