"""
改进的训练脚本 - 不使用sequence_lengths mask
支持全局最大池化和无mask的注意力机制
解决 Fold 2 被 OOM 杀死的问题
"""

import os
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from sklearn import metrics
import warnings
import pickle
import torch.nn.functional as F

warnings.filterwarnings('ignore')

# ==============================
# ✅ 修改后的 Dataset：共享全局数组 + 索引
# ==============================
class ProteinFeatureDataset(Dataset):
    def __init__(self, X1_global, X2_global, y_global, indices):
        """
        不复制特征数据，仅保存对全局数组的引用和本地索引
        注意：移除了seq_lengths_global，因为训练时不再需要sequence_lengths
        """
        self.X1_global = X1_global      # shape: (N_total, L, D1)
        self.X2_global = X2_global      # shape: (N_total, L, D2)
        self.y_global = y_global        # shape: (N_total,)
        self.indices = np.asarray(indices, dtype=np.int64)  # 本地索引列表

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        global_idx = self.indices[idx]
        # 每次只加载一个样本到内存
        x1 = torch.from_numpy(self.X1_global[global_idx]).float()
        x2 = torch.from_numpy(self.X2_global[global_idx]).float()
        y = torch.tensor(self.y_global[global_idx], dtype=torch.float32)
        return x1, x2, y


# ==============================
# 模型权重初始化
# ==============================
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


# ==============================
# 评估指标
# ==============================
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


# ==============================
# Focal Loss
# ==============================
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


# ==============================
# ✅ 修改：自定义 collate 函数（无sequence_lengths）
# ==============================
def collate_fn_no_length(batch):
    """
    不包含sequence_lengths的collate函数
    因为我们不再在训练时使用mask
    """
    x1_list, x2_list, y_list = zip(*batch)
    return (
        torch.stack(x1_list),
        torch.stack(x2_list),
        torch.stack(y_list)
    )


# ==============================
# ✅ 修改：单 fold 训练（无sequence_lengths参数）
# ==============================
def train_single_fold_dual_input(
    model, 
    train_dataset, 
    early_stop_dataset,
    val_dataset,
    num_epoch, batch_size, lr, 
    device, gamma=0, early_stop_ratio=0.1
):
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        pin_memory=True,
        num_workers=0,
        collate_fn=collate_fn_no_length  # ✅ 使用新的collate函数
    )
    early_stop_loader = DataLoader(
        early_stop_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        pin_memory=True,
        num_workers=0,
        collate_fn=collate_fn_no_length
    )

    # 获取训练标签用于 pos_weight
    if isinstance(train_dataset, Subset):
        y_train_np = train_dataset.dataset.y_global[train_dataset.dataset.indices]
    else:
        y_train_np = train_dataset.y_global[train_dataset.indices]
    num_pos = np.sum(y_train_np == 1)
    num_neg = np.sum(y_train_np == 0)
    pos_weight = float(num_neg / num_pos) if num_pos > 0 else 1.0

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=lr, weight_decay=0.01
    )
    loss_fn = FocalLoss(gamma, pos_weight, logits=False, reduction='mean')

    patience = 10
    count = 0
    best_early_stop_auc = 0.0
    best_model_state = None

    for epoch in range(num_epoch):
        model.train()
        train_loss = 0.0
        
        # ✅ 关键修改：不传sequence_lengths
        for X1, X2, y in train_loader:
            X1, X2, y = X1.to(device), X2.to(device), y.to(device)
            optimizer.zero_grad()
            # 不传 sequence_lengths 参数
            output = model(X1, X2).view(-1)
            loss = loss_fn(output, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            early_stop_scores_list = []
            early_stop_trues_list = []
            
            # ✅ 关键修改：不传sequence_lengths
            for X1, X2, y in early_stop_loader:
                X1, X2 = X1.to(device), X2.to(device)
                output = model(X1, X2).view(-1)
                early_stop_scores_list.append(output.cpu().numpy())
                early_stop_trues_list.append(y.numpy())
                val_loss += loss_fn(output, y.to(device)).item()

            early_stop_scores = np.concatenate(early_stop_scores_list)
            early_stop_trues = np.concatenate(early_stop_trues_list)
            _, _, _, _, _, early_stop_auc, _, _, _, _, _ = compute_metrics(early_stop_trues, early_stop_scores)
            
        print(f'Epoch {epoch + 1}/{num_epoch} - Train Loss: {train_loss / len(train_loader):.6f} - Val Loss: {val_loss / len(early_stop_loader):.6f} - Early Stop AUC: {early_stop_auc:.6f}')
        
        if early_stop_auc > best_early_stop_auc:
            count = 0
            best_early_stop_auc = early_stop_auc
            best_model_state = {k: v.cpu() for k, v in model.state_dict().items()}
            print(f'  ✅ New best early stop AUC: {best_early_stop_auc:.6f}')
        else:
            count += 1
            if count >= patience:
                print(f'  ⏹️  Early stopping at epoch {epoch + 1}')
                break

    return best_model_state, best_early_stop_auc


# ==============================
# 平衡 CV 划分
# ==============================
def create_balanced_cv_splits(y_all, n_splits=5, random_state=42):
    np.random.seed(random_state)
    pos_indices = np.where(y_all == 1)[0]
    neg_indices = np.where(y_all == 0)[0]
    
    n_pos = len(pos_indices)
    n_neg = len(neg_indices)
    
    print(f"\n{'='*70}")
    print(f"📊 创建平衡交叉验证划分")
    print(f"{'='*70}")
    print(f"总正样本数: {n_pos}")
    print(f"总负样本数: {n_neg}")
    
    np.random.shuffle(pos_indices)
    np.random.shuffle(neg_indices)
    
    pos_splits = np.array_split(pos_indices, n_splits)
    pos_split_sizes = [len(split) for split in pos_splits]
    print(f"\n正样本每折数量: {pos_split_sizes}")
    
    total_neg_needed = sum(pos_split_sizes)
    if total_neg_needed > n_neg:
        raise ValueError(f"负样本数量不足！需要 {total_neg_needed} 个，但只有 {n_neg} 个")
    
    neg_splits = []
    neg_start = 0
    for pos_size in pos_split_sizes:
        neg_end = neg_start + pos_size
        neg_splits.append(neg_indices[neg_start:neg_end])
        neg_start = neg_end
    
    cv_splits = []
    for i in range(n_splits):
        val_pos = pos_splits[i]
        val_neg = neg_splits[i]
        val_idx = np.concatenate([val_pos, val_neg])
        
        train_pos = np.concatenate([pos_splits[j] for j in range(n_splits) if j != i])
        train_neg_used = np.concatenate([neg_splits[j] for j in range(n_splits) if j != i])
        remaining_neg = neg_indices[neg_start:]
        train_neg = np.concatenate([train_neg_used, remaining_neg])
        train_idx = np.concatenate([train_pos, train_neg])
        
        cv_splits.append((train_idx, val_idx))
        
        print(f"\nFold {i+1}:")
        print(f"  验证集: {len(val_idx)} 样本 (正: {len(val_pos)}, 负: {len(val_neg)})")
        print(f"  训练集: {len(train_idx)} 样本 (正: {len(train_pos)}, 负: {len(train_neg)})")
    
    print(f"{'='*70}\n")
    return cv_splits


# ==============================
# ✅ 修改：主训练函数（无sequence_lengths）
# ==============================
def train_with_balanced_kfold(
    model_class,
    model_args,
    X_all1, X_all2, y_all,
    train_seqs, test_seqs,
    num_epoch, batch_size, lr, save_dir,
    gamma, device, n_splits=5, random_state=42,
    early_stop_ratio=0.1
):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    cv_splits = create_balanced_cv_splits(y_all, n_splits, random_state)

    fold_results = {k: [] for k in ['val_acc', 'val_f1', 'val_pre', 'val_rec', 'val_mcc', 'val_auc', 'val_aupr']}
    fold_results.update({'val_trues': [], 'val_scores': []})
    fold_models = []
    fold_val_aucs = []

    # 全局特征和标签（不再复制！）
    X1_global = X_all1
    X2_global = X_all2
    y_global = y_all

    for fold, (train_idx, val_idx) in enumerate(cv_splits, 1):
        print(f"\n{'='*70}")
        print(f"🔄 Fold {fold}/{n_splits}")
        print(f"{'='*70}")

        n_train = len(train_idx)
        n_val = len(val_idx)
        print(f"总训练集: {n_train} 样本 (正: {np.sum(y_global[train_idx])}, 负: {n_train - np.sum(y_global[train_idx])})")
        print(f"验证集: {n_val} 样本 (正: {np.sum(y_global[val_idx])}, 负: {n_val - np.sum(y_global[val_idx])})")

        # ✅ 关键：创建 Dataset 时不包含sequence_lengths
        full_train_dataset = ProteinFeatureDataset(
            X1_global, X2_global, y_global, train_idx
        )

        # 划分训练集和早停集（仅划分索引）
        n_early_stop = int(n_train * early_stop_ratio)
        perm = np.random.permutation(n_train)
        early_stop_local_idx = perm[:n_early_stop]
        train_local_idx = perm[n_early_stop:]

        # 映射回全局索引
        early_stop_global_idx = train_idx[early_stop_local_idx]
        train_global_idx = train_idx[train_local_idx]

        train_dataset = ProteinFeatureDataset(X1_global, X2_global, y_global, train_global_idx)
        early_stop_dataset = ProteinFeatureDataset(X1_global, X2_global, y_global, early_stop_global_idx)
        val_dataset = ProteinFeatureDataset(X1_global, X2_global, y_global, val_idx)

        # 实例化模型
        model = model_class(**model_args).to(device)
        model.apply(init_model_weights)

        print("\n🚀 训练中...")
        best_model_state, best_early_stop_auc = train_single_fold_dual_input(
            model, train_dataset, early_stop_dataset, val_dataset,
            num_epoch, batch_size, lr, device, gamma, early_stop_ratio
        )

        fold_models.append(best_model_state)

        # 评估验证集
        model.load_state_dict(best_model_state)
        model.eval()
        val_loader = DataLoader(
            val_dataset, 
            batch_size=batch_size, 
            shuffle=False, 
            pin_memory=True,
            num_workers=0,
            collate_fn=collate_fn_no_length
        )

        with torch.no_grad():
            val_scores_list = []
            val_trues_list = []
            
            # ✅ 关键修改：不传sequence_lengths
            for X1, X2, y in val_loader:
                X1, X2 = X1.to(device), X2.to(device)
                output = model(X1, X2).view(-1)
                val_scores_list.append(output.cpu().numpy())
                val_trues_list.append(y.numpy())

            val_scores = np.concatenate(val_scores_list)
            val_trues = np.concatenate(val_trues_list)

        val_acc, val_f1, val_pre, val_rec, val_mcc, val_auc, val_aupr, _, _, _, _ = compute_metrics(
            val_trues, val_scores, threshold=0.5
        )

        for k, v in zip(['val_acc', 'val_f1', 'val_pre', 'val_rec', 'val_mcc', 'val_auc', 'val_aupr'], 
                        [val_acc, val_f1, val_pre, val_rec, val_mcc, val_auc, val_aupr]):
            fold_results[k].append(v)
        fold_results['val_trues'].append(val_trues)
        fold_results['val_scores'].append(val_scores)
        fold_val_aucs.append(val_auc)

        print(f"\n📊 Fold {fold} 验证集结果:")
        print(f"  ACC:       {val_acc:.6f}")
        print(f"  F1:        {val_f1:.6f}")
        print(f"  Precision: {val_pre:.6f}")
        print(f"  Recall:    {val_rec:.6f}")
        print(f"  MCC:       {val_mcc:.6f}")
        print(f"  AUC:       {val_auc:.6f} ⭐")
        print(f"  AUPR:      {val_aupr:.6f}")

        # 保存模型
        fold_dir = os.path.join(save_dir, f'fold_{fold}')
        os.makedirs(fold_dir, exist_ok=True)
        torch.save(best_model_state, os.path.join(fold_dir, f'model_valauc_{val_auc:.3f}.pkl'))

        # ✅ 显式释放内存（重要！）
        del model, train_dataset, early_stop_dataset, val_dataset, val_loader
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    # 汇总结果
    print(f"\n{'='*70}")
    print(f"📊 {n_splits}折平衡交叉验证平均结果")
    print(f"{'='*70}\n")

    cv_summary = {}
    for metric, values in fold_results.items():
        if metric in ['val_trues', 'val_scores']:
            continue
        mean_val = np.mean(values)
        std_val = np.std(values)
        cv_summary[metric] = (mean_val, std_val)
        metric_name = metric.replace('val_', '').upper()
        print(f"{metric_name:10s}: {mean_val:.6f} ± {std_val:.6f}")

    best_fold_idx = np.argmax(fold_val_aucs)
    best_fold = best_fold_idx + 1
    print(f"\n🏆 最佳模型: Fold {best_fold} (验证集AUC: {fold_val_aucs[best_fold_idx]:.6f})")

    best_model_path = os.path.join(save_dir, f'best_model_fold{best_fold}_auc_{fold_val_aucs[best_fold_idx]:.3f}.pkl')
    torch.save(fold_models[best_fold_idx], best_model_path)
    print(f"✅ 最佳模型已保存: {best_model_path}")

    summary_file = os.path.join(save_dir, 'complete_results.pkl')
    with open(summary_file, 'wb') as f:
        pickle.dump({
            'cv_fold_results': fold_results,
            'cv_summary': cv_summary,
            'fold_val_aucs': fold_val_aucs,
            'best_fold': best_fold,
            'n_splits': n_splits,
            'random_state': random_state,
        }, f)

    print(f"📁 完整结果已保存: {summary_file}")
    print(f"\n{'='*70}")
    print(f"✅ 所有结果已保存到: {save_dir}")
    print(f"{'='*70}\n")

    return cv_summary, fold_results