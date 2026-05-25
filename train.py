import os
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
import warnings
import pickle
import torch.nn.functional as F
from utils import ProteinFeatureDataset, init_model_weights, compute_metrics, FocalLoss, collate_fn_no_length

warnings.filterwarnings('ignore')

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
        collate_fn=collate_fn_no_length
    )
    early_stop_loader = DataLoader(
        early_stop_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        pin_memory=True,
        num_workers=0,
        collate_fn=collate_fn_no_length
    )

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
        for X1, X2, y in train_loader:
            X1, X2, y = X1.to(device), X2.to(device), y.to(device)
            optimizer.zero_grad()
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
            print(f'New best early stop AUC: {best_early_stop_auc:.6f}')
        else:
            count += 1
            if count >= patience:
                print(f'Early stopping at epoch {epoch + 1}')
                break

    return best_model_state, best_early_stop_auc

def create_balanced_cv_splits(y_all, n_splits=5, random_state=42):
    np.random.seed(random_state)
    pos_indices = np.where(y_all == 1)[0]
    neg_indices = np.where(y_all == 0)[0]
    
    n_pos = len(pos_indices)
    n_neg = len(neg_indices)
    
    np.random.shuffle(pos_indices)
    np.random.shuffle(neg_indices)
    
    pos_splits = np.array_split(pos_indices, n_splits)
    pos_split_sizes = [len(split) for split in pos_splits]
    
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
    
    print(f"{'='*70}\n")
    return cv_splits

def train_with_balanced_kfold(
    model_class,
    model_args,
    X_all1, X_all2, y_all,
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

    X1_global = X_all1
    X2_global = X_all2
    y_global = y_all

    for fold, (train_idx, val_idx) in enumerate(cv_splits, 1):
        print(f"Fold {fold}/{n_splits}")

        n_train = len(train_idx)
        n_val = len(val_idx)

        full_train_dataset = ProteinFeatureDataset(
            X1_global, X2_global, y_global, train_idx
        )

        n_early_stop = int(n_train * early_stop_ratio)
        perm = np.random.permutation(n_train)
        early_stop_local_idx = perm[:n_early_stop]
        train_local_idx = perm[n_early_stop:]

        early_stop_global_idx = train_idx[early_stop_local_idx]
        train_global_idx = train_idx[train_local_idx]

        train_dataset = ProteinFeatureDataset(X1_global, X2_global, y_global, train_global_idx)
        early_stop_dataset = ProteinFeatureDataset(X1_global, X2_global, y_global, early_stop_global_idx)
        val_dataset = ProteinFeatureDataset(X1_global, X2_global, y_global, val_idx)

        model = model_class(**model_args).to(device)
        model.apply(init_model_weights)

        print("\nTraining")
        best_model_state, best_early_stop_auc = train_single_fold_dual_input(
            model, train_dataset, early_stop_dataset, val_dataset,
            num_epoch, batch_size, lr, device, gamma, early_stop_ratio
        )

        fold_models.append(best_model_state)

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

        print(f"\nFold {fold} Result:")
        print(f"  ACC:       {val_acc:.6f}")
        print(f"  F1:        {val_f1:.6f}")
        print(f"  Precision: {val_pre:.6f}")
        print(f"  Recall:    {val_rec:.6f}")
        print(f"  MCC:       {val_mcc:.6f}")
        print(f"  AUC:       {val_auc:.6f} ")
        print(f"  AUPR:      {val_aupr:.6f}")

        fold_dir = os.path.join(save_dir, f'fold_{fold}')
        os.makedirs(fold_dir, exist_ok=True)
        torch.save(best_model_state, os.path.join(fold_dir, f'model_valauc_{val_auc:.3f}.pkl'))

        del model, train_dataset, early_stop_dataset, val_dataset, val_loader
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    print(f"{n_splits} result(mean)")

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
    print(f"\nbest model: Fold {best_fold} (val AUC: {fold_val_aucs[best_fold_idx]:.6f})")

    best_model_path = os.path.join(save_dir, f'best_model_fold{best_fold}_auc_{fold_val_aucs[best_fold_idx]:.3f}.pkl')
    torch.save(fold_models[best_fold_idx], best_model_path)
    print(f"best model has been saved: {best_model_path}")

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

    print(f"full summary have been saved : {summary_file}")
    print(f"\n{'='*70}")
    print(f"full results have been saved to: {save_dir}")
    print(f"{'='*70}\n")

    return cv_summary, fold_results