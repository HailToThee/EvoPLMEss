from utils import load_feature_2
import torch
import torch.nn as nn
from model import Testmodel
from train import train_with_balanced_kfold
import numpy as np
import os

def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

file2 = './esmc_dim1_all.pkl'
file1 = './pssm_all.pkl'

X_all1, X_all2, y_all = load_feature_2(file1, file2)

X_all1 = np.asarray(X_all1, dtype=np.float32)
X_all2 = np.asarray(X_all2, dtype=np.float32)
y_all = np.asarray(y_all, dtype=np.float32)

embed_size1 = X_all1.shape[2]
embed_size2 = X_all2.shape[1]

dropout_rate, kernel_sizes, channel_nums = 0.0, [5, 9, 13], [128, 128, 128]
lr, batch_size, num_epoch = 5e-5, 4, 100
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

base_path_dir = './results'
if not os.path.exists(base_path_dir):
    os.makedirs(base_path_dir)

model = Testmodel(
    emb_dim1=embed_size1,
    emb_dim2=embed_size2,
    channel_sizes=channel_nums,
    kernel_sizes=kernel_sizes,
    dropout_rate=dropout_rate,
    max_len=800
)

print(f"model has been initialized")
print(f"total parameters: {sum(p.numel() for p in model.parameters()):,}")
model = Testmodel(
    emb_dim1=embed_size1,
    emb_dim2=embed_size2,
    channel_sizes=channel_nums,
    kernel_sizes=kernel_sizes,
    dropout_rate=dropout_rate,
    max_len=800)
total_params = sum(p.numel() for p in model.parameters())


trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

summary, fold_results = train_with_balanced_kfold(
    model_class=Testmodel,
    model_args={
        'emb_dim1': embed_size1,
        'emb_dim2': embed_size2,
        'channel_sizes': channel_nums,
        'kernel_sizes': kernel_sizes,
        'dropout_rate': dropout_rate,
        'max_len': 800
    },
    X_all1=X_all1,
    X_all2=X_all2,
    y_all=y_all,
    num_epoch=num_epoch,
    batch_size=batch_size,
    lr=lr,
    save_dir=base_path_dir,
    gamma=1.875,
    device=device,
)

for metric, (mean_val, std_val) in summary.items():
    print(f"{metric}: {mean_val:.6f} ± {std_val:.6f}")