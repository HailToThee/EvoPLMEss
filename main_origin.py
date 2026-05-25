from load_feature import load_feature_2
import torch
import torch.nn as nn
from model import Mymodel,Testmodel
from train import train_with_balanced_kfold
import numpy as np
import os
import pickle
from interpretability_analyzer import analyze_and_visualize

def set_seed(seed):
    """设置所有随机种子"""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# ============================================================================
# 🔑 第一步：加载序列数据
# ============================================================================

print("=" * 80)
print("📊 加载序列数据")
print("=" * 80)

with open('./train_test_dset_new.pkl', 'rb') as f:
    sequence_data = pickle.load(f)

print(f"\n加载的数据结构:")
print(f"  类型: {type(sequence_data)}")

if isinstance(sequence_data, dict):
    print(f"  键: {list(sequence_data.keys())}")
    
    if 'train_seq' in sequence_data and 'test_seq' in sequence_data:
        train_seqs = sequence_data['train_seq']
        test_seqs = sequence_data['test_seq']
        
        print(f"\n✅ 找到序列数据:")
        print(f"  训练序列数: {len(train_seqs)}")
        print(f"  测试序列数: {len(test_seqs)}")
        print(f"  第一个训练序列: {train_seqs[0][:50]}...")
        print(f"  第一个测试序列: {test_seqs[0][:50]}...")
    else:
        print(f"❌ 未找到 'train_seq' 或 'test_seq' 键")
        print(f"  可用的键: {list(sequence_data.keys())}")

elif isinstance(sequence_data, (list, tuple)):
    print(f"  长度: {len(sequence_data)}")
    print(f"  第一个元素类型: {type(sequence_data[0])}")

# ============================================================================
# 🔑 第二步：加载特征数据
# ============================================================================

print("\n" + "=" * 80)
print("📊 加载特征数据")
print("=" * 80)

file2 = './esmc_dim1_all.pkl'
file1 = './pssm_all.pkl'

X_all1, X_all2, y_all = load_feature_2(file1, file2)

X_all1 = np.asarray(X_all1, dtype=np.float32)
X_all2 = np.asarray(X_all2, dtype=np.float32)
y_all = np.asarray(y_all, dtype=np.float32)

if X_all1.shape[0] != len(train_seqs) + len(test_seqs):
    print(f"\n⚠️  警告: 特征数({X_all1.shape[0]}) 与序列数({len(train_seqs) + len(test_seqs)}) 不匹配!")
else:
    print(f"\n✅ 数据一致: 特征数 = 序列数 = {X_all1.shape[0]}")

# ============================================================================
# 第三步：模型配置和训练
# ============================================================================

print("\n" + "=" * 80)
print("🤖 模型配置")
print("=" * 80)

embed_size1 = X_all1.shape[2]
embed_size2 = X_all2.shape[1]

dropout_rate, kernel_sizes, channel_nums = 0.0, [5, 9, 13], [128, 128, 128]
lr, batch_size, num_epoch = 5e-5, 4, 100
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

base_path_dir = './try_try'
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

print(f"✅ 模型创建成功")
print(f"  参数数量: {sum(p.numel() for p in model.parameters()):,}")

# ============================================================================
# 第四步：训练模型
# ============================================================================

print("\n" + "=" * 80)
print("🚀 开始训练")
print("=" * 80)

model = Testmodel(
    emb_dim1=embed_size1,
    emb_dim2=embed_size2,
    channel_sizes=channel_nums,
    kernel_sizes=kernel_sizes,
    dropout_rate=dropout_rate,
    max_len=800)
total_params = sum(p.numel() for p in model.parameters())

# 仅计算需要梯度更新（即参与训练）的参数

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"模型的总参数量: {total_params:,}")
print(f"可训练的参数量: {trainable_params:,}") 
# 🔑 传入序列数据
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
    train_seqs=train_seqs,    # 🔑 新增
    test_seqs=test_seqs,      # 🔑 新增
    num_epoch=num_epoch,
    batch_size=batch_size,
    lr=lr,
    save_dir=base_path_dir,
    gamma=1.875,
    device=device,
)

print("\n" + "=" * 60)
for metric, (mean_val, std_val) in summary.items():
    print(f"{metric}: {mean_val:.6f} ± {std_val:.6f}")
print("=" * 60)