import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils import shuffle
import joblib
import os

# ==========================================
# 0. 全局设置
# ==========================================
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 10
plt.rcParams['figure.dpi'] = 300


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(42)


# ==========================================
# 1. 物理约束 Loss (保持不变)
# ==========================================
class PhysicsInformedLoss(nn.Module):
    def __init__(self, scaler_mean, scaler_scale, lambda_phy=0.5, lambda_pos=0.05):
        super(PhysicsInformedLoss, self).__init__()
        self.mse = nn.MSELoss()
        self.register_buffer('mean', torch.tensor(scaler_mean, dtype=torch.float32))
        self.register_buffer('scale', torch.tensor(scaler_scale, dtype=torch.float32))
        self.lambda_phy = lambda_phy
        self.lambda_pos = lambda_pos

    def forward(self, predictions_norm, targets_norm, epoch_weight=1.0):
        mse_loss = self.mse(predictions_norm, targets_norm)

        if epoch_weight <= 0:
            zero_tensor = torch.tensor(0.0, device=predictions_norm.device)
            return mse_loss, mse_loss, zero_tensor, zero_tensor

        pred_phys = predictions_norm * self.scale + self.mean
        E1, E2, E3 = pred_phys[:, 6], pred_phys[:, 7], pred_phys[:, 8]
        nu12, nu13, nu23 = pred_phys[:, 12], pred_phys[:, 13], pred_phys[:, 14]

        moduli = pred_phys[:, 6:12]
        loss_non_neg = torch.mean(torch.relu(-moduli) ** 2)

        eps = 1e-4
        E1_s, E2_s, E3_s = torch.abs(E1) + eps, torch.abs(E2) + eps, torch.abs(E3) + eps
        nu21 = nu12 * E2_s / E1_s
        nu31 = nu13 * E3_s / E1_s
        nu32 = nu23 * E3_s / E2_s
        delta = 1.0 - (nu12 * nu21) - (nu23 * nu32) - (nu31 * nu13) - (2.0 * nu12 * nu23 * nu31)
        loss_definite = torch.mean(torch.relu(0.001 - delta) ** 2)

        total_loss = mse_loss + epoch_weight * (self.lambda_phy * loss_non_neg + self.lambda_pos * loss_definite)
        return total_loss, mse_loss, loss_non_neg, loss_definite


# ==========================================
# 2. 神经网络 (优化点：增加宽度和深度)
# ==========================================
class CompositeANN(nn.Module):
    # === [优化 1] 默认 hidden_sizes 加宽加深 ===
    # 从 [32, 64, 32] -> [64, 128, 128, 64]
    def __init__(self, input_size, hidden_sizes=[64, 128, 128, 64], output_size=15):
        super(CompositeANN, self).__init__()
        layers = []
        prev_size = input_size

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.LayerNorm(hidden_size))
            # === [优化 2] 激活函数建议尝试 GELU (比 SiLU/ReLU 在物理回归中通常更平滑) ===
            layers.append(nn.GELU())
            prev_size = hidden_size

        layers.append(nn.Linear(prev_size, output_size))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# ==========================================
# 3. 数据处理 (保持不变)
# ==========================================
class CompositeDataset(Dataset):
    def __init__(self, inputs, outputs):
        self.inputs = torch.tensor(inputs, dtype=torch.float32)
        self.outputs = torch.tensor(outputs, dtype=torch.float32)

    def __len__(self): return len(self.inputs)

    def __getitem__(self, idx): return self.inputs[idx], self.outputs[idx]


def load_data(input_file, output_file):
    input_df = pd.read_csv(input_file, header=None, skiprows=1)
    output_df = pd.read_csv(output_file, header=None, skiprows=1)
    return input_df.values, output_df.values


# ==========================================
# 4. 训练流程 (优化点：Scheduler 和 Batch Size)
# ==========================================
def train_model(model, train_loader, test_inputs, test_outputs, output_scaler,
                epochs=1000, lr=0.002, patience=150):  # === 初始LR稍微调大一点点 ===
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = PhysicsInformedLoss(output_scaler.mean_, output_scaler.scale_).to(device)

    # Weight Decay 保持 1e-3 防止过拟合
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)

    # === [优化 3] 使用 CosineAnnealingWarmRestarts ===
    # T_0=epochs: 意味着整个训练过程是一个大的余弦下降周期，最后收敛到极小 LR
    # 这种策略通常比 Plateau 能收敛到更优的点
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    train_losses, test_losses = [], []
    mse_history, phy_nonneg_history, phy_definite_history = [], [], []

    best_test_loss = float('inf')
    patience_counter = 0
    warmup_epochs = 50

    test_inputs_t = torch.tensor(test_inputs, dtype=torch.float32).to(device)
    test_outputs_t = torch.tensor(output_scaler.transform(test_outputs), dtype=torch.float32).to(device)

    print(f">>> Training on {device} (Optimized Config)...")

    for epoch in range(epochs):
        model.train()
        epoch_total = 0.0
        epoch_mse = 0.0
        epoch_nonneg = 0.0
        epoch_definite = 0.0

        phy_weight = min(1.0, epoch / warmup_epochs)

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss, mse, non_neg, definite = criterion(outputs, targets, epoch_weight=phy_weight)
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_total += loss.item()
            epoch_mse += mse.item()
            epoch_nonneg += non_neg.item()
            epoch_definite += definite.item()

        num_batches = len(train_loader)
        avg_train_loss = epoch_total / num_batches

        train_losses.append(avg_train_loss)
        mse_history.append(epoch_mse / num_batches)
        phy_nonneg_history.append(epoch_nonneg / num_batches)
        phy_definite_history.append(epoch_definite / num_batches)

        # 验证
        model.eval()
        with torch.no_grad():
            pred = model(test_inputs_t)
            t_loss, _, _, _ = criterion(pred, test_outputs_t, epoch_weight=phy_weight)
            test_loss = t_loss.item()
        test_losses.append(test_loss)

        # === Scheduler 更新在 Epoch 结束 ===
        scheduler.step()

        if (epoch + 1) % 50 == 0:
            # 打印当前 LR 方便监控
            current_lr = scheduler.get_last_lr()[0]
            print(
                f'Epoch [{epoch + 1}/{epochs}] | Train: {avg_train_loss:.6f} | Test: {test_loss:.6f} | LR: {current_lr:.2e}')

        # Early Stopping
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            patience_counter = 0
            torch.save(model, 'full_model.pt')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print('Early stopping.')
                break

    # 保存历史
    df_history = pd.DataFrame({
        'Epoch': range(1, len(train_losses) + 1),
        'Total_Loss': train_losses,
        'Test_Loss': test_losses,
        'MSE_Loss': mse_history,
        'Phy_NonNeg': phy_nonneg_history,
        'Phy_Definite': phy_definite_history
    })
    df_history.to_csv('loss_history_detailed.csv', index=False)
    np.save('train_losses.npy', np.array(train_losses))
    np.save('test_losses.npy', np.array(test_losses))
    print(">>> Training Finished. Detailed history saved.")

    return train_losses, test_losses


# ==========================================
# 5. 评估部分 (保持不变)
# ==========================================
def evaluate_model_sci(model, test_inputs, test_targets, output_scaler):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    with torch.no_grad():
        test_inputs_t = torch.tensor(test_inputs, dtype=torch.float32).to(device)
        pred = output_scaler.inverse_transform(model(test_inputs_t).cpu().numpy())
    print(f"Evaluation complete. R2 Overall: {r2_score(test_targets, pred):.4f}")


# ==========================================
# 6. 主运行逻辑
# ==========================================
if __name__ == '__main__':
    input_file, output_file = 'filtered_input.csv', 'filtered_output.csv'

    if os.path.exists(input_file):
        inputs, outputs = load_data(input_file, output_file)
        inputs, outputs = shuffle(inputs, outputs, random_state=42)
        train_x, test_x, train_y, test_y = train_test_split(inputs, outputs, test_size=0.2, random_state=42)

        in_scaler = StandardScaler()
        train_x = in_scaler.fit_transform(train_x)
        test_x = in_scaler.transform(test_x)

        out_scaler = StandardScaler()
        train_y = out_scaler.fit_transform(train_y)

        joblib.dump(in_scaler, 'input_scaler.pkl')
        joblib.dump(out_scaler, 'output_scaler.pkl')

        # === [优化 4] 增大 Batch Size ===
        # Batch Size 从 64 -> 256，梯度更稳，训练更快
        train_loader = DataLoader(CompositeDataset(train_x, train_y), batch_size=256, shuffle=True)

        # === [优化 1] 调用更深的模型 ===
        # 移除了 hard-coded 参数，使用类中定义的默认更优参数 [64, 128, 128, 64]
        model = CompositeANN(input_size=train_x.shape[1], output_size=15)

        # 训练
        train_model(model, train_loader, test_x, test_y, out_scaler, epochs=1000, lr=0.002)

        best_model = torch.load('full_model.pt')
        evaluate_model_sci(best_model, test_x, test_y, out_scaler)

        dummy = torch.randn(1, train_x.shape[1]).to(next(best_model.parameters()).device)
        torch.onnx.export(best_model, dummy, "model.onnx", input_names=["input"], output_names=["output"])
        print("Model exported.")
    else:
        print("Data file not found.")