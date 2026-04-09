'''
@Project ：tjjm 
@File    ：train.py
@Author  ：EEPE
@Date    ：2026/4/1 20:55 
@Description ：核心建模  对模型进行改进
'''
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import torchvision.transforms as transforms
import torchvision.models as models
import matplotlib.pyplot as plt
from PIL import Image
import seaborn as sns

# ==========================================
# 0. 全局配置
# ==========================================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

DATA_ROOT = './results/multidata'
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.0001
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ==========================================
# 1. 辅助模块：位置编码
# ==========================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1024):
        super(PositionalEncoding, self).__init__()
        self.encoding = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        self.encoding[:, 0::2] = torch.sin(position * div_term)
        self.encoding[:, 1::2] = torch.cos(position * div_term)
        self.encoding = self.encoding.unsqueeze(0)

    def forward(self, x):
        return x + self.encoding[:, :x.size(1), :].to(x.device)


# ==========================================
# 2. 数据加载器
# ==========================================
class DualStreamDataset(Dataset):
    def __init__(self, root_dir, selected_bearings=None, val_mean=None, val_std=None):
        self.root_dir = root_dir
        self.samples = []
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        all_bearing_folders = [f for f in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, f))]
        if selected_bearings is not None:
            bearing_folders = [b for b in all_bearing_folders if b in selected_bearings]
        else:
            bearing_folders = all_bearing_folders
        print(f"正在处理轴承: {bearing_folders}")

        all_values = []
        temp_entries = []
        for bearing_name in bearing_folders:
            bearing_path = os.path.join(root_dir, bearing_name)
            time_folders = [f for f in os.listdir(bearing_path) if f.isdigit()]
            time_folders = sorted(time_folders, key=lambda x: int(x))
            for folder in time_folders:
                dir_h = os.path.join(bearing_path, folder, 'h')
                dir_v = os.path.join(bearing_path, folder, 'v')
                if os.path.exists(dir_h) and os.path.exists(dir_v):
                    val_h_path = os.path.join(dir_h, f"{folder}.npy")
                    val_v_path = os.path.join(dir_v, f"{folder}.npy")
                    if os.path.exists(val_h_path) and os.path.exists(val_v_path):
                        if val_mean is None:
                            val_h = np.load(val_h_path)
                            val_v = np.load(val_v_path)
                            all_values.append(val_h)
                            all_values.append(val_v)
                        temp_entries.append((bearing_name, int(folder), bearing_path))

        if val_mean is None:
            all_values = np.array(all_values)
            self.val_mean = all_values.mean(axis=0)
            self.val_std = all_values.std(axis=0)
            self.val_std[self.val_std == 0] = 1.0
        else:
            self.val_mean = val_mean
            self.val_std = val_std

        samples_per_bearing = {}
        for entry in temp_entries:
            bearing_name, folder_id, bearing_path = entry
            if bearing_name not in samples_per_bearing:
                samples_per_bearing[bearing_name] = []
            samples_per_bearing[bearing_name].append((folder_id, bearing_path))

        for bearing_name, entries in samples_per_bearing.items():
            entries_sorted = sorted(entries, key=lambda x: x[0])

            physical_values = []
            for idx, (folder_id, bearing_path) in enumerate(entries_sorted):
                folder_str = str(folder_id)
                val_h_path = os.path.join(bearing_path, folder_str, 'h', f"{folder_str}.npy")

                # 直接加载特征向量
                features = np.load(val_h_path)  # shape: (14,)

                # 选取第 0 个特征 (RMS) 作为衡量退化的指标
                physical_value = features[0]
                physical_values.append(physical_value)

            physical_values = np.array(physical_values)



            min_val, max_val = physical_values.min(), physical_values.max()
            if max_val != min_val:
                normalized_physical = (physical_values - min_val) / (max_val - min_val)
            else:
                normalized_physical = physical_values - min_val  # 如果数值不变，归一化后为0

            for idx, (folder_id, bearing_path) in enumerate(entries_sorted):
                folder_str = str(folder_id)
                self.samples.append({
                    'id': folder_id,
                    'bearing_id': bearing_name,
                    'img_h': os.path.join(bearing_path, folder_str, 'h', f"{folder_str}.png"),
                    'val_h': os.path.join(bearing_path, folder_str, 'h', f"{folder_str}.npy"),
                    'img_v': os.path.join(bearing_path, folder_str, 'v', f"{folder_str}.png"),
                    'val_v': os.path.join(bearing_path, folder_str, 'v', f"{folder_str}.npy"),
                    # --- 修改点：使用归一化后的物理值作为唯一标签 ---
                    'target_label': normalized_physical[idx]
                })
        print(f"数据集构建完成: 共 {len(self.samples)} 个样本")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 图像加载
        img_h = Image.open(sample['img_h']).convert('RGB')
        img_h = self.transform(img_h)
        img_v = Image.open(sample['img_v']).convert('RGB')
        img_v = self.transform(img_v)

        # 数值加载与标准化
        # --- 修改点：直接加载 14 维特征 ---
        val_h = np.load(sample['val_h'])
        val_v = np.load(sample['val_v'])


        val_h = (val_h - self.val_mean) / self.val_std
        val_v = (val_v - self.val_mean) / self.val_std

        val_h = torch.from_numpy(val_h).float()
        val_v = torch.from_numpy(val_v).float()


        return img_h, val_h, img_v, val_v, torch.tensor(sample['target_label'], dtype=torch.float32)



# ==========================================
# 3. 模型定义
# ==========================================
class ValueTransformer(nn.Module):
    def __init__(self, input_dim=16, d_model=64, nhead=4, num_layers=4):
        super(ValueTransformer, self).__init__()
        self.input_embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=256, dropout=0.1, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.global_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):

        x = x.unsqueeze(1)
        x = self.input_embedding(x)
        x = x.permute(1, 0, 2)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        x = x.permute(1, 2, 0)
        x = self.global_pool(x).squeeze(-1)
        return x


class DualStreamFusionNet(nn.Module):
    def __init__(self):
        super(DualStreamFusionNet, self).__init__()
        resnet_h = models.resnet18(pretrained=True)
        resnet_v = models.resnet18(pretrained=True)
        self.img_enc_h = nn.Sequential(*list(resnet_h.children())[:-1])
        self.img_enc_v = nn.Sequential(*list(resnet_v.children())[:-1])
        self.img_dim = 512
        self.value_encoder_h = ValueTransformer(input_dim=16, d_model=64)
        self.value_encoder_v = ValueTransformer(input_dim=16, d_model=64)
        self.val_dim = 64


        self.val_projection_h = nn.Linear(self.val_dim, self.img_dim)
        self.val_projection_v = nn.Linear(self.val_dim, self.img_dim)

        # 交叉注意力模块
        self.cross_attention_img_to_val = nn.MultiheadAttention(embed_dim=self.img_dim, num_heads=8, batch_first=True)
        self.cross_attention_val_to_img = nn.MultiheadAttention(embed_dim=self.img_dim, num_heads=8, batch_first=True)
        # 门控融合层
        self.fusion_gate_h_img = nn.Sequential(
            nn.Linear(self.img_dim, self.img_dim),
            nn.Sigmoid()
        )
        self.fusion_gate_h_val = nn.Sequential(
            nn.Linear(self.img_dim, self.img_dim),
            nn.Sigmoid()
        )

        self.fusion_gate_v_img = nn.Sequential(
            nn.Linear(self.img_dim, self.img_dim),
            nn.Sigmoid()
        )
        self.fusion_gate_v_val = nn.Sequential(
            nn.Linear(self.img_dim, self.img_dim),
            nn.Sigmoid()
        )

        # self.gate_h = nn.Linear(self.img_dim + self.val_dim, 2)
        # self.gate_v = nn.Linear(self.img_dim + self.val_dim, 2)


        self.inter_attention_h_to_v = nn.MultiheadAttention(embed_dim=self.img_dim, num_heads=8, batch_first=True)
        self.inter_attention_v_to_h = nn.MultiheadAttention(embed_dim=self.img_dim, num_heads=8, batch_first=True)


        self.gate_h_absorb_v = nn.Sequential(
            nn.Linear(self.img_dim, self.img_dim),
            nn.Sigmoid()
        )
        self.gate_v_absorb_h = nn.Sequential(
            nn.Linear(self.img_dim, self.img_dim),
            nn.Sigmoid()
        )

        self.proj_lowrank = nn.Linear(512, 128)
        self.proj_physical = nn.Linear(512, 128)

        # fusion_dim = self.img_dim * 2
        # fusion_dim = self.img_dim * 4
        fusion_dim = 384
        self.regressor = nn.Sequential(
            # nn.Linear(fusion_dim, 256),
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 2)
        )

    def forward(self, img_h, val_h, img_v, val_v):
        feat_img_h = self.img_enc_h(img_h).view(img_h.size(0), -1)
        feat_val_h = self.value_encoder_h(val_h)

        val_h_proj = self.val_projection_h(feat_val_h)  # [B, 512]


        # 逻辑：以数值特征为 Query，去查询图像特征 (Key/Value)
        # 这里
        attn_h_val_to_img, _ = self.cross_attention_val_to_img(
            val_h_proj.unsqueeze(1),  # Query (数值)
            feat_img_h.unsqueeze(1),  # Key (图像)
            feat_img_h.unsqueeze(1)  # Value (图像)
        )
        attn_h_img_to_val, _ = self.cross_attention_img_to_val(
            feat_img_h.unsqueeze(1),  # Query (数值)
            val_h_proj.unsqueeze(1),  # Key (图像)
            val_h_proj.unsqueeze(1)  # Value (图像)
        )
        # attn_out_h = attn_out_h.squeeze(1)
        # 融合双向信息
        combined_attn_h = attn_h_val_to_img + attn_h_img_to_val

        # 门控机制 (Gating)
        # 计算一个 0~1 的权重向量，决定保留多少注意力融合后的特征
        # gate_weights_h = self.fusion_gate(attn_out_h)  # [B, 512]
        gate_h_img = self.fusion_gate_h_img(combined_attn_h.squeeze(1))
        gate_h_val = self.fusion_gate_h_val(combined_attn_h.squeeze(1))

        # 门控加权 + 残差连接
        # fusion_h = feat_img_h + gate_weights_h * attn_out_h
        fusion_h = feat_img_h.unsqueeze(1) + attn_h_val_to_img * gate_h_img.unsqueeze(1) + val_h_proj.unsqueeze(1) + attn_h_img_to_val * gate_h_val.unsqueeze(1)


        feat_img_v = self.img_enc_v(img_v).view(img_v.size(0), -1)
        feat_val_v = self.value_encoder_v(val_v)
        val_v_proj = self.val_projection_v(feat_val_v)

        # 交叉注意力
        attn_v_val_to_img, _ = self.cross_attention_val_to_img(
            val_v_proj.unsqueeze(1),
            feat_img_v.unsqueeze(1),
            feat_img_v.unsqueeze(1)
        )
        attn_v_img_to_val, _ = self.cross_attention_img_to_val(
            feat_img_v.unsqueeze(1),
            val_v_proj.unsqueeze(1),
            val_v_proj.unsqueeze(1)
        )
        # 融合双向信息
        combined_attn_v = attn_v_val_to_img + attn_v_img_to_val
        gate_v_img = self.fusion_gate_v_img(combined_attn_v.squeeze(1))
        gate_v_val = self.fusion_gate_v_val(combined_attn_v.squeeze(1))
        fusion_v = feat_img_v.unsqueeze(1) + attn_v_val_to_img * gate_v_img.unsqueeze(1) + val_v_proj.unsqueeze(1) + attn_v_img_to_val * gate_v_val.unsqueeze(1)


        # global_fusion = torch.cat((fusion_h.squeeze(1), fusion_v.squeeze(1)), dim=1)
        # return self.regressor(global_fusion)

        # 1. 双向交叉注意力
        # H 作为 Query，去 V 的数据库里找信息
        attn_h_from_v, _ = self.inter_attention_h_to_v(
            fusion_h,  # Query (H)
            fusion_v,  # Key (V)
            fusion_v  # Value (V)
        )

        # V 作为 Query，去 H 的数据库里找信息
        attn_v_from_h, _ = self.inter_attention_v_to_h(
            fusion_v,  # Query (V)
            fusion_h,  # Key (H)
            fusion_h  # Value (H)
        )

        # 2. 门控融合 (残差连接)
        # 计算门控权重
        gate_h_weight = self.gate_h_absorb_v(fusion_h.squeeze(1))
        gate_v_weight = self.gate_v_absorb_h(fusion_v.squeeze(1))

        # 更新融合特征：原始特征 + 门控 * 对方特征
        # 注意维度对齐：gate_weight 是 [B, 512]，attn 是 [B, 1, 512]
        fusion_h_updated = fusion_h + (attn_h_from_v * gate_h_weight.unsqueeze(1))
        fusion_v_updated = fusion_v + (attn_v_from_h * gate_v_weight.unsqueeze(1))




        final_h = fusion_h_updated.squeeze(1)
        final_v = fusion_v_updated.squeeze(1)


        magnitude = torch.sqrt(final_h ** 2 + final_v ** 2 + 1e-8)

        phase = torch.atan2(final_v, final_h)



        proj_h = self.proj_lowrank(final_h)
        proj_v = self.proj_lowrank(final_v)

        # 2. 哈达玛积 (逐元素相乘)
        # 捕捉 H 和 V 的交互
        interaction = proj_h * proj_v


        proj_mag = self.proj_physical(magnitude)
        proj_phase = self.proj_physical(phase)

        global_fusion = torch.cat((interaction, proj_mag, proj_phase), dim=1)

        return self.regressor(global_fusion)


# ==========================================
# 4. 训练与评估逻辑
# ==========================================
def nll_loss(output, target):
    mu = output[:, 0]
    log_var = output[:, 1]
    log_var = torch.clamp(log_var, min=-10, max=10)

    precision = torch.exp(-log_var)
    loss = 0.5 * (log_var + (target - mu) ** 2 * precision + 1e-8)
    return torch.mean(loss)


def nll_picp_loss(output, target):
    mu = output[:, 0]
    log_var = output[:, 1]

    log_var = torch.clamp(log_var, min=-10, max=10)
    precision = torch.exp(-log_var)

    nll = 0.5 * (log_var + (target - mu) ** 2 * precision + 1e-8)
    nll_loss_value = torch.mean(nll)


    sigma = torch.sqrt(torch.exp(log_var))

    boundary = 1.645 * sigma
    residuals = torch.abs(target - mu)


    coverage_violation = torch.relu(residuals - boundary)

    coverage_penalty = torch.mean(coverage_violation)


    alpha = 5
    total_loss = nll_loss_value + alpha * coverage_penalty

    return total_loss


def huber_loss(output, target, delta=1.0):
    """
    只针对均值 mu 进行回归，不考虑方差
    """
    mu = output[:, 0]
    error = target - mu
    is_small_error = error.abs() <= delta
    # 小误差用平方，大误差用线性
    squared_loss = 0.5 * error ** 2
    linear_loss = delta * (error.abs() - 0.5 * delta)

    loss = torch.where(is_small_error, squared_loss, linear_loss)
    return torch.mean(loss)


def trend_consistency_loss(output, target):
    mu = output[:, 0]

    mse = torch.mean((mu - target) ** 2)


    # 计算相邻样本的预测差值 (假设数据是按时间排序的)
    # 如果 mu[i+1] > mu[i] (寿命变长了)，这是不对的，要惩罚
    diff_pred = mu[1:] - mu[:-1]


    monotonicity_penalty = torch.relu(diff_pred).mean()

    return mse + 0.5 * monotonicity_penalty


def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0
    for batch in loader:

        img_h, val_h, img_v, val_v, labels_physical = [b.to(device) for b in batch]

        optimizer.zero_grad()
        outputs = model(img_h, val_h, img_v, val_v)

        # --- Loss 计算预测值与真实物理轨迹的差异 ---
        # loss = nll_loss(outputs, labels_physical)
        # loss = huber_loss(outputs, labels_physical)
        # loss = trend_consistency_loss(outputs, labels_physical)
        loss = nll_picp_loss(outputs, labels_physical)


        loss.backward()


        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate_model(model, loader, device):
    model.eval()
    all_preds_mu = []
    all_preds_std = []
    all_labels_physical = []
    all_input_features = []

    with torch.no_grad():
        for batch in loader:
            img_h, val_h, img_v, val_v, labels_physical = batch
            img_h, val_h = img_h.to(device), val_h.to(device)
            img_v, val_v = img_v.to(device), val_v.to(device)

            outputs = model(img_h, val_h, img_v, val_v)
            mu = outputs[:, 0].cpu().numpy()
            log_var = outputs[:, 1].cpu().numpy()
            std = np.sqrt(np.exp(log_var))

            all_preds_mu.extend(mu)
            all_preds_std.extend(std)
            all_labels_physical.extend(labels_physical.numpy())
            all_input_features.extend(val_h.cpu().numpy())  # 保存特征

        preds_np = np.array(all_preds_mu)
        labels_np = np.array(all_labels_physical)

        rmse = np.sqrt(np.mean((preds_np - labels_np) ** 2))
        mae = np.mean(np.abs(preds_np - labels_np))


        ss_res = np.sum((labels_np - preds_np) ** 2)
        ss_tot = np.sum((labels_np - np.mean(labels_np)) ** 2)
        r2 = 1 - (ss_res / (ss_tot + 1e-8))


        lower_bound = preds_np - 1.645 * np.array(all_preds_std)
        upper_bound = preds_np + 1.645 * np.array(all_preds_std)
        coverage = np.mean((labels_np >= lower_bound) & (labels_np <= upper_bound))


        diffs = np.diff(preds_np)
        monotonicity = np.sum(diffs > 0) / len(diffs) if len(diffs) > 0 else 0

        print(
            f"评估结果 RMSE: {rmse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}, 覆盖率: {coverage:.2%}, 单调性: {monotonicity:.2f}")

        metrics = {
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'Coverage': coverage,
            'Monotonicity': monotonicity
        }

    return all_preds_mu, all_preds_std, all_labels_physical, np.array(all_input_features), metrics



def save_checkpoint(model, optimizer, epoch, loss, filename='checkpoint_last.pth'):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss
    }
    torch.save(checkpoint, filename)
    print(f"Checkpoint 已保存于 Epoch {epoch}，Loss: {loss:.4f}")


# ==========================================
# 5. 绘图逻辑
# ==========================================
def plot_comprehensive_analysis(preds_mu, preds_std, labels_physical, all_val_features, test_bearing_name, metrics=None,
                                save_dir="./results/plots"):

    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(14, 7))
    time_steps = range(len(labels_physical))

    # 绘制真实轨迹
    plt.plot(time_steps, labels_physical, label='True Degradation (RMS)', color='blue', linewidth=3, alpha=0.9)
    # 绘制预测均值
    plt.plot(time_steps, preds_mu, label='Predicted Mean ($\mu$)', color='red', linestyle='--', linewidth=2)
    # 绘制置信区间
    plt.fill_between(time_steps,
                     np.array(preds_mu) - 1.645 * np.array(preds_std),
                     np.array(preds_mu) + 1.645 * np.array(preds_std),
                     color='tomato', alpha=0.3, label='90% Prediction Interval')

    plt.title(f'Health State Evolution\nBearing {test_bearing_name} Probabilistic Prediction',
              fontsize=16, pad=20)
    plt.xlabel('Time Step (Time Step)', fontsize=12)
    plt.ylabel('Normalized Degradation', fontsize=12)
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/{test_bearing_name}_evolution.png", dpi=200)
    plt.close()

    plt.figure(figsize=(14, 6))
    uncertainty = np.array(preds_std)


    plt.imshow(uncertainty[np.newaxis, :], cmap='Reds', aspect='auto',
               extent=[0, len(uncertainty), min(labels_physical) - 0.1, max(labels_physical) + 0.1])

    plt.plot(labels_physical, label='True Value', color='blue', linewidth=2.5)
    plt.plot(preds_mu, label='Predicted Value', color='black', linestyle='-.', linewidth=2)

    plt.title('Uncertainty Heatmap', fontsize=16)
    plt.xlabel('Time Step')
    plt.ylabel('Health Indicator (RMS)')
    plt.colorbar(label='Uncertainty Intensity ($\sigma$)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/{test_bearing_name}_heatmap.png", dpi=200)
    plt.close()


    feature_names = ['RMS', 'Peak', 'Kurtosis', 'Skewness', 'ShapeFactor', 'CrestFactor', 'ImpulseFactor',
             'FreqCenter', 'MSF', 'RMSFreq', 'VarFreq', 'StdFreq', 'SpecKurt', 'SpecSkew', 'Speed_Hz', 'Load_kN']
    feature_names = feature_names[:16]

    correlations = []
    for i in range(16):

        corr = np.corrcoef(all_val_features[:, i], uncertainty)[0, 1]
        correlations.append(corr)


    plt.figure(figsize=(12, 6))
    colors = ['green' if x > 0 else 'gray' for x in correlations]
    plt.bar(feature_names, correlations, color=colors, alpha=0.7)

    plt.title(f'Feature Correlation Analysis', fontsize=16)
    plt.ylabel('Pearson Correlation Coefficient')
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/{test_bearing_name}_correlation.png", dpi=200)
    plt.close()


    plt.figure(figsize=(10, 6))


    errors = np.array(labels_physical) - np.array(preds_mu)
    normalized_errors = errors / (np.array(preds_std) + 1e-8)  # 加极小值防止除零


    sns.histplot(normalized_errors, kde=True, stat="density", bins=30, alpha=0.6, color='skyblue')

    x = np.linspace(-4, 4, 100)
    y = (1 / np.sqrt(2 * np.pi)) * np.exp(-x ** 2 / 2)
    plt.plot(x, y, 'r-', linewidth=2, label='Standard Normal N(0,1)')

    plt.title('Residual Distribution Test', fontsize=16)
    plt.xlabel('Standardized Residual')
    plt.ylabel('Probability Density')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/{test_bearing_name}_calibration.png", dpi=200)
    plt.close()

    if metrics is not None:
        plt.figure(figsize=(8, 4))

        metric_names = list(metrics.keys())
        metric_values = [f"{metrics[k]:.4f}" if k != "Coverage" else f"{metrics[k]:.2%}" for k in metric_names]

        table = plt.table(cellText=[metric_values],
                          cellLoc='center',
                          rowLabels=['Value'],
                          colLabels=metric_names,
                          loc='center',
                          bbox=[0.1, 0.2, 0.8, 0.6])  # 调整表格位置和大小

        table.auto_set_font_size(False)
        table.set_fontsize(12)
        # 高亮表头
        for key, cell in table.get_celld().items():
            if key[0] == 0:  # 表头行
                cell.set_facecolor('#4472C4')
                cell.set_text_props(color='w', weight='bold')

        plt.axis('off')
        plt.title(f'Metrics Summary\nBearing {test_bearing_name}', fontsize=16, pad=40)
        plt.tight_layout()
        plt.savefig(f"{save_dir}/{test_bearing_name}_metrics_table.png", dpi=200, bbox_inches='tight')
        plt.close()


# ==========================================
# 6. 主程序：留一法交叉验证
# ==========================================
def main():
    all_bearing_names = [f for f in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, f))]
    if len(all_bearing_names) < 2:
        raise ValueError("数据目录下需要至少2个轴承文件夹进行留一法交叉验证！")

    results = {}
    for test_bearing in all_bearing_names:

        # --- Checkpoint 文件名 ---
        CHECKPOINT_FILE = f'./saved_models/checkpoint_{test_bearing}.pth' # 每个轴承单独存档
        # BEST_MODEL_FILE = f'./saved_models/best_model_{test_bearing}.pth'

        print(f"\n{'#' * 60}")
        print(f"开始第 {all_bearing_names.index(test_bearing) + 1} 轮 LOOCV")
        print(f"测试轴承: {test_bearing}")
        print(f"{'#' * 60}")

        # --- 数据集构建 ---
        train_bearings = [b for b in all_bearing_names if b != test_bearing]
        train_dataset = DualStreamDataset(root_dir=DATA_ROOT, selected_bearings=train_bearings)
        train_mean, train_std = train_dataset.val_mean, train_dataset.val_std

        # 使用计算出的统计量重新构建 Dataset (确保训练测试一致)
        train_dataset = DualStreamDataset(root_dir=DATA_ROOT, selected_bearings=train_bearings, val_mean=train_mean,
                                          val_std=train_std)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

        test_dataset = DualStreamDataset(root_dir=DATA_ROOT, selected_bearings=[test_bearing], val_mean=train_mean,
                                         val_std=train_std)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

        print(f"训练样本数: {len(train_dataset)}, 测试样本数: {len(test_dataset)}")

        # --- 模型初始化 ---
        model = DualStreamFusionNet().to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

        # --- 尝试加载 Checkpoint ---
        start_epoch = 0
        best_loss = float('inf')

        if os.path.exists(CHECKPOINT_FILE):
            print(f"检测到存档，正在恢复训练: {CHECKPOINT_FILE}")
            checkpoint = torch.load(CHECKPOINT_FILE, map_location=DEVICE)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_loss = checkpoint['loss']
            print(f"已恢复到 Epoch {start_epoch - 1}")
        else:
            print("未检测到存档，将从头开始训练。")


        # --- 训练循环 ---
        print("开始训练...")
        main.best_loss = float('inf')  # 初始化最佳 Loss
        best_model_state = None

        for epoch in range(start_epoch, EPOCHS):
            avg_loss = train_epoch(model, train_loader, optimizer, DEVICE)
            print(f" Epoch [{epoch + 1}/{EPOCHS}], Loss: {avg_loss:.4f}")

            # --- 保存最新 Checkpoint ---
            save_checkpoint(model, optimizer, epoch, avg_loss, CHECKPOINT_FILE)

            # --- 保存最佳模型 ---
            if avg_loss < main.best_loss:
                main.best_loss = avg_loss
                save_dir = './saved_models'
                os.makedirs(save_dir, exist_ok=True)
                torch.save(model.state_dict(), f'{save_dir}/best_model_{test_bearing}.pth')

                best_model_state = model.state_dict()
                print(f" >>> 发现更优模型 Loss降至: {main.best_loss:.4f}")


        if best_model_state is not None:
            model.load_state_dict(best_model_state)
            print(f"\n[验证准备] 已加载本轮最优模型参数 (Loss: {main.best_loss:.4f})")

        # --- 评估 ---
        print(f"在测试集 {test_bearing} 上评估...")
        preds_mu, preds_std, labels_physical, all_input_features, metrics = evaluate_model(model, test_loader, DEVICE)


        plot_comprehensive_analysis(preds_mu, preds_std, labels_physical, all_input_features, test_bearing, metrics=metrics)

        # --- 结果存储 ---
        results[test_bearing] = metrics
        print(
            f" {test_bearing} 主要指标: RMSE={metrics['RMSE']:.4f}, R2={metrics['R2']:.4f}, 覆盖率={metrics['Coverage']:.2%}")

    # --- 最终汇总 ---
    print("\n" + "=" * 60)
    print("所有轮次完成！")

    for bearing, metrics_dict in results.items():
        print(f"{bearing} -> RMSE: {metrics_dict['RMSE']:.4f}, R2: {metrics_dict['R2']:.4f}")

    # 计算并打印平均 RMSE
    avg_rmse = np.mean([res['RMSE'] for res in results.values()])
    avg_r2 = np.mean([res['R2'] for res in results.values()])
    avg_coverage = np.mean([res['Coverage'] for res in results.values()])

    print("-" * 60)
    print(f"最终汇总 平均 RMSE: {avg_rmse:.4f}")
    print(f"最终汇总 平均 R2: {avg_r2:.4f}")
    print(f"最终汇总 平均 覆盖率: {avg_coverage:.2%}")


if __name__ == '__main__':
    main()