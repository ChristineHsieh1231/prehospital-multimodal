# ==========================================
# 檔名: pretrain_morphology_dae_v2.py
# 架構: GPUZeroPhaseFilter + QRS 能量閘門 MorphologyPreservingDAE
#       (零洩漏 + SQI 保護 + MIMIC-IV 原生導程順序 [I,II,III,aVR,aVF,aVL,V1..V6] 物理自洽修復版)
# 修正重點:
#   1. [修復 MIMIC-IV-ECG 導程索引 4/5 錯位] 確認 mimic_ecg.npy 原生順序為 [I, II, III, aVR, aVF, aVL, V1..V6]
#      (驗證誤差 0.0157 mV vs. 舊假設 0.2204 mV，降低 92.9%)，全面同步:
#        - compute_qrs_gated_einthoven_loss() 之 Goldberger aVF(4)/aVL(5) 代數公式
#        - GPUDenoisingCorruptor 之 LA / LL 單極假影耦合矩陣
#        - 12 導程視覺化對比圖標籤與 morphology_dae_qrs_gate_v2_config.json 導程紀錄
#   2. [開機自動物理自洽驗算] 訓練啟動前自動抽樣 200 筆驗證 [4=aVF, 5=aVL] 物理殘差，防止未來資料錯序
#   3. [新增 15% 輕噪恆等保真路徑] 避免 100% 重度雜訊訓練導致推論期過度平滑乾淨 ECG 之 ST-T 形態
#   4. [全時域軟權重物理約束] non_qrs_weight 改設下限 0.25，在保護 R 峰同時於 QRS 段仍維持肢體導程幾何一致
#   5. [補齊 0.8–2.2 Hz 連續肢體擺動假影] 對齊階段 3 穿透 0.5 Hz 高通濾波器之肢體電極擺動，根除下游假影捷徑
#   6. [零洩漏與介面相容] 維持與階段 1 (train_val_df_v2.pkl) 及階段 3 (train_atten_film_1DAE_v4_2.py) 100% 權重鍵名相容
# ==========================================
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import resource
try:
    _soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    _target = min(65536, _hard) if _hard != resource.RLIM_INFINITY else 65536
    if _soft < _target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (_target, _hard))
except Exception:
    pass

import json
import time
import math
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from sklearn.model_selection import GroupShuffleSplit
import matplotlib.pyplot as plt
from scipy.signal import iirnotch, butter, freqz

multiprocessing.set_start_method("spawn", force=True)
torch.multiprocessing.set_sharing_strategy("file_system")

plt.rcParams["font.sans-serif"] = ["PingFang TC", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# MIMIC-IV-ECG 原生 12 導程通道順序 (已由 Goldberger 物理定律驗證: index 4 = aVF, index 5 = aVL)
LEAD_NAMES = ["I", "II", "III", "aVR", "aVF", "aVL", "V1", "V2", "V3", "V4", "V5", "V6"]

# ==========================================
# 0. 全域對齊設定 (階段 3 將自動讀取驗證)
# ==========================================
DAE_CONFIG = {
    "seed": 42,
    "val_seed": 2026,
    "dae_val_ratio": 0.10,
    "fs": 500.0,
    "seq_len": 5000,
    "pad_len": 300,
    "in_channels": 12,
    "lead_names": LEAD_NAMES,     # 寫入 config.json 供階段 3 與 Streamlit 同步檢查
    "base_ch": 32,
    "ecg_clip_value": 12.0,       # 與階段 3 統一，避免分佈偏移並保留高聳 R 波
    "qrs_gate_thresh": 1.20,      # 與階段 3 統一
    "qrs_gate_init_scale": 0.85,
    "batch_size": 256,
    "train_workers": 6,
    "val_workers": 2,
    "epochs": 15,
    "max_lr": 1.8e-3,
    "weight_decay": 1e-4,
    "tv_loss_weight": 0.18,
    "einthoven_loss_weight": 0.25,
    "einthoven_qrs_min_weight": 0.25,  # QRS 區段保留 0.25 軟權重，兼顧 R 波保真與斷極重建
    "clean_identity_prob": 0.15,       # 15% 輕微雜訊恆等樣本，確保乾淨 ECG 推論不失真
    # SQI 目標品質閘門門檻
    "sqi_max_nan_frac": 0.05,
    "sqi_min_lead_std_mv": 0.01,
    "sqi_max_dead_leads": 2,
    "sqi_max_abs_mv": 15.0,
    "sqi_max_hf_energy_ratio": 0.25,
}


def get_device():
    if torch.backends.mps.is_available():
        print("✅ 成功啟用 Apple Silicon MPS 加速")
        return torch.device("mps")
    elif torch.cuda.is_available():
        print("✅ 成功啟用 NVIDIA CUDA GPU 加速")
        return torch.device("cuda")
    else:
        print("⚠️ 使用 CPU 執行運算")
        return torch.device("cpu")


def get_patient_groups(df: pd.DataFrame) -> np.ndarray:
    for col in ("subject_id", "general_subject_id", "patient_id"):
        if col in df.columns:
            return df[col].values
    raise KeyError("❌ train_val_df_v2.pkl 找不到病患 ID 欄位 (subject_id / general_subject_id / patient_id)！")


def verify_mimic_lead_order(npy_path: Path, sample_indices: np.ndarray, n_check: int = 200):
    """
    開機物理定律自動驗算: 抽樣檢查 mimic_ecg.npy 之 index 4/5 是否嚴格為 [aVF, aVL]，
    避免資料集導程排列不符導致 Goldberger 損失把 T 波拉平或反轉。
    """
    mm = np.load(str(npy_path), mmap_mode="r")
    transpose_needed = (mm.shape[1] == 5000)
    pick = sample_indices[:min(n_check, len(sample_indices))]
    batch = np.array(mm[pick], dtype=np.float32)
    del mm
    if transpose_needed:
        batch = batch.transpose(0, 2, 1)  # (N, 12, 5000)
    batch = np.nan_to_num(batch, nan=0.0, posinf=0.0, neginf=0.0)

    L1, L2, L3 = batch[:, 0], batch[:, 1], batch[:, 2]
    ch3, ch4, ch5 = batch[:, 3], batch[:, 4], batch[:, 5]

    err_ein = float(np.mean(np.abs(L2 - L1 - L3)))
    err_avr = float(np.mean(np.abs(ch3 + 0.5 * (L1 + L2))))
    avl_th = L1 - 0.5 * L2
    avf_th = L2 - 0.5 * L1

    err_mimic = float(np.mean(np.abs(ch4 - avf_th)) + np.mean(np.abs(ch5 - avl_th)))
    err_std = float(np.mean(np.abs(ch4 - avl_th)) + np.mean(np.abs(ch5 - avf_th)))

    print(
        f"🔍 [開機導程物理驗算 ({len(pick)} 筆)] "
        f"|II-I-III|={err_ein:.4f} mV, |aVR+0.5(I+II)|={err_avr:.4f} mV | "
        f"[4=aVF,5=aVL] 誤差={err_mimic:.4f} mV vs. [4=aVL,5=aVF] 誤差={err_std:.4f} mV"
    )
    if err_mimic >= err_std:
        raise ValueError(
            f"❌ 導程順序驗算失敗！資料檔似乎為 [4=aVL, 5=aVF] ({err_std:.4f} < {err_mimic:.4f})，"
            f"與本腳本設定的 MIMIC 原生順序 {LEAD_NAMES[:6]} 不符，請先核對資料源！"
        )
    print(f"✅ 確認資料導程順序 100% 符合 MIMIC-IV 原生排列: {LEAD_NAMES}")


# ==========================================
# 1. 零洩漏子集 mmap Dataset + 區塊隨機採樣器
# ==========================================
class MIMICSubsetECGDataset(Dataset):
    """
    僅讀取指定 npy_indices (來自 train_val_df_v2.pkl)，並預先遞增排序以維持外接 SSD 區塊循序讀取效率。
    """
    def __init__(self, npy_path: str, npy_indices: np.ndarray, split_name: str = "Train"):
        self.npy_path = str(npy_path)
        self.npy_indices = np.sort(np.asarray(npy_indices, dtype=np.int64))

        _dummy = np.load(self.npy_path, mmap_mode="r")
        self.full_shape = _dummy.shape
        self.transpose_needed = (self.full_shape[1] == 5000)
        del _dummy

        self.raw_mmap = None
        print(f"📂 [{split_name}] 綁定子集索引: {len(self.npy_indices):,} 筆 (來源全量形狀: {self.full_shape})")

    def __len__(self):
        return len(self.npy_indices)

    def __getitem__(self, idx):
        if self.raw_mmap is None:
            self.raw_mmap = np.load(self.npy_path, mmap_mode="r")
        real_idx = self.npy_indices[idx]
        sample = self.raw_mmap[real_idx]
        if self.transpose_needed:
            sample = sample.T  # 確保輸出為 (12, 5000)
        return torch.from_numpy(np.array(sample, dtype=np.float32))

    def get_raw(self, idx):
        if self.raw_mmap is None:
            self.raw_mmap = np.load(self.npy_path, mmap_mode="r")
        real_idx = self.npy_indices[idx]
        sample = self.raw_mmap[real_idx]
        if self.transpose_needed:
            sample = sample.T
        return np.array(sample, dtype=np.float32), int(real_idx)

    def close(self):
        if self.raw_mmap is not None:
            del self.raw_mmap
            self.raw_mmap = None


class ChunkedRandomSampler(Sampler):
    def __init__(self, data_source, chunk_size: int = 2048):
        self.num_samples = len(data_source)
        self.chunk_size = chunk_size

    def __iter__(self):
        num_chunks = math.ceil(self.num_samples / self.chunk_size)
        chunk_order = torch.randperm(num_chunks).tolist()
        indices = []
        for c in chunk_order:
            start = c * self.chunk_size
            end = min(start + self.chunk_size, self.num_samples)
            local_perm = torch.randperm(end - start) + start
            indices.extend(local_perm.tolist())
        return iter(indices)

    def __len__(self):
        return self.num_samples


# ==========================================
# 2. GPU 零相位前端濾波器與即時 SQI 品質閘門
# ==========================================
class GPUZeroPhaseFilter(nn.Module):
    def __init__(self, seq_len=5000, pad_len=300, fs=500.0):
        super().__init__()
        self.seq_len = seq_len
        self.pad_len = pad_len
        self.padded_len = seq_len + 2 * pad_len
        nyq = 0.5 * fs

        b_notch, a_notch = iirnotch(60.0 / nyq, Q=30.0)
        b_hp, a_hp = butter(2, 0.5 / nyq, btype="highpass")

        n_freqs = self.padded_len // 2 + 1
        _, h_notch = freqz(b_notch, a_notch, worN=n_freqs, fs=fs)
        _, h_hp = freqz(b_hp, a_hp, worN=n_freqs, fs=fs)

        mag_sq = (np.abs(h_notch) ** 2) * (np.abs(h_hp) ** 2)
        mag_sq[0] = 0.0

        self.register_buffer(
            "freq_response",
            torch.tensor(mag_sq, dtype=torch.float32).view(1, 1, -1)
        )

    @torch.no_grad()
    def forward(self, x):
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x = x - x.mean(dim=-1, keepdim=True)
        x_pad = F.pad(x, (self.pad_len, self.pad_len), mode="reflect")
        X_fft = torch.fft.rfft(x_pad, n=self.padded_len, dim=-1)
        X_filt = X_fft * self.freq_response
        x_clean = torch.fft.irfft(X_filt, n=self.padded_len, dim=-1)
        x_clean = x_clean[..., self.pad_len : self.pad_len + self.seq_len]

        base_wander = F.avg_pool1d(F.pad(x_clean, (100, 100), mode="reflect"), kernel_size=201, stride=1)
        base_wander = F.avg_pool1d(F.pad(base_wander, (50, 50), mode="reflect"), kernel_size=101, stride=1)
        return x_clean - base_wander


class GPUBatchSQIFilter(nn.Module):
    """
    GPU 端即時訊號品質過濾器 (SQI)：
    僅篩除不適合當作「乾淨重建真值」的重度損毀紀錄 (平線脫落、飽和尖峰、嚴重高頻肌電/雜訊)，
    不影響正常或心律不整波形。
    """
    def __init__(self, seq_len=5000, fs=500.0):
        super().__init__()
        freqs = torch.fft.rfftfreq(seq_len, d=1.0 / fs)
        self.register_buffer("hf_mask", freqs > 45.0)

    @torch.no_grad()
    def forward(self, raw_batch: torch.Tensor, clean_batch: torch.Tensor) -> torch.Tensor:
        nan_frac = (~torch.isfinite(raw_batch)).float().mean(dim=(1, 2))
        ok_nan = nan_frac <= DAE_CONFIG["sqi_max_nan_frac"]

        lead_stds = clean_batch.std(dim=-1)  # (B, 12)
        dead_leads = (lead_stds < DAE_CONFIG["sqi_min_lead_std_mv"]).sum(dim=1)
        ok_leads = dead_leads <= DAE_CONFIG["sqi_max_dead_leads"]

        max_abs = clean_batch.abs().amax(dim=(1, 2))
        ok_amp = max_abs <= DAE_CONFIG["sqi_max_abs_mv"]

        fft_pow = torch.fft.rfft(clean_batch, dim=-1).abs().pow(2)
        total_pow = fft_pow.sum(dim=(1, 2)) + 1e-8
        hf_pow = fft_pow[:, :, self.hf_mask].sum(dim=(1, 2))
        ok_hf = (hf_pow / total_pow) <= DAE_CONFIG["sqi_max_hf_energy_ratio"]

        return ok_nan & ok_leads & ok_amp & ok_hf


# ==========================================
# 3. QRS 能量閘門式形態保真降噪網路 (與階段 3 完全同步)
# ==========================================
class SmoothGateSkip(nn.Module):
    def __init__(self, ch, pool_k=7, gate_thresh=1.20, init_scale=0.85):
        super().__init__()
        self.gate_thresh = float(gate_thresh)
        self.smooth = nn.AvgPool1d(kernel_size=pool_k, stride=1, padding=pool_k // 2)
        bg_k = (pool_k * 5) | 1
        self.bg_pool = nn.AvgPool1d(kernel_size=bg_k, stride=1, padding=bg_k // 2)
        self.scale = nn.Parameter(torch.ones(1, ch, 1) * init_scale)

    def forward(self, skip_feat):
        low_freq = self.smooth(skip_feat)
        qrs_slope_energy = torch.abs(skip_feat - low_freq)
        bg_energy = self.bg_pool(qrs_slope_energy) + 1e-4
        rel_energy = qrs_slope_energy / bg_energy
        qrs_gate = torch.sigmoid((rel_energy - self.gate_thresh) * 3.0)
        gated_feat = qrs_gate * skip_feat + (1.0 - qrs_gate) * 0.15 * low_freq
        return gated_feat * self.scale


class DAEConvBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, k=5, dilation=1):
        super().__init__()
        pad = (k - 1) * dilation // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=k, padding=pad, dilation=dilation, bias=False),
            nn.InstanceNorm1d(out_ch, eps=1e-4, affine=True),
            nn.SiLU(inplace=True),
            nn.Conv1d(out_ch, out_ch, kernel_size=k, padding=pad, dilation=dilation, bias=False),
            nn.InstanceNorm1d(out_ch, eps=1e-4, affine=True),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class MorphologyPreservingDAE(nn.Module):
    def __init__(self, in_channels=12, out_channels=12, base_ch=32, gate_thresh=1.20, init_scale=0.85):
        super().__init__()
        self.enc1 = DAEConvBlock1D(in_channels, base_ch, k=7)
        self.pool1 = nn.MaxPool1d(2)

        self.enc2 = DAEConvBlock1D(base_ch, base_ch * 2, k=5)
        self.pool2 = nn.MaxPool1d(2)

        self.enc3 = DAEConvBlock1D(base_ch * 2, base_ch * 4, k=5)
        self.pool3 = nn.MaxPool1d(2)

        self.bottleneck = DAEConvBlock1D(base_ch * 4, base_ch * 8, k=5, dilation=2)

        self.skip3 = SmoothGateSkip(base_ch * 4, pool_k=5, gate_thresh=gate_thresh, init_scale=init_scale)
        self.skip2 = SmoothGateSkip(base_ch * 2, pool_k=7, gate_thresh=gate_thresh, init_scale=init_scale)
        self.skip1 = SmoothGateSkip(base_ch, pool_k=9, gate_thresh=gate_thresh, init_scale=init_scale)

        self.up3 = nn.ConvTranspose1d(base_ch * 8, base_ch * 4, kernel_size=2, stride=2)
        self.dec3 = DAEConvBlock1D(base_ch * 8, base_ch * 4, k=5)

        self.up2 = nn.ConvTranspose1d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = DAEConvBlock1D(base_ch * 4, base_ch * 2, k=5)

        self.up1 = nn.ConvTranspose1d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = DAEConvBlock1D(base_ch * 2, base_ch, k=5)

        self.out_conv = nn.Conv1d(base_ch, out_channels, kernel_size=3, padding=1)

    def forward_with_latent(self, x):
        orig_len = x.shape[-1]
        pad_len = (8 - (orig_len % 8)) % 8
        if pad_len > 0:
            x = F.pad(x, (0, pad_len), mode="reflect")

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))

        b = self.bottleneck(self.pool3(e3))

        d3 = self.up3(b)[..., :e3.shape[-1]]
        d3 = self.dec3(torch.cat([d3, self.skip3(e3)], dim=1))

        d2 = self.up2(d3)[..., :e2.shape[-1]]
        d2 = self.dec2(torch.cat([d2, self.skip2(e2)], dim=1))

        d1 = self.up1(d2)[..., :e1.shape[-1]]
        d1 = self.dec1(torch.cat([d1, self.skip1(e1)], dim=1))

        out = self.out_conv(d1)[..., :orig_len]
        return out, b[..., :orig_len // 8]

    def forward(self, x):
        out, _ = self.forward_with_latent(x)
        return out


# ==========================================
# 4. 跨導程電極遮罩/假影合成器 (已對齊 MIMIC-IV [I, II, III, aVR, aVF, aVL, V1..V6])
# ==========================================
class GPUDenoisingCorruptor(nn.Module):
    def __init__(self, channels=12, clean_identity_prob=0.15):
        super().__init__()
        self.channels = channels
        self.clean_identity_prob = float(clean_identity_prob)

        gauss_k = torch.tensor([0.06, 0.24, 0.40, 0.24, 0.06], dtype=torch.float32)
        self.register_buffer("gauss_k", gauss_k.view(1, 1, 5).repeat(channels, 1, 1))

        # 物理推導 (順序: [I, II, III, aVR, aVF, aVL, V1, V2, V3, V4, V5, V6]):
        #   I = LA - RA, II = LL - RA, III = LL - LA
        #   aVR = RA - 0.5(LA+LL), aVF = LL - 0.5(RA+LA), aVL = LA - 0.5(RA+LL)
        coupling = torch.tensor([
            [-1.0, -1.0,  0.0,  1.0, -0.5, -0.5, 0., 0., 0., 0., 0., 0.],  # RA 擾動
            [ 1.0,  0.0, -1.0, -0.5, -0.5,  1.0, 0., 0., 0., 0., 0., 0.],  # LA 擾動 (index 4=aVF:-0.5, 5=aVL:+1.0)
            [ 0.0,  1.0,  1.0, -0.5,  1.0, -0.5, 0., 0., 0., 0., 0., 0.],  # LL 擾動 (index 4=aVF:+1.0, 5=aVL:-0.5)
        ], dtype=torch.float32)
        self.register_buffer("electrode_coupling", coupling)

    @torch.no_grad()
    def forward(self, x, force_corrupt: bool = False):
        B, C, L = x.shape
        device = x.device

        # 1. 建構形態保真目標 (10ms 微平滑僅壓抑 >50Hz 毛刺，完整保留 R 波與 ST-T 形態)
        x_pad = F.pad(x, (2, 2), mode="reflect")
        x_smooth_target = F.conv1d(x_pad, self.gauss_k, groups=C)
        peak_gate = torch.clamp((x.abs() - 0.55) / 0.65, 0.0, 1.0)
        target = peak_gate * x + (1.0 - peak_gate) * x_smooth_target

        # 2. 背景肌電雜訊 + 隨機時序微遮罩
        x_corrupted = x + torch.randn_like(x) * 0.20
        time_mask = (torch.rand((B, 1, L), device=device) < 0.08).expand(B, C, L)
        x_corrupted = torch.where(time_mask, torch.randn_like(x) * 0.25, x_corrupted)

        # 3. 跨導程單一肢體電極拉扯 / 連續低頻擺動 / 脫落遮罩 (RA / LA / LL，嚴格符合 MIMIC aVF/aVL 耦合)
        elec_idx = torch.randint(0, 3, (B,), device=device)
        coupler = self.electrode_coupling[elec_idx].unsqueeze(-1)

        t = torch.linspace(0, 10.0, L, device=device).view(1, 1, L)
        c1 = torch.empty(B, 1, 1, device=device).uniform_(0.8, 9.2)
        w1 = torch.empty(B, 1, 1, device=device).uniform_(0.12, 0.35)
        a1 = torch.empty(B, 1, 1, device=device).uniform_(-1.8, 1.8)
        motion_dip = a1 * torch.exp(-((t - c1) / w1) ** 2)

        # [新增] 0.8–2.2 Hz 連續肢體擺動 (對齊階段 3 穿透 0.5 Hz 高通濾波器之低頻假影)
        freq = torch.empty(B, 1, 1, device=device).uniform_(0.8, 2.2)
        phase = torch.empty(B, 1, 1, device=device).uniform_(0.0, 2.0 * math.pi)
        wander_amp = torch.empty(B, 1, 1, device=device).uniform_(0.25, 0.65)
        limb_wander = wander_amp * torch.sin(2.0 * math.pi * freq * t + phase)

        emg_burst = 0.65 * torch.randn(B, 1, L, device=device) * torch.exp(-((t - c1) / (w1 * 2.5)) ** 2)

        mode_rand = torch.rand(B, 1, 1, device=device)
        inject_mask = (mode_rand < 0.60).float()                         # 60% 注入拉扯 + 連續擺動 + 肌電
        drop_elec_mask = ((mode_rand >= 0.60) & (mode_rand < 0.85)).float()

        x_corrupted = x_corrupted + inject_mask * coupler * (motion_dip + limb_wander + emg_burst)

        affected_leads = (coupler.abs() > 0.1).float()
        x_corrupted = (
            x_corrupted * (1.0 - drop_elec_mask * affected_leads)
            + (drop_elec_mask * affected_leads) * torch.randn_like(x) * 0.30
        )

        # 4. 輕噪恆等保真路徑 (預設 15%): 教導 DAE 遇到已乾淨 ECG 時不破壞微妙 P / ST-T 波形
        if (not force_corrupt) and self.clean_identity_prob > 0.0:
            is_clean_pass = (torch.rand(B, 1, 1, device=device) < self.clean_identity_prob)
            x_light = x + torch.randn_like(x) * 0.02
            x_noisy = torch.where(is_clean_pass, x_light, x_corrupted)
        else:
            x_noisy = x_corrupted

        clip_v = DAE_CONFIG["ecg_clip_value"]
        x_noisy = torch.clamp(x_noisy, min=-clip_v, max=clip_v)
        return x_noisy, target


# ==========================================
# 5. 尺度正規化 + MIMIC 原生順序 Einthoven / Goldberger 物理自洽損失
# ==========================================
def compute_qrs_gated_einthoven_loss(
    pred_norm: torch.Tensor,
    target_norm: torch.Tensor,
    stds: torch.Tensor,
    means: torch.Tensor,
) -> torch.Tensor:
    """
    在真實 mV 空間計算 Einthoven & Goldberger 代數殘差 (嚴格對應 MIMIC 順序 [I, II, III, aVR, aVF, aVL])，
    並除以該樣本 6 條肢體導程的平均標準差 (limb_scale) 正規化回無因次空間。
    QRS 區段維持 0.25 軟權重下限，確保肢體導程斷極時 R 波仍受幾何定律支撐，同時不壓損高聳尖峰。
    """
    precordial_amp = target_norm[:, 6:12, :].abs().mean(dim=1, keepdim=True)
    min_w = float(DAE_CONFIG["einthoven_qrs_min_weight"])
    time_weight = torch.clamp(1.0 - (1.0 - min_w) * (precordial_amp / 0.85), min=min_w, max=1.0).squeeze(1)

    pred_mv = pred_norm * stds + means
    L1, L2, L3 = pred_mv[:, 0, :], pred_mv[:, 1, :], pred_mv[:, 2, :]
    aVR, aVF, aVL = pred_mv[:, 3, :], pred_mv[:, 4, :], pred_mv[:, 5, :]

    res_einthoven = (L2 - L1 - L3).abs()
    res_avr = (aVR + 0.5 * (L1 + L2)).abs()
    res_avf = (aVF - (L2 - 0.5 * L1)).abs()   # index 4 = aVF
    res_avl = (aVL - (L1 - 0.5 * L2)).abs()   # index 5 = aVL

    limb_scale = stds[:, 0:6, :].mean(dim=1) + 1e-4  # (B, 1)
    norm_alg_res = ((res_einthoven + res_avr + res_avf + res_avl) / limb_scale) * time_weight
    return norm_alg_res.mean()


def compute_dae_losses(
    pred_fp32: torch.Tensor,
    target: torch.Tensor,
    stds: torch.Tensor,
    means: torch.Tensor,
):
    peak_weights = 1.0 + 6.0 * torch.clamp(target.abs(), max=3.5)
    rec_loss = (peak_weights * F.smooth_l1_loss(pred_fp32, target, reduction="none")).mean()

    baseline_mask = (target[:, :, 1:].abs() < 0.45).float()
    tv_loss = (baseline_mask * (pred_fp32[:, :, 1:] - pred_fp32[:, :, :-1]).abs()).mean()

    ein_loss = compute_qrs_gated_einthoven_loss(pred_fp32, target, stds, means)
    total_loss = (
        rec_loss
        + DAE_CONFIG["tv_loss_weight"] * tv_loss
        + DAE_CONFIG["einthoven_loss_weight"] * ein_loss
    )
    return total_loss, rec_loss, tv_loss, ein_loss


# ==========================================
# 6. 確定性驗證集評估函式
# ==========================================
@torch.no_grad()
def evaluate_dae(model, dataloader, frontend_filter, sqi_filter, corruptor, device):
    model.eval()
    torch.manual_seed(DAE_CONFIG["val_seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(DAE_CONFIG["val_seed"])

    total_loss, total_rec, total_ein = 0.0, 0.0, 0.0
    valid_samples, seen_samples = 0, 0
    clip_v = DAE_CONFIG["ecg_clip_value"]
    use_amp = device.type in ("mps", "cuda")

    for raw_batch in dataloader:
        raw_batch = raw_batch.to(device, non_blocking=True)
        seen_samples += raw_batch.size(0)

        clean_batch = frontend_filter(raw_batch)
        sqi_mask = sqi_filter(raw_batch, clean_batch)
        if sqi_mask.sum() == 0:
            continue

        clean_batch = clean_batch[sqi_mask]
        means = clean_batch.mean(dim=-1, keepdim=True)
        stds = torch.clamp(clean_batch.std(dim=-1, keepdim=True), min=1e-2)
        norm_x = torch.clamp((clean_batch - means) / stds, min=-clip_v, max=clip_v)

        x_noisy, target = corruptor(norm_x)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            pred = model(x_noisy)

        loss, rec_loss, _, ein_loss = compute_dae_losses(pred.float(), target, stds, means)
        if not torch.isfinite(loss):
            continue

        bs = clean_batch.size(0)
        total_loss += loss.item() * bs
        total_rec += rec_loss.item() * bs
        total_ein += ein_loss.item() * bs
        valid_samples += bs

    pass_rate = 100.0 * valid_samples / max(seen_samples, 1)
    return (
        total_loss / max(valid_samples, 1),
        total_rec / max(valid_samples, 1),
        total_ein / max(valid_samples, 1),
        pass_rate,
    )


# ==========================================
# 7. 未見驗證樣本視覺化對比 (原始 vs 降噪 & 人工污染修復測試)
# ==========================================
def plot_12lead_comparison(
    raw_ecg, denoised_ecg, fs=500, real_idx=0,
    title_prefix="Unseen Val Sample", save_path="ecg_qrs_gate_dae_v2_comparison.png"
):
    t = np.arange(raw_ecg.shape[-1]) / fs

    fig, axes = plt.subplots(6, 2, figsize=(18, 14), sharex=True)
    fig.suptitle(
        f"QRS-Gated & Einthoven-Consistent DAE v2 — MIMIC Lead Order ({title_prefix} | npy_idx #{real_idx})",
        fontsize=15, fontweight="bold", y=0.98
    )

    for i, lead in enumerate(LEAD_NAMES):
        row, col = i % 6, i // 6
        ax = axes[row, col]
        raw_centered = raw_ecg[i] - np.nanmedian(raw_ecg[i])
        ax.plot(t, raw_centered, color="#B0B0B0", linewidth=0.8, alpha=0.85, label="Input ECG (Centered)")
        ax.plot(t, denoised_ecg[i], color="#B85042", linewidth=1.15, label="DAE v2 Denoised")
        ax.set_ylabel(f"Lead {lead}\n(mV)", fontweight="bold", fontsize=10)
        ax.grid(True, which="both", linestyle="--", linewidth=0.5, color="#E0E0E0")
        if row == 0 and col == 1:
            ax.legend(loc="upper right", frameon=True, fontsize=9)
        if row == 5:
            ax.set_xlabel("Time (seconds)", fontsize=11)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=250)
    plt.close(fig)
    print(f"📊 已輸出視覺化對比圖: {save_path}")


# ==========================================
# 8. 主訓練迴圈
# ==========================================
def main():
    _REPO_ROOT = Path(__file__).resolve().parent.parent
    DATA_DIR = Path(os.environ.get("ECG_DATA_DIR", str(_REPO_ROOT / "data")))
    SAVE_DIR = Path(os.environ.get("ECG_WEIGHTS_DIR", str(_REPO_ROOT / "weights")))
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    NPY_PATH = DATA_DIR / "mimic_ecg.npy"
    TRAIN_VAL_DF_PATH = DATA_DIR / "train_val_df_v2.pkl"

    if not TRAIN_VAL_DF_PATH.exists():
        raise FileNotFoundError(
            f"❌ 找不到階段 1 輸出檔 {TRAIN_VAL_DF_PATH}！請先執行 tabular_data_v2.py 以確保零測試集洩漏。"
        )

    BEST_WEIGHT_PATH = SAVE_DIR / "morphology_dae_qrs_gate_v2_best.pth"
    LATEST_CKPT_PATH = SAVE_DIR / "morphology_dae_qrs_gate_v2_latest.pth"
    CONFIG_SAVE_PATH = SAVE_DIR / "morphology_dae_qrs_gate_v2_config.json"

    device = get_device()
    np.random.seed(DAE_CONFIG["seed"])
    torch.manual_seed(DAE_CONFIG["seed"])

    # 1. 載入階段 1 的 TrainVal 病患表，嚴格排除 20% Test Set
    df_tv = pd.read_pickle(TRAIN_VAL_DF_PATH).reset_index(drop=True)
    if "npy_index" not in df_tv.columns:
        raise KeyError("❌ train_val_df_v2.pkl 缺少 'npy_index' 欄位！")

    groups_tv = get_patient_groups(df_tv)
    gss = GroupShuffleSplit(
        n_splits=1, test_size=DAE_CONFIG["dae_val_ratio"], random_state=DAE_CONFIG["seed"]
    )
    dae_tr_pos, dae_va_pos = next(gss.split(df_tv, groups=groups_tv))

    # 驗證 DAE-Train 與 DAE-Val 零病患重疊
    assert len(set(groups_tv[dae_tr_pos]).intersection(set(groups_tv[dae_va_pos]))) == 0

    train_npy_indices = df_tv.iloc[dae_tr_pos]["npy_index"].values
    val_npy_indices = df_tv.iloc[dae_va_pos]["npy_index"].values

    # 開機物理自洽驗算 (確保 index 4=aVF, index 5=aVL)
    verify_mimic_lead_order(NPY_PATH, train_npy_indices, n_check=200)

    train_dataset = MIMICSubsetECGDataset(NPY_PATH, train_npy_indices, split_name="DAE-Train")
    val_dataset = MIMICSubsetECGDataset(NPY_PATH, val_npy_indices, split_name="DAE-Val")

    train_sampler = ChunkedRandomSampler(train_dataset, chunk_size=2048)
    train_loader = DataLoader(
        train_dataset,
        batch_size=DAE_CONFIG["batch_size"],
        sampler=train_sampler,
        num_workers=DAE_CONFIG["train_workers"],
        pin_memory=False,
        prefetch_factor=3,
        persistent_workers=(DAE_CONFIG["train_workers"] > 0),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=DAE_CONFIG["batch_size"],
        shuffle=False,
        num_workers=DAE_CONFIG["val_workers"],
        pin_memory=False,
        persistent_workers=False,
    )

    frontend_filter = GPUZeroPhaseFilter(
        seq_len=DAE_CONFIG["seq_len"], pad_len=DAE_CONFIG["pad_len"], fs=DAE_CONFIG["fs"]
    ).to(device)
    sqi_filter = GPUBatchSQIFilter(
        seq_len=DAE_CONFIG["seq_len"], fs=DAE_CONFIG["fs"]
    ).to(device)
    corruptor = GPUDenoisingCorruptor(
        channels=DAE_CONFIG["in_channels"],
        clean_identity_prob=DAE_CONFIG["clean_identity_prob"],
    ).to(device)

    model = MorphologyPreservingDAE(
        in_channels=DAE_CONFIG["in_channels"],
        out_channels=DAE_CONFIG["in_channels"],
        base_ch=DAE_CONFIG["base_ch"],
        gate_thresh=DAE_CONFIG["qrs_gate_thresh"],
        init_scale=DAE_CONFIG["qrs_gate_init_scale"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=DAE_CONFIG["max_lr"], weight_decay=DAE_CONFIG["weight_decay"]
    )
    total_steps = len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=DAE_CONFIG["max_lr"],
        epochs=DAE_CONFIG["epochs"],
        steps_per_epoch=total_steps,
        pct_start=0.1,
    )

    best_val_loss = float("inf")
    clip_v = DAE_CONFIG["ecg_clip_value"]
    use_amp = device.type in ("mps", "cuda")

    print(
        f"\n🚀 開始零洩漏 QRS-Gated DAE v2 (aVF/aVL 修復 + 連續肢體擺動去噪版) 預訓練 "
        f"(Train: {len(train_dataset):,} | Val: {len(val_dataset):,} | Batch: {DAE_CONFIG['batch_size']})"
    )

    for epoch in range(1, DAE_CONFIG["epochs"] + 1):
        torch.manual_seed(DAE_CONFIG["seed"] + epoch)
        model.train()

        epoch_loss, epoch_rec, epoch_ein = 0.0, 0.0, 0.0
        valid_samples, seen_samples = 0, 0
        t_start = time.time()

        for step, raw_batch in enumerate(train_loader, 1):
            raw_batch = raw_batch.to(device, non_blocking=True)
            seen_samples += raw_batch.size(0)

            clean_batch = frontend_filter(raw_batch)
            sqi_mask = sqi_filter(raw_batch, clean_batch)
            if sqi_mask.sum() == 0:
                scheduler.step()
                continue

            clean_batch = clean_batch[sqi_mask]
            means = clean_batch.mean(dim=-1, keepdim=True)
            stds = torch.clamp(clean_batch.std(dim=-1, keepdim=True), min=1e-2)
            norm_x = torch.clamp((clean_batch - means) / stds, min=-clip_v, max=clip_v)

            optimizer.zero_grad(set_to_none=True)
            x_noisy, target = corruptor(norm_x)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                pred = model(x_noisy)

            loss, rec_loss, _, ein_loss = compute_dae_losses(pred.float(), target, stds, means)
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            bs = clean_batch.size(0)
            epoch_loss += loss.item() * bs
            epoch_rec += rec_loss.item() * bs
            epoch_ein += ein_loss.item() * bs
            valid_samples += bs

            if step % 150 == 0 or step == total_steps:
                curr_loss = epoch_loss / max(valid_samples, 1)
                sqi_pass = 100.0 * valid_samples / max(seen_samples, 1)
                elapsed = time.time() - t_start
                speed = seen_samples / max(elapsed, 1e-3)
                print(
                    f"   Epoch [{epoch:02d}/{DAE_CONFIG['epochs']:02d}] Step [{step:04d}/{total_steps:04d}] | "
                    f"Train Loss: {curr_loss:.5f} | SQI通過率: {sqi_pass:5.1f}% | "
                    f"速度: {speed:.0f} samples/s | 耗時: {elapsed:.1f}s"
                )

        tr_loss = epoch_loss / max(valid_samples, 1)
        tr_rec = epoch_rec / max(valid_samples, 1)
        tr_ein = epoch_ein / max(valid_samples, 1)
        tr_sqi = 100.0 * valid_samples / max(seen_samples, 1)

        va_loss, va_rec, va_ein, va_sqi = evaluate_dae(
            model, val_loader, frontend_filter, sqi_filter, corruptor, device
        )
        epoch_time = time.time() - t_start

        print(
            f"✅ Epoch [{epoch:02d}/{DAE_CONFIG['epochs']:02d}] ({epoch_time:.1f}s) | "
            f"Train: {tr_loss:.5f} (Rec:{tr_rec:.4f}, Ein:{tr_ein:.4f}, SQI:{tr_sqi:.1f}%) | "
            f"Val: {va_loss:.5f} (Rec:{va_rec:.4f}, Ein:{va_ein:.4f}, SQI:{va_sqi:.1f}%)"
        )

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": tr_loss,
            "val_loss": va_loss,
            "config": DAE_CONFIG,
        }, LATEST_CKPT_PATH)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(model.state_dict(), BEST_WEIGHT_PATH)
            with open(CONFIG_SAVE_PATH, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        **DAE_CONFIG,
                        "lead_order_verified": True,
                        "best_epoch": epoch,
                        "best_val_loss": float(best_val_loss),
                        "best_val_rec": float(va_rec),
                        "best_val_ein": float(va_ein),
                    },
                    f, indent=2, ensure_ascii=False
                )
            print(f"   🌟 刷新最佳驗證 Loss ({best_val_loss:.5f} | Rec:{va_rec:.4f}, Ein:{va_ein:.4f})！已儲存至: {BEST_WEIGHT_PATH}")

    print(f"\n🎉 階段 2 DAE v2 (物理順序修復 + 連續肢體擺動去噪版) 預訓練完成！最佳驗證 Loss: {best_val_loss:.5f}")
    print(f"   權重位置: {BEST_WEIGHT_PATH}")
    print(f"   設定檔案: {CONFIG_SAVE_PATH}")

    # 2. 在未見驗證樣本上視覺化驗證 (1. 原波形降噪  2. 強制人工污染修復)
    model.load_state_dict(torch.load(BEST_WEIGHT_PATH, map_location=device, weights_only=True))
    model.eval()

    raw_sample, real_idx = val_dataset.get_raw(0)
    raw_tensor = torch.from_numpy(raw_sample).unsqueeze(0).to(device)

    with torch.no_grad():
        clean_tensor = frontend_filter(raw_tensor)
        mean_val = clean_tensor.mean(dim=-1, keepdim=True)
        std_val = torch.clamp(clean_tensor.std(dim=-1, keepdim=True), min=1e-2)
        norm_tensor = torch.clamp((clean_tensor - mean_val) / std_val, min=-clip_v, max=clip_v)

        denoised_norm = model(norm_tensor)
        denoised_ecg = (denoised_norm * std_val + mean_val).cpu().squeeze(0).numpy()

        torch.manual_seed(DAE_CONFIG["val_seed"])
        noisy_norm, _ = corruptor(norm_tensor, force_corrupt=True)
        repaired_norm = model(noisy_norm)
        noisy_ecg_mv = (noisy_norm * std_val + mean_val).cpu().squeeze(0).numpy()
        repaired_ecg_mv = (repaired_norm * std_val + mean_val).cpu().squeeze(0).numpy()

    plot_12lead_comparison(
        raw_sample, denoised_ecg, fs=int(DAE_CONFIG["fs"]), real_idx=real_idx,
        title_prefix="Unseen Val Raw -> Denoised",
        save_path=str(SAVE_DIR / "ecg_qrs_gate_dae_v2_val_raw.png"),
    )
    plot_12lead_comparison(
        noisy_ecg_mv, repaired_ecg_mv, fs=int(DAE_CONFIG["fs"]), real_idx=real_idx,
        title_prefix="Unseen Val Corrupted -> Repaired",
        save_path=str(SAVE_DIR / "ecg_qrs_gate_dae_v2_val_repaired.png"),
    )

    if getattr(train_loader, "_iterator", None) is not None:
        train_loader._iterator._shutdown_workers()
        train_loader._iterator = None
    train_dataset.close()
    val_dataset.close()


if __name__ == "__main__":
    main()