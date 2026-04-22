# 数据预处理模块
# 注释使用中文，代码使用英语

import numpy as np
from scipy import signal
from scipy.signal import butter, lfilter, iirnotch
import mne
from sklearn.decomposition import FastICA

class EEGPreprocessor:
    def __init__(self, sampling_rate=256, high_pass=0.5, low_pass=30.0, notch_freq=50.0):
        """初始化预处理器"""
        self.sampling_rate = sampling_rate
        self.high_pass = high_pass
        self.low_pass = low_pass
        self.notch_freq = notch_freq
        self.ica = FastICA(n_components=10, random_state=42)
    
    def filter_signal(self, eeg_data):
        """滤波处理"""
        # 高通滤波
        b, a = butter(4, self.high_pass, btype='highpass', fs=self.sampling_rate)
        filtered = lfilter(b, a, eeg_data, axis=-1)
        
        # 低通滤波
        b, a = butter(4, self.low_pass, btype='lowpass', fs=self.sampling_rate)
        filtered = lfilter(b, a, filtered, axis=-1)
        
        # 陷波滤波
        b, a = iirnotch(self.notch_freq, 30, self.sampling_rate)
        filtered = lfilter(b, a, filtered, axis=-1)
        
        return filtered
    
    def remove_artifacts(self, eeg_data):
        """去除伪迹"""
        # ICA去噪
        n_channels, n_samples = eeg_data.shape
        if n_channels > 1:
            # 对多通道数据应用ICA
            transformed = self.ica.fit_transform(eeg_data.T).T
            # 简单阈值过滤
            threshold = 3 * np.std(transformed, axis=-1, keepdims=True)
            transformed = np.clip(transformed, -threshold, threshold)
            return transformed
        return eeg_data
    
    def normalize(self, eeg_data):
        """信号归一化"""
        mean = np.mean(eeg_data, axis=-1, keepdims=True)
        std = np.std(eeg_data, axis=-1, keepdims=True)
        return (eeg_data - mean) / (std + 1e-8)
    
    def data_augmentation(self, eeg_data):
        """数据增强"""
        augmented = []
        
        # 原始数据
        augmented.append(eeg_data)
        
        # 高斯噪声注入
        noise = np.random.normal(0, 0.01, eeg_data.shape)
        augmented.append(eeg_data + noise)
        
        # 时间扭曲（简单实现）
        if eeg_data.shape[-1] > 100:
            # 随机裁剪
            start = np.random.randint(0, eeg_data.shape[-1] - 100)
            augmented.append(eeg_data[:, start:start+100])
        
        # 信号幅度缩放
        scale = np.random.uniform(0.8, 1.2)
        augmented.append(eeg_data * scale)
        
        return augmented
    
    def preprocess(self, eeg_data):
        """完整预处理流程"""
        # 滤波
        filtered = self.filter_signal(eeg_data)
        # 去噪
        denoised = self.remove_artifacts(filtered)
        # 归一化
        normalized = self.normalize(denoised)
        return normalized
