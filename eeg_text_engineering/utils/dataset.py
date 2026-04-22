# 数据加载模块
# 注释使用中文，代码使用英语

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from .preprocessing import EEGPreprocessor

class EEGTextDataset(Dataset):
    def __init__(self, data_dir, preprocessor=None, max_seq_len=100):
        """初始化数据集"""
        self.data_dir = data_dir
        self.preprocessor = preprocessor
        self.max_seq_len = max_seq_len
        self.data = self._load_data()
        self.vocab = self._build_vocab()
    
    def _load_data(self):
        """加载数据"""
        # 这里是示例实现，实际应根据数据格式调整
        # 假设数据格式为：(eeg_data, text)
        data = []
        
        # 模拟数据（实际使用时应替换为真实数据加载）
        for i in range(100):
            # 生成随机EEG数据 (channels, seq_length)
            eeg_data = np.random.randn(16, 1024)
            # 生成随机文本
            text = f"Sample text {i} about EEG signals and brain activity"
            data.append((eeg_data, text))
        
        return data
    
    def _build_vocab(self):
        """构建词汇表"""
        vocab = {
            '<PAD>': 0,
            '<SOS>': 1,
            '<EOS>': 2,
            '<UNK>': 3
        }
        
        # 统计词频
        word_freq = {}
        for _, text in self.data:
            words = text.lower().split()
            for word in words:
                word_freq[word] = word_freq.get(word, 0) + 1
        
        # 按词频排序，取前9996个词（预留4个特殊标记）
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:9996]
        for word, _ in sorted_words:
            vocab[word] = len(vocab)
        
        return vocab
    
    def _text_to_ids(self, text):
        """文本转ID序列"""
        words = text.lower().split()
        ids = [self.vocab.get(word, self.vocab['<UNK>']) for word in words]
        # 添加SOS和EOS标记
        ids = [self.vocab['<SOS>']] + ids + [self.vocab['<EOS>']]
        # 填充或截断
        if len(ids) > self.max_seq_len:
            ids = ids[:self.max_seq_len]
        else:
            ids += [self.vocab['<PAD>']] * (self.max_seq_len - len(ids))
        return ids
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        """获取单个样本"""
        eeg_data, text = self.data[idx]
        
        # 预处理EEG数据
        if self.preprocessor:
            eeg_data = self.preprocessor.preprocess(eeg_data)
        
        # 转换为张量
        eeg_tensor = torch.FloatTensor(eeg_data)
        text_ids = torch.LongTensor(self._text_to_ids(text))
        
        return eeg_tensor, text_ids

def get_dataloader(data_dir, batch_size=32, num_workers=4, preprocessor=None):
    """获取数据加载器"""
    dataset = EEGTextDataset(data_dir, preprocessor)
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        collate_fn=None
    )
    return dataloader, dataset.vocab
