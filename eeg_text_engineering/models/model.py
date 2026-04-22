# 模型模块
# 注释使用中文，代码使用英语

import torch
import torch.nn as nn
import torch.nn.functional as F

class SpatialTemporalCNN(nn.Module):
    """空间-时间CNN，用于提取EEG特征"""
    def __init__(self, num_channels, hidden_dim=64, layers=3, kernel_size=3):
        super(SpatialTemporalCNN, self).__init__()
        
        # 空间卷积层（处理通道间关系）
        self.spatial_conv = nn.Conv1d(num_channels, hidden_dim, kernel_size=1)
        
        # 时间卷积层
        self.temporal_convs = nn.ModuleList()
        for i in range(layers):
            in_channels = hidden_dim if i > 0 else hidden_dim
            out_channels = hidden_dim * 2 if i < layers - 1 else hidden_dim
            self.temporal_convs.append(
                nn.Sequential(
                    nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=1),
                    nn.BatchNorm1d(out_channels),
                    nn.ReLU(),
                    nn.MaxPool1d(kernel_size=2, stride=2)
                )
            )
    
    def forward(self, x):
        """前向传播"""
        # 输入形状: (batch_size, num_channels, seq_length)
        
        # 空间卷积
        x = self.spatial_conv(x)
        
        # 时间卷积
        for conv in self.temporal_convs:
            x = conv(x)
        
        # 输出形状: (batch_size, hidden_dim, seq_length/2^(layers))
        return x

class PositionalEncoding(nn.Module):
    """位置编码"""
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """前向传播"""
        x = x + self.pe[:x.size(0), :]
        return x

class TransformerEncoder(nn.Module):
    """Transformer编码器"""
    def __init__(self, input_dim, hidden_dim=256, num_layers=4, num_heads=4, dropout=0.1):
        super(TransformerEncoder, self).__init__()
        
        # 线性投影
        self.proj = nn.Linear(input_dim, hidden_dim)
        
        # 位置编码
        self.pos_encoder = PositionalEncoding(hidden_dim)
        
        # Transformer编码器层
        encoder_layers = nn.TransformerEncoderLayer(hidden_dim, num_heads, hidden_dim * 4, dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
    
    def forward(self, x):
        """前向传播"""
        # 输入形状: (batch_size, hidden_dim, seq_length)
        # 转置为: (seq_length, batch_size, hidden_dim)
        x = x.permute(2, 0, 1)
        
        # 线性投影
        x = self.proj(x)
        
        # 位置编码
        x = self.pos_encoder(x)
        
        # Transformer编码
        x = self.transformer_encoder(x)
        
        # 输出形状: (seq_length, batch_size, hidden_dim)
        return x

class TransformerDecoder(nn.Module):
    """Transformer解码器"""
    def __init__(self, vocab_size, hidden_dim=256, num_layers=4, num_heads=4, dropout=0.1):
        super(TransformerDecoder, self).__init__()
        
        # 词嵌入
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        
        # 位置编码
        self.pos_encoder = PositionalEncoding(hidden_dim)
        
        # Transformer解码器层
        decoder_layers = nn.TransformerDecoderLayer(hidden_dim, num_heads, hidden_dim * 4, dropout)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layers, num_layers)
        
        # 输出层
        self.fc = nn.Linear(hidden_dim, vocab_size)
    
    def forward(self, tgt, memory):
        """前向传播"""
        # 输入形状: tgt (batch_size, seq_length)
        # 转置为: (seq_length, batch_size)
        tgt = tgt.permute(1, 0)
        
        # 词嵌入
        tgt = self.embedding(tgt)
        
        # 位置编码
        tgt = self.pos_encoder(tgt)
        
        # 生成掩码
        tgt_seq_len = tgt.size(0)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_seq_len).to(tgt.device)
        
        # Transformer解码
        output = self.transformer_decoder(tgt, memory, tgt_mask=tgt_mask)
        
        # 输出层
        output = self.fc(output)
        
        # 输出形状: (seq_length, batch_size, vocab_size)
        return output

class EEGToTextModel(nn.Module):
    """EEG转Text模型"""
    def __init__(self, num_channels, vocab_size, cnn_hidden_dim=64, transformer_hidden_dim=256):
        super(EEGToTextModel, self).__init__()
        
        # CNN特征提取
        self.cnn = SpatialTemporalCNN(num_channels, cnn_hidden_dim)
        
        # Transformer编码器
        self.encoder = TransformerEncoder(cnn_hidden_dim, transformer_hidden_dim)
        
        # Transformer解码器
        self.decoder = TransformerDecoder(vocab_size, transformer_hidden_dim)
    
    def forward(self, eeg, text):
        """前向传播"""
        # CNN特征提取
        cnn_features = self.cnn(eeg)
        
        # Transformer编码
        memory = self.encoder(cnn_features)
        
        # Transformer解码
        output = self.decoder(text, memory)
        
        return output
    
    def generate(self, eeg, vocab, max_len=100):
        """生成文本"""
        # CNN特征提取
        cnn_features = self.cnn(eeg)
        
        # Transformer编码
        memory = self.encoder(cnn_features)
        
        # 生成过程
        batch_size = eeg.size(0)
        device = eeg.device
        
        # 初始输入：SOS标记
        tgt = torch.tensor([vocab['<SOS>']] * batch_size, device=device).unsqueeze(1)
        
        generated = []
        for _ in range(max_len):
            output = self.decoder(tgt, memory)
            next_token = output[-1, :, :].argmax(dim=-1)
            generated.append(next_token.unsqueeze(1))
            tgt = torch.cat([tgt, next_token.unsqueeze(1)], dim=1)
            
            # 检查是否生成了EOS标记
            if (next_token == vocab['<EOS>']).all():
                break
        
        generated = torch.cat(generated, dim=1)
        return generated
