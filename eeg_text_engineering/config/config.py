# 配置文件
# 注释使用中文，代码使用英语

class Config:
    # 数据配置
    DATA_DIR = "data/"
    BATCH_SIZE = 32
    NUM_WORKERS = 4
    SAMPLING_RATE = 256  # 采样率
    NUM_CHANNELS = 16     # 通道数
    SEQ_LENGTH = 1024     # 序列长度
    
    # 预处理配置
    HIGH_PASS = 0.5       # 高通滤波
    LOW_PASS = 30.0       # 低通滤波
    NOTCH_FREQ = 50.0     # 陷波频率
    
    # CNN配置
    CNN_HIDDEN_DIM = 64
    CNN_LAYERS = 3
    CNN_KERNEL_SIZE = 3
    
    # Transformer配置
    TRANSFORMER_HIDDEN_DIM = 256
    TRANSFORMER_LAYERS = 4
    TRANSFORMER_HEADS = 4
    TRANSFORMER_DROPOUT = 0.1
    
    # 文本生成配置
    VOCAB_SIZE = 10000
    MAX_SEQ_LEN = 100
    BEAM_SIZE = 5
    
    # 训练配置
    EPOCHS = 100
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5
    EARLY_STOP_PATIENCE = 10
    
    # 路径配置
    CHECKPOINT_DIR = "checkpoints/"
    LOG_DIR = "logs/"
    
    # 其他配置
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 导入必要的库
import torch
