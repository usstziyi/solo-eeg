# 训练脚本
# 注释使用中文，代码使用英语

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import Config
from utils.preprocessing import EEGPreprocessor
from utils.dataset import get_dataloader
from models.model import EEGToTextModel
from utils.trainer import Trainer

def main():
    """主函数"""
    # 加载配置
    config = Config()
    
    # 初始化预处理器
    preprocessor = EEGPreprocessor(
        sampling_rate=config.SAMPLING_RATE,
        high_pass=config.HIGH_PASS,
        low_pass=config.LOW_PASS,
        notch_freq=config.NOTCH_FREQ
    )
    
    # 获取数据加载器
    train_loader, vocab = get_dataloader(
        config.DATA_DIR,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
        preprocessor=preprocessor
    )
    
    # 由于是示例，使用相同的数据作为验证集
    val_loader, _ = get_dataloader(
        config.DATA_DIR,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
        preprocessor=preprocessor
    )
    
    # 初始化模型
    model = EEGToTextModel(
        num_channels=config.NUM_CHANNELS,
        vocab_size=len(vocab),
        cnn_hidden_dim=config.CNN_HIDDEN_DIM,
        transformer_hidden_dim=config.TRANSFORMER_HIDDEN_DIM
    )
    
    # 初始化训练器
    trainer = Trainer(model, config)
    
    # 开始训练
    print("开始训练...")
    best_loss = trainer.train(train_loader, val_loader)
    print(f"训练完成，最佳验证损失: {best_loss:.4f}")

if __name__ == "__main__":
    main()
