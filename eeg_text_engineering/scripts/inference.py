# 推理脚本
# 注释使用中文，代码使用英语

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from config.config import Config
from utils.preprocessing import EEGPreprocessor
from models.model import EEGToTextModel

def load_model(model_path, config, vocab):
    """加载模型"""
    model = EEGToTextModel(
        num_channels=config.NUM_CHANNELS,
        vocab_size=len(vocab),
        cnn_hidden_dim=config.CNN_HIDDEN_DIM,
        transformer_hidden_dim=config.TRANSFORMER_HIDDEN_DIM
    )
    model.load_state_dict(torch.load(model_path, map_location=config.DEVICE))
    model.to(config.DEVICE)
    model.eval()
    return model

def generate_from_eeg(eeg_data, model, preprocessor, vocab, config):
    """从EEG数据生成文本"""
    # 预处理EEG数据
    preprocessed_eeg = preprocessor.preprocess(eeg_data)
    
    # 转换为张量
    eeg_tensor = torch.FloatTensor(preprocessed_eeg).unsqueeze(0).to(config.DEVICE)
    
    # 生成文本
    id_to_word = {v: k for k, v in vocab.items()}
    
    # 使用模型生成
    model.eval()
    with torch.no_grad():
        generated_ids = model.generate(eeg_tensor, vocab)
    
    # 转换ID为文本
    words = []
    for id in generated_ids[0]:
        word = id_to_word.get(id.item(), '<UNK>')
        if word == '<EOS>':
            break
        words.append(word)
    
    generated_text = ' '.join(words)
    return generated_text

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
    
    # 构建词汇表（实际使用时应加载训练时的词汇表）
    vocab = {
        '<PAD>': 0,
        '<SOS>': 1,
        '<EOS>': 2,
        '<UNK>': 3,
        'sample': 4,
        'text': 5,
        'about': 6,
        'eeg': 7,
        'signals': 8,
        'and': 9,
        'brain': 10,
        'activity': 11
    }
    
    # 加载模型
    model_path = f"{config.CHECKPOINT_DIR}/best_model.pth"
    if os.path.exists(model_path):
        model = load_model(model_path, config, vocab)
        print("模型加载成功！")
    else:
        print("模型文件不存在，请先训练模型。")
        return
    
    # 生成示例EEG数据
    eeg_data = np.random.randn(config.NUM_CHANNELS, config.SEQ_LENGTH)
    
    # 生成文本
    generated_text = generate_from_eeg(eeg_data, model, preprocessor, vocab, config)
    print(f"生成的文本: {generated_text}")

if __name__ == "__main__":
    main()
