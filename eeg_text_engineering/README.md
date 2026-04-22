# EEG信号转Text工程

## 工程结构

```
eeg_text_engineering/
├── config/            # 配置文件
│   └── config.py      # 模型和训练配置
├── data/              # 数据目录
├── models/            # 模型定义
│   └── model.py       # CNN + Transformer模型
├── utils/             # 工具函数
│   ├── preprocessing.py  # 数据预处理
│   ├── dataset.py         # 数据加载
│   └── trainer.py         # 训练和评估
├── scripts/           # 脚本文件
│   ├── train.py       # 训练脚本
│   └── inference.py   # 推理脚本
└── requirements.txt   # 依赖项
```

## 技术栈

- PyTorch：深度学习框架
- NumPy/SciPy：科学计算
- MNE-Python：EEG信号处理
- scikit-learn：机器学习工具
- tqdm：进度条

## 安装依赖

```bash
pip install -r requirements.txt
```

## 训练模型

```bash
cd scripts
python train.py
```

## 推理

```bash
cd scripts
python inference.py
```

## 模型架构

1. **数据预处理**：滤波、去噪、归一化、数据增强
2. **CNN特征提取**：空间-时间CNN，捕获通道间关系和时序特征
3. **Transformer编码**：处理长序列依赖
4. **Transformer解码**：自回归生成文本

## 注意事项

- 当前使用的是模拟数据，实际使用时需要替换为真实EEG数据
- 词汇表需要根据实际文本数据重新构建
- 可以根据需要调整模型参数和训练配置
