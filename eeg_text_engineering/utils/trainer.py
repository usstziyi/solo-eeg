# 训练和评估模块
# 注释使用中文，代码使用英语

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os
from sklearn.metrics import accuracy_score

class Trainer:
    def __init__(self, model, config):
        """初始化训练器"""
        self.model = model.to(config.DEVICE)
        self.config = config
        self.criterion = nn.CrossEntropyLoss(ignore_index=0)  # 忽略PAD标记
        self.optimizer = optim.Adam(
            model.parameters(), 
            lr=config.LEARNING_RATE, 
            weight_decay=config.WEIGHT_DECAY
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, 
            mode='min', 
            factor=0.1, 
            patience=5
        )
    
    def train_epoch(self, dataloader):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch in tqdm(dataloader, desc="Training"):
            eeg, text = batch
            eeg = eeg.to(self.config.DEVICE)
            text = text.to(self.config.DEVICE)
            
            # 输入是text的前n-1个 token，目标是text的后n-1个 token
            input_text = text[:, :-1]
            target_text = text[:, 1:]
            
            # 前向传播
            output = self.model(eeg, input_text)
            
            # 计算损失
            loss = self.criterion(output.view(-1, output.size(-1)), target_text.view(-1))
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # 计算准确率
            _, predicted = output.max(dim=-1)
            correct += (predicted == target_text).sum().item()
            total += target_text.numel()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(dataloader)
        accuracy = correct / total
        return avg_loss, accuracy
    
    def evaluate(self, dataloader):
        """评估模型"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                eeg, text = batch
                eeg = eeg.to(self.config.DEVICE)
                text = text.to(self.config.DEVICE)
                
                input_text = text[:, :-1]
                target_text = text[:, 1:]
                
                output = self.model(eeg, input_text)
                loss = self.criterion(output.view(-1, output.size(-1)), target_text.view(-1))
                
                _, predicted = output.max(dim=-1)
                correct += (predicted == target_text).sum().item()
                total += target_text.numel()
                
                total_loss += loss.item()
        
        avg_loss = total_loss / len(dataloader)
        accuracy = correct / total
        return avg_loss, accuracy
    
    def train(self, train_loader, val_loader):
        """训练模型"""
        best_val_loss = float('inf')
        patience = 0
        
        for epoch in range(self.config.EPOCHS):
            print(f"Epoch {epoch+1}/{self.config.EPOCHS}")
            
            # 训练
            train_loss, train_acc = self.train_epoch(train_loader)
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            
            # 验证
            val_loss, val_acc = self.evaluate(val_loader)
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            
            # 学习率调度
            self.scheduler.step(val_loss)
            
            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience = 0
                os.makedirs(self.config.CHECKPOINT_DIR, exist_ok=True)
                torch.save(self.model.state_dict(), f"{self.config.CHECKPOINT_DIR}/best_model.pth")
                print("Saved best model!")
            else:
                patience += 1
                if patience >= self.config.EARLY_STOP_PATIENCE:
                    print("Early stopping!")
                    break
            
            print()
        
        return best_val_loss

    def generate_text(self, eeg, vocab):
        """生成文本"""
        self.model.eval()
        with torch.no_grad():
            generated_ids = self.model.generate(eeg, vocab)
        
        # 转换ID为文本
        id_to_word = {v: k for k, v in vocab.items()}
        generated_texts = []
        
        for ids in generated_ids:
            words = []
            for id in ids:
                word = id_to_word.get(id.item(), '<UNK>')
                if word == '<EOS>':
                    break
                words.append(word)
            generated_text = ' '.join(words)
            generated_texts.append(generated_text)
        
        return generated_texts
