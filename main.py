import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path

# 从其他文件导入必要的函数和类
from args import get_args          
from dataset import create_dataloaders
from model import UNetLext         
from trainer import Trainer        
from utils import dice_loss_from_logits 

def main():
    # 1. 获取命令行参数
    args = get_args()
    
    # 2. 设置设备 (GPU/CPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 3. 创建输出目录
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 4. 创建 DataLoader
    print("Loading data...")
    train_loader, val_loader, test_loader = create_dataloaders(args)

    # 5. 初始化模型 (确保 input_channels=1)
    print("Initializing model...")
    model = UNetLext(
        basic_width=32,          
        depth=4,                 
        input_channels=1,        
        output_channels=1,       
        convolution='regular',
        activation='relu'
    ).to(device)
    
    # 6. 定义优化器
    optimizer = optim.Adam(
        model.parameters(), 
        lr=args.lr, 
        weight_decay=args.wd
    )
    
    # 7. 定义损失函数 (Dice Loss)
    criterion = dice_loss_from_logits 

    # 8. 初始化并运行 Trainer
    print(f"Starting training for {int(args.epochs)} epochs...")
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        train_loader=train_loader,
        val_loader=val_loader,
        out_dir=out_dir
    )
    
    trainer.run(epochs=int(args.epochs))

    print("Training finished.")

if __name__ == '__main__':
    main()