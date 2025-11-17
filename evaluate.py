import torch
from pathlib import Path
from PIL import Image
import numpy as np

# 导入必要的模块
from args import get_args
from dataset import create_dataloaders, IMG_SIZE
from model import UNetLext
from utils import dice_score_from_logits

# 设置模型输入/输出通道
INPUT_CHANNELS = 1 
OUTPUT_CHANNELS = 1

def save_mask(tensor_mask, filename, output_dir):
    """将预测的 Tensor 掩码保存为 PNG 图像文件。"""
    mask_np = tensor_mask.squeeze().cpu().numpy()
    
    # 转换为二值图像 [0, 255]
    mask_img = (mask_np * 255).astype(np.uint8)
    
    pil_img = Image.fromarray(mask_img, mode='L')
    output_dir.mkdir(parents=True, exist_ok=True)
    pil_img.save(output_dir / filename)

@torch.no_grad()
def evaluate_model(model, data_loader, device, output_masks_dir=None):
    """
    在给定数据集上评估模型并计算 Dice Score，或保存预测掩码。
    """
    model.eval()
    total_dice_score = 0.0
    
    is_test_mode = data_loader.dataset.mode == 'test'
    
    if is_test_mode:
        print("Running in TEST mode: Generating and saving predicted masks.")
    else:
        print("Running in VALIDATION mode: Calculating Dice Score.")
        
    for i, data in enumerate(data_loader):
        if is_test_mode:
            images, filenames = data
            masks = None
        else:
            images, masks = data
        
        images = images.to(device, dtype=torch.float32)

        # 前向传播
        logits = model(images)
        
        # 将 logits 转换为硬性二值预测 (Hard Dice: 0 或 1)
        preds = (torch.sigmoid(logits) > 0.5).float()
        
        if is_test_mode:
            # 在测试集上，保存预测结果
            for j in range(preds.shape[0]):
                mask_filename = filenames[j].replace('.png', '_pred.png').replace('.jpg', '_pred.png')
                save_mask(preds[j], mask_filename, output_masks_dir)
        else:
            # 在验证集上，计算 Dice Score
            score = dice_score_from_logits(logits, masks.to(device, dtype=torch.float32))
            total_dice_score += score
            
    if not is_test_mode:
        avg_dice = total_dice_score / len(data_loader)
        return avg_dice
    else:
        return None

def main():
    args = get_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = Path(args.out_dir)
    
    # 1. 初始化模型并加载训练好的权重
    model = UNetLext(
        basic_width=32, depth=4, input_channels=INPUT_CHANNELS, output_channels=OUTPUT_CHANNELS
    ).to(device)
    
    weights_path = out_dir / 'best_model.pth'
    if not weights_path.exists():
        print(f"Error: Model weights not found at {weights_path}. Please run main.py first.")
        return
        
    print(f"Loading model weights from {weights_path}...")
    model.load_state_dict(torch.load(weights_path, map_location=device))
    
    # 2. 创建 DataLoader
    _, val_loader, test_loader = create_dataloaders(args)
    
    # 3. 在验证集上评估并报告 Dice Score 
    print("\n--- Final Evaluation on Validation Set ---")
    avg_val_dice = evaluate_model(model, val_loader, device)
    
    if avg_val_dice is not None:
        print(f"\n✅ Final Validation Dice Score: {avg_val_dice:.4f}")
        
    # 4. 在测试集上生成预测掩码
    test_masks_dir = out_dir / 'test_predictions'
    print(f"\n--- Generating Predictions for Test Set (50 images) ---")
    print(f"Saving masks to: {test_masks_dir}")
    evaluate_model(model, test_loader, device, output_masks_dir=test_masks_dir)
    print("✅ All test predictions saved.")

if __name__ == '__main__':
    main()