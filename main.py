import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path

# Import the necessary functions and classes from other files
from args import get_args          
from dataset import create_dataloaders
from model import UNetLext         
from trainer import Trainer        
from utils import dice_loss_from_logits 

def main():
    # 1. Get command-line parameters
    args = get_args()
    
    # 2. Set up the device (GPU/CPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 3. Create an output directory
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 4. create DataLoader
    print("Loading data...")
    train_loader, val_loader, test_loader = create_dataloaders(args)

    # 5. Initialize the model (ensure input_channels=1)
    print("Initializing model...")
    model = UNetLext(
        basic_width=32,          
        depth=4,                 
        input_channels=1,        
        output_channels=1,       
        convolution='regular',
        activation='relu'
    ).to(device)
    
    # 6. Define the optimizer
    optimizer = optim.Adam(
        model.parameters(), 
        lr=args.lr, 
        weight_decay=args.wd
    )
    
    # 7. Dice Loss
    criterion = dice_loss_from_logits 

    # 8. Initialize and run Trainer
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