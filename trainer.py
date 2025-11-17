import torch
import time
from pathlib import Path

# Import the Dice Score metric from other files
from utils import dice_score_from_logits 

class Trainer:
    def __init__(self, model, optimizer, criterion, device, train_loader, val_loader, out_dir):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.out_dir = out_dir
        
        self.best_val_score = 0.0
        self.history = {'train_loss': [], 'val_loss': [], 'val_score': []}

    def _train_one_epoch(self):
        """Perform one epoch of training."""
        self.model.train()
        running_loss = 0.0
        start_time = time.time()
        
        for images, masks in self.train_loader:
            images = images.to(self.device, dtype=torch.float32)
            masks = masks.to(self.device, dtype=torch.float32)

            self.optimizer.zero_grad()
            logits = self.model(images)
            loss = self.criterion(logits, masks)
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item() * images.size(0)

        epoch_loss = running_loss / len(self.train_loader.dataset)
        end_time = time.time()
        print(f"  Train Loss: {epoch_loss:.4f} | Time: {end_time - start_time:.2f}s")
        return epoch_loss

    @torch.no_grad()
    def _validate(self):
        """Perform verification."""
        self.model.eval()
        running_loss = 0.0
        running_score = 0.0
        
        for images, masks in self.val_loader:
            images = images.to(self.device, dtype=torch.float32)
            masks = masks.to(self.device, dtype=torch.float32)

            logits = self.model(images)
            loss = self.criterion(logits, masks)
            running_loss += loss.item() * images.size(0)
            
            score = dice_score_from_logits(logits, masks.to(device=self.device, dtype=torch.float32))
            running_score += score * images.size(0)

        val_loss = running_loss / len(self.val_loader.dataset)
        val_score = running_score / len(self.val_loader.dataset) 
        
        print(f"  Validation Loss: {val_loss:.4f} | Validation Dice Score: {val_score:.4f}")
        return val_loss, val_score

    def run(self, epochs: int):
        """Run the complete training and validation cycle."""
        for epoch in range(1, epochs + 1):
            print(f"--- Epoch {epoch}/{epochs} ---")
            
            train_loss = self._train_one_epoch()
            val_loss, val_score = self._validate()
            
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_score'].append(val_score)

            # Model preservation logic (based on the highest validation Dice Score)
            if val_score > self.best_val_score:
                self.best_val_score = val_score
                model_save_path = self.out_dir / 'best_model.pth'
                torch.save(self.model.state_dict(), model_save_path)
                print(f"*** New best score ({val_score:.4f}). Model saved to {model_save_path} ***")