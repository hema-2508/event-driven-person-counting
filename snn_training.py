"""
OPTIMIZED SNN TRAINING - Person Counting
Target: 90%+ accuracy with neuromorphic approach
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from tqdm import tqdm

class SurrogateGradientSpike(torch.autograd.Function):
    """Fast sigmoid surrogate gradient"""
    scale = 100.0
    
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return (input > 0).float()
    
    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        grad = grad_output / (SurrogateGradientSpike.scale * torch.abs(input) + 1.0) ** 2
        return grad

spike_fn = SurrogateGradientSpike.apply

class LIFLayer(nn.Module):
    """Optimized LIF neuron layer with learnable parameters"""
    def __init__(self, threshold=1.0, tau=0.5):
        super(LIFLayer, self).__init__()
        self.threshold = nn.Parameter(torch.tensor(threshold))
        self.tau = nn.Parameter(torch.tensor(tau))
    
    def forward(self, x, mem):
        decay = torch.sigmoid(self.tau)
        mem = mem * decay + x
        spike = spike_fn(mem - self.threshold)
        mem = mem - spike * self.threshold  # Soft reset
        return spike, mem

class OptimizedPersonCountSNN(nn.Module):
    """High-accuracy Spiking Neural Network"""
    def __init__(self, num_classes=4, time_steps=25):
        super(OptimizedPersonCountSNN, self).__init__()
        self.time_steps = time_steps
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.lif1 = LIFLayer(threshold=0.5, tau=0.5)
        
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.lif2 = LIFLayer(threshold=0.5, tau=0.5)
        
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.lif3 = LIFLayer(threshold=0.5, tau=0.5)
        
        self.conv4 = nn.Conv2d(128, 256, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.lif4 = LIFLayer(threshold=0.5, tau=0.5)
        
        self.pool = nn.AvgPool2d(2, 2)
        
        # FC layers
        self.fc1 = nn.Linear(256 * 4 * 4, 512)
        self.bn5 = nn.BatchNorm1d(512)
        self.lif5 = LIFLayer(threshold=0.5, tau=0.5)
        
        self.fc2 = nn.Linear(512, 256)
        self.bn6 = nn.BatchNorm1d(256)
        self.lif6 = LIFLayer(threshold=0.5, tau=0.5)
        
        self.fc3 = nn.Linear(256, num_classes)
        
    def forward(self, x):
        batch_size = x.size(0)
        device = x.device
        
        # Initialize membrane potentials
        mem1 = torch.zeros(batch_size, 32, 64, 64).to(device)
        mem2 = torch.zeros(batch_size, 64, 32, 32).to(device)
        mem3 = torch.zeros(batch_size, 128, 16, 16).to(device)
        mem4 = torch.zeros(batch_size, 256, 8, 8).to(device)
        mem5 = torch.zeros(batch_size, 512).to(device)
        mem6 = torch.zeros(batch_size, 256).to(device)
        
        output_sum = torch.zeros(batch_size, 4).to(device)
        
        # Process over time steps
        for t in range(self.time_steps):
            # Input encoding with rate coding
            scale = 1.0 - 0.2 * (t / self.time_steps)
            x_t = x * scale
            
            if self.training:
                x_t = x_t + torch.randn_like(x_t) * 0.02
            
            # Layer 1
            c1 = self.bn1(self.conv1(x_t))
            s1, mem1 = self.lif1(c1, mem1)
            s1 = self.pool(s1)
            
            # Layer 2
            c2 = self.bn2(self.conv2(s1))
            s2, mem2 = self.lif2(c2, mem2)
            s2 = self.pool(s2)
            
            # Layer 3
            c3 = self.bn3(self.conv3(s2))
            s3, mem3 = self.lif3(c3, mem3)
            s3 = self.pool(s3)
            
            # Layer 4
            c4 = self.bn4(self.conv4(s3))
            s4, mem4 = self.lif4(c4, mem4)
            s4 = self.pool(s4)
            
            # Flatten
            s4_flat = s4.view(batch_size, -1)
            
            # FC layers
            f1 = self.bn5(self.fc1(s4_flat))
            s5, mem5 = self.lif5(f1, mem5)
            
            f2 = self.bn6(self.fc2(s5))
            s6, mem6 = self.lif6(f2, mem6)
            
            # Output
            output = self.fc3(s6)
            output_sum += output
        
        return output_sum / self.time_steps

class PersonDataset(Dataset):
    def __init__(self, image_paths, labels, augment=False):
        self.image_paths = image_paths
        self.labels = labels
        self.augment = augment
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img = cv2.imread(self.image_paths[idx], cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (64, 64))
        
        if self.augment:
            if np.random.rand() > 0.5:
                img = cv2.flip(img, 1)
            
            alpha = np.random.uniform(0.7, 1.3)
            beta = np.random.uniform(-30, 30)
            img = np.clip(alpha * img + beta, 0, 255).astype(np.uint8)
            
            angle = np.random.uniform(-15, 15)
            M = cv2.getRotationMatrix2D((32, 32), angle, 1.0)
            img = cv2.warpAffine(img, M, (64, 64))
            
            if np.random.rand() > 0.5:
                crop_size = np.random.randint(56, 64)
                start = np.random.randint(0, 64 - crop_size)
                img = img[start:start+crop_size, start:start+crop_size]
                img = cv2.resize(img, (64, 64))
        
        img = img.astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5
        
        img = torch.from_numpy(img).unsqueeze(0)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return img, label

def load_dataset(base_dir="person_dataset"):
    label_map = {
        '0_people': 0,
        '1_person': 1,
        '2_people': 2,
        '3_people': 3
    }
    
    train_paths, train_labels = [], []
    test_paths, test_labels = [], []
    
    for label_name, label_id in label_map.items():
        train_folder = os.path.join(base_dir, 'train', label_name)
        if os.path.exists(train_folder):
            for filename in os.listdir(train_folder):
                if filename.endswith(('.jpg', '.png')):
                    train_paths.append(os.path.join(train_folder, filename))
                    train_labels.append(label_id)
        
        test_folder = os.path.join(base_dir, 'test', label_name)
        if os.path.exists(test_folder):
            for filename in os.listdir(test_folder):
                if filename.endswith(('.jpg', '.png')):
                    test_paths.append(os.path.join(test_folder, filename))
                    test_labels.append(label_id)
    
    return train_paths, train_labels, test_paths, test_labels

def train_snn():
    print("=" * 80)
    print("🟢 OPTIMIZED SNN TRAINING - Person Counting")
    print("=" * 80)
    
    print("📁 Loading dataset...")
    X_train, y_train, X_test, y_test = load_dataset()
    
    if len(X_train) == 0:
        print("❌ No training images found!")
        return
    
    print(f"✅ Loaded {len(X_train)} training, {len(X_test)} test images")
    
    for i in range(4):
        train_count = y_train.count(i)
        test_count = y_test.count(i)
        print(f"   Class {i}: {train_count} train, {test_count} test")
    
    train_dataset = PersonDataset(X_train, y_train, augment=True)
    test_dataset = PersonDataset(X_test, y_test, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Device: {device}")
    
    model = OptimizedPersonCountSNN(num_classes=4, time_steps=25).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max',
                                                           patience=5, factor=0.5)
    
    num_epochs = 50
    train_losses, train_accs, test_accs = [], [], []
    best_acc = 0.0
    patience_counter = 0
    
    print("\n🧠 SNN Training started (target: 90%+ accuracy)...")
    print("-" * 80)
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        train_loss = running_loss / len(train_loader)
        train_acc = 100 * correct_train / total_train
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        model.eval()
        correct = 0
        total = 0
        class_correct = [0] * 4
        class_total = [0] * 4
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                for i in range(labels.size(0)):
                    label = labels[i].item()
                    class_correct[label] += (predicted[i] == labels[i]).item()
                    class_total[label] += 1
        
        test_acc = 100 * correct / total
        test_accs.append(test_acc)
        
        scheduler.step(test_acc)
        
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), 'snn_person_count.pth')
            patience_counter = 0
        else:
            patience_counter += 1
        
        print(f"Epoch {epoch+1:02d} | Loss: {train_loss:.4f} | "
              f"Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}% | "
              f"Best: {best_acc:.2f}%")
        
        if (epoch + 1) % 10 == 0:
            print("  Per-class accuracy:")
            for i in range(4):
                if class_total[i] > 0:
                    acc = 100 * class_correct[i] / class_total[i]
                    print(f"    Class {i}: {acc:.1f}%")
        
        if patience_counter >= 15:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break
    
    print(f"\n✅ Best model saved: {best_acc:.2f}% accuracy")
    
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(train_losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    
    plt.subplot(1, 3, 2)
    plt.plot(train_accs, label='Train')
    plt.plot(test_accs, label='Test')
    plt.title('Accuracy Over Time')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 3, 3)
    for i in range(4):
        if class_total[i] > 0:
            acc = 100 * class_correct[i] / class_total[i]
            plt.bar(i, acc)
    plt.title('Final Per-Class Accuracy')
    plt.xlabel('Class')
    plt.ylabel('Accuracy (%)')
    plt.xticks([0, 1, 2, 3], ['0', '1', '2', '3'])
    plt.grid(True, axis='y')
    
    plt.tight_layout()
    plt.savefig('snn_training_results.png', dpi=150)
    print("✅ Training curves saved: snn_training_results.png")
    
    print("\n" + "=" * 80)
    print("📊 FINAL SNN RESULTS:")
    print(f"   Best Test Accuracy: {best_acc:.2f}%")
    print(f"   Final Train Accuracy: {train_accs[-1]:.2f}%")
    print("=" * 80)

if __name__ == "__main__":
    train_snn()
