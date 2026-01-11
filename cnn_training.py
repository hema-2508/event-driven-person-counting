"""
OPTIMIZED CNN TRAINING - Person Counting
Target: 95%+ accuracy with robust training
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from tqdm import tqdm

class OptimizedPersonCountCNN(nn.Module):
    """Enhanced CNN for high accuracy person counting"""
    def __init__(self, num_classes=4):
        super(OptimizedPersonCountCNN, self).__init__()
        
        # Convolutional blocks with batch norm
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        
        # Fully connected layers
        self.fc1 = nn.Linear(256 * 4 * 4, 512)
        self.bn5 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, 256)
        self.bn6 = nn.BatchNorm1d(256)
        self.fc3 = nn.Linear(256, num_classes)
        
    def forward(self, x):
        # Conv block 1
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)  # 32x32
        
        # Conv block 2
        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)  # 16x16
        
        # Conv block 3
        x = torch.relu(self.bn3(self.conv3(x)))
        x = self.pool(x)  # 8x8
        
        # Conv block 4
        x = torch.relu(self.bn4(self.conv4(x)))
        x = self.pool(x)  # 4x4
        
        # Flatten
        x = x.view(-1, 256 * 4 * 4)
        
        # FC layers
        x = torch.relu(self.bn5(self.fc1(x)))
        x = self.dropout(x)
        
        x = torch.relu(self.bn6(self.fc2(x)))
        x = self.dropout(x)
        
        x = self.fc3(x)
        
        return x

class PersonDataset(Dataset):
    """Enhanced dataset with strong augmentation"""
    def __init__(self, image_paths, labels, augment=False):
        self.image_paths = image_paths
        self.labels = labels
        self.augment = augment
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img = cv2.imread(self.image_paths[idx], cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (64, 64))
        
        # Strong augmentation for training
        if self.augment:
            # Horizontal flip
            if np.random.rand() > 0.5:
                img = cv2.flip(img, 1)
            
            # Brightness and contrast
            alpha = np.random.uniform(0.7, 1.3)  # Contrast
            beta = np.random.uniform(-30, 30)    # Brightness
            img = np.clip(alpha * img + beta, 0, 255).astype(np.uint8)
            
            # Rotation
            angle = np.random.uniform(-15, 15)
            M = cv2.getRotationMatrix2D((32, 32), angle, 1.0)
            img = cv2.warpAffine(img, M, (64, 64))
            
            # Random crop and resize
            if np.random.rand() > 0.5:
                crop_size = np.random.randint(56, 64)
                start = np.random.randint(0, 64 - crop_size)
                img = img[start:start+crop_size, start:start+crop_size]
                img = cv2.resize(img, (64, 64))
            
            # Gaussian noise
            if np.random.rand() > 0.7:
                noise = np.random.normal(0, 5, img.shape)
                img = np.clip(img + noise, 0, 255).astype(np.uint8)
        
        # Normalize
        img = img.astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5
        
        img = torch.from_numpy(img).unsqueeze(0)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return img, label

def load_dataset(base_dir="person_dataset"):
    """Load training and test sets"""
    label_map = {
        '0_people': 0,
        '1_person': 1,
        '2_people': 2,
        '3_people': 3
    }
    
    train_paths, train_labels = [], []
    test_paths, test_labels = [], []
    
    for label_name, label_id in label_map.items():
        # Training set
        train_folder = os.path.join(base_dir, 'train', label_name)
        if os.path.exists(train_folder):
            for filename in os.listdir(train_folder):
                if filename.endswith(('.jpg', '.png')):
                    train_paths.append(os.path.join(train_folder, filename))
                    train_labels.append(label_id)
        
        # Test set
        test_folder = os.path.join(base_dir, 'test', label_name)
        if os.path.exists(test_folder):
            for filename in os.listdir(test_folder):
                if filename.endswith(('.jpg', '.png')):
                    test_paths.append(os.path.join(test_folder, filename))
                    test_labels.append(label_id)
    
    return train_paths, train_labels, test_paths, test_labels

def train_cnn():
    print("=" * 80)
    print("🔴 OPTIMIZED CNN TRAINING - Person Counting")
    print("=" * 80)
    
    # Load dataset
    print("📁 Loading dataset...")
    X_train, y_train, X_test, y_test = load_dataset()
    
    if len(X_train) == 0:
        print("❌ No training images found! Run dataset collection first.")
        return
    
    print(f"✅ Loaded {len(X_train)} training, {len(X_test)} test images")
    
    # Class distribution
    for i in range(4):
        train_count = y_train.count(i)
        test_count = y_test.count(i)
        print(f"   Class {i}: {train_count} train, {test_count} test")
    
    # Create datasets
    train_dataset = PersonDataset(X_train, y_train, augment=True)
    test_dataset = PersonDataset(X_test, y_test, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)
    
    # Initialize model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Device: {device}")
    
    model = OptimizedPersonCountCNN(num_classes=4).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', 
                                                      patience=5, factor=0.5)
    
    # Training
    num_epochs = 50
    train_losses, train_accs, test_accs = [], [], []
    best_acc = 0.0
    patience_counter = 0
    
    print("\n🏋️  Training started (target: 95%+ accuracy)...")
    print("-" * 80)
    
    for epoch in range(num_epochs):
        # Training phase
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
        
        # Testing phase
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
        
        # Learning rate scheduling
        scheduler.step(test_acc)
        
        # Save best model
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), 'cnn_person_count.pth')
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Print results
        print(f"Epoch {epoch+1:02d} | Loss: {train_loss:.4f} | "
              f"Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}% | "
              f"Best: {best_acc:.2f}%")
        
        # Per-class accuracy
        if (epoch + 1) % 10 == 0:
            print("  Per-class accuracy:")
            for i in range(4):
                if class_total[i] > 0:
                    acc = 100 * class_correct[i] / class_total[i]
                    print(f"    Class {i}: {acc:.1f}%")
        
        # Early stopping
        if patience_counter >= 15:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break
    
    print(f"\n✅ Best model saved: {best_acc:.2f}% accuracy")
    
    # Plot training curves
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
    plt.savefig('cnn_training_results.png', dpi=150)
    print("✅ Training curves saved: cnn_training_results.png")
    
    print("\n" + "=" * 80)
    print("📊 FINAL CNN RESULTS:")
    print(f"   Best Test Accuracy: {best_acc:.2f}%")
    print(f"   Final Train Accuracy: {train_accs[-1]:.2f}%")
    print("=" * 80)

if __name__ == "__main__":
    train_cnn()
