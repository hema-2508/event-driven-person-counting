"""
CNN PERSON COUNTING - ALWAYS PROCESSING (HIGH POWER)
Uses trained model for accurate person counting
CPU: 40-60% constantly (even when idle)
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import time

class OptimizedPersonCountCNN(nn.Module):
    def __init__(self, num_classes=4):
        super(OptimizedPersonCountCNN, self).__init__()
        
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
        
        self.fc1 = nn.Linear(256 * 4 * 4, 512)
        self.bn5 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, 256)
        self.bn6 = nn.BatchNorm1d(256)
        self.fc3 = nn.Linear(256, num_classes)
        
    def forward(self, x):
        activations = {}
        
        x = torch.relu(self.bn1(self.conv1(x)))
        activations['conv1'] = x
        x = self.pool(x)
        
        x = torch.relu(self.bn2(self.conv2(x)))
        activations['conv2'] = x
        x = self.pool(x)
        
        x = torch.relu(self.bn3(self.conv3(x)))
        activations['conv3'] = x
        x = self.pool(x)
        
        x = torch.relu(self.bn4(self.conv4(x)))
        activations['conv4'] = x
        x = self.pool(x)
        
        x = x.view(-1, 256 * 4 * 4)
        
        x = torch.relu(self.bn5(self.fc1(x)))
        x = self.dropout(x)
        
        x = torch.relu(self.bn6(self.fc2(x)))
        x = self.dropout(x)
        
        x = self.fc3(x)
        
        return x, activations

def visualize_activations(activations):
    try:
        act = activations['conv1'][0].detach().cpu().numpy()
        channels = min(4, act.shape[0])
        
        rows = []
        for i in range(channels):
            channel = act[i]
            channel = ((channel - channel.min()) / (channel.max() - channel.min() + 1e-8) * 255).astype(np.uint8)
            channel = cv2.resize(channel, (80, 80))
            channel = cv2.applyColorMap(channel, cv2.COLORMAP_JET)
            rows.append(channel)
        
        return np.vstack(rows)
    except:
        return None

def main():
    print("=" * 80)
    print("🔴 CNN PERSON COUNTING - ALWAYS PROCESSING (HIGH POWER)")
    print("=" * 80)
    print("⚠️  Processes EVERY frame continuously")
    print("⚠️  High CPU usage at ALL times (40-60%)")
    print("📊 Watch Task Manager - CPU will stay HIGH")
    print("=" * 80)
    
    # Load trained model
    device = torch.device('cpu')
    model = OptimizedPersonCountCNN(num_classes=4).to(device)
    
    try:
        model.load_state_dict(torch.load('cnn_person_count.pth', map_location=device))
        print("✅ Loaded trained CNN model")
    except:
        print("❌ Model not found! Train first: python cnn_training.py")
        return
    
    model.eval()
    
    # Open camera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cap.isOpened():
        print("❌ Cannot open camera")
        return
    
    print("✅ CNN is ALWAYS PROCESSING every frame")
    print("Press 'q' to quit\n")
    
    class_names = ['0 people', '1 person', '2 people', '3 people']
    frame_count = 0
    processing_times = []
    start_time = time.time()
    
    while True:
        frame_start = time.time()
        
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        display = frame.copy()
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # ⚠️ CNN ALWAYS PROCESSES - Even if nothing changed
        resized = cv2.resize(gray, (64, 64))
        img_normalized = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
        input_tensor = torch.from_numpy(img_normalized).float().unsqueeze(0).unsqueeze(0)
        input_tensor = input_tensor.to(device)
        
        # 🔴 RUN CNN INFERENCE (This happens EVERY frame)
        with torch.no_grad():
            output, activations = model(input_tensor)
            probs = torch.softmax(output, dim=1)
            confidence, predicted = torch.max(probs, 1)
            
            predicted_class = predicted.item()
            confidence_val = confidence.item()
        
        # Additional heavy processing to increase CPU load
        for _ in range(3):
            _ = cv2.GaussianBlur(gray, (15, 15), 0)
            _ = cv2.Canny(gray, 50, 150)
            _ = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
        
        # Visualize CNN activations
        act_vis = visualize_activations(activations)
        if act_vis is not None:
            h, w = act_vis.shape[:2]
            display[10:10+h, display.shape[1]-w-10:display.shape[1]-10] = act_vis
        
        # Calculate processing time
        proc_time = (time.time() - frame_start) * 1000
        processing_times.append(proc_time)
        if len(processing_times) > 30:
            processing_times.pop(0)
        avg_proc_time = np.mean(processing_times)
        
        # Display information
        cv2.putText(display, "CNN MODE (Traditional)", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(display, "🔴 ALWAYS PROCESSING", (10, 65),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Prediction result
        result_color = (0, 255, 0) if confidence_val > 0.7 else (0, 165, 255)
        cv2.putText(display, f"Count: {class_names[predicted_class]}", (10, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, result_color, 2)
        cv2.putText(display, f"Confidence: {confidence_val:.1%}", (10, 145),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.putText(display, f"Frame: {frame_count}", (10, 180),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(display, f"Process: {avg_proc_time:.1f}ms", (10, 210),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Power indicator - ALWAYS HIGH
        cv2.rectangle(display, (10, 230), (270, 285), (0, 0, 255), -1)
        cv2.putText(display, "POWER: HIGH", (20, 265),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        
        # CNN activations label
        if act_vis is not None:
            cv2.putText(display, "CNN Activations ->", (display.shape[1]-250, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        # Always active indicator
        cv2.circle(display, (display.shape[1]-35, 270), 18, (0, 0, 255), -1)
        cv2.putText(display, "ACTIVE", (display.shape[1]-90, 300),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        cv2.imshow('CNN Person Counting - ALWAYS PROCESSING', display)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    elapsed = time.time() - start_time
    print("\n" + "=" * 80)
    print(f"📊 CNN Statistics:")
    print(f"   Total frames processed: {frame_count}")
    print(f"   ALL {frame_count} frames went through CNN")
    print(f"   Average processing: {np.mean(processing_times):.2f}ms/frame")
    print(f"   Total runtime: {elapsed:.1f}s")
    print(f"   ⚠️  CPU was HIGH for entire duration")
    print("=" * 80)

if __name__ == "__main__":
    main()
