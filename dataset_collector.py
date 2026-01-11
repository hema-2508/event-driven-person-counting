"""
ENHANCED DATASET COLLECTION - Person Counting
Collect high-quality labeled images for training
Goal: 100+ images per class for high accuracy
"""

import cv2
import numpy as np
import os
from datetime import datetime

def create_dataset_folders():
    """Create organized dataset structure"""
    base_dir = "person_dataset"
    labels = ['0_people', '1_person', '2_people', '3_people']
    
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)
    
    for label in labels:
        train_dir = os.path.join(base_dir, 'train', label)
        test_dir = os.path.join(base_dir, 'test', label)
        if not os.path.exists(train_dir):
            os.makedirs(train_dir)
        if not os.path.exists(test_dir):
            os.makedirs(test_dir)
    
    return base_dir

def main():
    print("=" * 80)
    print("📸 ENHANCED DATASET COLLECTION - Person Counting")
    print("=" * 80)
    print("Target: Collect 100+ images per class for high accuracy")
    print("")
    print("Instructions:")
    print("  Press '0' - Save as 0 people (empty scene)")
    print("  Press '1' - Save as 1 person")
    print("  Press '2' - Save as 2 people")
    print("  Press '3' - Save as 3 people")
    print("  Press 't' - Switch to TEST mode (for test set)")
    print("  Press 'q' - Quit")
    print("")
    print("Tips for high accuracy:")
    print("  - Vary distance (close, medium, far)")
    print("  - Vary lighting conditions")
    print("  - Vary poses and positions")
    print("  - Include different backgrounds")
    print("=" * 80)
    
    base_dir = create_dataset_folders()
    
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cap.isOpened():
        print("❌ Cannot open camera")
        return
    
    count_train = {'0': 0, '1': 0, '2': 0, '3': 0}
    count_test = {'0': 0, '1': 0, '2': 0, '3': 0}
    mode = 'train'
    
    print("\n✅ Camera ready - Start collecting TRAINING images!")
    print("   (Press 't' to switch to test mode later)\n")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        display = frame.copy()
        
        # Mode indicator
        mode_color = (0, 255, 0) if mode == 'train' else (255, 0, 255)
        mode_text = f"MODE: {mode.upper()}"
        cv2.rectangle(display, (10, 10), (300, 50), mode_color, -1)
        cv2.putText(display, mode_text, (20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Instructions
        cv2.putText(display, "Press 0/1/2/3 to save | 't' for test mode | 'q' to quit", 
                   (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Show counts
        y_pos = 110
        cv2.putText(display, "TRAINING SET:", (10, y_pos),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        y_pos += 30
        for key, val in count_train.items():
            target = 100
            progress = min(100, (val / target) * 100)
            color = (0, 255, 0) if val >= target else (0, 165, 255)
            text = f"  {key} people: {val}/{target} ({progress:.0f}%)"
            cv2.putText(display, text, (10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            # Progress bar
            cv2.rectangle(display, (250, y_pos-15), (250 + int(progress*2), y_pos-5), color, -1)
            y_pos += 25
        
        y_pos += 10
        cv2.putText(display, "TEST SET:", (10, y_pos),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        y_pos += 30
        for key, val in count_test.items():
            target = 30
            progress = min(100, (val / target) * 100)
            color = (255, 0, 255) if val >= target else (128, 0, 128)
            text = f"  {key} people: {val}/{target} ({progress:.0f}%)"
            cv2.putText(display, text, (10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            cv2.rectangle(display, (250, y_pos-15), (250 + int(progress*2), y_pos-5), color, -1)
            y_pos += 25
        
        cv2.imshow('Dataset Collection - High Accuracy Mode', display)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('t'):
            mode = 'test' if mode == 'train' else 'train'
            print(f"\n🔄 Switched to {mode.upper()} mode")
        elif key in [ord('0'), ord('1'), ord('2'), ord('3')]:
            # Save image
            label_map = {
                ord('0'): '0_people',
                ord('1'): '1_person',
                ord('2'): '2_people',
                ord('3'): '3_people'
            }
            
            label = label_map[key]
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"{label}_{timestamp}.jpg"
            filepath = os.path.join(base_dir, mode, label, filename)
            
            cv2.imwrite(filepath, frame)
            
            if mode == 'train':
                count_train[chr(key)] += 1
            else:
                count_test[chr(key)] += 1
            
            print(f"✅ Saved [{mode}]: {filename}")
    
    cap.release()
    cv2.destroyAllWindows()
    
    print("\n" + "=" * 80)
    print("📊 Dataset Collection Summary:")
    print("\nTRAINING SET:")
    train_total = sum(count_train.values())
    for key, val in count_train.items():
        print(f"   {key} people: {val} images")
    print(f"   Total: {train_total} images")
    
    print("\nTEST SET:")
    test_total = sum(count_test.values())
    for key, val in count_test.items():
        print(f"   {key} people: {val} images")
    print(f"   Total: {test_total} images")
    
    if train_total >= 400 and test_total >= 120:
        print("\n✅ Excellent! You have enough data for high accuracy training")
    else:
        print(f"\n⚠️  Recommended: 100+ per class for training, 30+ for test")
    print("=" * 80)

if __name__ == "__main__":
    main()
