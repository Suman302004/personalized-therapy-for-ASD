import cv2
import os
from tqdm import tqdm

BASE = r"D:\personalized-therapy-for-ASD\data\raw\DAiSEE_FRAMES"
NEW_SIZE = (96, 96)

def process_split(split):
    print(f"\nResizing {split}...")
    split_path = os.path.join(BASE, split)

    for folder in os.listdir(split_path):
        folder_path = os.path.join(split_path, folder)
        if not os.path.isdir(folder_path):
            continue

        for img_name in tqdm(os.listdir(folder_path)):
            img_path = os.path.join(folder_path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.resize(img, NEW_SIZE, interpolation=cv2.INTER_AREA)
            cv2.imwrite(img_path, img)

process_split("Train")
process_split("Validation")
process_split("Test")

print("\nDONE ✓ All frames resized.")

