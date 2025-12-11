import os
import shutil
from sklearn.model_selection import train_test_split

BASE = r"D:\personalized-therapy-for-ASD\data\raw\DAiSEE_FRAMES_96"

train_dir = os.path.join(BASE, "Train")
val_dir   = os.path.join(BASE, "Validation")
test_dir  = os.path.join(BASE, "Test")

# Create folders if missing
os.makedirs(val_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

folders = sorted([f for f in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, f))])

# 80% train, 10% validation, 10% test
train_folders, temp = train_test_split(folders, test_size=0.2, random_state=42)
val_folders, test_folders = train_test_split(temp, test_size=0.5, random_state=42)

def move_folders(folder_list, destination):
    for f in folder_list:
        src = os.path.join(train_dir, f)
        dst = os.path.join(destination, f)
        if os.path.exists(src):
            shutil.move(src, dst)

move_folders(val_folders, val_dir)
move_folders(test_folders, test_dir)

print("Done!")
print("Train:", len(train_folders))
print("Validation:", len(val_folders))
print("Test:", len(test_folders))
