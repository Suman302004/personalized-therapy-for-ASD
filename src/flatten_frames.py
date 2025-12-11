import glob
import os
import shutil

BASE = r"D:\personalized-therapy-for-ASD\data\raw\DAiSEE_FRAMES_96"
splits = ["Train", "Validation", "Test"]

for split in splits:
    print(f"\n=== Processing {split} ===")
    split_path = os.path.join(BASE, split)

    # Find ALL jpg files inside ALL nested folders instantly
    pattern = os.path.join(split_path, "**", "*.jpg")
    files = glob.glob(pattern, recursive=True)

    print(f"  Found {len(files)} frames")

    for filepath in files:
        # example: ...\Train\110001\1100010003\0001.jpg
        parts = filepath.split(os.sep)

        # video_id = the folder right after split (e.g. Train\110001)
        try:
            idx = parts.index(split) + 1
            video_id = parts[idx]
        except:
            continue

        dest_folder = os.path.join(split_path, video_id)
        os.makedirs(dest_folder, exist_ok=True)

        dest = os.path.join(dest_folder, os.path.basename(filepath))

        # Only move if destination does not already exist
        if not os.path.exists(dest):
            shutil.move(filepath, dest)

    print(f"  ✔ Done flattening {split}")

print("\n🎉 SUPER-FAST FLATTENING COMPLETE!")
