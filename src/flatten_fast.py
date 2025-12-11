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
        parts = filepath.split(os.sep)

        try:
            idx = parts.index(split) + 1
            video_id = parts[idx]
        except:
            continue

        dest_folder = os.path.join(split_path, video_id)
        os.makedirs(dest_folder, exist_ok=True)

        dest = os.path.join(dest_folder, os.path.basename(filepath))

        if not os.path.exists(dest):
            shutil.move(filepath, dest)

    print(f"  ✔ Done flattening {split}")

print("\n🎉 SUPER-FAST FLATTENING COMPLETE!")
