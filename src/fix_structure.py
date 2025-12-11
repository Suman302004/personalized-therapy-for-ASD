import os
import shutil

ROOT = r"D:\personalized-therapy-for-ASD\data\raw\DAiSEE_FRAMES_96"

splits = ["Train", "Test", "Validation"]

for split in splits:
    split_dir = os.path.join(ROOT, split)
    if not os.path.exists(split_dir):
        continue

    print(f"\nProcessing {split}...")

    # Example: ROOT/Train/110001
    for video_id in os.listdir(split_dir):
        video_folder = os.path.join(split_dir, video_id)
        if not os.path.isdir(video_folder):
            continue

        print(f"  → Fixing {video_id}")

        # loop inside wrong nested folders
        for sub in os.listdir(video_folder):
            subfolder = os.path.join(video_folder, sub)

            if os.path.isdir(subfolder):
                # move all JPEGs up one level
                for file in os.listdir(subfolder):
                    if file.lower().endswith(".jpg"):
                        src = os.path.join(subfolder, file)
                        dst = os.path.join(video_folder, file)
                        shutil.move(src, dst)

                # remove empty subfolder
                shutil.rmtree(subfolder, ignore_errors=True)

print("\n✔ FIXED structure successfully!")

