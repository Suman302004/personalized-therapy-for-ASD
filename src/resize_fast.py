import os
import cv2
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing

INPUT_ROOT = r"D:\personalized-therapy-for-ASD\data\raw\DAiSEE_FRAMES"
OUTPUT_ROOT = r"D:\personalized-therapy-for-ASD\data\raw\DAiSEE_FRAMES_96"

SIZE = (96, 96)

os.makedirs(OUTPUT_ROOT, exist_ok=True)

# Use ALL CPU CORES
MAX_WORKERS = multiprocessing.cpu_count()
print(f"Using {MAX_WORKERS} threads for ultra-fast resizing")

def process_image(task):
    src_path, dst_path = task
    img = cv2.imread(src_path)
    if img is None:
        return False
    resized = cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)
    cv2.imwrite(dst_path, resized)
    return True

def process_split(split):
    print(f"\n=== Processing {split} ===")

    src_split = os.path.join(INPUT_ROOT, split)
    dst_split = os.path.join(OUTPUT_ROOT, split)

    if not os.path.exists(src_split):
        print(f"Skipping {split}, folder missing.")
        return

    os.makedirs(dst_split, exist_ok=True)

    tasks = []

    # Load ALL FILE PATHS FIRST (fast)
    for root, dirs, files in os.walk(src_split):
        rel = root.replace(src_split, "").lstrip("\\/")
        out_dir = os.path.join(dst_split, rel)
        os.makedirs(out_dir, exist_ok=True)

        for f in files:
            if not f.lower().endswith(".jpg"):
                continue

            src_path = os.path.join(root, f)
            dst_path = os.path.join(out_dir, f)

            tasks.append((src_path, dst_path))

    print(f"Total images to resize: {len(tasks)}")

    # MULTITHREADED RESIZING
    done = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(process_image, t) for t in tasks]

        for future in as_completed(futures):
            done += 1
            if done % 5000 == 0:
                print(f"{done}/{len(tasks)} resized...")

    print(f"✓ Finished {split}")

process_split("Train")
process_split("Validation")
process_split("Test")

print("\n🚀 DONE — Ultra-fast resizing completed!")
