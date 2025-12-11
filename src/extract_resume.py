import os
import cv2

DATASET = r"D:\personalized-therapy-for-ASD\data\raw\DAiSEE\DAiSEE\DataSet"
OUTPUT = r"D:\personalized-therapy-for-ASD\data\raw\DAiSEE_FRAMES"
os.makedirs(OUTPUT, exist_ok=True)

def extract_resume(split):
    input_path = os.path.join(DATASET, split)
    output_path = os.path.join(OUTPUT, split)
    os.makedirs(output_path, exist_ok=True)

    print(f"\n🟦 Starting: {split}")

    for folder in os.listdir(input_path):
        folder_in = os.path.join(input_path, folder)
        if not os.path.isdir(folder_in):
            continue

        for video in os.listdir(folder_in):
            if not video.lower().endswith((".avi", ".mp4")):
                continue

            video_path = os.path.join(folder_in, video)
            save_dir = os.path.join(output_path, folder, video.split(".")[0])
            os.makedirs(save_dir, exist_ok=True)

            # Skip if frames already extracted
            if len(os.listdir(save_dir)) > 0:
                print(f"✔️ SKIPPED (already done): {folder}/{video}")
                continue

            print(f"⏳ Extracting: {folder}/{video}")

            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                fps = 30

            interval = int(fps)  # 1 frame per second
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            frame_idx = 0
            saved = 0

            while frame_idx < frame_count:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if not ret:
                    break

                cv2.imwrite(os.path.join(save_dir, f"{saved:04d}.jpg"), frame)
                saved += 1
                frame_idx += interval

            cap.release()

    print(f"✅ DONE: {split}")


extract_resume("Train")
extract_resume("Test")
extract_resume("Validation")

print("\n🎉 ALL EXTRACTION COMPLETED — resuming skipped correctly!")

