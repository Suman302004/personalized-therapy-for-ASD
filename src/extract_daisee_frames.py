mkdir src -ErrorAction SilentlyContinue

@"
import os
import cv2

INPUT_ROOT = r"D:\personalized-therapy-for-ASD\data\raw\DAiSEE\DAiSEE\DataSet"
OUTPUT_ROOT = r"D:\personalized-therapy-for-ASD\data\raw\DAiSEE_FRAMES"

os.makedirs(OUTPUT_ROOT, exist_ok=True)

def extract_split(split):
    in_path = os.path.join(INPUT_ROOT, split)
    out_path = os.path.join(OUTPUT_ROOT, split)

    print(f"\n=== Processing {split} ===")
    print("Input :", in_path)
    print("Output:", out_path)

    if not os.path.exists(in_path):
        print("❌ Split folder not found!")
        return
    
    for folder in os.listdir(in_path):
        folder_path = os.path.join(in_path, folder)
        if not os.path.isdir(folder_path):
            continue

        for video_folder in os.listdir(folder_path):
            vf_path = os.path.join(folder_path, video_folder)

            if not os.path.isdir(vf_path):
                continue

            for file in os.listdir(vf_path):
                if file.lower().endswith((".avi", ".mp4")):
                    video = os.path.join(vf_path, file)
                    save_dir = os.path.join(out_path, folder, video_folder)
                    os.makedirs(save_dir, exist_ok=True)

                    print("Extracting:", video)

                    cap = cv2.VideoCapture(video)
                    f = 0
                    ok, frame = cap.read()
                    while ok:
                        cv2.imwrite(os.path.join(save_dir, f"{f:04d}.jpg"), frame)
                        ok, frame = cap.read()
                        f += 1
                    cap.release()

extract_split("Train")
extract_split("Validation")
extract_split("Test")

print("\n🎉 DONE — ALL FRAMES EXTRACTED.")
"@ | Set-Content -Path src\extract_fast.py -Encoding utf8
me_name = f"{frame_id:04d}.jpg"
                    cv2.imwrite(os.path.join(save_dir, frame_name), frame)
                    frame_id += 1

                success, frame = cap.read()
                current_frame += 1

            cap.release()

    print(f"✅ FAST extraction finished: {split}")


extract_fast("Train")
extract_fast("Test")
extract_fast("Validation")

print("\n🎉 ALL DONE — FAST extraction complete!")
