import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from tqdm import tqdm

# Import mediapipe properly
try:
    import mediapipe as mp
except ImportError:
    print("MediaPipe not installed. Please run: pip install mediapipe")
    raise

from utils.dataset import AVSEC3Dataset


def save_lip_montage(lip_crops, output_dir, filename, fps=10):
    """
    Save a montage video of lip crops to visualize temporal consistency.
    """
    if len(lip_crops) == 0:
        return

    valid_crops = [crop for crop in lip_crops if np.any(crop)]
    if len(valid_crops) == 0:
        print(f"   Warning: No valid crops found for montage")
        return

    h, w = valid_crops[0].shape[:2]

    output_path = os.path.join(output_dir, filename)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    for crop in lip_crops:
        if crop.dtype != np.uint8:
            crop = crop.astype(np.uint8)

        if np.all(crop == 0):
            crop = np.zeros((h, w, 3), dtype=np.uint8)
            cv2.putText(crop, "NO DETECTION", (10, h//2),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        out.write(crop)

    out.release()
    print(f"   Saved lip montage: {output_path}")


def analyze_bbox_stability(video_path, output_dir, sample_idx, lip_landmarks):
    """
    Analyze bounding box center and size stability across frames.
    Uses its own MediaPipe instance.
    """
    # Initialize MediaPipe for this function
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5
    )

    cap = cv2.VideoCapture(video_path)
    bbox_history = []
    frame_indices = []

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            h, w = frame.shape[:2]
            lip_points = []
            for idx in lip_landmarks:
                x = int(landmarks[idx].x * w)
                y = int(landmarks[idx].y * h)
                lip_points.append([x, y])
            lip_points = np.array(lip_points)
            min_x, min_y = np.min(lip_points, axis=0)
            max_x, max_y = np.max(lip_points, axis=0)
            cx = (min_x + max_x) / 2
            cy = (min_y + max_y) / 2
            bbox_w = max_x - min_x
            bbox_h = max_y - min_y
            bbox_history.append((cx, cy, bbox_w, bbox_h))
            frame_indices.append(frame_idx)

        frame_idx += 1

    cap.release()
    face_mesh.close()  # Clean up

    if len(bbox_history) < 10:
        print(f"   Sample {sample_idx}: Not enough frames for bbox analysis ({len(bbox_history)} frames)")
        return

    bbox_array = np.array(bbox_history)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].plot(frame_indices, bbox_array[:, 0])
    axes[0, 0].set_title("Bounding Box Center X")
    axes[0, 0].set_ylabel("X (pixels)")

    axes[0, 1].plot(frame_indices, bbox_array[:, 1])
    axes[0, 1].set_title("Bounding Box Center Y")
    axes[0, 1].set_ylabel("Y (pixels)")

    axes[1, 0].plot(frame_indices, bbox_array[:, 2])
    axes[1, 0].set_title("Bounding Box Width")
    axes[1, 0].set_ylabel("Width (pixels)")

    axes[1, 1].plot(frame_indices, bbox_array[:, 3])
    axes[1, 1].set_title("Bounding Box Height")
    axes[1, 1].set_ylabel("Height (pixels)")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"sample_{sample_idx}_bbox_stability.png"))
    plt.close()

    x_std = np.std(bbox_array[:, 0])
    y_std = np.std(bbox_array[:, 1])
    w_std = np.std(bbox_array[:, 2])
    h_std = np.std(bbox_array[:, 3])

    print(f"   Sample {sample_idx} - BBox Stability: X std={x_std:.1f}, Y std={y_std:.1f}, W std={w_std:.1f}, H std={h_std:.1f}")

    if x_std > 30 or y_std > 30:
        print(f"   ⚠️  Warning: BBox jitter detected! Consider temporal smoothing.")


def verify_lip_motion(lip_crops, threshold=10):
    """
    Compute frame-to-frame pixel difference. If the max difference
    is below the threshold, the lip is static.
    """
    if len(lip_crops) < 2:
        return False, 0, 0

    diffs = []
    for i in range(1, len(lip_crops)):
        if np.all(lip_crops[i-1] == 0) or np.all(lip_crops[i] == 0):
            continue

        prev = lip_crops[i-1].astype(np.float32)
        curr = lip_crops[i].astype(np.float32)
        diff = np.mean(np.abs(prev - curr))
        diffs.append(diff)

    if len(diffs) == 0:
        return False, 0, 0

    max_diff = np.max(diffs)
    avg_diff = np.mean(diffs)

    if max_diff < threshold:
        print(f"   ⚠️  Warning: Lip motion is too low (max diff = {max_diff:.2f}, threshold = {threshold}).")
        return False, max_diff, avg_diff

    return True, max_diff, avg_diff


def verify_lip_extraction(csv_path, num_samples=10, output_dir="verification_output"):
    """
    Run comprehensive verification on the lip extraction pipeline.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Initialize dataset
    dataset = AVSEC3Dataset(csv_path)

    # Get lip landmarks from dataset
    lip_landmarks = dataset.lip_landmarks

    # Randomly sample indices
    total_samples = len(dataset)
    num_samples = min(num_samples, total_samples)
    indices = np.random.choice(total_samples, num_samples, replace=False)

    all_stats = []

    for idx in tqdm(indices, desc="Verifying samples"):
        row = dataset.data.iloc[idx]
        video_path = row['video_path']

        print(f"\nProcessing sample {idx}: {os.path.basename(video_path)}")

        # Load video and extract all frames
        cap = cv2.VideoCapture(video_path)
        frames = []
        lip_crops = []
        detection_flags = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)

            # Extract lip using the dataset's method
            lip = dataset._extract_lip_region(frame)
            lip_crops.append(lip)

            is_detected = not np.all(lip == 0)
            detection_flags.append(is_detected)

        cap.release()

        total_frames = len(frames)
        detected_frames = sum(detection_flags)
        detection_rate = detected_frames / total_frames if total_frames > 0 else 0

        print(f"   Total frames: {total_frames}, Detected: {detected_frames} ({detection_rate*100:.1f}%)")

        # Check lip motion
        has_motion, max_diff, avg_diff = verify_lip_motion(lip_crops)
        if has_motion:
            print(f"   Lip motion: Max diff = {max_diff:.2f}, Avg diff = {avg_diff:.2f} ✅")

        # Analyze bbox stability (only if detection rate is good)
        if detection_rate > 0.5:
            analyze_bbox_stability(video_path, output_dir, idx, lip_landmarks)

        # Generate visual grid for this sample
        fig = plt.figure(figsize=(15, 10))
        gs = GridSpec(3, 5, figure=fig)

        # Plot 5 random frames from this video
        sample_indices = np.linspace(0, min(total_frames-1, 50), 5, dtype=int)

        for i, fi in enumerate(sample_indices):
            # Original frame
            ax_orig = fig.add_subplot(gs[0, i])
            if fi < len(frames):
                frame_copy = frames[fi].copy()
                ax_orig.imshow(cv2.cvtColor(frame_copy, cv2.COLOR_BGR2RGB))
            ax_orig.set_title(f"Frame {fi}")
            ax_orig.axis('off')

            # Cropped lip
            ax_lip = fig.add_subplot(gs[1, i])
            if fi < len(lip_crops):
                lip_img = lip_crops[fi]
                ax_lip.imshow(lip_img.astype(np.uint8))
                ax_lip.set_title(f"Lip {fi}" if detection_flags[fi] else "FAILED")
            ax_lip.axis('off')

        # Plot detection rate as a bar
        ax_stat = fig.add_subplot(gs[2, :])
        colors = ['green' if detection_flags[i] else 'red' for i in range(min(total_frames, 100))]
        plot_frames = min(total_frames, 100)
        ax_stat.bar(range(plot_frames), [1 if detection_flags[i] else 0 for i in range(plot_frames)], color=colors)
        ax_stat.set_xlabel("Frame Index")
        ax_stat.set_ylabel("Detection Success")
        ax_stat.set_ylim(-0.1, 1.1)
        ax_stat.set_title(f"Detection Success Rate: {detection_rate*100:.1f}%")
        ax_stat.grid(True, alpha=0.3)

        # Save figure
        fig.suptitle(f"Sample {idx}: {os.path.basename(video_path)}")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"sample_{idx}_verification.png"), dpi=150, bbox_inches='tight')
        plt.close(fig)

        # Save lip montage video
        save_lip_montage(lip_crops, output_dir, f"sample_{idx}_lip_sequence.mp4")

        # Store statistics
        all_stats.append({
            'sample_idx': idx,
            'video_name': os.path.basename(video_path),
            'total_frames': total_frames,
            'detected_frames': detected_frames,
            'detection_rate': detection_rate,
            'has_motion': has_motion,
            'max_motion_diff': max_diff,
            'avg_motion_diff': avg_diff
        })

    # Save comprehensive statistics report
    stats_df = pd.DataFrame(all_stats)
    stats_df.to_csv(os.path.join(output_dir, "detection_statistics.csv"), index=False)

    # Print summary
    print("\n" + "="*50)
    print("VERIFICATION SUMMARY")
    print("="*50)
    print(f"Total samples verified: {len(stats_df)}")
    print(f"Average detection rate: {stats_df['detection_rate'].mean()*100:.2f}%")
    print(f"Min detection rate: {stats_df['detection_rate'].min()*100:.2f}%")
    print(f"Max detection rate: {stats_df['detection_rate'].max()*100:.2f}%")

    if stats_df['detection_rate'].mean() < 0.90:
        print("\n⚠️  WARNING: Average detection rate is below 90%!")
        print("   This will severely hurt your AVSE performance.")
        print("   Consider lowering MediaPipe confidence thresholds to 0.3")
    else:
        print("\n✅ Detection rate looks healthy! Proceed to training.")

    motion_ok = stats_df['has_motion'].sum()
    print(f"\nMotion verification: {motion_ok}/{len(stats_df)} samples have valid lip motion")

    if motion_ok < len(stats_df) * 0.8:
        print("\n⚠️  WARNING: More than 20% of samples have static or no lip motion!")

    return stats_df

if __name__ == "__main__":
    verify_lip_extraction(
        csv_path="metadata/avse3/train_list_mono_avse3.csv",
        num_samples=20,
        output_dir="verification_output"
    )
