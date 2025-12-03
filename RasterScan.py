import cv2
import numpy as np
import os
import glob
from tqdm import tqdm

# ==============================================================================
# STEP 1: CONFIGURATION AND CONSTANTS
# ==============================================================================

# Define Kaggle Paths
INPUT_DIR = '/kaggle/input/video8'
OUTPUT_DIR = '/kaggle/working/'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------------------------
# THE CRITICAL FIX FOR WINDOW SIZE:
# The size of the final green box displayed around the OD.
# Increased from 120 to 250 pixels to ensure the full OD is captured.
FINAL_OD_WINDOW_SIZE = 250 
# ------------------------------------------------------------------------------

# Raster Scan Settings (used for FINDING the center, not displaying the box)
SCAN_WINDOW_SIZE = 60  # Size of the small window used for intensity check
SCAN_STEP_SIZE = 15    # Step size for the raster scan
LOCATION_BONUS_WEIGHT = 120 # Weight for penalizing distant candidates

# ==============================================================================
# STEP 2: OPTIC DISK LOCALIZATION FUNCTION (The "Smart Scan")
# ==============================================================================

def find_od_smart_scan(frame, box_size, step_size, location_weight):
    """
    Finds the optical disk center using a weighted raster scan (Intensity + Centrality).
    """
    h, w = frame.shape[:2]
    image_center_x, image_center_y = w / 2, h / 2
    
    # 1. Pre-process the Image
    # OD is brightest in the green channel
    green_channel = frame[:, :, 1]
    
    # Simple inpainting to remove small bright artifacts (vessels/lesions)
    _, bright_mask = cv2.threshold(green_channel, 245, 255, cv2.THRESH_BINARY)
    inpainted = cv2.inpaint(green_channel, bright_mask, 5, cv2.INPAINT_TELEA)
    
    # Strong blurring to find the largest bright blob (the OD)
    blurred = cv2.medianBlur(inpainted, 35)

    highest_score = -1
    best_box_coords = (0, 0)

    # 2. Raster Scan Loop
    for y in range(0, h - box_size, step_size):
        for x in range(0, w - box_size, step_size):
            window = blurred[y:y + box_size, x:x + box_size]
            intensity_score = np.mean(window)
            
            # Calculate distance from the image center
            box_center_x, box_center_y = x + box_size / 2, y + box_size / 2
            dist_from_center = np.sqrt((box_center_x - image_center_x)**2 + (box_center_y - image_center_y)**2)
            
            # Reward boxes close to the center
            location_bonus = location_weight * (1 - dist_from_center / (w/2)) if w > 0 else 0

            # Combined Score
            final_score = intensity_score + location_bonus

            if final_score > highest_score:
                highest_score = final_score
                best_box_coords = (x, y)
    
    return best_box_coords, box_size

# ==============================================================================
# STEP 3: MAIN VIDEO PROCESSING LOOP
# ==============================================================================

video_files = glob.glob(os.path.join(INPUT_DIR, '*.avi')) # Finds all video files
print(f"✅ Found {len(video_files)} videos. Starting final tuned raster scan process...")

for video_path in video_files:
    video_filename = os.path.basename(video_path)
    output_path = os.path.join(OUTPUT_DIR, video_filename)
    
    # Video I/O Setup
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25 # Fallback FPS
    
    # Output Video Writer
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
    
    print(f"\nProcessing: {video_filename}...")
    
    last_known_box = None 
    frame_number = 0
    
    # Process Frames
    for _ in tqdm(range(total_frames)):
        ret, frame = cap.read()
        if not ret: break
            
        # Optimization: Only run the heavy scan every 1 second (1 frame per FPS)
        if frame_number % fps == 0:
            coords, scan_size = find_od_smart_scan(frame, SCAN_WINDOW_SIZE, SCAN_STEP_SIZE, LOCATION_BONUS_WEIGHT)
            if coords is not None:
                last_known_box = (coords, scan_size)

        # Draw the large, consistent box using the latest known center
        if last_known_box is not None:
            # The coordinates returned by find_od_smart_scan are the top-left of the small scan window.
            coords, scan_size = last_known_box
            x, y = coords
            
            # 1. Calculate the center based on the small scan box
            center_x = x + scan_size // 2
            center_y = y + scan_size // 2
            
            # 2. Calculate the new top-left coordinates for the LARGE display box
            half_display = FINAL_OD_WINDOW_SIZE // 2
            display_x1 = int(center_x - half_display)
            display_y1 = int(center_y - half_display)
            display_x2 = int(center_x + half_display)
            display_y2 = int(center_y + half_display)

            # Draw the green box
            cv2.rectangle(frame, (display_x1, display_y1), 
                          (display_x2, display_y2), 
                          (0, 255, 0), 2) # Green color, thickness 2

        out.write(frame)
        frame_number += 1

    print(f"✔️ Finished. Video saved to: {output_path}")
    cap.release()
    out.release()

# ==============================================================================
# STEP 4: CONCLUSION
# ==============================================================================

print("\n🎉 All videos have been processed successfully with the enlarged detection window!")
