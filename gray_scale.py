import os
import cv2
import json
import subprocess
import shutil
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from ultralytics import YOLO
import platform
import numpy as np
from PIL import Image
import io
import torch 

coco_ann = {
    'nose': 0, 'right_shoulder': 6, 'right_elbow': 8, 'right_wrist': 10,
    'left_shoulder': 5, 'left_elbow': 7, 'left_wrist': 9, 'right_hip': 12,
    'right_knee': 14, 'right_ankle': 16, 'left_hip': 11, 'left_knee': 13,
    'left_ankle': 15, 'right_eye': 2, 'left_eye': 1, 'right_ear': 4,
    'left_ear': 3
}
coco_middle = {
    'nose--left_eye': 0, 'nose--right_eye': 1, 'left_eye--left_ear': 2, 'right_eye--right_ear': 3,
    'left_shoulder--left_elbow': 4, 'right_shoulder--right_elbow': 5, 'left_elbow--left_wrist': 6, 'right_elbow--right_wrist': 7,
    'left_hip--right_hip': 8, 'left_shoulder--left_hip': 9, 'right_shoulder--right_hip': 10,
    'left_hip--left_knee': 11, 'right_hip--right_knee': 12, 'left_knee--left_ankle': 13, 'right_knee--right_ankle': 14, 'left_shoulder--right_shoulder': 15
}

# Paths to folders and files
videos_folder = 'one_video'
final_folder = 'one_videos'
maximum_json_path = os.path.join(final_folder, 'maximum_lift.json')

# Create a global lock for JSON operations
json_lock = Lock()


# Check if GPU is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load your pose model globally (this will only be done once) and load it to GPU if available
model_pose = YOLO('yolov8n-pose.pt').to(device)
model_base = YOLO('yolov8n.pt')


def detect_largest_y2_bbox2(image_path):
    model = model_base
    results = model(image_path)
    
    boxes = results[0].boxes  # Access the Boxes object
    boxes_tensor = boxes.xyxy  # xyxy format (x1, y1, x2, y2)

    boxes_list = boxes_tensor.tolist()  # Convert to list format

    max_y2_index = None
    max_y2_value = -1
    for i, box in enumerate(boxes_list):
        _, _, _, y2 = map(int, box)
        if y2 > max_y2_value:
            max_y2_value = y2
            max_y2_index = i

    if max_y2_index is None:
        raise ValueError("No objects found in the image.")

    return list(map(int, boxes_list[max_y2_index]))
def get_ffmpeg_path():
    if platform.system() == 'Windows':
        return r'C:\ProgramData\chocolatey\bin\ffmpeg.exe'
    else:
        return 'ffmpeg'
# Function to load the JSON file or create an empty one
def load_maximum_json(file_path):
    with json_lock:  # Acquire lock before accessing the JSON file
        if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
            try:
                with open(file_path, 'r') as file:
                    return json.load(file)
            except json.JSONDecodeError:
                print(f"Error: Corrupt or empty JSON file: {file_path}")
                return {}
        else:
            print(f"Info: JSON file not found, creating a new one: {file_path}")
            return {}

# Function to save updated JSON data
def save_maximum_json(file_path, data):
    with json_lock:  # Acquire lock before writing to the JSON file
        with open(file_path, 'w') as file:
            json.dump(data, file, indent=4)
            print(f"Updated JSON data saved to {file_path}")

# Function to extract frames from video files
def extract_frames(video_path, output_folder):
    print(f"Extracting frames from video: {video_path}")
    
    if os.path.exists(output_folder):
        print(f"Removing existing output folder: {output_folder}")
        shutil.rmtree(output_folder)
    os.makedirs(output_folder)
    print(f" folders created ")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file: {video_path}")
        return False  # Return False to indicate failure
    print(f" video capture opened")
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_path = os.path.join(output_folder, f"frame_{frame_count}.jpg")
        cv2.imwrite(frame_path, frame)
        frame_count += 1
        print(f"Extracting frames {frame_count}")
        if frame_count % 100 == 0:  # Log every 100 frames
            print(f"Extracted {frame_count} frames...")
    
    cap.release()
    print(f"Extracted {frame_count} frames from {video_path} to {output_folder}")
    return True  # Indicate success

# Function to calculate max dimensions from JSON file
def detect_largest_y2_bbox(image_path):
    # Perform inference on the image
    print(f"loading Yolov8n.pt {image_path}")
    #model = YOLO('yolov8n.pt')
    model = model_base
    print(f"loading Yolov8n.pt {image_path}")
    results = model(image_path)
    boxes_tensor = results[0].orig_img  # Get the tensor from the results list
    #print(f"boxes tensor {boxes_tensor}")

    # Convert tensor to a list of lists and extract bounding boxes
    boxes = boxes_tensor[:, :4].tolist()  # Extract first four columns (bounding box coordinates)
    print(f" boxes tensor 2")

    # Find the bounding box with the highest y2 coordinate
    max_y2_index = None
    max_y2_value = -1
    for i, box in enumerate(boxes):
        _, _, _, y2 = map(int, box)  # Convert coordinates to integers
        if y2 > max_y2_value:
            max_y2_value = y2
            max_y2_index = i

    print(f" in detect_largest_y2_bbox {max_y2_index}")
    if max_y2_index is None:
        raise ValueError("No objects found in the image.")

    # Extract the bounding box with the highest y2 coordinate
    return map(int, boxes[max_y2_index])

# Function to process all images in the input folder and find the max height and width
def detect_and_crop_objects_in_folder(input_folder):
    # Variables to track the frames with the largest height and width
    max_height = -1
    max_width = -1

    # Get list of image files in the input folder
    image_files = [f for f in os.listdir(input_folder) if f.endswith(('.jpg', '.jpeg', '.png'))]
    print(f" in detect and crop objects {input_folder} got image files")

    # Process each image in the folder
    for image_file in image_files:
        # Construct the path to the input image
        print(f" in image file loop")
        image_path = os.path.join(input_folder, image_file)

        # Perform object detection and get the largest y2 bounding box
        try:
            x1, y1, x2, y2 = detect_largest_y2_bbox2(image_path)
            print(f" after detect of largest y2 bbox {image_path}")

            # Calculate height and width
            height = y2 - y1
            width = x2 - x1

            # Check for the largest height
            if height > max_height:
                max_height = height

            # Check for the largest width
            if width > max_width:
                max_width = width

        except ValueError as e:
            print(f"Error processing {image_file}: {e}")
    print(f" in detect and crop images {max_height} {max_width}")
    return max_height, max_width

# Function to perform object detection and get key points
def coord1(input_file, model):
    print(f"Running YOLO model on {input_file}")
    results = model(input_file)
    if not results or len(results) == 0:
        print(f"Warning: No results found for {input_file}")
        return None

    keypoints = results[0].keypoints
    if keypoints is None:
        print(f"Warning: No keypoints found in {input_file}")
        return None
    
    xy_item1 = keypoints.xy[:17]
    max_y = -1
    hip_right, hip_left = [0, 0], [0, 0]
    
    for xy_item in [xy_item1]:
        for item_index in range(xy_item.size(0)):
            if xy_item.size(1) < 13:
                return None
            coordinate = xy_item[item_index, 13]
            if max_y < coordinate[1].item():
                max_y = coordinate[1].item()
                hip_right = [xy_item[item_index, 11][0].item(), xy_item[item_index, 11][1].item()]
                hip_left = [xy_item[item_index, 12][0].item(), xy_item[item_index, 12][1].item()]
    
    highest_centre_hip = [(hip_left[0] + hip_right[0]) / 2, (hip_left[1] + hip_right[1]) / 2]
    print(f"Centre Hip coordinates: {highest_centre_hip}")
    return highest_centre_hip

# Function to crop images
#def crop_images(input_dir, output_dir, crop_width, crop_height, model):
def crop_images(input_dir, output_dir, crop_width, crop_height):
    print(f"Cropping images in {input_dir}")
    ffmpeg_path = get_ffmpeg_path()  # Use the new function to get the ffmpeg path

    #model = YOLO('yolov8n-pose.pt')
    model = model_pose
    os.makedirs(output_dir, exist_ok=True)


    for filename in os.listdir(input_dir):
        print(f" filename {filename}")
        if filename.endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
            input_file = os.path.join(input_dir, filename)
            output_file = os.path.join(output_dir, filename)
            
            print(f"Processing {input_file}")
            
            # Get the midpoint coordinates for the current image using the provided model
            coordinate = coord1(input_file, model)
            if coordinate is None:
                print(f"Skipping {filename}: coordinate not found")
                continue
            
            image = cv2.imread(input_file)
            if image is None:
                print(f"Failed to read the image: {input_file}")
                continue
            
            img_height, img_width, _ = image.shape
            x = int(coordinate[0] - (crop_width // 2))
            y = int(coordinate[1] - (crop_height // 2))
            
            if x < 0:
                x = 0
            if y < 0:
                y = 0
            if x + crop_width > img_width:
                x = img_width - crop_width
            if y + crop_height > img_height:
                y = img_height - crop_height
            
            print(f"Image size: width={img_width}, height={img_height}")
            print(f"Crop coordinates: x={x}, y={y}, width={crop_width}, height={crop_height}")
            
            command = [
                ffmpeg_path, '-i', input_file, '-vf', 
                f'crop={crop_width}:{crop_height}:{x}:{y}', output_file
            ]
            print(f"crop command {command}")
            
            try:
                subprocess.run(command, check=True, timeout=60)  # Add a timeout for safety
                print(f'Cropped {input_file} and saved to {output_file}')
            except subprocess.CalledProcessError as e:
                print(f"Error cropping {input_file}: {e}")
            except subprocess.TimeoutExpired:
                print(f"Error: Cropping {input_file} timed out")
                

# Define color maps for keypoints
keypoint_colors = {
    # Upper Parts (Bright Blue)
    'nose': (0, 255, 255), 
    'left_eye': (0, 255, 255), 'right_eye': (0, 255, 255),
    'left_ear': (0, 255, 255), 'right_ear': (0, 255, 255),
    'left_shoulder': (0, 255, 255), 'right_shoulder': (0, 255, 255),
    'left_elbow': (0, 255, 255), 'right_elbow': (0, 255, 255),
    'left_wrist': (0, 255, 255), 'right_wrist': (0, 255, 255),

    # Middle Parts (Bright Red)
    'left_hip': (255, 0, 0), 'right_hip': (255, 0, 0),

    # Lower Parts (Bright Green)
    'left_knee': (0, 255, 0), 'right_knee': (0, 255, 0),
    'left_ankle': (0, 200, 50), 'right_ankle': (0, 200, 50),
}

connection_colors = {
    # Upper Parts (Bright Blue for elbows and wrists)
    'nose--left_eye': (0, 255, 255), 'nose--right_eye': (0, 255, 255),
    'left_eye--left_ear': (0, 255, 255), 'right_eye--right_ear': (0, 255, 255),
    'left_shoulder--left_elbow': (0, 255, 255), 'right_shoulder--right_elbow': (0, 255, 255),
    'left_elbow--left_wrist': (0, 255, 255), 'right_elbow--right_wrist': (0, 255, 255),

    # Middle Parts (Bright Red)
    'left_shoulder--left_hip': (255, 0, 0), 'right_shoulder--right_hip': (255, 0, 0),
    'left_shoulder--right_shoulder': (255, 0, 0), 'left_hip--right_hip': (255, 0, 0),

    # Lower Parts (Bright Green)
    'left_hip--left_knee': (0, 255, 0), 'right_hip--right_knee': (0, 255, 0),
    'left_knee--left_ankle': (0, 200, 50), 'right_knee--right_ankle': (0, 200, 50),
}

import cv2
import io


def eval_video(video_frames, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    keypoint_jsons = []  # Store keypoint JSON files

    global_keypoint_ranges = {}  # Accumulate min-max values across all frames

    # --- FIRST PASS: Process each frame and save keypoints ---
    for frame_idx, input_file in enumerate(video_frames):
        print(f"\nProcessing Frame {frame_idx}: {input_file}")

        results = model_pose(input_file, device=device, verbose=False)
        keypoints = results[0].keypoints

        if keypoints is None or keypoints.xy is None:
            print(f"Skipping Frame {frame_idx} due to missing keypoints.")
            continue

        xy_item1 = keypoints.xy[:17]  # COCO format, process up to 17 keypoints

        image = Image.open(input_file).convert('L')
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG")
        buffer.seek(0)
        image_array = np.frombuffer(buffer.getvalue(), dtype=np.uint8)
        oriImg = cv2.imdecode(image_array, cv2.IMREAD_GRAYSCALE)
        canvas = cv2.cvtColor(oriImg, cv2.COLOR_GRAY2BGR)

        keypoint_data = {}

        print(f"Frame {frame_idx}: Found {len(xy_item1[0])} keypoints.")

        for i, keypoint_name in enumerate(coco_ann.keys()):
            if i < xy_item1.shape[1]:  # Ensure keypoint exists
                part = xy_item1[0, i]  # Select keypoint at index i
                x, y = part[0].item(), part[1].item()

                if x != 0 and y != 0:  # Ignore missing keypoints
                    color = keypoint_colors.get(keypoint_name, (255, 255, 255))
                    cv2.circle(canvas, (int(x), int(y)), 5, color, thickness=-1)
                    keypoint_data[keypoint_name] = {"x": float(x), "y": float(y)}

                    print(f"Frame {frame_idx}: Keypoint {keypoint_name} -> x: {x}, y: {y}")

                    # --- Update min/max values globally across frames ---
                    if keypoint_name not in global_keypoint_ranges:
                        global_keypoint_ranges[keypoint_name] = {
                            "min_x": x, "max_x": x,
                            "min_y": y, "max_y": y
                        }
                    else:
                        global_keypoint_ranges[keypoint_name]["min_x"] = min(global_keypoint_ranges[keypoint_name]["min_x"], x)
                        global_keypoint_ranges[keypoint_name]["max_x"] = max(global_keypoint_ranges[keypoint_name]["max_x"], x)
                        global_keypoint_ranges[keypoint_name]["min_y"] = min(global_keypoint_ranges[keypoint_name]["min_y"], y)
                        global_keypoint_ranges[keypoint_name]["max_y"] = max(global_keypoint_ranges[keypoint_name]["max_y"], y)

        # Save the processed frame
        output_file = os.path.join(output_dir, os.path.basename(input_file))
        cv2.imwrite(output_file, canvas)

        # Save keypoint data for this frame
        keypoint_file = os.path.splitext(output_file)[0] + "_keypoints.json"
        keypoint_jsons.append(keypoint_file)

        with open(keypoint_file, 'w') as f:
            json.dump(keypoint_data, f, indent=4)

        print(f"Frame {frame_idx}: Keypoints saved to {keypoint_file}")
        print(f"Frame {frame_idx}: Processed image saved to {output_file}")

    # Debugging: Print number of processed frames
    print(f"Total frames processed: {len(video_frames)}")
    print(f"Total keypoint JSON files created: {len(keypoint_jsons)}")

    # --- FINAL STEP: Save global min-max keypoint range ---
    range_file = os.path.join(output_dir, "keypoint_range.json")
    with open(range_file, 'w') as f:
        json.dump(global_keypoint_ranges, f, indent=4)

    print(f"\nFinal Keypoint Min-Max Range Saved to: {range_file}")

    print("\n=== Final Summary ===")
    for keypoint_name, values in global_keypoint_ranges.items():
        print(f"{keypoint_name}: min_x={values['min_x']}, max_x={values['max_x']}, "
              f"min_y={values['min_y']}, max_y={values['max_y']}")



def frames_to_video(frames_folder, output_video_path, fps=30):
    if not os.path.exists(frames_folder):
        print(f"Error: Frames folder '{frames_folder}' does not exist.")
        return

    frame_files = sorted(
        [f for f in os.listdir(frames_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))],
        key=lambda x: int(x.split('_')[1].split('.')[0])
    )

    if not frame_files:
        print(f"Error: No image files found in {frames_folder}")
        return

    first_frame = cv2.imread(os.path.join(frames_folder, frame_files[0]))
    height, width, _ = first_frame.shape

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    for frame_file in frame_files:
        frame = cv2.imread(os.path.join(frames_folder, frame_file))
        if frame is None:
            print(f"Error: Failed to read {frame_file}")
            continue
        out.write(frame)

    out.release()
    print(f"Video created: {output_video_path}")



# Function to delete a directory
def delete_directory(directory):
    if os.path.exists(directory):
        shutil.rmtree(directory)
        print(f"Deleted directory: {directory}")

# Function to process each video file
def process_video(video_file):
    print(f"Processing video: {video_file}")
    
    video_path = os.path.join(videos_folder, video_file)
    frame_folder = os.path.join('frames', video_file.split('.')[0])
    cropped_folder = os.path.join('cropped', video_file.split('.')[0])
    eval_output_dir = os.path.join('eval_output', video_file.split('.')[0])  # Directory for eval outputs
    output_video = os.path.join(final_folder, f"final_{os.path.splitext(video_file)[0]}.mp4")


    # Check if the final video already exists
    if os.path.exists(output_video):
        print(f"Video {video_file} already processed. Skipping...")
        return

    # Step 1: Extract frames only if the frame folder does not exist or is empty
    if not os.path.exists(frame_folder) or len(os.listdir(frame_folder)) == 0:
        if not extract_frames(video_path, frame_folder):
            print(f"Failed to extract frames for {video_file}. Skipping...")
            return
    else:
        print(f"Frames already extracted for {video_file}. Skipping extraction...")

    # Step 2: Detect max height and width, but skip if cropped folder exists and contains files
    if not os.path.exists(cropped_folder) or len(os.listdir(cropped_folder)) == 0:
        max_height, max_width = detect_and_crop_objects_in_folder(frame_folder)
        print(f"Max height {max_height} width {max_width}")

        if not max_height or not max_width:
            print(f"Failed to get max dimensions for {video_file}. Skipping...")
            return
        
        # Step 3: Crop images only if the cropped folder doesn't exist
        crop_images(frame_folder, cropped_folder, max_width, max_height)
    else:
        print(f"Cropped images already exist for {video_file}. Skipping cropping...")

    # Step 4: Evaluate keypoints on cropped images and save the grayscale processed images
    for cropped_image in os.listdir(cropped_folder):
        if cropped_image.endswith(('.jpg', '.jpeg', '.png')):
           eval_video([os.path.join(cropped_folder, cropped_image)], eval_output_dir)
    
    # Step 5: Use the grayscale processed images to create the final video
    frames_to_video(eval_output_dir, output_video, fps=30)

    # Clean up temporary directories
    delete_directory(frame_folder)
    delete_directory(cropped_folder)


def process_videos():
    print("Starting video processing...")
    
    files = os.listdir(videos_folder)
    video_files = [f for f in files if f.endswith('.mp4') or f.endswith('.mov') or f.endswith('.MOV')]

    if not video_files:
        print("No video files found in the video folder.")
        return

    # Load YOLO models once at the start
    global model_frame
    print("Loading YOLO model...")
    #model_frame = YOLO('yolov8n-pose.pt')

    # Use ThreadPoolExecutor for parallel processing
    with ThreadPoolExecutor(max_workers=3) as executor:
        executor.map(process_video, video_files)

    for video_file in video_files:
        process_video(video_file)

    print("All videos processed successfully!")

# Run the main function
if __name__ == "__main__":
    process_videos()
