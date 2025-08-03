#imports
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
import pandas as pd
from torchvision.transforms.functional import to_pil_image
from torchvision import transforms
from transformers import (VisionEncoderDecoderModel, TimesformerModel, AutoModelForCausalLM, 
                          AutoTokenizer, AutoImageProcessor, GPT2LMHeadModel, GPT2Tokenizer)
import torchvision.transforms as transforms
from datasets import load_dataset


####grayscale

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


# final_folder = "one_videos"
# os.makedirs(final_folder, exist_ok=True)
# maximum_json_path = os.path.join(final_folder, 'maximum_lift.json')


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


def eval(input_file, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    results = model_pose(input_file, device=device, verbose=False)
    keypoints = results[0].keypoints
    xy_item1 = keypoints.xy[:17]
    
    max_y = -1
    temp = None
    for xy_item in [xy_item1]:
        for item_index in range(xy_item.size(0)):
            if xy_item.size(1) < 13:
                return
            coordinate = xy_item[item_index, 13]
            if max_y < coordinate[1].item():
                max_y = coordinate[1].item()
                temp = item_index

    image = Image.open(input_file).convert('L')
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    buffer.seek(0)
    image_array = np.frombuffer(buffer.getvalue(), dtype=np.uint8)
    oriImg = cv2.imdecode(image_array, cv2.IMREAD_GRAYSCALE)
    canvas = cv2.cvtColor(oriImg, cv2.COLOR_GRAY2BGR)

    # Draw keypoints with different colors
    for i, keypoint_name in enumerate(coco_ann.keys()):
        if i < xy_item1.shape[1]:  # Ensure valid index for keypoints
            part = xy_item1[temp, i]
            if part[0].item() != 0 and part[1].item() != 0:
                color = keypoint_colors.get(keypoint_name, (255, 255, 255))  # Default to white
                cv2.circle(canvas, (int(part[0].item()), int(part[1].item())), 5, color, thickness=-1)

    # Draw connections with different colors
    for key, color in connection_colors.items():
        jl = key.split('--')
        if len(jl) == 2:
            idx1 = coco_ann.get(jl[0])
            idx2 = coco_ann.get(jl[1])
            if idx1 is not None and idx2 is not None and idx1 < xy_item1.shape[1] and idx2 < xy_item1.shape[1]:
                pt1 = xy_item1[temp, idx1]
                pt2 = xy_item1[temp, idx2]
                if (pt1[0].item() != 0 and pt1[1].item() != 0) and (pt2[0].item() != 0 and pt2[1].item() != 0):
                    cv2.line(canvas, (int(pt1[0]), int(pt1[1])), (int(pt2[0]), int(pt2[1])), color, 3)

    output_file = os.path.join(output_dir, os.path.basename(input_file))
    cv2.imwrite(output_file, canvas)


# Function to delete a directory
def delete_directory(directory):
    if os.path.exists(directory):
        shutil.rmtree(directory)
        print(f"Deleted directory: {directory}")



import argparse

def process_video(video_path):
    video_file = os.path.basename(video_path)
    print(f"Processing video: {video_file}")

    frame_folder = os.path.join('frames', video_file.split('.')[0])
    cropped_folder = os.path.join('cropped', video_file.split('.')[0])
    eval_output_dir = os.path.join('eval_output', video_file.split('.')[0])

    # Check if eval_output already exists
    if os.path.exists(eval_output_dir) and len(os.listdir(eval_output_dir)) > 0:
        print(f"Eval output already exists for {video_file}. Skipping processing...")
        return

    # Step 1: Extract frames only if needed
    if not os.path.exists(frame_folder) or len(os.listdir(frame_folder)) == 0:
        if not extract_frames(video_path, frame_folder):
            print(f"Failed to extract frames for {video_file}. Skipping...")
            return
    else:
        print(f"Frames already extracted for {video_file}. Skipping extraction...")

    # Step 2: Detect max height and width, crop images
    if not os.path.exists(cropped_folder) or len(os.listdir(cropped_folder)) == 0:
        max_height, max_width = detect_and_crop_objects_in_folder(frame_folder)
        print(f"Max height {max_height}, width {max_width}")

        if not max_height or not max_width:
            print(f"Failed to get max dimensions for {video_file}. Skipping...")
            return
        crop_images(frame_folder, cropped_folder, max_width, max_height)
    else:
        print(f"Cropped images already exist for {video_file}. Skipping cropping...")

    # Step 3: Evaluate keypoints
    for cropped_image in os.listdir(cropped_folder):
        if cropped_image.endswith(('.jpg', '.jpeg', '.png')):
            eval(os.path.join(cropped_folder, cropped_image), eval_output_dir)

    print(f"Eval output ready for further preprocessing: {eval_output_dir}")

    # Clean up temporary directories
    delete_directory(frame_folder)
    delete_directory(cropped_folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process a single video for frame extraction, cropping, and keypoint evaluation.")
    parser.add_argument('--video-file', type=str, required=True, help="Path to the video file")
    parser.add_argument('--model-name', type=str, required=True, help="Name of the model to load")
    args = parser.parse_args()



    # Process the single video
    process_video(args.video_file)

    # Define model directory
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model_dir = "."
    allowed_models = {"attention_model", "only_stickfig_model", "stickfig_vid_model"}

    # Check if the provided model name is valid
    if args.model_name not in allowed_models:
        print(f"Invalid model name: {args.model_name}. Exiting.")
        exit()

    selected_model_path = os.path.join(model_dir, args.model_name)

    if not os.path.exists(selected_model_path):
        print(f"Model path not found: {selected_model_path}. Exiting.")
        exit()

    print(f"Loading model from: {selected_model_path}\n")

    # Load encoder and decoder
    try:
        encoder = TimesformerModel.from_pretrained(selected_model_path).to(device)
        decoder = AutoModelForCausalLM.from_pretrained("gpt2").to(device)
        loaded_model = VisionEncoderDecoderModel(encoder=encoder, decoder=decoder).to(device)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        exit()

    # Load tokenizer and image processor
    try:
        loaded_tokenizer = AutoTokenizer.from_pretrained("gpt2")
        image_processor = AutoImageProcessor.from_pretrained("MCG-NJU/videomae-base")
        print("Tokenizer and image processor loaded successfully.")
    except Exception as e:
        print(f"Error loading tokenizer/image processor: {e}")
        exit()

    # Load dataset
    train_csv = "input/data1/caelen/dataset/sample.csv"
    column_names = [
        "video_path", "squat_position", "racquet_carriage", 
        "leg_stance", "lunge_length", "knee_alignment", "overall_lift"
    ]

    try:
        train_dataset = load_dataset(
            'csv',
            data_files={'sample': train_csv},
            delimiter=',',
            column_names=column_names,
            skiprows=1
        )
        print("Dataset loaded successfully.")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        exit()

    # Extract class columns and their unique values
    class_columns = {col: list(set(train_dataset["sample"][col])) for col in column_names if col != "video_path"}

    # Define hidden size
    hidden_size = encoder.config.hidden_size

    # Create classifiers dynamically
    classifiers = {}
    for col, classes in class_columns.items():
        num_classes = len(classes)
        classifier = torch.nn.Linear(hidden_size, num_classes)
        weight_path = os.path.join(selected_model_path, f"{col}_classifier.pth")

        if os.path.exists(weight_path):
            try:
                classifier.load_state_dict(torch.load(weight_path))
                print(f"Loaded weights for {col} classifier.")
            except Exception as e:
                print(f"Error loading weights for {col}: {e}")
        else:
            print(f"Warning: No saved weights found for {col} classifier at {weight_path}")

        classifiers[col] = classifier.to(device)

    # Ensure model is in eval mode
    loaded_model.eval()
    print("Model set to evaluation mode.")

    # Summary of loaded components
    print("\nSummary:")
    print(f"Model Path: {selected_model_path}")
    print("Loaded Classifiers:")
    for col, classifier in classifiers.items():
        print(f"  - {col}: {classifier}")

    print("Setup complete! Ready to process videos.")


# Define preprocess transformations
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),  # Adjust size as per model input
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# Function to process frames from eval_output directory
def process_frames_from_folder(eval_folder, num_frames=16, output_csv="predictions.csv"):
    results = []
    
    # Iterate through each video folder
    for video_name in sorted(os.listdir(eval_folder)):
        video_path = os.path.join(eval_folder, video_name)

        if not os.path.isdir(video_path):
            continue  # Skip non-directory files
        
        print(f"Processing {video_name}...")

        # Collect and sort frames
        frame_files = sorted(
            [os.path.join(video_path, f) for f in os.listdir(video_path) if f.endswith(('.png', '.jpg'))]
        )

        if len(frame_files) == 0:
            print(f"No frames found in {video_name}, skipping...")
            continue

        # Load frames and apply preprocessing
        frames = []
        for frame_file in frame_files[:num_frames]:  # Take up to num_frames
            img = Image.open(frame_file).convert("RGB")
            frames.append(preprocess(img))

        # Handle padding or truncation
        while len(frames) < num_frames:
            frames.append(frames[-1])  # Pad with last frame if needed
        frames = frames[:num_frames]  # Trim if needed

        # Convert to tensor
        frames_tensor = torch.stack(frames).to(device)  # [num_frames, 3, 224, 224]
        frames_tensor = frames_tensor.unsqueeze(0)  # Add batch dimension [1, num_frames, 3, 224, 224]

        # Debugging: Print tensor shape before encoder
        print(f"Shape of pixel values sent to encoder: {frames_tensor.shape}")

        # Pass frames through encoder
        try:
            encoder_outputs = loaded_model.encoder(pixel_values=frames_tensor)

            # Debugging: Print shape of encoder output
            print(f"Shape of encoder output: {encoder_outputs.last_hidden_state.shape}")

            pooled_output = encoder_outputs.last_hidden_state.mean(dim=1)  # [1, hidden_size]

            if hasattr(loaded_model, 'temporal_dense'):
                pooled_output = loaded_model.temporal_dense(pooled_output)

            # Debugging: Print shape of pooled output
            print(f"Shape of pooled output sent to classifier: {pooled_output.shape}")

            # Classify outputs
            predictions = {"video_name": video_name}
            for col, classifier in classifiers.items():
                logits = classifier(pooled_output)

                # Debugging: Print shape of classifier output
                print(f"Shape of classifier output for {col}: {logits.shape}")

                pred_idx = torch.argmax(logits, dim=-1).item()
                pred_label = class_columns[col][pred_idx]
                predictions[col] = pred_label

            results.append(predictions)
            print(f"Predictions for {video_name}: {predictions}")

        except Exception as e:
            print(f"Error processing {video_name}: {str(e)}")
            results.append({"video_name": video_name, **{col: "Error" for col in classifiers.keys()}})
    
    # Save predictions to CSV
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)
    print(f"Predictions saved to {output_csv}")

# Example usage
eval_folder = "eval_output/"  # Folder containing video frame directories
process_frames_from_folder(eval_folder, num_frames=16, output_csv="predictions.csv")
