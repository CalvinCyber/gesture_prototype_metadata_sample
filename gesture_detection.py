import cv2
import os
import json
import ffmpeg
import torch
import numpy as np
from datetime import datetime
from deep_sort_realtime.deepsort_tracker import DeepSort
from facenet_pytorch import MTCNN
import mediapipe as mp
from scenedetect import VideoManager, SceneManager
from scenedetect.detectors import ContentDetector

# Load YOLOv8
from ultralytics import YOLO
yolo_model = YOLO("yolov8n.pt")  # Use a smaller model for demo

# Face detector (MTCNN)
mtcnn = MTCNN(keep_all=True, device='cuda' if torch.cuda.is_available() else 'cpu')

# Gesture recognition (MediaPipe Hands)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()

# Deep SORT tracker
tracker = DeepSort()

def detect_faces(frame):
    boxes, _ = mtcnn.detect(frame)
    return boxes if boxes is not None else []

def detect_gestures(frame):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)
    return results.multi_hand_landmarks if results.multi_hand_landmarks else []

def detect_objects(frame):
    results = yolo_model(frame)[0]
    return results.boxes.data.cpu().numpy()

def track_objects(detections, frame):
    tracks = tracker.update_tracks(detections, frame=frame)
    return [t.track_id for t in tracks if t.is_confirmed()]

def scene_segmentation(video_path):
    video_manager = VideoManager([video_path])
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector())
    video_manager.set_downscale_factor()
    video_manager.start()
    scene_manager.detect_scenes(frame_source=video_manager)
    return scene_manager.get_scene_list()

def process_video(video_path, output_json="metadata_output.json"):
    cap = cv2.VideoCapture(video_path)
    frame_rate = cap.get(cv2.CAP_PROP_FPS)
    metadata = []

    frame_id = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % int(frame_rate) != 0:
            frame_id += 1
            continue

        timestamp = frame_id / frame_rate
        faces = detect_faces(frame)
        gestures = detect_gestures(frame)
        objects = detect_objects(frame)

        metadata.append({
            "frame": frame_id,
            "timestamp": str(datetime.utcfromtimestamp(timestamp)),
            "faces_detected": len(faces),
            "gestures_detected": len(gestures),
            "objects_detected": len(objects),
        })

        frame_id += 1

    cap.release()

    # Scene segmentation
    scenes = scene_segmentation(video_path)
    scene_times = [{"start": str(s[0].get_timecode()), "end": str(s[1].get_timecode())} for s in scenes]

    output = {
        "video": os.path.basename(video_path),
        "processed_at": datetime.utcnow().isoformat(),
        "scene_segments": scene_times,
        "frame_metadata": metadata
    }

    with open(output_json, "w") as f:
        json.dump(output, f, indent=4)

    print(f"[✔] Metadata written to {output_json}")

if __name__ == "__main__":
    video_file = "2025-07-31 17-08-09.mkv"  # Replace with your video path
    process_video(video_file)
