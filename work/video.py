import warnings
warnings.filterwarnings(
    "ignore",
    message=r"pkg_resources is deprecated.*",
    category=UserWarning
)
warnings.filterwarnings(
    "ignore",
    message=r"Importing from timm\.models\.layers is deprecated.*",
    category=FutureWarning
)

from sam3.model_builder import build_sam3_video_predictor
from pathlib import Path
import colorsys
import torch
import json
import cv2
import time


checkpoint_path = "D:/MySoftware/AI/models/sam3/sam3.pt"
result_path = Path("assets/results/video")
result_path.mkdir(parents = True, exist_ok = True)

predictor = build_sam3_video_predictor(
    checkpoint_path = checkpoint_path,
    gpus_to_use = [0],
    async_loading_frames = True
)


def get_color(index):
    h = (index * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def annotate(frame, instances):
    annotation = frame.copy()

    for instance in instances:
        index = instance["index"]
        x1, y1, x2, y2 = map(round, instance["box"])
        color = get_color(index)

        cv2.rectangle(annotation, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotation, f"ID {index}", (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255),
            2, cv2.LINE_AA
        )

    return annotation


def get_instances(outputs, W, H):
    instances = []

    for index, box, score in zip(
        outputs["out_obj_ids"],
        outputs["out_boxes_xywh"],
        outputs["out_probs"]
    ):
        x, y, w, h = box
        box = [x*W, y*H, (x+w)*W, (y+h)*H]

        instances.append({
            "index": int(index),
            "box": [round(float(v), 2) for v in box],
            "score": round(float(score), 2)
        })

    return instances


def track(video_path, category):
    video_path = Path(video_path)
    output_dir = result_path/video_path.stem/category
    output_dir.mkdir(parents = True, exist_ok = True)

    results = {}

    # GPU inference
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start_time = time.perf_counter()

    
    response = predictor.handle_request({
        "type": "start_session",
        "resource_path": str(video_path),
        "offload_video_to_cpu": True,
        "offload_state_to_cpu": True
    })
    session_id = response["session_id"]

    try:
        with torch.inference_mode(), torch.autocast(
            device_type = "cuda",
            dtype = torch.bfloat16
        ):
            predictor.handle_request({
                "type": "add_prompt",
                "session_id": session_id,
                "frame_index": 0,
                "text": category
            })

            responses = predictor.handle_stream_request({
                "type": "propagate_in_video",
                "session_id": session_id,
                "propagation_direction": "forward"
            })

            for response in responses:
                frame_index = response["frame_index"]
                outputs = response["outputs"]

                results[frame_index] = {
                    "out_obj_ids": outputs["out_obj_ids"].copy(),
                    "out_boxes_xywh": outputs["out_boxes_xywh"].copy(),
                    "out_probs": outputs["out_probs"].copy()
                }

        torch.cuda.synchronize()
        inference_time = time.perf_counter() - start_time

        peak_allocated = torch.cuda.max_memory_allocated() / 1024**3
        peak_reserved = torch.cuda.max_memory_reserved() / 1024**3

    finally:
        predictor.handle_request({
            "type": "close_session",
            "session_id": session_id
        })

    print(f"GPU inference completed: {inference_time:.3f} s")
    print(f"Peak allocated memory: {peak_allocated:.3f} GiB")
    print(f"Peak reserved memory: {peak_reserved:.3f} GiB")

    # CPU postprocessing
    start_time = time.perf_counter()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = cv2.VideoWriter(
        str(output_dir/"tracked.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (W, H)
    )

    tracks = {}
    frame_index = 0

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            if frame_index in results:
                instances = get_instances(results[frame_index], W, H)
            else:
                instances = []

            annotation = annotate(frame, instances)
            writer.write(annotation)

            for instance in instances:
                index = instance["index"]

                if index not in tracks:
                    tracks[index] = []

                tracks[index].append({
                    "frame": frame_index,
                    "timestamp": round(frame_index / fps, 3),
                    "box": instance["box"],
                    "score": instance["score"]
                })

            print(f"Rendering: {frame_index + 1}/{n}")
            frame_index += 1

    finally:
        cap.release()
        writer.release()

    with open(output_dir/"tracks.json", "w", encoding = "utf-8") as f:
        json.dump(tracks, f, indent = 4)

    process_time = time.perf_counter() - start_time

    lines = [
        f"Video: {video_path.name}",
        f"Category: {category}",
        f"Resolution: {W} x {H}",
        f"Video FPS: {fps:.3f}",
        f"Total frames: {n}",
        f"Processed frames: {len(results)}",
        f"Total tracked objects: {len(tracks)}",
        f"Inference time: {inference_time:.3f} s",
        f"Inference FPS: {len(results) / inference_time:.3f}",
        f"Postprocessing time: {process_time:.3f} s",
        f"Peak allocated memory: {peak_allocated:.3f} GiB",
        f"Peak reserved memory: {peak_reserved:.3f} GiB"
    ]

    report = "\n".join(lines)
    print(report)

    with open(output_dir/"report.md", "w", encoding = "utf-8") as f:
        f.write(report)

    return tracks


if __name__ == "__main__":
    track("assets/datasets/videos/soapbox.mp4", "person driving the car")