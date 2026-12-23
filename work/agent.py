from assets.agent.tools import *
from assets.agent.request import *
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from PIL import Image
from threading import Lock
import numpy as np
import base64
import torch
import json
import time
import os


sam_lock = Lock()


result_path = Path('./assets/results/task3')
os.makedirs(result_path, exist_ok = True)
data_path = Path("./assets/saves/test_samples.json")

CONFIDENCE = 0.21
NMS_T = 1.0

def process(image, category, max_steps = 5):
    W, H = image.size
    image_data = encode_image(image)
    with sam_lock:
        instances = segment(image, category, confidence = CONFIDENCE, nms_t = NMS_T)
    # inclusions = detect_inclusion(instances)
    # remove(instances, inclusions)
    
    total_latency = 0.0
    total_input_tokens, total_output_tokens = 0, 0
    cur_steps = 0
    previous_actions = []

    for step in range(max_steps):
        annotation = annotate(image, instances)
        prompt = (
            f"Target category: {category}.\n"
            f"Image size: {W} x {H} pixels.\n"
            f"Current count: {len(instances)}.\n"
            f"Current instances: {json.dumps(instances)}.\n"
            f"Previous actions: {json.dumps(previous_actions)}.\n"
            f"Remaining steps: {max_steps - step}."
        )
        decision, latency, input_tokens, output_tokens = request(image_data, encode_image(annotation), prompt)
        total_latency += latency
        total_input_tokens += input_tokens
        total_output_tokens += output_tokens
        action = decision["action"]
        
        # print(f"| {step + 1} | {latency} (s) | {input_tokens} | {output_tokens} |")

        if action == "finish":
            break
        elif action == "crop":
            region = decision["region"]
            cropped = crop(image, region)
            with sam_lock:
                crop_instances = segment(cropped, category, confidence = CONFIDENCE, nms_t = NMS_T)
            instances = merge_instances(instances, crop_instances, region)
        elif action == "remove":
            instances = remove(instances, decision["indexes"])
        else:
            print("Unknown request.")
            continue
        previous_actions.append(decision)
        cur_steps += 1

    log = {
        "vlm_latency": total_latency,
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "actions": previous_actions,
        "steps": cur_steps
    }

    return reindex(instances), log


def infer(workers = 8):
    with open(data_path, "r", encoding = "utf-8") as f:
        samples = json.load(f)
    
    n = len(samples)
    
    output_dir = Path(result_path)/MODEL/f"{CONFIDENCE}_{NMS_T}"
    os.makedirs(output_dir, exist_ok = True)
    anno_path = output_dir/"annotations"
    os.makedirs(anno_path, exist_ok = True)

    rec_path = output_dir/"records.json"
    tmp_path = rec_path.with_suffix(".tmp")
    if rec_path.exists():
        with open(rec_path, "r", encoding = "utf-8") as f:
            records = json.load(f)
    else: records = []
    completed = {record["index"] for record in records}
    pending = [s for s in samples if s["index"] not in completed]

    def run(sample):
        # print(f"Processing: {sample["index"]} ({sample["name"]}).")
        image = Image.open(sample["image"]).convert("RGB")
        prompt = sample["prompt"]

        instances, log = process(image, prompt)
        annotation = annotate(image, instances)
        annotation.save(f"{anno_path}/{Path(sample["name"]).stem}.png")

        record = {
            "index": sample["index"],
            "name": sample["name"],
            "gt_count": sample["gt_count"],
            "prediction": len(instances),
            "prompt": prompt,
            "instances": [instance["box"] for instance in instances]
        }
        record |= log
        return record
    
    with ThreadPoolExecutor(max_workers = workers) as executor:
        futures = [executor.submit(run, sample) for sample in pending]

        for future in as_completed(futures):
            try:
                records.append(future.result())
                print(f"Completed: {len(records)} / {n}")
            except Exception as e:
                print(f"Failed: {e}")
                continue

            records.sort(key = lambda r: r["index"])
            with open(tmp_path, "w", encoding = "utf-8") as f:
                json.dump(records, f, indent = 4)
            os.replace(tmp_path, rec_path)

    sae, sse, sape = 0.0, 0.0, 0.0
    correct = 0
    total_latency = 0.0
    total_steps = 0
    total_input_tokens, total_output_tokens = 0, 0

    completed = len(records)
    if not completed:
        return

    for record in records:
        pred, gt = record["prediction"], record["gt_count"]
        error = abs(pred - gt)

        sae += error
        sse += error ** 2
        sape += error / gt
        correct += int(pred == gt)

        total_latency += record["vlm_latency"]
        total_steps += record["steps"]
        total_input_tokens += record["input_tokens"]
        total_output_tokens += record["output_tokens"]

    mae = sae / completed
    rmse = np.sqrt(sse / completed)
    mape = sape / completed
    acc = correct / completed

    lines = [
        "| Model | MAE | RMSE | MAPE | Accuracy |",
        "| :-- | --: | --: | --: | --: |",
        f"| {MODEL} | {mae:.3f} | {rmse:.3f} | {mape:.2%} | {acc:.2%} |\n",
        f"Completed: {completed} / {n}",
        f"Average latency: {total_latency / completed:.3f} s",
        f"Average steps: {total_steps / completed:.3f}",
        f"Total input tokens: {total_input_tokens}",
        f"Total output tokens: {total_output_tokens}"
    ]
    report = "\n".join(lines)
    print(report)
    with open(output_dir/"report.md", "w", encoding = "utf-8") as f:
        f.write(report)


if __name__ == "__main__":
    infer(4)

    for i, frame in enumerate(frames):
        image = Image.open(frame).convert("RGB")
        instances, log = process(image, prompt)
    