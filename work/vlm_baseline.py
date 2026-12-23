from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
from pathlib import Path
from PIL import Image
import numpy as np
import mimetypes
import base64
import json
import time
import os


result_path = Path('./assets/results/task2')
os.makedirs(result_path, exist_ok = True)
data_path = Path("./assets/saves/test_samples.json")


# ChatGPT
""" client = OpenAI(
    api_key = "your api key",
    base_url = "https://api.openai.com/v1",
    max_retries = 0,
    timeout = 180.0
)
MODEL = "gpt-6.3-astra" """

# DeepSeek
client = OpenAI(
    api_key = "your api key",
    base_url = "https://api.deepseek.com/v1",
    max_retries=0,
    timeout=180.0
)
MODEL = "deepseek-flash"


def request(image_path, category, task = "count"):
    mime_type = mimetypes.guess_type(image_path)[0]
    with Image.open(image_path) as image:
        W, H = image.size
    with open(image_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")

    if task == "count":
        prompt = (
            f"Count every instance of {category} in the image. "
            "Return only a non-negative integer."
        )
    elif task == "detect":
        prompt = (
            f"Detect every instance of {category} in the image. "
            f"The original image has width {W} and height {H} pixels. "
            "Each bounding box must be represented as [x1, y1, x2, y2], "
            "where (x1, y1) is the top-left corner and "
            "(x2, y2) is the bottom-right corner. "
            "Use absolute pixel coordinates in the original image. "
            "Do not normalize the coordinates. "
            "All coordinates must be integers. "
            f"Ensure 0 <= x1 < x2 <= {W} and 0 <= y1 < y2 <= {H}. "
            'Return only valid JSON in the format {"boxes": array}. '
            "Do not include explanations or Markdown formatting."
        )
    else:
        raise ValueError(f"Unknown task: {task}")

    start_time = time.perf_counter()
    response = client.chat.completions.create(
        model = MODEL,
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{image_data}"
                        }
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ],
        temperature = 1
    )
    latency = time.perf_counter() - start_time

    if response.choices[0].finish_reason == "length":
        raise ValueError("Model output was truncated.")

    answer = response.choices[0].message.content.strip()
    input_tokens = response.usage.prompt_tokens
    output_tokens = response.usage.completion_tokens

    if answer.startswith("```"):
        answer = "\n".join(answer.splitlines()[1:-1]).strip()

    if task == "count":
        pred = int(answer)
        if pred < 0:
            raise ValueError("Invalid count.")
        boxes = []
    else:
        result = json.loads(answer)
        boxes = np.array(result["boxes"], dtype = np.float32).reshape(-1, 4)
        pred = len(boxes)
        boxes = boxes.tolist()

    return pred, boxes, input_tokens, output_tokens, latency


def infer(data_path = data_path, task = "count", workers = 4):
    with open(data_path, "r", encoding = "utf-8") as f:
        samples = json.load(f)

    n = len(samples)
    output_dir = Path(result_path)/MODEL/task
    os.makedirs(output_dir, exist_ok = True)
    cache_path = output_dir/"vlm_records.json"

    for i, sample in enumerate(samples):
        sample["index"] = i + 1

    records = []

    if cache_path.exists():
        with open(cache_path, "r", encoding = "utf-8") as f:
            records = json.load(f)

    completed_names = {r["name"] for r in records}
    pending = [s for s in samples if s["name"] not in completed_names]

    print(f"Total samples: {n}")
    print(f"Pending samples: {len(pending)}")
    print(f"Concurrent workers: {workers}")

    def run(sample):
        try:
            return request(sample["image"], sample["prompt"], task)
        except Exception as e:
            print(f"Failed: {sample['name']} | {e}", flush = True)
            return None

    with ThreadPoolExecutor(max_workers = workers) as executor:
        results = executor.map(run, pending)
        for sample, result in zip(pending, results):
            if result is None:
                continue
            pred, boxes, input_tokens, output_tokens, latency = result
            record = {
                "index": sample["index"],
                "name": sample["name"],
                "prediction": pred,
                "gt_count": sample["gt_count"],
                "boxes": boxes,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency": latency
            }
            records.append(record)
            print(
                f"{len(records)} ({sample['name']}): {pred} v.s. {sample['gt_count']}, Latency: {latency:.3f}s",
                flush = True)
            with open(cache_path.with_suffix(".tmp"), "w") as f:
                json.dump(records, f, indent = 4)
            os.replace(cache_path.with_suffix(".tmp"), cache_path)

    records.sort(key = lambda r: r["index"])
    completed = len(records)

    if completed == 0:
        print("No completed samples.")
        return

    sae, sse, sape = 0.0, 0.0, 0.0
    correct = 0
    total_time = 0.0
    total_input_tokens = 0
    total_output_tokens = 0

    lines = [
        "| Sample | Pred | GT | Error |",
        "| :-- | --: | --: | --: |"
    ]

    for record in records:
        i = record["index"]
        name = record["name"]
        pred = record["prediction"]
        gt = record["gt_count"]
        error = abs(pred - gt)

        sae += error
        sse += error ** 2
        sape += error / gt
        correct += int(pred == gt)

        total_time += record["latency"]
        total_input_tokens += record["input_tokens"]
        total_output_tokens += record["output_tokens"]

        lines.append(f"| {i} ({name}) | {pred} | {gt} | {abs(error)} |")

    mae = sae / completed
    rmse = np.sqrt(sse / completed)
    mape = sape / completed
    acc = correct / completed
    mean_latency = total_time / completed

    lines.extend([
        "\n| MAE | RMSE | MAPE | Accuracy |",
        "| --: | --: | --: | --: |",
        f"| {mae:.3f} | {rmse:.3f} | {mape:.2%} | {acc:.2%} |\n",
        f"Model: {MODEL}",
        f"Completed samples: {completed}/{n}",
        f"Average latency: {mean_latency:.3f}s",
        f"Input tokens: {total_input_tokens}",
        f"Output tokens: {total_output_tokens}"
        ])
    report = "\n".join(lines)
    with open(output_dir/"vlm_inference.md", "w", encoding = "utf-8") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    infer(task = "detect", workers = 8)