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


from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from torchvision.ops import nms
from pathlib import Path
from PIL import Image
import numpy as np
import json
import random
import torch
import time
import os


rng = random.Random(42)


model = build_sam3_image_model(
    checkpoint_path = r"D:\MySoftware\AI\models\sam3\sam3.pt",
    load_from_HF = False,
    device = "cuda"
)
processor = Sam3Processor(model, confidence_threshold = 0.1)


result_path = Path('./assets/results/soapbox') ##
os.makedirs(result_path, exist_ok = True)
save_path = Path("./assets/saves/soapbox") ##
os.makedirs(save_path, exist_ok = True)


frames = sorted(Path("assets/datasets/DAVIS/JPEGImages/480p/soapbox").glob("*.jpg")) ##
samples = [
    {
        "index": i,
        "name": frame.name,
        "image": str(frame),
        "prompt": "person with a helmet"
    }
    for i, frame in enumerate(frames)
]


def load_predictions(split="val"):
    cache_path = Path(f"{save_path}/task1")
    os.makedirs(cache_path, exist_ok = True)
    cache_path = Path(f"{save_path}/{split}_predictions.pt")
    # with open(f"{save_path}/{split}_samples.json", "r") as f:
    #     samples = json.load(f)

    if cache_path.exists():
        cache = torch.load(
            cache_path,
            map_location="cpu",
            weights_only=True
        )
        if cache["samples"] == samples:
            return cache

    records = []
    total_time = 0.0
    torch.cuda.reset_peak_memory_stats()

    for i, sample in enumerate(samples):
        print(f"Inference: {i + 1} / {len(samples)}")
        image = Image.open(sample["image"]).convert("RGB")

        torch.cuda.synchronize()
        start_time = time.perf_counter()

        with torch.inference_mode(), torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16
        ):
            state = processor.set_image(image)
            result = processor.set_text_prompt(
                state = state,
                prompt = sample["prompt"]
            )

        torch.cuda.synchronize()
        total_time += time.perf_counter() - start_time
        records.append({
            "name": sample["name"],
            "image": sample["image"],
            "prompt": sample["prompt"],
            # "gt_count": sample["gt_count"],
            # "masks": result["masks"].cpu().float(),
            "boxes": result["boxes"].cpu().float(),
            "scores": result["scores"].cpu().float()
        })
        del result, state

    cache = {
        "samples": samples,
        "records": records,
        "initial_threshold": processor.confidence_threshold,
        "mean_time": total_time / len(samples),
        "peak_allocated": torch.cuda.max_memory_allocated() / 1024**3,
        "peak_reserved": torch.cuda.max_memory_reserved() / 1024**3
    }
    torch.save(cache, cache_path)
    return cache


def search(thresholds, nms_thresholds, epoch = None, split="val"):
    cache = load_predictions(split)
    records = cache["records"]

    if min(thresholds) < cache["initial_threshold"]:
        raise ValueError("Minimum threshold should surpass the recorded.")

    n = len(records)
    m = len(thresholds)
    l = len(nms_thresholds)

    sae = np.zeros((m, l))
    sse = np.zeros((m, l))
    sape = np.zeros((m, l))
    correct = np.zeros((m, l))

    threshold_tensor = torch.tensor(
        thresholds,
        dtype=torch.float32,
        device="cuda"
    )

    rec = ["| | pred | gt |",
           "| :-- | :-- | :-- |"]
    start_time = time.perf_counter()
    for i, record in enumerate(records):
        print(f"Search: {i + 1} / {n}")
        # gt = record["gt_count"]
        boxes = record["boxes"].cuda()
        scores = record["scores"].cuda()

        for k, nms_t in enumerate(nms_thresholds):
            if nms_t >= 1.0:
                filtered_scores = scores
            else:
                keep = nms(boxes, scores, float(nms_t))
                filtered_scores = scores[keep]

            pred = (
                filtered_scores[:, None]
                > threshold_tensor[None, :]
            ).sum(dim=0).cpu().numpy()
            # rec.append(f"| {i + 1} | {pred[0]} | {gt} |")
            # 
            # error = np.abs(pred - gt)       
            # sae[:, k] += error
            # sse[:, k] += error ** 2
            # sape[:, k] += error / gt
            # correct[:, k] += (pred == gt)

    total_time = time.perf_counter() - start_time
    mae = sae / n
    rmse = np.sqrt(sse / n)
    mape = sape / n
    acc = correct / n

    lines = [
        "| Confidence | NMS | MAE | RMSE | MAPE | Accuracy |",
        "| :-- | :-- | :-- | :-- | :-- | :-- |"
    ]

    for j, conf_t in enumerate(thresholds):
        for k, nms_t in enumerate(nms_thresholds):
            lines.append(
                f"| {conf_t:.3f} "
                f"| {nms_t:.3f} "
                f"| {mae[j, k]:.3f} "
                f"| {rmse[j, k]:.3f} "
                f"| {mape[j, k]:.2%} "
                f"| {acc[j, k]:.2%} |"
            )

    if split == "val":
        lines.append("\nBest Configurations:")
        for name, metric in [
            ("MAE", mae),
            ("RMSE", rmse),
            ("MAPE", mape),
            ("Accuracy", acc)
        ]:
            if name == "Accuracy":
                index = np.argmax(metric)
            else:
                index = np.argmin(metric)
            j, k = np.unravel_index(index, metric.shape)
            lines.append(
                f"{name}: {metric[j, k]:.4f}, "
                f"Confidence={thresholds[j]:.3f}, "
                f"NMS={nms_thresholds[k]:.3f}"
            )

    lines.extend([
        f"\nDataset: {split}",
        f"Total samples: {n}",
        f"Average SAM3 inference time: {cache['mean_time']:.3f} s",
        f"Peak allocated memory: {cache['peak_allocated']:.3f} GiB",
        f"Peak reserved memory: {cache['peak_reserved']:.3f} GiB",
        f"Total parameter search time: {total_time:.3f} s"
        ])
    recs = "\n".join(rec)
    report = "\n".join(lines)

    epoch_result_path = Path(f"{result_path}/task1/{split}/{epoch}")
    os.makedirs(epoch_result_path, exist_ok=True)
    with open(
        f"{epoch_result_path}/{split}_grid_search.md",
        "w",
        encoding="utf-8"
    ) as f:
        f.write(report)
    with open(
            f"{epoch_result_path}/{split}_inference_records.md",
            "w",
            encoding="utf-8"
        ) as f:
            f.write(recs)

    np.savez(
        f"{epoch_result_path}/{split}_grid_search.npz",
        thresholds=thresholds,
        nms_thresholds=nms_thresholds,
        mae=mae,
        rmse=rmse,
        mape=mape,
        acc=acc
    )
    print(report)


if __name__ == '__main__':
    search([0.21], [0.16], split = 'test')
    print("hello")