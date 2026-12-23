from matplotlib.patches import Rectangle
from torchvision.ops import nms
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import numpy as np
import colorsys
import random
import torch
import json
import os
from sfm_baseline import samples


rng = random.Random(42)
result_path = Path(f"./assets/results/soapbox/task2/comparison") ##
os.makedirs(result_path, exist_ok = True)
sam_path = Path(f"./assets/saves/soapbox/test_predictions.pt") ##
# sam_path = Path(f"./assets/saves/task1/test_predictions.pt")


def compare(name, prompt, image, boxes, gt = -1):
    fig, axes = plt.subplots(1, len(boxes), figsize = (7 * len(boxes), 8), squeeze = True)
    axes = np.atleast_1d(axes)

    for axis, (model_name, model_boxes) in zip(axes, boxes):
        axis.imshow(image)
        for i, (x1, y1, x2, y2) in enumerate(model_boxes):
            rect = Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth = 1,
                edgecolor = colorsys.hsv_to_rgb(rng.random(), 0.85, 1.0),
                facecolor = "none"
            )
            axis.add_patch(rect)
            axis.text(x1, y1, str(i + 1), color = "white", fontsize = 8)
        axis.set_title(f"{model_name} | Pred: {len(model_boxes)} | GT: {gt}")
        axis.axis("off")

    fig.suptitle(f"{name} {prompt}")
    fig.tight_layout()
    fig.savefig(Path(result_path)/f"{name}.png", dpi = 150)
    plt.close(fig)


def run(vlm_names = ["deepseek-flash", "gpt-6.3-astra"], confidence = 0.21, nms_t = 0.16):
    vlms_records = {}
    for vlm_name in vlm_names:
        vlm_path = Path(f"./assets/results/task2/{vlm_name}/detect/vlm_records.json")
        with open(vlm_path, "r", encoding = "utf-8") as f:
            vlms_records[vlm_name] = {r["name"]: r for r in json.load(f)}
    sam_records = torch.load(sam_path, map_location = "cpu")["records"]
    sam_records = {r["name"]: r for r in sam_records}

    # with open(Path(f"./assets/saves/test_samples.json"), "r") as f: 
    #     samples = json.load(f)

    for i, sample in enumerate(samples):
        name = sample["name"]
        prompt = sample["prompt"]
        # gt = sample["gt_count"]
        boxes = []

        sam = sam_records[name]
        sam_boxes = sam["boxes"].cuda()
        scores = sam["scores"].cuda()
        keep = nms(sam_boxes, scores, nms_t)
        flag = scores[keep] > confidence
        sam_boxes = sam_boxes[keep[flag]].cpu().numpy()
        boxes.append(("SAM3", sam_boxes))

        for vlm_name in vlm_names:
            boxes.append((vlm_name, vlms_records[vlm_name][name]["boxes"]))

        with Image.open(sam["image"]) as image:
            compare(Path(name).stem, prompt, image.convert("RGB"), boxes)
            # compare(Path(name).stem, prompt, image.convert("RGB"), boxes, gt)
        print(f"Visualizing: {i + 1} / {len(samples)}")


if __name__ == "__main__":
    run([])