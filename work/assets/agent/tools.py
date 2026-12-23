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
from PIL import ImageDraw
from io import BytesIO
import base64
import torch
import time


model = build_sam3_image_model(
    checkpoint_path = r"D:\MySoftware\AI\models\sam3\sam3.pt",
    load_from_HF = False,
    device = "cuda"
)
processor = Sam3Processor(model, confidence_threshold = 0.1)


def encode_image(image):
    buffer = BytesIO()
    image.save(buffer, format = "PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def reindex(instances):
    instances.sort(key = lambda ins: (ins["box"][1], ins["box"][0]))
    for i, instance in enumerate(instances):
        instance["index"] = i + 1
    return instances


def segment(image, category, confidence = 0.21, nms_t = 0.16):
    torch.cuda.synchronize()
    start_time = time.perf_counter()

    with torch.inference_mode(), torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16
    ):
        state = processor.set_image(image)
        result = processor.set_text_prompt(
            state = state,
            prompt = category
        )
    
    # masks = result["masks"].float()
    boxes = result["boxes"].float()
    scores = result["scores"].float()
    keep = nms(boxes, scores, nms_t)
    flag = scores[keep] > confidence
    # masks = masks[keep[flag]]
    boxes = boxes[keep[flag]].cpu().tolist()
    scores = scores[keep[flag]].cpu().tolist()
    del result, state

    torch.cuda.synchronize()
    print(f"SAM3 inference time: {(time.perf_counter() - start_time):.3f} (s).")

    instances = [
        {
            "index": i + 1,
            "box": [round(x, 2) for x in box],
            "score": round(score, 3),
        } 
        for i, (box, score) in enumerate(zip(boxes, scores))
    ]
    return instances


def annotate(image, instances):
    output = image.copy()
    draw = ImageDraw.Draw(output)
    for instance in instances:
        box = instance["box"]
        index = instance["index"]
        draw.rectangle(box, outline = "cyan", width = 2)
        draw.text((box[0], box[1]), str(index), fill = (255, 165, 0), stroke_width = 1, stroke_fill = "black")
    return output


def crop(image, region):
    return image.crop(tuple(region))


def decrop(instances, region):
    x0, y0 = region[:2]
    for instance in instances:
        x1, y1, x2, y2 = instance["box"]
        instance["box"] = [x0 + x1, y0 + y1, x0 + x2, y0 + y2]
    return instances


def merge_instances(instances, crop_instances, region, nms_t = 0.16):
    decrop_instances = decrop(crop_instances, region)
    merged = instances + decrop_instances

    boxes = torch.tensor([r["box"] for r in merged], dtype = torch.float32)
    scores = torch.tensor([r["score"] for r in merged], dtype = torch.float32)
    keep = nms(boxes.reshape(-1, 4), scores, nms_t).tolist()
    
    merged = [merged[i] for i in keep]
    for i, instance in enumerate(merged):
        instance["index"] = i + 1
    return merged


def detect_inclusion(instances, contain_t = 0.9, ratio = 4, min_count = 3):
    def area(instance):
        x1, y1, x2, y2 = instance["box"]
        return (x2 - x1) * (y2 - y1)

    ordered = [(area(instance), instance) for instance in instances]
    ordered = sorted(ordered, key = lambda x: x[0], reverse = True)
    indexes = []

    for i, (area_a, a) in enumerate(ordered):
        ax1, ay1, ax2, ay2 = a["box"]
        count = 0
        for area_b, b in ordered[i + 1:]:
            if area_b <= 0: break
            if area_a < ratio * area_b: continue

            bx1, by1, bx2, by2 = b["box"]
            w = max(0, min(ax2, bx2) - max(ax1, bx1))
            h = max(0, min(ay2, by2) - max(ay1, by1))

            if w * h >= contain_t * area_b:
                count += 1
            if count >= min_count:
                indexes.append(a["index"])
                break
    return indexes


def remove(instances, indexes):
    return [r for r in instances if r["index"] not in indexes]