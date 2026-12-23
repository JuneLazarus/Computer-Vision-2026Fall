from pathlib import Path
import json
import os


result_path = Path('./assets/results')
os.makedirs(result_path, exist_ok = True)
save_path = Path("./assets/saves")
os.makedirs(save_path, exist_ok = True)


# data loader
def load_data(split = "val"):
    if split != "val": split = "test"
    root = Path("assets/datasets/FSC147")
    with open(root / "annotation_FSC147_384.json") as f:
        annotations = json.load(f)
    with open(root / "Train_Test_Val_FSC_147.json") as f:
        splits = json.load(f)

    classes = {}
    with open(root / "ImageClasses_FSC147.txt") as f:
        for line in f:
            filename, category = line.strip().split(maxsplit = 1)
            classes[filename] = category

    dataset = []
    for i, filename in enumerate(splits[split]):
        sample = {
            "index": i + 1,
            "name": filename,
            "image": str(root / "images_384_VarV2" / filename),
            "prompt": classes[filename],
            "gt_count": len(annotations[filename]["points"])
        }
        dataset.append(sample)
    return dataset

""" 
val_samples = load_data("val")
with open("val_samples.json", "w") as f:
    json.dump(val_samples, f, indent=4)

test_samples = load_data("test")
with open("test_samples.json", "w") as f:
    json.dump(test_samples, f, indent=4)

for i, sample in enumerate(test_samples):
    sample["index"] = i + 1

with open("test_samples.json", "w", encoding="utf-8") as f:
    json.dump(test_samples, f, indent=4, ensure_ascii=False) 
"""

""" 
cd work
conda-init
conda activate D:\MySoftware\AI\envs\sam3 
"""




# Not fixed sample size and threshold sift without NMS
def test(sample_size = 0, thresholds = [0.5], split = "test"):
    dataset = load_data(split)
    samples = dataset if sample_size == 0 else rng.sample(dataset, sample_size)
    n, m = len(samples), len(thresholds)
    sae, sse, sape, correct = np.zeros(m), np.zeros(m), np.zeros(m), np.zeros(m)
    total_time = 0.0
    
    for sample in samples:
        name = sample["name"]
        image = Image.open(sample["image"]).convert("RGB")

        torch.cuda.synchronize()
        start_time = time.perf_counter()
        with torch.inference_mode(), torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16
            ):
            state = processor.set_image(image)
            result = processor.set_text_prompt(state = state,prompt = sample["prompt"])

        torch.cuda.synchronize()
        total_time += time.perf_counter() - start_time

        masks = result["masks"].cpu().float().numpy()
        boxes = result["boxes"].cpu().float().numpy()
        print(boxes.shape)
        scores = result["scores"].cpu().float().numpy()

        for i in range(m):
            flag = scores > thresholds[i]
            visualize_with_masks(f'{Path(name).stem}_{thresholds[i]}', image, masks[flag])
            # visualize_with_boxes(f'{Path(name).stem}_{thresholds[i]}', image, boxes[flag])
            pred, gt = flag.sum().item(), sample["gt_count"]
            print(f"{name} with {thresholds[i]}: {pred} v.s. {gt}.")
            error = abs(pred - gt)
            sae[i] += error
            sse[i] += error ** 2
            sape[i] += error / gt
            correct[i] += int(pred == gt)
        del result, state, scores
        print()

    mae = sae / n
    rmse = np.sqrt(sse / n)
    mape = sape / n
    acc = correct / n
    mean_time = total_time / n
    peak_vram = torch.cuda.max_memory_reserved() / 1024**3

    print("| Threshold | MAE | RMSE | MAPE | Accuracy | Average Inference Time | Peak GPU Memory |")
    print("| :-- | :-- | :-- | :-- | :-- | :-- | :-- |")
    for i in range(m):
        print(f"| {thresholds[i]} | {mae[i]:.3f} | {rmse[i]:.3f} | {mape[i]:.3f} | {(acc[i]):.3f} | {mean_time:.3f} (s) | {peak_vram:.3f} GB |")
        