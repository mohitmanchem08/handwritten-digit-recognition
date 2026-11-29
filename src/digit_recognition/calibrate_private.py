import argparse
import getpass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from digit_recognition.models.torch_models import CNN
from digit_recognition.ocr import load_digit_model, prepare_digit, segment_digits


def remove_green_annotations(image_path: Path, inpaint=False, remove_dark_green=False) -> bytes:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    min_value = 40 if remove_dark_green else 135
    annotation = cv2.inRange(hsv, np.array([35, 70, min_value]), np.array([90, 255, 255]))
    if inpaint:
        annotation = cv2.dilate(annotation, np.ones((3, 3), np.uint8), iterations=2)
        if cv2.countNonZero(annotation):
            image = cv2.inpaint(image, annotation, 3, cv2.INPAINT_TELEA)
    else:
        image[annotation > 0] = (255, 255, 255)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Could not process image: {image_path}")
    return encoded.tobytes()


def line_image(image_path: Path, region=None, angle=0, green_mode="bright") -> bytes:
    payload = remove_green_annotations(
        image_path,
        inpaint=(region is not None or angle != 0),
        remove_dark_green=green_mode == "all",
    )
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if angle:
        height, width = image.shape[:2]
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
        image = cv2.warpAffine(image, matrix, (width, height), borderValue=(255, 255, 255))
    if region is not None:
        x, y, width, height = region
        image = image[y:y + height, x:x + width]
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Could not prepare image: {image_path}")
    return encoded.tobytes()


def split_candidate(mask: np.ndarray):
    width = mask.shape[1]
    if width < 24 or width / max(mask.shape[0], 1) < 0.75:
        return None
    projection = (mask > 0).sum(axis=0).astype(np.float32)
    smooth = cv2.GaussianBlur(projection.reshape(1, -1), (0, 0), 2).ravel()
    left, right = int(width * 0.35), int(width * 0.65)
    if right <= left:
        return None
    split = left + int(np.argmin(smooth[left:right]))
    left_peak = float(smooth[:split].max(initial=0))
    right_peak = float(smooth[split:].max(initial=0))
    smaller_peak = min(left_peak, right_peak)
    if smaller_peak < 1:
        return None
    quality = float(smooth[split]) / smaller_peak
    if quality > 0.45:
        return None
    return split, quality


def labeled_crops(image_path: Path, labels: str, region=None, angle=0, green_mode="bright", inference_crops=False) -> list[tuple[np.ndarray, int]]:
    if inference_crops:
        if region is not None or angle != 0:
            raise ValueError("Inference crops cannot be combined with a region or rotation.")
        _, _, segmented, _ = segment_digits(image_path.read_bytes())
        normalized = [crop for crop, _ in segmented]
        if len(normalized) != len(labels):
            raise ValueError(f"Inference found {len(normalized)} digits, but the answer has {len(labels)}.")
        return [(np.asarray(crop, dtype=np.float32), int(label)) for crop, label in zip(normalized, labels)]

    payload = line_image(image_path, region, angle, green_mode)
    gray, boxes, segmented, _ = segment_digits(payload)
    normalized = [crop for crop, _ in segmented]

    if len(normalized) != len(labels):
        if region is None:
            candidates = []
            heights = [box[3] for box in boxes]
            typical_height = float(np.median(heights)) if heights else 0
            for (x, y, width, height), crop in zip(boxes, normalized):
                if x < 40 or y <= 1 or height < typical_height * 0.55:
                    continue
                if x + width > gray.shape[1] - 1:
                    continue
                if width / max(height, 1) > 1.35:
                    midpoint = crop.shape[1] // 2
                    candidates.extend((
                        cv2.resize(crop[:, :midpoint], (28, 28)),
                        cv2.resize(crop[:, midpoint:], (28, 28)),
                    ))
                else:
                    candidates.append(crop)
            normalized = candidates
            if len(normalized) != len(labels):
                raise ValueError(
                    f"Found {len(normalized)} digit crops but the supplied answer has {len(labels)} digits. "
                    "The annotated screenshot may need cleaner crops before calibration."
                )
            return [(np.asarray(crop, dtype=np.float32), int(label))
                    for crop, label in zip(normalized, labels)]

        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        keep = list(range(len(boxes)))
        if region is None and len(boxes) > len(labels):
            typical_height = float(np.median([box[3] for box in boxes]))
            keep = [index for index, (x, y, width, height) in enumerate(boxes)
                    if x >= 40 and y > 1 and height >= typical_height * 0.55
                    and x + width < gray.shape[1] - 1]
        parts = [mask[y:y + height, x:x + width].copy() for index, (x, y, width, height)
                 in enumerate(boxes) if index in keep]
        while len(parts) < len(labels):
            ranked = []
            for index, part in enumerate(parts):
                split = split_candidate(part)
                if split is not None:
                    position, quality = split
                    ranked.append((quality, index, position))
            if ranked:
                _, index, position = min(ranked)
            else:
                wide = [(part.shape[1] / max(part.shape[0], 1), index)
                        for index, part in enumerate(parts)]
                ratio, index = max(wide, default=(0, -1))
                if ratio < 1.3:
                    break
                position = parts[index].shape[1] // 2
            part = parts.pop(index)
            parts[index:index] = [part[:, :position], part[:, position:]]
        normalized = [prepare_digit(part) for part in parts]

    if len(normalized) != len(labels):
        raise ValueError(
            f"Found {len(normalized)} digit crops but the supplied answer has {len(labels)} digits. "
            "The annotated screenshot may need cleaner crops before calibration."
        )
    return [(np.asarray(crop, dtype=np.float32), int(label)) for crop, label in zip(normalized, labels)]


class AugmentedDigits(Dataset):
    def __init__(self, examples):
        self.examples = examples
        self.transform = transforms.RandomAffine(degrees=8, translate=(0.08, 0.08), scale=(0.92, 1.08))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        image, label = self.examples[index]
        tensor = torch.from_numpy(image.copy()).unsqueeze(0)
        return self.transform(tensor), label


def main():
    parser = argparse.ArgumentParser(
        description="Create a private, local CNN calibration from labeled annotated screenshots."
    )
    parser.add_argument("--base-checkpoint", type=Path,
                        default=Path("results/tuning/reproducible/best_cnn.pt"))
    parser.add_argument("--image", type=Path, action="append", required=True,
                        help="supply twice, in the same order as --digits")
    def parse_region(value):
        if value.lower() == "none":
            return None
        return tuple(map(int, value.split(",")))

    parser.add_argument("--region", action="append", type=parse_region,
                        help="optional x,y,width,height crop for each image")
    parser.add_argument("--angle", action="append", type=float,
                        help="optional rotation in degrees for each image")
    parser.add_argument("--green-mode", action="append", choices=("bright", "all"),
                        help="use all for screenshots with green boxes, bright for photos with green ink")
    parser.add_argument("--digits", action="append",
                        help="correct digits for each image, excluding a leading plus sign; omit to enter them privately")
    parser.add_argument("--output", type=Path, default=Path("data/private_digit_model.pt"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--inference-crops", action="store_true",
                        help="calibrate from the exact crops the reader currently sends to the CNN")
    args = parser.parse_args()
    if args.digits is None:
        args.digits = [getpass.getpass(f"Digits for image {index + 1} (input hidden): ")
                       for index in range(len(args.image))]
    regions = args.region or [None] * len(args.image)
    angles = args.angle or [0.0] * len(args.image)
    green_modes = args.green_mode or ["bright"] * len(args.image)
    if (len(args.image) != len(args.digits) or len(regions) != len(args.image)
            or len(angles) != len(args.image) or len(green_modes) != len(args.image) or args.epochs < 1):
        parser.error("provide one digit label per image and a positive epoch count")
    if any(region is not None and len(region) != 4 for region in regions):
        parser.error("each region must be x,y,width,height")
    if any(not digits.isdigit() for digits in args.digits):
        parser.error("labels must contain only digits 0–9")

    examples = []
    for image_path, labels, region, angle, green_mode in zip(args.image, args.digits, regions, angles, green_modes):
        examples.extend(labeled_crops(image_path, labels, region, angle, green_mode, args.inference_crops))
    print(f"Prepared {len(examples)} labeled digit crops; source images will not be saved.")

    model, _, checkpoint = load_digit_model(args.base_checkpoint)
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=0.001, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(AugmentedDigits(examples), batch_size=min(32, len(examples)), shuffle=True)
    exact_images = torch.from_numpy(np.stack([image for image, _ in examples])[:, None])
    exact_labels = torch.tensor([label for _, label in examples])
    best_state = None
    best_correct = -1
    stable = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        for images, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            predictions = model(exact_images).argmax(1)
            correct = int((predictions == exact_labels).sum())
        if correct > best_correct:
            best_correct = correct
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        stable = stable + 1 if correct == len(examples) else 0
        if epoch % 20 == 0 or stable >= 5:
            print(f"epoch {epoch}: {correct}/{len(examples)} supplied crops classified correctly", flush=True)
        if stable >= 5:
            break

    model.load_state_dict(best_state)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "width": int(checkpoint["width"]),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "calibration_samples": len(examples),
        "calibration_fit_accuracy": best_correct / len(examples),
        "private_local_calibration": True,
    }, args.output)
    print(f"Best fit: {best_correct}/{len(examples)} supplied crops")
    print(f"Saved private calibrated weights to {args.output}; raw images and labels were not saved.")
    print("This small calibration may overfit these examples and is not a measure of general accuracy.")


if __name__ == "__main__":
    main()
