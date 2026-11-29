from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from digit_recognition.models.torch_models import CNN


def load_digit_model(checkpoint_path: Path):
    device = torch.device("cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = CNN(width=int(checkpoint["width"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, device, checkpoint


def prepare_digit(crop: np.ndarray) -> np.ndarray:
    height, width = crop.shape
    scale = 20.0 / max(height, width)
    resized = cv2.resize(crop, (max(1, round(width * scale)), max(1, round(height * scale))))
    canvas = np.zeros((28, 28), dtype=np.uint8)
    y = (28 - resized.shape[0]) // 2
    x = (28 - resized.shape[1]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    moments = cv2.moments(canvas)
    if moments["m00"]:
        center_x = moments["m10"] / moments["m00"]
        center_y = moments["m01"] / moments["m00"]
        shift = np.float32([[1, 0, 13.5 - center_x], [0, 1, 13.5 - center_y]])
        canvas = cv2.warpAffine(canvas, shift, (28, 28), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return canvas.astype(np.float32) / 255.0


def split_touching(box, crop, typical_width):
    x, y, width, height = box
    if width < typical_width * 1.4 or width / max(height, 1) < 0.85:
        return [(box, crop)]
    projection = (crop > 0).sum(axis=0).astype(np.float32)
    smooth = cv2.GaussianBlur(projection.reshape(1, -1), (0, 0), 2).ravel()
    left, right = int(width * 0.35), int(width * 0.65)
    split = left + int(np.argmin(smooth[left:right]))
    left_peak = smooth[:split].max(initial=0)
    right_peak = smooth[split:].max(initial=0)
    if min(left_peak, right_peak) < 1 or smooth[split] > 0.38 * min(left_peak, right_peak):
        return [(box, crop)]
    if min(split, width - split) < typical_width * 0.3:
        return [(box, crop)]
    return [
        ((x, y, split, height), crop[:, :split]),
        ((x + split, y, width - split, height), crop[:, split:]),
    ]


def normalize_paper(gray: np.ndarray) -> np.ndarray:
    sigma = max(8.0, min(gray.shape) / 18)
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    background = np.maximum(background, 32)
    return cv2.divide(gray, background, scale=255)


def segment_digits(image_bytes: bytes):
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    color = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if color is None:
        raise ValueError("The uploaded file could not be read as an image.")
    if max(color.shape[:2]) > 1600:
        ratio = 1600 / max(color.shape[:2])
        color = cv2.resize(color, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
    green_overlay = cv2.inRange(hsv, np.array([35, 70, 135]), np.array([90, 255, 255]))
    green_overlay = cv2.dilate(green_overlay, np.ones((3, 3), np.uint8), iterations=2)
    if cv2.countNonZero(green_overlay):
        color = cv2.inpaint(color, green_overlay, 3, cv2.INPAINT_TELEA)
    source_gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    gray = normalize_paper(source_gray)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    line_width = max(60, int(gray.shape[1] * 0.35))
    horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, (line_width, 1))
    long_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, horizontal)
    if cv2.countNonZero(long_lines):
        long_lines = cv2.dilate(long_lines, np.ones((3, 3), np.uint8), iterations=2)
        mask[long_lines > 0] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(20, gray.shape[0] * gray.shape[1] * 0.00008)
    boxes = []
    crops = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        is_long_rule = width > gray.shape[1] * 0.18 and width / max(height, 1) > 5
        touches_frame = x <= 1 or y <= 1 or x + width >= gray.shape[1] - 1 or y + height >= gray.shape[0] - 1
        if is_long_rule:
            continue
        if touches_frame:
            continue
        if cv2.contourArea(contour) >= min_area and height >= 5 and width >= 2:
            boxes.append((x, y, width, height))
            crops.append(mask[y:y + height, x:x + width])
    if boxes:
        typical_height = float(np.median([box[3] for box in boxes]))
        retained = [
            (box, crop) for box, crop in zip(boxes, crops)
            if box[3] >= max(5, typical_height * 0.55)
        ]
        boxes = [box for box, _ in retained]
        crops = [crop for _, crop in retained]
    if boxes:
        typical_width = float(np.median([box[2] for box in boxes]))
        split = [part for box, crop in zip(boxes, crops)
                 for part in split_touching(box, crop, typical_width)]
        boxes = [box for box, _ in split]
        crops = [crop for _, crop in split]
    ordered = sorted(zip(boxes, crops), key=lambda item: item[0][0])
    boxes = [box for box, _ in ordered]
    crops = [crop for _, crop in ordered]
    if not boxes:
        raise ValueError("No digits were found. Use dark, separated digits on a plain light background.")
    has_plus = False
    if boxes:
        first = crops[0]
        middle_row = first[first.shape[0] // 2, :].mean() / 255
        middle_col = first[:, first.shape[1] // 2].mean() / 255
        aspect = first.shape[1] / first.shape[0]
        is_cross = 0.45 <= aspect <= 1.55 and middle_row > 0.45 and middle_col > 0.45
        if is_cross:
            has_plus = True
            boxes.pop(0)
            crops.pop(0)
    if not boxes:
        raise ValueError("No digits were found. Use dark, separated digits on a plain light background.")
    digits = [(prepare_digit(crop), box) for box, crop in zip(boxes, crops)]
    return gray, boxes, digits, has_plus


def predict_image(image_bytes: bytes, model, device):
    gray, boxes, digits, has_plus = segment_digits(image_bytes)
    if not digits:
        raise ValueError("No digits were found. Use dark, separated digits on a plain light background.")
    batch = torch.from_numpy(np.stack([digit for digit, _ in digits])[:, None]).to(device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(batch), dim=1)
    scores, labels = probabilities.max(dim=1)
    alternative_scores, alternative_labels = probabilities.topk(3, dim=1)
    choices = [
        list(zip(row_labels, row_scores))
        for row_labels, row_scores in zip(alternative_labels.cpu().tolist(), alternative_scores.cpu().tolist())
    ]
    return gray, boxes, labels.cpu().tolist(), scores.cpu().tolist(), has_plus, choices


def annotated_preview(gray: np.ndarray, boxes, labels):
    preview = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    for (x, y, width, height), digit in zip(boxes, labels):
        cv2.rectangle(preview, (x, y), (x + width, y + height), (40, 170, 80), 2)
        cv2.putText(preview, str(digit), (x, max(y - 6, 16)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (20, 90, 30), 2, cv2.LINE_AA)
    return Image.fromarray(preview)
