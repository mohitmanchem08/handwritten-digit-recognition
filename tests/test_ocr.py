import cv2
import numpy as np
import pytest
import torch

from digit_recognition.ocr import predict_image, segment_digits, split_touching


def test_segment_digits_finds_separated_dark_marks():
    image = np.full((100, 180), 255, dtype=np.uint8)
    cv2.putText(image, "12", (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 0, 5)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    _, boxes, digits, has_plus = segment_digits(encoded.tobytes())
    assert len(boxes) == len(digits) == 2
    assert not has_plus
    assert boxes[0][0] < boxes[1][0]
    assert digits[0][0].shape == (28, 28)


def test_segment_digits_rejects_blank_images():
    image = np.full((64, 64), 255, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    with pytest.raises(ValueError, match="No digits"):
        segment_digits(encoded.tobytes())


def test_long_underline_is_removed_and_leading_plus_is_preserved():
    image = np.full((120, 520), 255, dtype=np.uint8)
    cv2.putText(image, "+314159265358", (8, 82), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 4)
    cv2.line(image, (12, 99), (505, 99), 0, 4)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    _, boxes, digits, has_plus = segment_digits(encoded.tobytes())
    assert has_plus
    assert len(boxes) == len(digits) == 12
    assert all(width / height < 5 for _, _, width, height in boxes)


def test_previous_green_detection_overlay_is_removed_before_segmenting():
    image = np.full((120, 200, 3), 255, dtype=np.uint8)
    cv2.putText(image, "12", (20, 88), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 5)
    cv2.rectangle(image, (14, 35), (80, 100), (40, 170, 80), 2)
    ok, encoded = cv2.imencode(".png", image)
    assert ok

    _, boxes, digits, has_plus = segment_digits(encoded.tobytes())

    assert len(boxes) == len(digits) == 2
    assert not has_plus


def test_yellow_paper_with_uneven_light_is_normalized():
    image = np.zeros((130, 240, 3), dtype=np.uint8)
    for x in range(image.shape[1]):
        light = 0.65 + 0.35 * x / image.shape[1]
        image[:, x] = (int(35 * light), int(205 * light), int(245 * light))
    cv2.putText(image, "42", (25, 95), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (15, 15, 15), 6)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok

    _, boxes, digits, has_plus = segment_digits(encoded.tobytes())

    assert len(boxes) == len(digits) == 2
    assert not has_plus


def test_dark_green_ink_on_yellow_paper_is_not_removed_as_an_overlay():
    image = np.full((130, 240, 3), (0, 220, 255), dtype=np.uint8)
    cv2.putText(image, "+12", (12, 94), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (20, 90, 30), 6)
    ok, encoded = cv2.imencode(".png", image)
    assert ok

    _, boxes, digits, has_plus = segment_digits(encoded.tobytes())

    assert len(boxes) == len(digits) == 2
    assert has_plus


def test_wide_connected_component_splits_at_a_clear_vertical_valley():
    crop = np.zeros((40, 60), dtype=np.uint8)
    crop[5:35, 4:23] = 255
    crop[5:35, 38:57] = 255
    crop[19:22, 22:39] = 255

    parts = split_touching((10, 20, 60, 40), crop, typical_width=25)

    assert len(parts) == 2
    assert parts[0][0][2] + parts[1][0][2] == 60


def test_prediction_alternatives_pair_digit_labels_with_probabilities():
    image = np.full((100, 180), 255, dtype=np.uint8)
    cv2.putText(image, "12", (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 0, 5)
    ok, encoded = cv2.imencode(".png", image)
    assert ok

    def fixed_model(batch):
        logits = torch.zeros((len(batch), 10))
        logits[:, 7] = 3
        logits[:, 2] = 2
        return logits

    _, _, labels, _, _, choices = predict_image(encoded.tobytes(), fixed_model, torch.device("cpu"))
    assert labels == [7, 7]
    assert all(choice[0][0] == 7 for choice in choices)
    assert all(choice[0][1] > choice[1][1] for choice in choices)
