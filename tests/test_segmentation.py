import cv2
import numpy as np

from src.pill_pipeline import preprocess_and_crop


def test_blank_image_has_explicit_no_pill_reason():
    image = np.full((400, 600, 3), 255, dtype=np.uint8)
    result = preprocess_and_crop(image)
    assert result.success is False
    assert result.segmentation_status == "no_pill_detected"
    assert "no_pill_detected" in result.segmentation_reason_codes
    assert result.selected_area_ratio == 0.0


def test_tiny_pill_has_explicit_too_small_reason():
    image = np.full((400, 600, 3), 255, dtype=np.uint8)
    cv2.circle(image, (300, 200), 12, (30, 30, 30), thickness=-1)
    result = preprocess_and_crop(image)
    assert result.success is False
    assert result.segmentation_status == "pill_too_small"
    assert "pill_too_small" in result.segmentation_reason_codes


def test_distinct_pills_are_rejected_as_multiple():
    image = np.full((400, 600, 3), 255, dtype=np.uint8)
    cv2.circle(image, (160, 200), 65, (35, 35, 180), thickness=-1)
    cv2.ellipse(
        image,
        (430, 200),
        (95, 35),
        0,
        0,
        360,
        (30, 30, 30),
        thickness=-1,
    )
    result = preprocess_and_crop(image)
    assert result.success is False
    assert result.segmentation_status == "multiple_pills_detected"
    assert "multiple_pills_detected" in result.segmentation_reason_codes
