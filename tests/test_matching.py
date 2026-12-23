import cv2
import numpy as np

import matching


def textured(seed, size=400):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.integers(0, 256, (size, size, 3), dtype=np.uint8), (0, 0), 2)
    for _ in range(40):  # shapes give ORB real corners
        p1, p2 = (int(v) for v in rng.integers(0, size, 2)), (int(v) for v in rng.integers(0, size, 2))
        cv2.rectangle(img, tuple(p1), tuple(p2), tuple(int(c) for c in rng.integers(0, 256, 3)), 3)
    return img


def reencode(img, quality=70):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return buf.tobytes()


def test_decode_bgr_roundtrip_and_garbage():
    assert matching.decode_bgr(reencode(textured(1))).shape[2] == 3
    assert matching.decode_bgr(b"garbage") is None


def test_resaved_copy_matches_with_no_changes():
    original = textured(1)
    resaved = matching.decode_bgr(reencode(original))
    assessment = matching.assess_changes(original, resaved)
    assert assessment["matched"]
    assert matching.is_resaved_copy(assessment)


def test_edited_copy_is_not_a_resaved_copy():
    original = textured(1)
    edited = original.copy()
    cv2.rectangle(edited, (100, 100), (260, 260), (0, 255, 0), -1)
    assessment = matching.assess_changes(original, matching.decode_bgr(reencode(edited)))
    assert assessment["matched"]
    assert not matching.is_resaved_copy(assessment)


def test_unchanged_crop_is_a_cropped_copy_not_a_resaved_one():
    original = textured(1)
    crop = matching.decode_bgr(reencode(original[:, :240]))
    assessment = matching.assess_changes(original, crop)
    assert assessment["matched"]
    assert matching.is_cropped_copy(assessment)
    assert not matching.is_resaved_copy(assessment)


def test_whole_and_edited_copies_are_not_cropped_copies():
    original = textured(1)
    whole = matching.assess_changes(original, matching.decode_bgr(reencode(original)))
    assert not matching.is_cropped_copy(whole)
    edited = original.copy()
    cv2.rectangle(edited, (100, 100), (260, 260), (0, 255, 0), -1)
    assert not matching.is_cropped_copy(
        matching.assess_changes(original, matching.decode_bgr(reencode(edited)))
    )


def test_unrelated_images_do_not_match():
    assert not matching.assess_changes(textured(1), textured(2))["matched"]


def test_undecodable_input_is_reported():
    assert matching.assess_changes(None, textured(1)) == {"matched": False, "reason": "undecodable"}
