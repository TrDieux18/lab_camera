"""
feature_extractor.py — Trích xuất vector đặc trưng (Feature Vector) chuẩn hóa
cho mô hình Machine Learning nhận diện cử chỉ và biểu cảm.
"""
import numpy as np


def dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def extract_features(face, hands, body, tongue=0.0, gesture=0.0):
    """
    Trích xuất vector 33 đặc trưng chuẩn hóa từ các đối tượng Face, Hand, Body.
    Vector này độc lập với độ phân giải và khoảng cách tới camera.
    """
    fw = face.w if face is not None else 200.0

    # 1. Nhóm đặc trưng khuôn mặt (Face Blendshapes & Orientation)
    if face is not None:
        jaw = face.b("jawOpen")
        sneer = (face.b("noseSneerLeft") + face.b("noseSneerRight")) / 2.0
        brow_down = (face.b("browDownLeft") + face.b("browDownRight")) / 2.0
        frown = (face.b("mouthFrownLeft") + face.b("mouthFrownRight")) / 2.0
        lip_up = (face.b("mouthUpperUpLeft") + face.b("mouthUpperUpRight")) / 2.0
        squint = (face.b("eyeSquintLeft") + face.b("eyeSquintRight")) / 2.0
        blink = (face.b("eyeBlinkLeft") + face.b("eyeBlinkRight")) / 2.0
        turn = face.turn_signed
        face_seen = 1.0
    else:
        jaw = sneer = brow_down = frown = lip_up = squint = blink = turn = 0.0
        face_seen = 0.0

    # 2. Nhóm đặc trưng bàn tay (Hand Gestures & Interactions)
    num_hands = len(hands)
    h0_seen = 1.0 if num_hands >= 1 else 0.0
    h0_open = 1.0 if (h0_seen and hands[0].open) else 0.0
    h0_horiz = 1.0 if (h0_seen and hands[0].horizontal) else 0.0
    h0_vert = 1.0 if (h0_seen and hands[0].vertical) else 0.0

    h0_dist_mouth = min(dist(hands[0].palm, face.mouth) / fw, 3.0) if (h0_seen and face) else 3.0
    h0_dist_nose = min(dist(hands[0].palm, face.nose) / fw, 3.0) if (h0_seen and face) else 3.0
    h0_thumb_index = min(dist(hands[0].thumb, hands[0].index) / fw, 3.0) if (h0_seen and face) else 3.0
    h0_thumb_nose = min(dist(hands[0].thumb, face.nose) / fw, 3.0) if (h0_seen and face) else 3.0
    h0_index_mouth = min(dist(hands[0].index, face.mouth) / fw, 3.0) if (h0_seen and face) else 3.0
    h0_on_head = 1.0 if (h0_seen and face and hands[0].palm[1] < face.eye_y) else 0.0

    h1_seen = 1.0 if num_hands >= 2 else 0.0
    h1_open = 1.0 if (h1_seen and hands[1].open) else 0.0
    h1_horiz = 1.0 if (h1_seen and hands[1].horizontal) else 0.0
    h1_vert = 1.0 if (h1_seen and hands[1].vertical) else 0.0
    h1_dist_mouth = min(dist(hands[1].palm, face.mouth) / fw, 3.0) if (h1_seen and face) else 3.0
    h1_on_head = 1.0 if (h1_seen and face and hands[1].palm[1] < face.eye_y) else 0.0

    if num_hands >= 2 and face:
        hands_index_dist = min(dist(hands[0].index, hands[1].index) / fw, 3.0)
        hands_thumb_dist = min(dist(hands[0].thumb, hands[1].thumb) / fw, 3.0)
        # Check timeout T-shape
        timeout_shape = 1.0 if ((hands[0].horizontal and hands[1].vertical) or
                                (hands[1].horizontal and hands[0].vertical)) else 0.0
        # Check heart shape
        heart_shape = 1.0 if (hands_index_dist < 0.35 and hands_thumb_dist < 0.35) else 0.0
    else:
        hands_index_dist = hands_thumb_dist = 3.0
        timeout_shape = heart_shape = 0.0

    # 3. Nhóm đặc trưng cơ thể & chuyển động (Body & Dynamics)
    elbows_up = 1.0 if (body and body.elbows_up) else 0.0
    body_seen = 1.0 if (body and body.seen) else 0.0

    features = [
        jaw, sneer, brow_down, frown, lip_up, squint, blink, turn, face_seen,
        float(num_hands), h0_seen, h0_open, h0_horiz, h0_vert,
        h0_dist_mouth, h0_dist_nose, h0_thumb_index, h0_thumb_nose, h0_index_mouth, h0_on_head,
        h1_seen, h1_open, h1_horiz, h1_vert, h1_dist_mouth, h1_on_head,
        hands_index_dist, hands_thumb_dist, timeout_shape, heart_shape,
        elbows_up, body_seen, float(tongue), float(gesture)
    ]
    return np.array(features, dtype=np.float32)
