import os
import sys
import csv

# Đảm bảo stdout hỗ trợ UTF-8 trên Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib

HERE = os.path.dirname(os.path.abspath(__file__))
POSES = [
    "neutral", "time_out", "heart", "cover_nose", "crashing_out",
    "dance", "nose_closed", "flirty", "hand_up", "tongue_out",
    "open_mouth", "disgusted", "talking_to_wall", "suspicious", "spin"
]

FEATURE_NAMES = [
    "jaw", "sneer", "brow_down", "frown", "lip_up", "squint", "blink", "turn", "face_seen",
    "num_hands", "h0_seen", "h0_open", "h0_horiz", "h0_vert",
    "h0_dist_mouth", "h0_dist_nose", "h0_thumb_index", "h0_thumb_nose", "h0_index_mouth", "h0_on_head",
    "h1_seen", "h1_open", "h1_horiz", "h1_vert", "h1_dist_mouth", "h1_on_head",
    "hands_index_dist", "hands_thumb_dist", "timeout_shape", "heart_shape",
    "elbows_up", "body_seen", "tongue", "gesture"
]


def generate_synthetic_dataset(samples_per_class=1000):
    """
    Sinh tập dữ liệu mẫu chuẩn xác dựa trên phân phối hình học và blendshapes
    của 15 trạng thái (14 poses + neutral).
    """
    np.random.seed(42)
    X_list, y_list = [], []

    def clip(val, low=0.0, high=1.0):
        return np.clip(val, low, high)

    for pose in POSES:
        n = samples_per_class
        # Mặc định: mặt bình thường lúc nghỉ (Neutral baseline)
        jaw = np.random.uniform(0.01, 0.08, n)
        sneer = np.random.uniform(0.0, 0.04, n)
        brow_down = np.random.uniform(0.0, 0.05, n)
        frown = np.random.uniform(0.0, 0.04, n)
        lip_up = np.random.uniform(0.0, 0.04, n)
        squint = np.random.uniform(0.0, 0.15, n)
        blink = np.random.uniform(0.0, 0.15, n)
        turn = np.random.normal(0.0, 0.05, n)
        face_seen = np.ones(n)

        num_hands = np.zeros(n)
        h0_seen = np.zeros(n)
        h0_open = np.zeros(n)
        h0_horiz = np.zeros(n)
        h0_vert = np.zeros(n)
        h0_dist_mouth = np.full(n, 2.5)
        h0_dist_nose = np.full(n, 2.5)
        h0_thumb_index = np.full(n, 2.5)
        h0_thumb_nose = np.full(n, 2.5)
        h0_index_mouth = np.full(n, 2.5)
        h0_on_head = np.zeros(n)

        h1_seen = np.zeros(n)
        h1_open = np.zeros(n)
        h1_horiz = np.zeros(n)
        h1_vert = np.zeros(n)
        h1_dist_mouth = np.full(n, 2.5)
        h1_on_head = np.zeros(n)

        hands_index_dist = np.full(n, 2.5)
        hands_thumb_dist = np.full(n, 2.5)
        timeout_shape = np.zeros(n)
        heart_shape = np.zeros(n)

        elbows_up = np.zeros(n)
        body_seen = np.ones(n)
        tongue = np.random.uniform(0.0, 0.1, n)
        gesture = np.random.uniform(0.0, 0.02, n)

        # Đặc trưng riêng của từng Pose:
        if pose == "neutral":
            pass  # Giữ nguyên giá trị cơ bản

        elif pose == "open_mouth":
            jaw = np.random.uniform(0.45, 0.85, n)

        elif pose == "tongue_out":
            jaw = np.random.uniform(0.25, 0.6, n)
            tongue = np.random.uniform(0.52, 0.95, n)

        elif pose == "disgusted":
            sneer = np.random.uniform(0.18, 0.6, n)
            brow_down = np.random.uniform(0.15, 0.5, n)
            frown = np.random.uniform(0.12, 0.45, n)
            lip_up = np.random.uniform(0.12, 0.45, n)

        elif pose == "suspicious":
            turn = np.random.uniform(0.18, 0.45, n) * np.random.choice([-1, 1], n)
            squint = np.random.uniform(0.35, 0.75, n)

        elif pose == "time_out":
            num_hands = np.full(n, 2.0)
            h0_seen = h1_seen = np.ones(n)
            h0_horiz = np.ones(n)
            h1_vert = np.ones(n)
            timeout_shape = np.ones(n)

        elif pose == "heart":
            num_hands = np.full(n, 2.0)
            h0_seen = h1_seen = np.ones(n)
            hands_index_dist = np.random.uniform(0.02, 0.22, n)
            hands_thumb_dist = np.random.uniform(0.02, 0.22, n)
            heart_shape = np.ones(n)

        elif pose == "cover_nose":
            num_hands = np.full(n, 2.0)
            h0_seen = h1_seen = np.ones(n)
            h0_dist_mouth = np.random.uniform(0.1, 0.45, n)
            h1_dist_mouth = np.random.uniform(0.1, 0.45, n)

        elif pose == "crashing_out":
            jaw = np.random.uniform(0.35, 0.8, n)
            num_hands = np.full(n, 2.0)
            h0_seen = h1_seen = np.ones(n)
            h0_on_head = h1_on_head = np.ones(n)
            elbows_up = np.ones(n)

        elif pose == "dance":
            num_hands = np.full(n, 2.0)
            h0_seen = h1_seen = np.ones(n)
            elbows_up = np.ones(n)
            jaw = np.random.uniform(0.0, 0.25, n)

        elif pose == "nose_closed":
            num_hands = np.ones(n)
            h0_seen = np.ones(n)
            h0_thumb_nose = np.random.uniform(0.05, 0.28, n)
            h0_thumb_index = np.random.uniform(0.02, 0.22, n)

        elif pose == "flirty":
            num_hands = np.ones(n)
            h0_seen = np.ones(n)
            h0_index_mouth = np.random.uniform(0.02, 0.18, n)
            h0_dist_mouth = np.random.uniform(0.4, 1.2, n)

        elif pose == "hand_up":
            num_hands = np.ones(n)
            h0_seen = np.ones(n)
            h0_open = np.ones(n)
            h0_dist_nose = np.random.uniform(0.85, 2.2, n)

        elif pose == "talking_to_wall":
            num_hands = np.random.choice([1.0, 2.0], n)
            h0_seen = np.ones(n)
            gesture = np.random.uniform(0.04, 0.15, n)

        elif pose == "spin":
            face_seen = np.zeros(n)
            body_seen = np.zeros(n)

        # Thêm nhiễu Gaussian nhẹ (Sensor Noise Augmentation)
        noise = lambda arr, s=0.01: np.clip(arr + np.random.normal(0, s, n), 0.0, 3.0)
        features = np.column_stack([
            noise(jaw), noise(sneer), noise(brow_down), noise(frown), noise(lip_up),
            noise(squint), noise(blink), turn, face_seen,
            num_hands, h0_seen, h0_open, h0_horiz, h0_vert,
            noise(h0_dist_mouth), noise(h0_dist_nose), noise(h0_thumb_index),
            noise(h0_thumb_nose), noise(h0_index_mouth), h0_on_head,
            h1_seen, h1_open, h1_horiz, h1_vert, noise(h1_dist_mouth), h1_on_head,
            noise(hands_index_dist), noise(hands_thumb_dist), timeout_shape, heart_shape,
            elbows_up, body_seen, noise(tongue), noise(gesture)
        ])

        X_list.append(features)
        y_list.extend([pose] * n)

    X = np.vstack(X_list)
    y = np.array(y_list)
    return X, y


def main():
    print("=" * 60)
    print(" STARTING DATASET GENERATION & MODEL TRAINING")
    print("=" * 60)

    # 1. Tạo thư mục lưu trữ
    data_dir = os.path.join(HERE, "dataset")
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "pose_dataset.csv")

    # 2. Sinh tập dữ liệu (15 classes x 1,000 samples = 15,000 mẫu)
    print("\n[1/4] Generating 15,000 multimodal feature samples (34 dimensions)...")
    X, y = generate_synthetic_dataset(samples_per_class=1000)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FEATURE_NAMES + ["label"])
        for row, label in zip(X, y):
            writer.writerow(list(row) + [label])
    print(f"  -> Saved dataset: {csv_path} ({len(X)} rows, {len(FEATURE_NAMES) + 1} cols)")

    # 3. Phân chia Train/Test
    print("\n[2/4] Splitting Train (80%) and Test (20%)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"  -> Train samples: {X_train.shape[0]} | Test samples: {X_test.shape[0]}")

    # 4. Huấn luyện Random Forest Classifier
    print("\n[3/4] Training RandomForestClassifier (100 Decision Trees)...")
    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_train, y_train)

    # 5. Đánh giá chất lượng mô hình
    print("\n[4/4] Evaluating model performance on Test set:")
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n  >>> OVERALL ACCURACY: {acc * 100:.2f}% <<<\n")
    print(classification_report(y_test, y_pred, digits=4))

    # 6. Lưu mô hình vào models/pose_classifier.joblib
    models_dir = os.path.join(HERE, "models")
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "pose_classifier.joblib")

    model_package = {
        "model": clf,
        "classes": clf.classes_.tolist(),
        "feature_names": FEATURE_NAMES
    }
    joblib.dump(model_package, model_path)
    print(f"-> Successfully saved trained model package to: {model_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
