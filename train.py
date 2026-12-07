import cv2
import numpy as np

import config
from src.face_engine import get_embedding
from src.knn_model import predict_face, train_knn

# 1. Load the dataset and convert every face image into an embedding.
people = sorted(d.name for d in config.DATASET_DIR.iterdir()
                if d.is_dir() and any(d.glob("*.jpg")))
if not people:
    raise RuntimeError("The dataset is empty. Run register.py first.")

embeddings, labels = [], []
for label_id, name in enumerate(people):
    for image_path in sorted((config.DATASET_DIR / name).glob("*.jpg")):
        face_image = cv2.imread(str(image_path))
        if face_image is None:
            continue
        if face_image.shape[:2] != (112, 112):
            face_image = cv2.resize(face_image, (112, 112))
        embeddings.append(get_embedding(face_image))
        labels.append(label_id)

X = np.vstack(embeddings).astype(np.float32)
y = np.array(labels, dtype=np.int32)
print("People:", people)
print("Training samples:", len(X), "| Embedding size:", X.shape[1])

# 2. Check accuracy on held-back images (20% of each person's images).
rng = np.random.default_rng(42)
train_idx, test_idx = [], []
for label_id in range(len(people)):
    idx = rng.permutation(np.where(y == label_id)[0])
    n_test = max(1, len(idx) // 5) if len(idx) >= 5 else 0
    test_idx.extend(idx[:n_test])
    train_idx.extend(idx[n_test:])

if test_idx:
    check_model = train_knn(X[train_idx], y[train_idx])
    correct = 0
    for i in test_idx:
        predicted, _ = predict_face(check_model, X[i], people)
        correct += predicted == people[y[i]]
    print(f"Hold-out accuracy: {correct}/{len(test_idx)} = {correct / len(test_idx) * 100:.1f}%")
    print("(Images were captured seconds apart, so the live attendance session is the real check.)")

# 3. Train the final model on all images and save it.
config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
knn_model = train_knn(X, y)
knn_model.save(config.KNN_MODEL_PATH, people)
print("\nModel trained and saved to", config.KNN_MODEL_PATH)
print("Next step: python attendance.py")
