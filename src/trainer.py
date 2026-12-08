"""Turns the face dataset into a KNN model.

Each student's embeddings are cached in dataset/<id>/embeddings.npz, so retraining
after adding one student only processes that student's images.
"""
import cv2
import numpy as np

import config
from src import db
from src.face_engine import get_embedding
from src.knn_model import predict_face, train_knn


def _student_embeddings(student_id):
    folder = config.DATASET_DIR / student_id
    images = sorted(folder.glob("*.jpg"))
    cache = folder / "embeddings.npz"
    if cache.exists():
        data = np.load(cache)
        if int(data["count"]) == len(images):
            return data["embeddings"]
    vectors = []
    for path in images:
        face = cv2.imread(str(path))
        if face is None:
            continue
        if face.shape[:2] != (112, 112):
            face = cv2.resize(face, (112, 112))
        vectors.append(get_embedding(face))
    embeddings = np.vstack(vectors).astype(np.float32) if vectors else np.zeros((0, 128), np.float32)
    np.savez(cache, embeddings=embeddings, count=len(images))
    return embeddings


def train_model(log=print):
    """Train on every registered student with images. Returns a summary dict."""
    students = [s for s in db.list_students()
                if (config.DATASET_DIR / s["student_id"]).is_dir()]
    people, blocks, labels = [], [], []
    for student in students:
        emb = _student_embeddings(student["student_id"])
        if len(emb) == 0:
            log(f"Skipping {student['student_id']}: no usable images")
            continue
        label_id = len(people)
        people.append(student["student_id"])
        blocks.append(emb)
        labels.extend([label_id] * len(emb))
        log(f"{student['student_id']} ({student['name']}): {len(emb)} images")

    if not people:
        if config.KNN_MODEL_PATH.exists():
            config.KNN_MODEL_PATH.unlink()
        return {"people": 0, "samples": 0, "holdout_accuracy": None}

    X = np.vstack(blocks).astype(np.float32)
    y = np.array(labels, dtype=np.int32)

    # Hold-out check: 20% of each student's images. Images are captured seconds
    # apart, so this is optimistic - the live session is the real test.
    rng = np.random.default_rng(42)
    train_idx, test_idx = [], []
    for label_id in range(len(people)):
        idx = rng.permutation(np.where(y == label_id)[0])
        n_test = len(idx) // 5 if len(idx) >= 5 else 0
        test_idx.extend(idx[:n_test])
        train_idx.extend(idx[n_test:])
    accuracy = None
    if test_idx and len(people) > 1:
        check = train_knn(X[train_idx], y[train_idx])
        correct = sum(predict_face(check, X[i], people, 0.0)[0] == people[y[i]] for i in test_idx)
        accuracy = round(correct / len(test_idx) * 100, 1)
        log(f"Hold-out accuracy: {accuracy}%")

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    train_knn(X, y).save(config.KNN_MODEL_PATH, people)
    log(f"Model saved: {len(people)} students, {len(X)} samples")
    return {"people": len(people), "samples": int(len(X)), "holdout_accuracy": accuracy}
