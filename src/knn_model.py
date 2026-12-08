from collections import Counter

import numpy as np

import config


class KNNFaceModel:
    # K-Nearest Neighbours face classifier (NumPy, so it works on every OpenCV build).

    def __init__(self, k=config.K_NEIGHBOURS):
        self.k = k

    def train(self, features, label_ids):
        self.features = np.asarray(features, dtype=np.float32)
        self.label_ids = np.asarray(label_ids, dtype=np.int32)
        self.k = min(self.k, len(self.features))
        return self

    def predict(self, embedding):
        # Embeddings have length 1, so cosine similarity is a simple dot product.
        similarities = self.features @ embedding
        nearest = np.argsort(similarities)[::-1][:self.k]
        votes = Counter(self.label_ids[nearest].tolist())
        label_id = votes.most_common(1)[0][0]
        confidence = float(similarities[nearest][self.label_ids[nearest] == label_id].max())
        return label_id, confidence

    def save(self, path, people):
        np.savez(path, features=self.features, label_ids=self.label_ids, k=self.k,
                 people=np.array(people))

    @classmethod
    def load(cls, path):
        data = np.load(path)
        model = cls(int(data["k"]))
        model.features, model.label_ids = data["features"], data["label_ids"]
        model.people = [str(name) for name in data["people"]]
        return model


def train_knn(features, label_ids):
    return KNNFaceModel(config.K_NEIGHBOURS).train(features, label_ids)


def predict_face(model, embedding, names, threshold=config.CONFIDENCE_THRESHOLD):
    label_id, confidence = model.predict(embedding)
    name = names[label_id] if confidence >= threshold else "Unknown"
    return name, confidence
