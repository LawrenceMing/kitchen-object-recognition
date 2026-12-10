import numpy as np
from sklearn.cluster import KMeans


def build_vocabulary(train_descriptors, vocabulary_size, seed, n_init=3, max_iter=100):
    # Learn the vocabulary using training descriptors only.
    descriptors = np.vstack([d for d in train_descriptors if len(d) > 0])
    vocabulary = KMeans(
        n_clusters=vocabulary_size,
        random_state=seed,
        n_init=n_init,
        max_iter=max_iter,
    )
    vocabulary.fit(descriptors)
    return vocabulary


def encode_images(descriptors, vocabulary, normalisation="l1"):
    # Assign each descriptor to a visual word and count the assignments.
    features = []

    for image_descriptors in descriptors:
        histogram = np.zeros(vocabulary.n_clusters, dtype=np.float32)

        if len(image_descriptors) > 0:
            words = vocabulary.predict(image_descriptors)
            histogram = np.bincount(
                words, minlength=vocabulary.n_clusters
            ).astype(np.float32)
            if normalisation == "l2":
                histogram = histogram / np.linalg.norm(histogram)
            else:
                histogram = histogram / histogram.sum()
                if normalisation == "sqrt_l1":
                    histogram = np.sqrt(histogram)

        features.append(histogram)

    return np.array(features)
