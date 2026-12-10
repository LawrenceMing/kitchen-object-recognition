import cv2
import numpy as np


def extract_sift(image_paths, config):
    sift = cv2.SIFT_create(
        nfeatures=config["nfeatures"],
        contrastThreshold=config["contrastThreshold"],
        edgeThreshold=config["edgeThreshold"],
        nOctaveLayers=config["nOctaveLayers"],
        sigma=config["sigma"],
    )
    all_descriptors = []

    for path in image_paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        _, descriptors = sift.detectAndCompute(image, None)

        # Images without keypoints will have an empty descriptor array.
        if descriptors is None:
            descriptors = np.empty((0, 128), dtype=np.float32)

        all_descriptors.append(descriptors)

    return all_descriptors
