import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class ImageDataset(Dataset):
    def __init__(self, image_paths, labels, class_names, image_size):
        self.image_paths = image_paths
        self.labels = labels
        self.class_to_index = {name: i for i, name in enumerate(class_names)}
        self.image_size = image_size

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        with Image.open(self.image_paths[index]) as image:
            image = image.convert("RGB")
            image = image.resize(
                (self.image_size, self.image_size), Image.Resampling.BILINEAR
            )
            image = np.array(image, dtype=np.float32) / 255.0

        # Convert HWC image arrays to CHW tensors.
        image = torch.from_numpy(image).permute(2, 0, 1)
        label = self.class_to_index[self.labels[index]]
        return image, label
