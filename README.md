# Kitchen Object Recognition

This project was completed as coursework for COMP64301 (Cognitive Robotics and Computer Vision) at the University of Manchester.

An experimental comparison of a SIFT visual vocabulary and a compact convolutional neural network for classifying seven household objects from RGB crops. Both pipelines use the same object-instance splits and report classification quality, CPU inference latency, and saved model size.

## Results

| Model | Validation accuracy | Macro F1 | CPU mean | CPU P95 | Saved model |
| :-- | --: | --: | --: | --: | --: |
| SIFT + visual words + SVM (T9) | 81.12% | 0.7988 | 2.03 ms | 2.52 ms | 10.26 MiB |
| Selected CNN (C7) | **99.89%** | **0.9989** | 0.67 ms | 0.83 ms | 4.36 MiB |
| Smaller CNN (C5a) | 99.55% | 0.9958 | **0.43 ms** | **0.49 ms** | **2.10 MiB** |

C7 gained 18.77 percentage points over T9 on the shared validation set. C5a misclassified four validation crops versus one for C7, while using about half the saved model storage. Across three seeds, the selected CNN configuration achieved a mean accuracy of 99.78% (sample standard deviation 0.11 percentage points).

![Paired horizontal bars comparing T9 and C7 validation recall for seven object categories. The largest gains are for bowls, soda cans, and coffee mugs.](docs/figures/validation-recall.svg)

The validation set has one held-out object per category and multiple views of each object. It was used to select configurations, so the scores describe that selection set. The reserved test split was not evaluated. CPU timings include image loading, preprocessing, and classification, and vary by hardware. The experiment covers cropped images, with scene detection and robot control outside its scope.

[Traditional experiment results](results/traditional/experiment_results.csv) · [CNN experiment results](results/cnn/experiment_results.csv)

## Methods

- **Traditional:** Extract SIFT descriptors from grayscale images, cluster training descriptors with k-means, encode each image as a visual-word histogram, and classify it with an SVM. The experiment varies feature extraction, vocabulary size, normalisation, and SVM settings.
- **CNN:** Train three convolution, ReLU, and pooling blocks from scratch on resized RGB crops. A dense layer and dropout precede the seven class scores. The experiment varies input resolution, channel widths, dropout, learning rate, and batch size. Each fit saves its best validation Macro F1 checkpoint.

The [traditional suite](config/traditional_experiments.csv) produces 24 records including the combined T9 run. The [CNN suite](config/cnn_experiments.csv) produces 23 records including two seed repeats. Some rows intentionally reuse fits with identical settings.

## Reproduce the experiments

1. Create a Python environment and install the packages.

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

2. Download `rgbd-dataset_eval.zip` from the [official Washington RGB-D Object Dataset page](https://rgbd-dataset.cs.washington.edu/dataset.html). Pass the local archive to the data preparation script from the repository root.

   ```bash
   python scripts/prepare_data.py /path/to/rgbd-dataset_eval.zip
   ```

   The helper uses the provided object-instance splits to extract 4,569 training and 895 validation RGB crops. The dataset provider restricts the images to non-commercial research and educational use. Obtain the images from the provider for each local setup.

3. Launch a suite from the repository root.

   ```bash
   python main.py traditional
   python main.py cnn
   ```

   New summaries, per-image predictions, confusion matrices, and fitted models are written under `runs/`. The CNN records per-epoch training and validation metrics. It uses Apple MPS when available and otherwise uses the CPU. Both pipelines measure inference on the CPU.

## Sources

- K. Lai, L. Bo, X. Ren, and D. Fox, “A Large-Scale Hierarchical Multi-View RGB-D Object Dataset,” ICRA, 2011. [Paper](https://doi.org/10.1109/ICRA.2011.5980382)
- D. G. Lowe, “Distinctive Image Features from Scale-Invariant Keypoints,” IJCV, 2004. [Paper](https://doi.org/10.1023/B:VISI.0000029664.99615.94)
- G. Csurka et al., “Visual Categorization with Bags of Keypoints,” ECCV Workshop on Statistical Learning in Computer Vision, 2004. [Paper](https://www.cse.psu.edu/~rtc12/CSE586/papers/bowCsurka-eccv-04.pdf)
