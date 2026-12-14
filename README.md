# CNN Pruning and Quantization for Edge AI

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Satya97990/CNN-Pruning-and-Quantization-for-Edge-AI/blob/main/Assignment3_Pruning_Edge_AI.ipynb)

> **Coursework note:** This project was done as **Assignment 3 (Pruning)** for the course **CP 330: Edge AI**, taught by **Prof. Pandarasamy Arjunan**, at the **Indian Institute of Science (IISc), Bangalore**, in 2026. It builds on the quantization work from Assignment 2 ([Quantized-MobileNet-VGG-Benchmarking](https://github.com/Satya97990/Quantized-MobileNet-VGG-Benchmarking)).

This project studies how pruning and quantization change the accuracy, size and speed of three image classifiers: **MobileNetV2**, **VGG16** and **ResNet50**. All three are fine-tuned on the Rock-Paper-Scissors dataset. They are then pruned at 30% to 90% sparsity, fine-tuned again, and converted to FP16 and INT8 TFLite models.

## Highlights

| Model | Setup | Accuracy | Size |
|---|---|---|---|
| MobileNetV2 | FP32 baseline | 92.47% | 9.14 MB |
| MobileNetV2 | 30% pruned + fine-tuned + INT8 | 90.62%\* | **2.39 MB (3.8x smaller)** |
| VGG16 | FP32 baseline | 97.31% | 56.22 MB |
| VGG16 | 60% pruned, no retraining | **94.09%** | 56.22 MB |
| VGG16 | 50% pruned + fine-tuned + INT8 | 96.88%\* | **14.10 MB (4.0x smaller)** |
| ResNet50 | FP32 baseline | 82.53% | 90.57 MB |
| ResNet50 | 30% pruned + fine-tuned + FP16 | 69.38%\* | 44.84 MB (2.0x smaller) |

\* TFLite accuracy was measured on the first 160 test images. Keras accuracy uses all 372 test images.

## Setup

- **Dataset:** Rock-Paper-Scissors from TensorFlow Datasets. 2,520 training images and 372 test images, resized to 160x160.
- **Models:** MobileNetV2, VGG16 and ResNet50 with ImageNet weights. Only the top 10 layers of each backbone are trained, plus a new 3-class head.
- **Training:** Adam (lr 1e-4), 15 epochs, random flip and rotation for augmentation.
- **Tools:** TensorFlow 2.19 (legacy Keras 2), TensorFlow Model Optimization Toolkit, TFLite.
- **Hardware:** Google Colab, T4 GPU. TFLite models run on the CPU interpreter.
- **Metrics:** test accuracy, parameter count, saved model size, FLOPs/MACs, and latency.

## What the notebook does

| Task | What it covers |
|---|---|
| 1. Baseline | Train the three models and record accuracy, parameters, size, FLOPs, MACs and latency. |
| 2. One-shot pruning | Magnitude-based unstructured pruning at 30%, 40%, ..., 90% sparsity. Compare weight histograms before and after. |
| 3. Layer sensitivity | Prune one layer at a time (0% to 90%) and see how much accuracy drops. Done for the last 10 Conv/Dense layers of each backbone. |
| 4. Pruning + fine-tuning | Fine-tune every pruned model for 3 epochs (lr 1e-5) and measure how much accuracy comes back. |
| 5. Iterative pruning | Prune in 10% steps, with 2 epochs of fine-tuning after each step, up to 90%. |
| 6. Pruning + quantization | Convert the 30% and 50% pruned, fine-tuned models to FP16 and INT8 TFLite. |
| 7. Comparison | Compare the three models on compression, accuracy loss and latency. |

## Results

### 1. Baseline

| Model | Accuracy | Parameters | FLOPs (M) | MACs (M) | Latency, batch of 32 |
|---|---|---|---|---|---|
| MobileNetV2 | 92.47% | 2.26 M | 305.76 | 152.88 | 78.44 ms |
| VGG16 | 97.31% | 14.72 M | 15,669.88 | 7,834.94 | 113.12 ms |
| ResNet50 | 82.53% | 23.59 M | 3,943.82 | 1,971.91 | 104.96 ms |

VGG16 has fewer parameters than ResNet50 but about 4x more FLOPs. Parameter count alone does not tell you the compute cost.

### 2. One-shot pruning (no retraining)

| Sparsity | MobileNetV2 | VGG16 | ResNet50 |
|---|---|---|---|
| 30% | 79.30% | 96.77% | 34.68% |
| 40% | 59.95% | 96.24% | 33.33% |
| 50% | 33.33% | 96.51% | 33.33% |
| 60% | 33.33% | 94.09% | 33.33% |
| 70% | 33.33% | 70.16% | 33.33% |
| 80% | 33.33% | 33.33% | 33.33% |
| 90% | 33.33% | 33.33% | 33.33% |

33.33% is random guessing for three classes.

- **VGG16** has a lot of redundant weights. It stays above 94% up to 60% sparsity.
- **MobileNetV2** is already compact. It drops to 60% accuracy at 40% sparsity.
- **ResNet50** was the most fragile in this setup. It fell to random guessing at only 30% sparsity.

Weight histograms show the expected spike at zero after pruning (VGG16 before and at 70% sparsity):

<p>
  <img src="figures/weight_distributions/vgg16_baseline.png" width="48%">
  <img src="figures/weight_distributions/vgg16_sparsity_70.png" width="48%">
</p>

All 24 histograms are in [`figures/weight_distributions`](figures/weight_distributions).

### 3. Layer-wise sensitivity

Each of the last 10 Conv/Dense layers was pruned on its own while the rest of the model stayed unchanged. The red line is a degradation threshold T, set about 5 to 6 points below each baseline.

| VGG16 (T = 92%) | MobileNetV2 (T = 86%) | ResNet50 (T = 76%) |
|---|---|---|
| ![](figures/layer_sensitivity_vgg16.png) | ![](figures/layer_sensitivity_mobilenetv2.png) | ![](figures/layer_sensitivity_resnet50.png) |

- **VGG16:** every tested layer stays above T up to 70% sparsity. Only a few layers drop below T at 80% to 90%.
- **MobileNetV2:** four layers fall below T at just 20% to 50% sparsity. The final 1x1 conv layer stays above T even at 90%.
- **ResNet50:** most conv5 layers fall below T between 20% and 60% sparsity. The last conv layer stays above T at every level.

So a single pruning ratio for the whole network is not a good choice. Sensitive layers need a lower ratio than robust ones.

### 4 and 5. One-shot vs fine-tuned vs iterative pruning

![Pruning strategies comparison](figures/pruning_strategies_comparison.png)

| Sparsity | VGG16 one-shot | VGG16 + fine-tune | VGG16 iterative | ResNet50 + fine-tune | ResNet50 iterative |
|---|---|---|---|---|---|
| 30% | 96.77% | 97.58% | 97.04% | 69.62% | 65.05% |
| 50% | 96.51% | 98.12% | 96.77% | 61.29% | 41.94% |
| 70% | 70.16% | 96.77% | 96.24% | 33.33% | 33.33% |
| 80% | 33.33% | 98.39% | 98.39% | 33.33% | 33.33% |
| 90% | 33.33% | 89.25% | 79.30% | 33.33% | 33.33% |

- Fine-tuning brings back most of the lost accuracy for VGG16, even at 70% to 90% pruning.
- For MobileNetV2, iterative pruning did best at 30% (93.82% vs 91.13% with one-shot + fine-tune). Beyond 40%, no method could save it.
- For VGG16 at 90% and for ResNet50 at 30% to 60%, one-shot pruning + 3 epochs of fine-tuning beat the iterative schedule in this run.

### 6. Pruning + quantization

| Model | Setup | Accuracy | Size |
|---|---|---|---|
| MobileNetV2 | FP32 | 92.47% | 9.14 MB |
| MobileNetV2 | 30% pruned + FT, FP16 | 89.38% | 4.26 MB |
| MobileNetV2 | 30% pruned + FT, INT8 | 90.62% | 2.39 MB |
| VGG16 | FP32 | 97.31% | 56.22 MB |
| VGG16 | 50% pruned + FT, FP16 | 98.75% | 28.08 MB |
| VGG16 | 50% pruned + FT, INT8 | 96.88% | 14.10 MB |
| ResNet50 | FP32 | 82.53% | 90.57 MB |
| ResNet50 | 30% pruned + FT, FP16 | 69.38% | 44.84 MB |
| ResNet50 | 30% pruned + FT, INT8 | 36.88% | 22.81 MB |

- FP16 halves the size, and accuracy stays within about 2 points for all three models.
- INT8 cuts the size about 4x. It stays within about 2 points for MobileNetV2 and VGG16, but it breaks ResNet50.
- The 30% and 50% pruned models give exactly the same TFLite size. So the size drop comes from quantization. Unstructured pruning only sets weights to zero; the zeros are still stored. To turn sparsity into smaller files, the model has to be compressed (for example with gzip) or stored in a sparse format.

The full table, including latency, is in [`results/task6_pruning_plus_quantization.csv`](results/task6_pruning_plus_quantization.csv).

## Key takeaways

1. **VGG16 is the most pruning-friendly.** It has a lot of spare capacity, so it handles high sparsity well.
2. **MobileNetV2 gives the best size vs accuracy trade-off.** At 30% pruning + INT8, it keeps 90.62% accuracy in 2.39 MB.
3. **ResNet50 is the most sensitive** to both pruning and INT8 quantization in this setup.
4. **Pruning and quantization work best together.** Pruning finds which weights matter. Quantization gives the real storage savings.

## Notes on measurement

- **Latency is not comparable across Keras and TFLite rows.** Keras latency is the time for a batch of 32 images on the GPU. TFLite latency is the time for one image on the CPU interpreter.
- **File sizes in Task 1 and Task 4 include the Adam optimizer state** saved with trained models. Tasks 2 and 6 save freshly compiled models without it. This is why MobileNetV2 shows 14.76 MB in Task 1 and 9.14 MB later.
- **INT8 here is dynamic-range quantization** (`tf.lite.Optimize.DEFAULT` with no representative dataset). Weights are INT8; activations stay in float.
- **Task 3 used 10 test batches (320 images)** per evaluation to keep run time short.

## Next steps

- Keep the pruning masks during fine-tuning. Fine-tune with the `prune_low_magnitude` wrappers and the `UpdatePruningStep` callback, then strip them. This makes sure the fine-tuned models keep their target sparsity.
- Use the sensitivity results to set a different pruning ratio for each layer.
- Try structured (channel) pruning, which reduces FLOPs and latency on normal hardware.
- Measure all latencies on the same device and per image.

## Repository structure

```
.
├── Assignment3_Pruning_Edge_AI.ipynb   # full notebook with code, outputs and analysis
├── figures/
│   ├── pruning_strategies_comparison.png
│   ├── layer_sensitivity_{vgg16,mobilenetv2,resnet50}.png
│   └── weight_distributions/           # 24 weight histograms (3 models x 8 sparsity levels)
├── results/                            # result tables as CSV, one file per task
├── requirements.txt
└── LICENSE
```

## How to run

1. Open the notebook in Google Colab with a GPU runtime (the badge at the top).
2. Run the `pip install` cell first, then restart the runtime. The pruning toolkit needs `numpy<2.0`, and a restart after training would lose the trained models.
3. Run all cells from the top. The first cell sets `TF_USE_LEGACY_KERAS=1` before TensorFlow is imported.

To run locally:

```bash
pip install -r requirements.txt
jupyter notebook Assignment3_Pruning_Edge_AI.ipynb
```

## References

1. [Pruning in Keras example](https://www.tensorflow.org/model_optimization/guide/pruning/pruning_with_keras), TensorFlow Model Optimization.
2. [Pruning comprehensive guide](https://www.tensorflow.org/model_optimization/guide/pruning/comprehensive_guide), TensorFlow Model Optimization.
3. S. Han, J. Pool, J. Tran, W. Dally. [Learning both Weights and Connections for Efficient Neural Networks](https://arxiv.org/abs/1506.02626). NeurIPS 2015.
4. H. Mao et al. [Exploring the Regularity of Sparse Structure in Convolutional Neural Networks](https://arxiv.org/abs/1705.08922). 2017.
5. S. Han. [Efficient Methods and Hardware for Deep Learning](https://dl.acm.org/doi/10.5555/AAI28115679). PhD thesis, Stanford University, 2017.

## Author

**Satyajeet Kumar**, M.Tech in Computational and Data Sciences, IISc Bangalore. [GitHub](https://github.com/Satya97990) · [LinkedIn](https://www.linkedin.com/in/satya02/)
