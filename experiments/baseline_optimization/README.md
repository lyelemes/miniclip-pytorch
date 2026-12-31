# Baseline Training Optimization

## Research questions

1. **Training hyperparameters:** Which training hyperparameters provide the best image–text retrieval performance on Flickr30k?

2. **Regularization and augmentation:** Given the model was trained on relatively small dataset (especially when compared with the 400 million image–text pairs used to train the original CLIP), how do data augmentation and regularization impact retrieval performance?

3. **Overfitting and data limitations:** To what extent can the transformer-based MiniCLIP model learn from Flickr30k until overfitting starts?

## Experimental setup

- **Dataset:** Flickr30k
- **Architecture:** MiniCLIP's vision encoder is based on the Data-efficient Image Transformers (DeiT) architecture introduced by Touvron et al. in *Training data-efficient image transformers & distillation through attention* [1]. It follows the same architectural configuration, including the number of transformer layers, embedding dimension, and number of attention heads. The vision encoder is adapted from image classification to image–text contrastive learning.
- **Training objective:** Contrastive image–text alignment. The image–text contrastive learning approach is inspired by CLIP, introduced by Radford et al. [2].
- **Evaluation metric:** Image–text retrieval (Recall@1, Recall@5, Recall@10 and Rsum)
- **Training duration:** Preliminary screening used 20 epochs, then 100-epoch experiments for selected configurations.
- **Random seed:** 100 (unless written otherwise)
- **Validation:** Flickr30k validation split

## Parameters investigated

| Parameter | Values tested | Selected value |
|---|---|---|
| Learning rate | 1.25e-4, 2.5e-4, 5e-4, 1e-3 | 2.5e-4 |
| Crop scale | [0.2, 1.0], [0.5, 1.0] | [0.5, 1.0] |
| Color jitter | 0.0, 0.3 | 0.0 |
| DropPath | 0.0, 0.1, 0.2 | 0.1 |

### 1. Learning rate

Investigate different learning rates to report a baseline configuration and evaluate their impact on retrieval performance and training convergence.

### 2. Data augmentation

Investigate the impact of image augmentation, random crop scale and color jitter, on retrieval performance.

### 3. DropPath

Investigate different DropPath rates as a regularization and evaluate their impact on model performance.

### 4. Training convergence and overfitting

Analyze training loss and validation retrieval performance across epochs to assess training convergence and investigate signs of overfitting.

## Results

### 1. Selected baseline configuration
The selected baseline configuration uses a learning rate of 2.5e-4, a random crop scale of [0.5, 1.0], color jitter of 0.0, and a maximum DropPath rate of 0.1. The configuration was evaluated using three random seeds (100, 101, and 102) to assess the consistency of its performance.

| Metric | Mean ± Std |
|---|---:|
| Best validation Rsum | 148.87 ± 2.08 |
| Final validation Rsum | 148.17 ± 1.95 |
| Last 10 epochs mean Rsum | 147.70 ± 2.01 |

### 2. Training convergence and generalization

In the initial run using a crop scale of [0.5, 1.0], training loss continued to decrease during training, but validation retrieval performance improved during the earlier epochs before plateauing. This indicates that further training did not result in better retrieval performance on the validation set. This suggests limited generalization and potential overfitting.

To address this, additional regularization and data augmentations were investigated. Adjusting the random crop scale and applying DropPath regularization improved validation retrieval performance compared with the initial configuration. The selected configuration uses a crop scale of [0.5, 1.0], no color jitter, and a maximum DropPath rate of 0.1.

Despite these improvements, retrieval performance remains limited on Flickr30k. This may be due to training a transformer-based image–text model on a relatively small dataset compared with the large-scale datasets used to train models such as the original CLIP.

The selected configuration was evaluated using three random seeds. The relatively consistent retrieval results across these runs indicate that its performance is reasonably reproducible and not solely dependent on a particular random initialization.

Also the experiments showed that stronger data augmentation and regularization did not necessarily improve retrieval performance. Increasing color jitter from 0.0 to 0.3 reduced the best validation Rsum from 149.9 to 145.5. Similarly, increasing the maximum DropPath rate from 0.1 to 0.2 resulted in a substantial performance reduction, from 149.5 to 137.9.

Combining color jitter with DropPath further reduced retrieval performance, and Rsum decreased to 142.8 and 137.1 for DropPath rates of 0.1 and 0.2.

These findings suggest that excessive augmentation and regularization may hinder the model's ability to learn useful image–text representations from the relatively small Flickr30k dataset. Rather than improving generalization, stronger regularization may make it more difficult for the model to learn meaningful cross-modal representations.

### 3. Numerical results, plots, logs

Numerical results are reported in:
- `results/tables/baseline_training_hyperparameter_ablation.csv`

Figures are available in:
- `results/figures/`

Training logs and configurations for reported runs are in:
- `results/logs/`

## Conclusion

- **Learning rate:** A learning rate 2.5e-4 provided the best retrieval performance among the tested values.
- **Data augmentation:** Stronger color jitter did not improve retrieval performance. Increasing color jitter from 0.0 to 0.3 reduced the best validation Rsum.
- **Crop scale:** The crop range [0.5, 1.0] performed slightly better than [0.2, 1.0] in the comparison without DropPath.
- **DropPath:** A maximum DropPath rate 0.1 performed better than both 0.0 and 0.2.
- **Combined regularization:** Combining stronger color jitter and DropPath resulted in lower retrieval performance. This shows that excessive regularization can hinder representation learning on the relatively small training dataset.
- **Reproducibility:** The selected configuration achieved a mean best validation Rsum of 148.87 ± 2.08 across three random seeds.

Overall, the experiments suggest that moderate regularization is more effective than simply increasing augmentation and regularization strength. However, most augmentation comparisons were conducted using a single random seed, and the results should be interpreted as observed trends, hence further experiments with multiple seeds are needed to confirm these observations.

The limited size of Flickr30k is a challenge for training transformer-based image–text models from scratch.

## References

[1] H. Touvron et al., "Training data-efficient image transformers & distillation through attention,"
*Proceedings of the 38th International Conference on Machine Learning*, vol. 139, 
pp. 10347–10357, 2021. 
[Online]. Available: https://proceedings.mlr.press/v139/touvron21a.html

[2] A. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision,"
arXiv:2103.00020, 2021. 
[Online]. Available: https://arxiv.org/abs/2103.00020