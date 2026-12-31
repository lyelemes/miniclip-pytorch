# LiT Text Encoder Ablation

## Research questions

1. **Pretrained vision encoder and dataset size:** Unlike the baseline MiniCLIP experiments, this setup follows the **Locked-image Tuning (LiT)** approach introduced by Zhai et al. [2] The model has the same contrastive image–text learning objective used by CLIP. But LiT has a different training strategy. The pretrained vision encoder is frozen while the text encoder is trained to align with its image representations. This approach investigates whether transferring pretrained visual representations can improve image–text alignment when training on a relatively small dataset. So the question is does using a pretrained, frozen vision encoder provide an advantage over training the vision encoder from scratch when working with a relatively small dataset such as Flickr30k?

2. **Text encoder architecture and training:** How do the architecture and training hyperparameters of the text encoder impact image–text retrieval performance when using a pretrained, frozen vision encoder?

## Experimental setup

- **Dataset:** Flickr30k
- **Vision encoder:** Pretrained and frozen `facebook/deit-tiny-patch16-224` (DeiT-Tiny, pretrained on ImageNet-1k) [1]. It uses the same architecture as the baseline vision encoder, but initializes its weights from the pretrained checkpoint.
- **Text encoder:** Trainable transformer with the same architecture as the baseline text encoder.
- **Training objective:** Contrastive image–text alignment
- **Evaluation metric:** Image–text retrieval (Recall@1, Recall@5, Recall@10 and Rsum)
- **Training duration:** 30 epochs
- **Random seeds:** 100, 101 and 102
- **Validation:** Flickr30k validation split

## Parameters investigated

| Experiment    | Parameter               | Values tested      |
|---------------|-------------------------|--------------------|
| Learning rate | Learning rate           | 2.5e-4, 5e-4, 1e-3 |
| Depth         | Text transformer layers | 2, 4, 6, 12        |
| Width         | Embedding dimension     | 128, 192, 384      |
| Width         | Attention heads         | 2, 3, 6            |
| DropPath      | Maximum DropPath rate   | 0.1, 0.2           |

1. **Learning rate:** Investigate how the optimal learning rate differs when using a frozen pretrained vision encoder compared with training both encoders from scratch.

2. **Depth:** Investigate how the number of transformer layers in the text encoder impacts image–text retrieval performance.

3. **Width:** Investigate how different text embedding dimensions and corresponding numbers of attention heads impact image–text retrieval performance.

4. **DropPath:** Investigate how different DropPath rates impact image–text retrieval performance as a regularization method.

## Results

### 1. Training optimization

To compare with the baseline model, the LiT configurations with six-layer text encoder have the same data augmentation and regularization settings, including DropPath, weight decay, and optimizer betas. Additional learning rates and DropPath rates were tested with the 12-layer text encoder to investigate whether further optimization could improve its performance and whether the deeper encoder could match or outperform the six-layer configuration.

**Six-layer text encoder**

The learning-rate experiments suggest that a learning rate of 5.00e-4 is a optimal choice for the six-layer text encoder. This is higher than the 2.50e-4 selected for the baseline model. The 5.00e-4 configuration achieved a mean validation Rsum of 310.67 across three seeds (307.8, 309.9 and 314.3). However, the 2.50e-4 configuration was only evaluated with one seed, achieving 313.3. Therefore, the results do not establish that 5.00e-4 is definitively better.

**Twelve-layer text encoder**

For the 12-layer encoder, the best result among the tested learning rates was obtained with 2.50e-4. This reached 307.2 in validation Rsum. The corresponding result with 5.00e-4 was 304.6. Increasing the learning rate to 1.00e-3 reduced performance to 297.2.

The DropPath comparison also showed a decrease in performance when increasing the maximum DropPath rate from 0.1 to 0.2, and validation Rsum decreased from 304.6 to 300.0.

These comparisons were done using a single seed for each configuration, so the observed differences should be interpreted as pattern, not statistically significant.

**Summary**

Overall, the six-layer LiT configuration performed better than the tested 12-layer configurations. The experiments suggest a possible shift towards a higher learning rate for the six-layer LiT setup compared with the baseline. However, the results are insufficient to conclude that freezing the vision encoder itself caused this shift. The additional learning-rate and DropPath experiments did not demonstrate that the deeper text encoder could outperform the shallower configuration.


### 2. Text encoder architecture ablation 

With the vision encoder frozen, experiments were conducted to investigate how the depth and width of the text encoder impact image–text retrieval performance.

**Depth**

Increasing the text encoder depth from 2 to 4 layers resulted in a moderate improvement in mean validation Rsum, from 313.03 ± 6.19 to 313.83 ± 2.42. It also reduced the standard deviation across random seeds. This shows more consistent performance.

However, further increasing the depth to 6 and 12 layers did not improve retrieval performance. The six-layer configuration achieved a mean validation Rsum 310.67 ± 3.29, but the 12-layer configuration achieved 307.37 ± 3.18. These results show that increasing the number of transformer layers beyond four did not provide additional benefits for the retrieval.

**Width**

Increasing the text encoder width had a more substantial impact on retrieval performance. With six transformer layers, increasing the embedding dimension from 128 to 192 and then to 384, and increasing attention heads from 2 to 3 and 6, improved mean validation Rsum from 299.50 ± 3.15 to 310.67 ± 3.29 and 321.87 ± 3.48.

This showed a clear improvement across the three tested seeds. Since embedding dimension and number of attention heads were changed together, their individual contributions cannot be separated from these experiments.

Configurations selected for downstream evaluation

Based on the validation results, both the 4-layer and 6-layer text encoders with an embedding dimension of 384 and 6 attention heads were selected for downstream evaluation. The 6-layer configuration achieved the highest mean validation retrieval performance, while the 4-layer configuration provided a more computationally efficient alternative with competitive performance. Evaluating both configurations on downstream tasks will help determine whether the additional model depth translates into improved transfer performance.

### 3. Numerical results, plots, logs

Numerical results are reported in:

- `results/tables/lit_text_encoder_training_hyperparameter_ablation.csv`
- `results/tables/lit_text_encoder_ablation.csv`

Figures are available in:

- `results/figures/`

Training logs and configurations for reported runs are available in:

- `results/logs/`

## Conclusion

The experiments suggest that the relationship between model capacity and performance may depend on the available training data. Radford et al. [2] report that increasing the capacity of the text encoder consistently improves performance, with an even more pronounced improvement from increasing the capacity of the vision encoder: "We show in Appendix B that increasing the text tower’s capacity consistently improves performance. The same is true, and more pronounced, for the image tower" [2]. However, the results in this project do not show the same consistent improvement from increasing text encoder depth.

With the vision encoder frozen and pretrained, increasing text encoder depth from 2 to 4 layers resulted in a moderate improvement in retrieval performance. However, further increasing the depth to 6 and 12 layers did not provide additional benefits. In contrast, increasing the text embedding dimension, together with the number of attention heads, resulted in a substantial improvement in retrieval performance. This suggests that, within the tested configurations, increasing the width of the text encoder was more beneficial than increasing its depth.

These findings should be interpreted in the context of the relatively small Flickr30k dataset and the evaluation task used in this project. Unlike the original CLIP study, which used a much larger training dataset, these experiments investigate image–text retrieval performance under limited-data conditions. The conclusions are based on retrieval metrics and cannot necessarily be extended to zero-shot classification and out-of-distribution (OOD) evaluation.

The training optimization experiments also showed that the 6-layer LiT configuration performed better than the tested 12-layer configurations. The results suggest a possible shift towards a higher learning rate for the 6-layer LiT setup compared with the baseline. However, one seed is not sufficient to conclude that freezing the vision encoder caused this shift. Additional learning-rate and DropPath experiments did not show that the deeper text encoder could outperform the shallower configuration.

For downstream evaluation, both the 4-layer and 6-layer text encoders with an embedding dimension of 384 and 6 attention heads were selected. This will show whether the higher retrieval performance of the 6-layer model translates into improved downstream performance, and whether the more compact 4-layer model offers a better trade-off between performance and model complexity.

## References

[1] H. Touvron et al., "Training data-efficient image transformers & distillation through attention," *Proceedings of the 38th International Conference on Machine Learning*, vol. 139, pp. 10347–10357, 2021. [Online]. Available: https://proceedings.mlr.press/v139/touvron21a.html

[2] X. Zhai et al., "LiT: Zero-Shot Transfer with Locked-image text Tuning," arXiv preprint arXiv:2111.07991, 2022. [Online]. Available: https://arxiv.org/abs/2111.07991