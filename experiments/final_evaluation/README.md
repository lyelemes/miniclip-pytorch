# Final Evaluation

## 1. Flickr30k — In-distribution retrieval

- I→T: Image-to-text retrieval.
- T→I: Text-to-image retrieval.
- Rsum: Sum of the six Recall@K metrics.
- Values are percentages, except Rsum, which is the sum of the recall percentages.
- Standard deviations are calculated using the sample standard deviation (`ddof=1`).

Test split (1K images). Results reported as mean ± standard deviation across three random seeds.

| Model | R@1 I→T | R@5 I→T | R@10 I→T | R@1 T→I | R@5 T→I | R@10 T→I | Rsum |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 11.00 ± 1.01 | 28.97 ± 1.10 | 39.43 ± 0.55 | 8.62 ± 0.25 | 24.37 ± 0.70 | 33.90 ± 0.50 | 146.29 ± 0.50 |
| LiT (4-layer, 384-dim) | 35.80 ± 2.29 | 64.70 ± 0.92 | 74.83 ± 0.71 | 25.71 ± 0.26 | 53.42 ± 0.26 | 65.09 ± 0.55 | 319.55 ± 4.06 |
| LiT (6-layer, 384-dim) | 36.43 ± 1.80 | 64.17 ± 0.38 | 74.37 ± 0.49 | 25.51 ± 0.17 | 53.53 ± 0.13 | 65.05 ± 0.39 | 319.05 ± 1.36 |

## 2. MS COCO 2014 — Out-of-distribution retrieval

- I→T: Image-to-text retrieval.
- T→I: Text-to-image retrieval.
- Rsum: Sum of the six Recall@K metrics.
- Values are percentages, except Rsum, which is the sum of the recall percentages.
- Standard deviations are calculated using the sample standard deviation (`ddof=1`).

Karpathy test split (5K images). Results reported as mean ± standard deviation across three random seeds.

| Model | R@1 I→T | R@5 I→T | R@10 I→T | R@1 T→I | R@5 T→I | R@10 T→I | Rsum |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 1.83 ± 0.21 | 5.79 ± 0.42 | 9.35 ± 0.50 | 1.33 ± 0.03 | 4.76 ± 0.11 | 7.82 ± 0.16 | 30.88 ± 0.62 |
| LiT (4-layer, 384-dim) | 8.24 ± 0.25 | 22.06 ± 0.25 | 31.09 ± 0.27 | 5.59 ± 0.07 | 16.34 ± 0.11 | 24.45 ± 0.29 | 107.77 ± 1.17 |
| LiT (6-layer, 384-dim) | 8.43 ± 0.25 | 21.81 ± 0.19 | 31.25 ± 0.29 | 5.62 ± 0.07 | 16.43 ± 0.20 | 24.42 ± 0.09 | 107.96 ± 0.60 |

## 3. Zero-shot Image Classification

- Top-1 and Top-5 accuracy are reported as percentages.
- Random baselines assume a uniform distribution across classes. This assumption holds for CIFAR-10 and Food-101 but approximate for Oxford-IIIT Pets.
- Standard deviations are calculated using the sample standard deviation (`ddof=1`).
- Each model was evaluated using three random seeds: 100, 101 and 102.
- Prompt templates were adapted to each dataset, following the CLIP paper's finding that prompt wording can impact zero-shot classification performance.

Evaluation on:
- Oxford-IIIT Pets
- Food-101
- CIFAR-10

Results are reported as mean ± standard deviation across three random seeds. All values are percentages.

### CIFAR-10

Test split (10K images, 10 classes). Random baseline: Top-1 = 10.00%, Top-5 = 50.00%.

| Model | Top-1 Accuracy (%) | Top-5 Accuracy (%) |
|---|---:|---:|
| Baseline | 15.63 ± 1.91 | 66.51 ± 3.21 |
| LiT (4-layer, 384-dim) | 49.28 ± 3.73 | 85.65 ± 3.89 |
| LiT (6-layer, 384-dim) | 48.29 ± 0.62 | 82.14 ± 2.25 |

### Oxford-IIIT Pets

Test split (3.67K images, 37 classes). Random baseline: Top-1 = 2.70%, Top-5 = 13.51%.

| Model | Top-1 Accuracy (%) | Top-5 Accuracy (%) |
|---|---:|---:|
| Baseline | 3.60 ± 0.41 | 16.36 ± 1.55 |
| LiT (4-layer, 384-dim) | 10.04 ± 1.54 | 26.62 ± 3.28 |
| LiT (6-layer, 384-dim) | 10.06 ± 1.40 | 27.35 ± 3.44 |

### Food-101

Test split (25.25K images, 101 classes). Random baseline: Top-1 = 0.99%, Top-5 = 4.95%.

| Model | Top-1 Accuracy (%) | Top-5 Accuracy (%) |
|---|---:|---:|
| Baseline | 0.99 ± 0.05 | 5.30 ± 0.31 |
| LiT (4-layer, 384-dim) | 1.99 ± 0.15 | 8.35 ± 0.10 |
| LiT (6-layer, 384-dim) | 1.60 ± 0.23 | 7.37 ± 1.05 |

## 4. Comparison and Discussion

On the Flickr30k validation split, the 6-layer LiT model achieved a slightly higher mean Rsum (321.87 ± 3.48) than the 4-layer model (319.27 ± 0.55). Both LiT configurations substantially outperformed the baseline (148.87 ± 2.08).

However, on the test split, the two LiT models achieved nearly identical performance. The 4-layer model obtained 319.55 ± 4.06 on Rsum, compared with 319.05 ± 1.36 for the 6-layer model. This shows that the additional two transformer layers did not result in an improvement on the test set. The 4-layer model may be a more computationally efficient alternative with comparable performance.

The improvement of LiT over the baseline was also consistent on the test set. The 4-layer and 6-layer models achieved approximately 2.18 times the baseline Rsum. Approximately 2.14 and 2.16 times on the validation split.

The models achieved lower retrieval performance on MS COCO than on Flickr30k. However, comparing retrieval performance between them should be done with caution because the MS COCO evaluation uses a larger retrieval gallery (5K images compared with 1K images for Flickr30k). This makes the retrieval task on MS COCO more challenging. Also Flickr30k contains many images with people, and MS COCO covers a wide range of objects and scenes.

Another observation is that image-to-text recall is higher than text-to-image recall across all evaluated models and seeds. This pattern is present on both Flickr30k and MS COCO. This difference may be due to the evaluation protocol. As each image has five corresponding captions, so retrieving any of these captions is considered correct, but each caption has only one corresponding ground-truth image. Hence, this may contribute to its higher recall in image-to-text retrieval. 

On zero-shot classification, across all three datasets, both LiT models outperform the baseline MiniCLIP. The improvement is substantial on CIFAR-10 and Oxford-IIIT Pets. On Food-101, LiT also improves over the baseline, although the absolute accuracy remains relatively low.

The difference between the 4-layer and 6-layer LiT models is relatively small and varies across datasets. The 4-layer model achieves higher accuracy on CIFAR-10 and Food-101, but the 6-layer model performs slightly better on Oxford-IIIT Pets. These results show that increasing text encoder depth does not guarantee an improvement in zero-shot classification performance. The smaller text encoder with 4 layers achieves comparable transfer performance with lower capacity.

Food-101 is challenging for all models. The baseline achieves only 0.99% Top-1 accuracy. That is approximately equal to the random baseline 0.99%. Although both LiT models get higher accuracies, their Top-1 accuracy is still below 2%. This shows that the models do not output discriminative image-text representations for the food classes. Although ImageNet pretraining may provide some relevant representations through pretrained vision encoder's backbone, this does not necessarily translate into zero-shot classification of the 101 Food-101 dataset. One possible explanation is that training the text encoder on Flickr30k captions did not align text and vision representations in food-related concepts. This shows the models' limitation on food concepts in zero-shot classification.

Another observation is that the improvement in accuracy over the baseline is more visible for Top-1 accuracy than for Top-5 accuracy. This shows that LiT improves the ranking the correct class as the candidate with the highest similarity. 

Across all three models, CIFAR-10 achieves the highest absolute accuracy, then Oxford-IIIT Pets and Food-101. Since CIFAR-10 has only 10 classes, while 37 classes in Oxford-IIIT Pets and 101 in Food-101, the results shouldnt be compared directly. Also prompt template impacts accuracy too.

Although CIFAR-10 has relatively low image resolution (32 × 32 pixels) and limited visual overlap with Flickr30k, CIFAR-10 achieves the highest accuracy. This may be due to smaller class cardinality. Oxford-IIIT Pets dataset may contain similar visual objects and scenes to those in the Flickr30k training data.

## 5. Conclusion

The retrieval results show that the LiT models outperform the baseline in both in-distribution and cross-dataset evaluations. LiT improvements over the baseline generalize beyond the retrieval task on the validation split. Showing again that pretrained vision encoder is valuable when training uses limited small image–text data on the retrieval and zeroshot tasks.

The zero-shot classification results show that LiT transfers better than the baseline across the datasets, although the gap between them varies by dataset. The results on zero-shot classification agree with the retrieval results that increasing the text encoder depth from 4 to 6 layers does not result in substantial improvement on both tasks.

## 6. Limitations

## 6. Limitations and Future Work

1. **Dataset composition**

   The zero-shot classification experiments use datasets with different numbers of classes and different levels of visual difficulty. This makes direct comparisons of classification accuracy difficult. Future work can compare datasets with similar class cardinality but different semantic concepts. This would investigate which visual concepts are captured by the learned representations and whether certain concepts transfer more effectively than others.

2. **Evaluation of learned representations**

   The current experiments primarily evaluate representations through image–text retrieval and zero-shot classification. Further investigation using linear probing could help assess the quality of the learned visual representations independently of the text encoder. Also training an MLP head can show how much nonlinearity is required to obtain better classification performance. Comparing these results between the baseline and LiT models would show the effectiveness of the learned visual representations.

3. **Impact of training dataset's diversity on transferability**

   Since this study focuses on training with a relatively small dataset, further experiments can investigate how the semantic diversity of the training data impacts transferability. For example, training CLIP models on datasets focused on a single visual concept and evaluating them on unrelated concepts can show how well image–text representations generalize beyond the concepts learned during training.

4. **Comparison with fine-tuned pretrained CLIP models**

   Another addition can be to compare LiT with a pretrained CLIP model that is fine-tuned on a small dataset.