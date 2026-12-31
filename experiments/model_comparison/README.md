# # Model Comparison: Baseline MiniCLIP vs. LiT

## 1. Experimental setup

Two approaches to training MiniCLIP on Flickr30k:

- **Baseline MiniCLIP:** Both the vision and text encoders are trained from scratch using contrastive image–text learning.
- **LiT:** A pretrained vision encoder is frozen, while the text encoder is trained to align with its visual representations.

The comparison investigates whether using pretrained visual representations through the LiT training strategy provides an advantage over training both encoders from scratch when using a relatively small image–text dataset.

## 2. Training dynamics and convergence

The LiT model shows faster convergence than the baseline MiniCLIP, reaching substantially higher validation retrieval performance after only 30 training epochs, compared with 100 epochs in the baseline. This suggests that using the pretrained vision encoder provides a more effective starting point for learning image–text alignment on Flickr30k, as LiT reduces the amount of training required to achieve strong retrieval performance.

## 3. Validation retrieval performance

| Configuration      | Text layers | Embedding dim. | Heads | Mean validation Rsum |
| ------------------ | ----------- | -------------- | ----- | -------------------- |
| **Baseline MiniCLIP(selected)**  | **6**           | **192**            | **3**     | **148.87 ± 2.08**        |
| LiT                | 2           | 192            | 3     | 313.03 ± 6.19        |
| LiT                | 4           | 192            | 3     | 313.83 ± 2.42        |
| LiT                | 6           | 192            | 3     | 310.67 ± 3.29        |
| **LiT (selected)** | **4**       | **384**        | **6** | **319.27 ± 0.55**    |
| **LiT (selected)** | **6**       | **384**        | **6** | **321.87 ± 3.48**    |

The LiT model (6-layer text encoders with an embedding dimension of 384 and 6 attention heads) achieved a mean validation Rsum of 321.87 ± 3.48, compared with 148.87 ± 2.08 for the baseline MiniCLIP. This is approximately 116% improvement over the baseline. Hence, LiT achieved more than twice the retrieval performance of the baseline across the tested configurations. This shows a substantial advantage for the tested configurations.

This result suggests that pretrained vision backbone that already learnt visual representations from image classification can substantially improve image–text retrieval performance when training data is limited.

## 4. Relation to the original LiT study

Zhai et al. (2022) report that LiT generally improves zero-shot classification performance, while its advantage in image–text retrieval is less consistent.

Also when the baseline and LiT configurations share the same encoder architecture, DropPath rate (0.1) and weight decay (0.05), the LiT model still achieved substantially higher retrieval performance. The 6-layer LiT configuration, using a 192-dimensional text embedding and 3 attention heads, achieved a mean validation Rsum of 310.67 ± 3.29 across three seeds, compared with 148.87 ± 2.08 for the baseline. This is approximately 109% improvement in mean validation Rsum.

The results in this project show a substantial retrieval improvement for LiT over the baseline trained from scratch. This provides evidence that the LiT approach can also be beneficial for image–text retrieval on small datasets.

## 5. Summary

The comparison indicates that the LiT approach provides substantial benefits over the baseline MiniCLIP in the tested Flickr30k retrieval setting. It achieves higher validation retrieval performance and converges faster, suggesting that pretrained visual backbone is valuable when training uses limited small image–text data.

Further evaluation on Flickr30k test split, MS COCO and zero-shot classification benchmarks is necessary to determine whether these improvements generalize beyond the validation retrieval task.