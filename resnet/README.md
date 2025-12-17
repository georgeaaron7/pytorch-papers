# ResNet

<img width="1000" height="313" alt="image" src="https://github.com/user-attachments/assets/2e69c7d7-c2b3-4c20-a56d-518cd420379f" />

`Deep Residual Learning for Image Recognition by Kaiming He et al., CVPR 2016`

this document is an attempt at a technical deep-dive and implementation-focused walkthrough of the ResNet (Residual Network) architecture based on the original paper.
using my own implementation notes, mistakes, and observations, which were then expanded and organized into a clear technical explanation with the help of AI. 

## 1. Motivation: Why ResNet Was Needed

### 1.1 The Degradation Problem

Before ResNet, it was observed that simply increasing the depth of a neural network led to **worse training and test performance**, even when overfitting was not the issue.

Key observation from the paper:
- Deeper networks should, in theory, perform at least as well as shallower ones
- In practice, deeper plain CNNs showed **higher training error**

This was not just vanishing gradients. Even with:
- Batch Normalization
- Careful initialization
- Modern optimizers

Performance still degraded as depth increased.

---

### 1.2 Vanishing and Exploding Gradients

As networks get deeper:
- Gradients shrink or blow up exponentially
- Early layers stop receiving meaningful updates
- Optimization becomes unstable

ResNet does not remove gradients entirely, but **creates shortcut paths** that allow gradients to flow directly across many layers.

---

## 2. Residual Learning: The Core Idea

### 2.1 Residual Formulation

Instead of learning a direct mapping:

```

H(x)

```

ResNet learns:

```

F(x) = H(x) - x
H(x) = F(x) + x

```

This simple reformulation changes optimization behavior drastically.

---

### 2.2 Why Residual Connections Help

Residual or skip connections allow the network to:
- Learn an **identity mapping** easily
- Skip layers that hurt performance
- Avoid degradation as depth increases

Important insight:
> If a layer hurts performance, the network can learn F(x) = 0 and effectively skip it.

This acts as an implicit form of regularization and stabilizes training.

---

## 3. Bottleneck Blocks: Structure and Purpose

<img width="502" height="253" alt="image" src="https://github.com/user-attachments/assets/bbc0091d-845a-4dea-81a8-c99db38cd07b" />


### 3.1 Why Bottlenecks Exist

In very deep networks (50+ layers), using standard convolution blocks would:
- Explode parameter count
- Increase compute cost significantly

ResNet introduces the **bottleneck block** to make deep networks efficient.

---

### 3.2 Bottleneck Architecture

A bottleneck block consists of:

```

Input
→ 1x1 Conv (channel reduction)
→ 3x3 Conv (spatial processing)
→ 1x1 Conv (channel expansion)
→ Add residual
→ ReLU

```

Key idea:
- Reduce channels before expensive 3x3 convolution
- Restore channels after processing

This keeps computation manageable while preserving representational power.

---

### 3.3 Channel Bottleneck, Not Spatial Bottleneck

Common misconception:
> Bottleneck means reducing spatial size

Correction:
- Bottleneck refers to **channel reduction**
- Spatial resolution usually stays the same inside a block

---

## 4. Spatial Resolution and Stride Rules

### 4.1 What Controls Spatial Size

Spatial size is controlled by:
- `stride`
- `padding`

Key rules:
- `stride = 1` keeps spatial size
- `stride = 2` halves spatial size
- Padding is chosen to preserve alignment

---

### 4.2 Inside a Bottleneck Block

Inside a standard bottleneck block:
- **No spatial change occurs**
- `stride = 1`
- `padding = 1` for 3x3 convolution

This preserves resolution while deepening feature extraction.

---

### 4.3 Downsampling in ResNet

Downsampling happens:
- Only at **stage boundaries**
- Only in the **first block of a stage**

Rules:
- conv2_x: never downsamples, stride = 1 always
- conv3_x, conv4_x, conv5_x:
  - first block uses `stride = 2`
  - remaining blocks use `stride = 1`

This ensures:
- Gradual reduction of spatial size
- Sufficient feature learning at each scale

---

## 5. Fixing Residual Shape Mismatch

### 5.1 The Residual Addition Problem

Residual addition requires:
```

same height
same width
same channel count

```

But downsampling and channel expansion break this.

---

### 5.2 Projection Shortcut (1x1 Convolution)

When shapes do not match, ResNet uses a **projection shortcut**:

```

1x1 Conv with stride

```

This:
- Adjusts channel count
- Matches spatial resolution
- Preserves alignment

Important rule:
- Use projection **only when necessary**
- Otherwise, use identity shortcut

This preserves the theoretical benefit of residual learning.

---

## 6. Stride Placement Nuances

Important nuance:
- Stride is applied in **only one convolution per block**
- Typically the 3x3 convolution

Never:
- Apply stride to all convolutions
- Use pooling inside bottleneck blocks

---

## 7. Padding Choices Explained

### 7.1 conv1 Padding = 3

conv1 uses:
```

7x7 kernel, stride = 2, padding = 3

```

Reason:
- Centers the convolution
- Prevents discarding border information
- Produces clean halving of spatial size

---

### 7.2 MaxPool Padding = 1

MaxPool uses:
```

3x3 kernel, stride = 2, padding = 1

```

Without padding:
- Output size would be misaligned
- Feature maps would shrink incorrectly

Padding ensures:
- Exact halving of resolution
- Consistent spatial alignment

---

## 8. Global Average Pooling

### 8.1 What It Does

Global average pooling:
- Averages **over spatial dimensions**
- Does **not** change channel count

Example:
```

7x7x2048 → 1x1x2048

```

Channels remain unchanged.

---

### 8.2 Why It Is Used

Benefits:
- Reduces overfitting
- Removes need for large fully connected layers
- Allows variable input sizes

ResNet uses:
```

AdaptiveAvgPool2d((1, 1))

```

---

## 9. Flattening Before Fully Connected Layer

After global average pooling:
- Output shape is `(B, 2048, 1, 1)`
- Must be flattened to `(B, 2048)`

Skipping flattening will cause runtime errors.

---

## 10. Fully Connected Layer

For ImageNet:
```

Linear(2048 → 1000)

```

Softmax is **not** included in the model:
- `CrossEntropyLoss` applies it internally
- Improves numerical stability

---

## 11. Why `bias=False` in Convolutions

When using BatchNorm after convolution:
- Bias term becomes redundant
- BatchNorm already includes a learnable shift

Using `bias=False`:
- Reduces parameter count
- Matches original ResNet design
- Improves numerical stability

---

## 12. ResNet Stage Summary

<img width="545" height="246" alt="image" src="https://github.com/user-attachments/assets/3828480b-f55f-44f4-a24a-428c56bee702" />

---

## 13. Final Takeaways

- ResNet solves optimization issues, not just gradient flow
- Identity shortcuts are fundamental, not optional
- Bottlenecks reduce channels, not spatial size
- Downsampling is rare and deliberate
- Projection shortcuts are used only when necessary
- Small padding and stride mistakes break the architecture
- Correct ResNet implementations are subtle and precise

---


## imp stuff: 
- adv of using residual or skip connections is that in any layer reduces performace then it tends to get skipped by regularisation
- key observation was that as number of layers increased the problem of vanishing/exploding gradient came in. 

- bottleneck: downsample -> process -> rescale back? 
- downsample (decreasing resolution): no padding, stride > 1
- maintaining: for 3x3, padding = 1 needed to preserve size. stride = 1.
- uncreasing (upsampling): 

- inside the block there's no change in input size at all. 
- stride=2 halves spatial size
- stride=1 keeps it
- residual connection has problem with size, needs to be fixed with a 1x1 convolution
- we need bottlenecks channel because in channels not always out channel / 2
- conv2_x NEVER downsamples spatially, stride = 1 always
- always, only the first block of each bottleneck has stride = 2 (downsampling purposes), rest all have 1
- in conv1 padding=3, so that convolution is centered and doesn't discard border information
- global avg pooling averages over spatial dimensions not channels
- after the adaptiveavgpool, we must flatten the layer
- bias=False means that the layer's operation will not include addition of a separate bias term to the result of conv