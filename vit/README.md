# Vision Transformer (ViT) Implementation

this file is for my quick reference / revision whenever required. 

an implementation of the **vision transformer** model as proposed in the paper "**an image is worth 16x16 words: transformers for image recognition at scale**" on the **mnist** dataset.

<img width="901" height="493" alt="image" src="https://github.com/user-attachments/assets/400b8835-e891-4de6-91c8-873779d2e49f" />

## core: 
the vit treats an image as a sequence of image patches, similar to how a standard transformer treats a sequence of words.

1.  **patching:** the image is divided into non-overlapping patches (our "words").
2.  **linear embedding:** each patch is flattened and linearly projected into a vector of size $d$ (our `embedding_dim`).
3.  **position & class tokens:** a special, learnable **[class] token** is prepended to the sequence of patch embeddings. **positional embeddings** are added to the patch and class tokens to retain spatial information (since mha is permutation-invariant).
4.  **transformer encoder:** the resulting sequence is fed through a stack of standard transformer encoder blocks (alternating multi-head attention and mlp blocks, both with residual connections and layer normalization).
5.  **classification:** only the output corresponding to the **[class] token** is used for final classification, passed through a small mlp head.

---

## implementation details (slightly diff from paper, tweaked to fit MNIST dataset)

| parameter | value | description |
| :--- | :--- | :--- |
| `img_size` | 28 | mnist image dimension. |
| `patch_size` | 7 | patch dimension, leads to $(28/7)^2 = 16$ patches. |
| `num_patches` | 16 | the length of the input sequence *before* the class token. |
| `embedding_dim` | 64 | the dimension $d$ of all tokens (patches, class, position). |
| `attention_heads` | 4 | number of heads in multi-head attention. |
| `transformer_blocks` | 4 | the number of encoder layers $l$ stacked. |
| `mlp_hidden_nodes` | 128 | the size of the hidden layer in the feed-forward part of the encoder. |

--- 

### 1. `patch_embedding` class

this is where the image-to-sequence transformation happens.

| step | transformation | key point / code observation |
| :--- | :--- | :--- |
| **conv2d** | $(b, 1, 28, 28) \rightarrow (b, 64, 4, 4)$ | uses a $\text{kernel/stride size} = 7$. the output channels equal the embedding dimension (64). this single convolution performs both **patching** and **linear projection**. |
| **flatten** | $(b, 64, 4, 4) \rightarrow (b, 64, 16)$ | flattens the $4 \times 4$ spatial dimensions into 16 (the number of patches). |
| **transpose** | $(b, 64, 16) \rightarrow (b, 16, 64)$ | crucial step: sequence of length 16 with embedding dim 64. **batch-first format** $(b, L, d)$ is required for multiheadattention when $\text{batch-first}=\text{true}$. |

### 2. `vision_transformer` class

this module handles the token preparation and full model structure.

* **learnable parameters:**
    * `self.cls_token`: a single vector of size $(1, 1, 64)$, which gets prepended to every batch element.
    * `self.position_embedding`: a vector of size $(1, 17, 64)$, where $17 = \text{num patches} + 1$ (for the `cls_token`). this is simply added to the token sequence.
* **forward step implementation points:**
    * `class_tokens = self.cls_token.expand(b, -1, -1)`: expands the single `cls_token` to match the current batch size $b$.
    * `x = torch.cat((class_tokens, x), dim=1)`: concatenates the class token **before** the patch embeddings (dim 1 is the sequence dimension).
    * `x = x + self.position_embedding`: positional embedding is added.
    * `x = x[:,0]`: **critical step.** after all transformer blocks, we only extract the first token (index 0), which is the **[class] token** that aggregates global information. this is what is fed to the classification head.

### 3. `transformer_encoder` class

a standard transformer encoder block.

* **key implementation points:**
    * `multihead_attention = nn.multiheadattention(..., batch-first=true)`: setting $\text{batch\-first}=\text{true}$ simplifies the input/output format to $(b, L, d)$, avoiding manual transposes.
    * **residual connection and layer norm:** the order is pre-norm (layer norm applied *before* the operation) as seen in later transformer variants:
        1.  `x = x + multihead_attention(...)` (after pre-norm and attention)
        2.  `x = x + mlp(...)` (after pre-norm and mlp)

---

## common mistakes 

| area | issue / observation | resolution / code snippet |
| :--- | :--- | :--- |
| **dimensionality** | the transition from $(b, c, h, w)$ to $(b, L, d)$ is tricky. | `x = x.flatten(2); x = x.transpose(1,2)` in `patchembedding`. |
| **mha input format** | `nn.multiheadattention` defaults to $L \times b \times d$. | set $\text{batch\-first}=\text{true}$ to use the standard $(b, L, d)$ format. |
| **cls token** | the single `cls_token` must be expanded to match the batch size. | `class_tokens = self.cls_token.expand(b, -1, -1)` |
| **output** | only the aggregated class token is used for classification. | `x = x[:,0]` in `visiontransformer.forward()`, which extracts the token at index 0 (the `cls_token`). |
| **device handling**| ensures all tensors (data, model, learnable params) are on the same device (e.g., mps). | `model = visiontransformer().to(device)` and `images, labels = images.to(device), labels.to(device)`. |

---

## implementational summary

1.  **data:** load mnist and apply `transforms.totensor()`.
2.  **patching (`patchembedding`):** define a `nn.conv2d` with $\text{kernel/stride size} = \text{patch\-size}$ and $\text{out\-channels} = \text{embedding\-dim}$ to combine patching and embedding into one step.
3.  **encoder block (`transformerencoder`):** define a standard transformer block with two residual paths: $\text{mha} \rightarrow \text{add \ norm} \rightarrow \text{mlp} \rightarrow \text{add \ norm}$. use **pre-norm**.
4.  **full model (`visiontransformer`):**
    * instantiate **learnable** `cls_token` and `position_embedding` as `nn.parameter`.
    * in `forward()`, append the expanded `cls\_token`, add the `position\_embedding`, pass through `transformer\_blocks`.
    * **extract** the class token: `x = x[:,0]`.
    * pass the class token to the `mlp\_head` for final classification.
5.  **training:** use standard cross entropy loss and an adam optimizer.