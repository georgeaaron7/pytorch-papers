# VGGNet

this file is for my quick reference / revision whenever required. 

<img width="1375" height="761" alt="image" src="https://github.com/user-attachments/assets/7368bb60-d843-46ed-9224-02509defd235" />


## high-level overview

- deep cnn for image classification (typically imagenet, 1000 classes).
- input: rgb images of shape `3 x 224 x 224`.
- output: logits of shape `batch_size x num_classes` (default `1000`).
- structure:
  - convolutional feature extractor (13 conv layers + 5 maxpools).
  - fully connected classifier (3 linear layers).

## architecture definition

- `vgg_types` dictionary specifies different variants (vgg11/13/16/19).
- each list element:
  - `int` → conv block with that many output channels.
  - `'m'` → maxpool layer (`2x2`, stride `2`).
- vgg16 configuration:

```
[64, 64, 'm',
 128, 128, 'm',
 256, 256, 256, 'm',
 512, 512, 512, 'm',
 512, 512, 512, 'm']
```

## convolutional layers

- constructed by `create_conv_layers(architecture)`:

for each element `x` in the architecture list:
- if `x` is `int`:
  - `conv2d(in_channels, out_channels=x, kernel_size=3, stride=1, padding=1)`
  - `batchnorm2d(x)`
  - `relu`
  - update `in_channels = x`
- if `x == 'm'`:
  - `maxpool2d(kernel_size=2, stride=2)`

result:
- 5 maxpools in total.
- spatial size progression for `224 x 224` input:
  - `224 -> 112 -> 56 -> 28 -> 14 -> 7`
- final conv output shape: `batch_size x 512 x 7 x 7`.

## fully connected layers

- after conv part:
  - flatten: `x = x.reshape(batch_size, -1)` → `512 * 7 * 7 = 25088` features.
- classifier (`self.fcs`):

```
linear(25088, 4096)
relu
dropout(p=0.5)
linear(4096, 4096)
relu
dropout(p=0.5)
linear(4096, num_classes)   # default num_classes = 1000
```

- output shape: `batch_size x num_classes`.

## forward pass summary

1. `x = self.conv_layers(x)`  
   - run through all conv + relu + bn + maxpool layers.
2. `x = x.reshape(x.shape[0], -1)`  
   - flatten to `batch_size x 25088`.
3. `x = self.fcs(x)`  
   - pass through 3 linear layers with relu and dropout.
4. return logits of shape `batch_size x num_classes`.