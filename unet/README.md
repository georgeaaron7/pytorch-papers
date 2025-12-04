# U-Net

this file is for my quick reference / revision whenever required.


<img width="1555" height="1036" alt="image" src="https://github.com/user-attachments/assets/a720b26d-4e0c-4f5a-897a-4adfe9bda43f" />

```U-Net: Convolutional Networks for Biomedical Image Segmentation```

## imp stuff: 
- upsampling block uses ```nn.ConvTranspose2d```. In it, out_channels is always half of in_channels because the residual connection is going to be concatinated with it.


## doubleconv (repeated everywhere)
- 2 × conv2d(3×3, stride=1, padding=1) + relu  
- preserves spatial size  
- pattern: `conv(in → out) → relu → conv(out → out) → relu`

## downsample block
inputs →  
1. doubleconv(in → out)  
2. save output = **skip**  
3. maxpool(2×2, stride=2) → **down**  
returns `(skip, down)`  

blocks:  
- d1: 1→64  
- d2: 64→128  
- d3: 128→256  
- d4: 256→512  

## bottleneck
- doubleconv(512 → 1024)


## upsample block
inputs: (x_from_decoder, skip_from_encoder)  
1. convtranspose2d(in_ch, in_ch/2, 2×2, stride=2)  
2. concat with skip → channels double  
3. doubleconv(concat_ch → out_ch)

blocks:  
- u1: 1024→512 (concat: 512 + 512)  
- u2: 512→256 (concat: 256 + 256)  
- u3: 256→128 (concat: 128 + 128)  
- u4: 128→64  (concat: 64 + 64)

## output layer
- conv2d(64 → num_classes, 1×1)  
- per-pixel classification