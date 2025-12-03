# VGGNet

this file is for my quick reference / revision whenever required.

<img width="1116" height="373" alt="image" src="https://github.com/user-attachments/assets/7ae629b7-22b3-4998-9a63-030fbcea1341" />

`ImageNet Classification with Deep Convolutional Neural Networks`


## tabular summary of the architecture:

| S. No | Operations                      | In Channels | Out Channels | Kernel Size | Stride | Padding |
|:----:|----------------------------------|:-----------:|:------------:|:-----------:|:------:|:-------:|
| 1    | Conv → ReLU → (LRN) → Pool       |      3      |      96      |     11      |   4    |    0    |
| 2    | Conv → ReLU → (LRN) → Pool       |     96      |     256      |      5      |   1    |    2    |
| 3    | Conv → ReLU                      |    256      |     384      |      3      |   1    |    1    |
| 4    | Conv → ReLU                      |    384      |     384      |      3      |   1    |    1    |
| 5    | Conv → ReLU → Pool               |    384      |     256      |      3      |   1    |    1    |
| 6    | FC → ReLU                        |      9216   |     4096     |      –      |   –    |    –    |
| 7    | FC → ReLU                        |      4096   |     4096     |      –      |   –    |    –    |
| 8    | FC → Output                      |      4069   |     1000     |      –      |   –    |    –    |

## stuff i missed out during implementation: 
 - out_channels was specified as number of filters in the original paper, don't go by the diagram
 - out_channels is not calculated from any formula, but it is a design parameter chosen by the authors.
 - there's relu activation at the end of each conv layer and fc layer
 - the reason whhy we use lrn instead of other better norm techniques is because they weren't invited at that time.
 - dropout = 0.5 in fc1 and fc2