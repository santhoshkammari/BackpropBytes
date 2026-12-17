# Chapter 9: CNNs & Computer Vision

This chapter builds computer vision from the ground up: how a convolution works, how architectures grew from LeNet to ViT, and how to reuse, augment, detect, segment and explain.
After it, you can design and debug a CNN, fine-tune a pretrained model on a small dataset, pick a detector or segmenter, and check what your model actually looks at.

```mermaid
flowchart LR
  S1["1. CNN Building Blocks<br/>convolution, stride, padding<br/>pooling, receptive field"] --> S2["2. Architecture Evolution<br/>VGG 3×3 kernels<br/>ResNet skip connections<br/>ViT, ConvNeXt"]
  S2 --> S3["3. Transfer Learning<br/>feature extraction<br/>gradual unfreezing<br/>frozen BatchNorm"]
  S3 --> S4["4. Image Augmentation<br/>does the label survive?<br/>CutMix, MixUp<br/>RandAugment, TTA"]
  S4 --> S5["5. Detection & Segmentation<br/>IoU, anchors, NMS<br/>YOLO, DETR<br/>U-Net, Mask R-CNN"]
  S5 --> S6["6. Modern Vision<br/>ViT, Swin<br/>CLIP, DINOv2, SAM<br/>foundation models"]
  S6 --> S7["7. Interpretability<br/>saliency, Grad-CAM<br/>occlusion, TCAV"]
  S7 --> S8["8. Nice to Know<br/>flow, tracking, pose<br/>video, search, 3D"]
```
