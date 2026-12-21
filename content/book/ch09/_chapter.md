# Chapter 9: CNNs & Computer Vision

This chapter builds computer vision from the ground up: how a convolution works, how architectures grew from LeNet to ViT, and how to reuse, augment, detect, segment and explain.
After it, you can design and debug a CNN, fine-tune a pretrained model on a small dataset, pick a detector or segmenter, and check what your model actually looks at.

```mermaid
flowchart LR
    accTitle: Chapter 9: CNNs & Computer Vision
    accDescr: Flowchart: 1. CNN Building Blocks convolution, stride, padding pooling, receptive field; 2. Architecture Evolution VGG 3×3 kernels ResNet skip connections ViT, ConvNeXt; 3. ...
  S1["1. CNN Building Blocks<br/>convolution, stride, padding<br/>pooling, receptive field"] --> S2["2. Architecture Evolution<br/>VGG 3×3 kernels<br/>ResNet skip connections<br/>ViT, ConvNeXt"]
  S2 --> S3["3. Transfer Learning<br/>feature extraction<br/>gradual unfreezing<br/>frozen BatchNorm"]
  S3 --> S4["4. Image Augmentation<br/>does the label survive?<br/>CutMix, MixUp<br/>RandAugment, TTA"]
  S4 --> S5["5. Detection & Segmentation<br/>IoU, anchors, NMS<br/>YOLO, DETR<br/>U-Net, Mask R-CNN"]
  S5 --> S6["6. Modern Vision<br/>ViT, Swin<br/>CLIP, DINOv2, SAM<br/>foundation models"]
  S6 --> S7["7. Interpretability<br/>saliency, Grad-CAM<br/>occlusion, TCAV"]
  S7 --> S8["8. Nice to Know<br/>flow, tracking, pose<br/>video, search, 3D"]
```

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="Map of chapter 9. CNN building blocks lead to architectures. Architectures give backbones to detection and segmentation, pretrained weights to transfer learning, and ViT to modern vision. Modern foundation models are adapted with transfer learning. Transfer learning pairs with augmentation for small data. Detections feed tracking and other topics in nice to know. Modern vision attention maps link to interpretability."><title>Map of chapter 9. CNN building blocks lead to architectures. Architectures give backbones to detection and segmentation, pretrained weights to transfer learning, and ViT to modern vision. Modern foundation models are adapted with transfer learning. Transfer learning pairs with augmentation for small data. Detections feed tracking and other topics in nice to know. Modern vision attention maps link to interpretability.</title><desc>Sections 1 and 2 build the network; 3 to 8 reuse it, and the arrows show which idea each section borrows from another.</desc>
<defs><marker id="b0900a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0900b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="172" y="20" width="136" height="44" rx="5"/><text class="s" x="240" y="38" text-anchor="middle">1 CNN blocks</text><text class="s m" x="240" y="56" text-anchor="middle">conv, pool, RF</text>
<rect class="bxa" x="172" y="100" width="136" height="44" rx="5"/><text class="s" x="240" y="118" text-anchor="middle">2 Architectures</text><text class="s m" x="240" y="136" text-anchor="middle">VGG→ResNet→ViT</text>
<rect class="bx" x="20" y="200" width="136" height="44" rx="5"/><text class="s" x="88" y="218" text-anchor="middle">5 Detect, segment</text><text class="s m" x="88" y="236" text-anchor="middle">IoU, NMS, U-Net</text>
<rect class="bx" x="172" y="200" width="136" height="44" rx="5"/><text class="s" x="240" y="218" text-anchor="middle">3 Transfer</text><text class="s m" x="240" y="236" text-anchor="middle">fine-tune, freeze</text>
<rect class="bx" x="324" y="200" width="136" height="44" rx="5"/><text class="s" x="392" y="218" text-anchor="middle">6 Modern vision</text><text class="s m" x="392" y="236" text-anchor="middle">CLIP, DINOv2, SAM</text>
<rect class="bx" x="20" y="300" width="136" height="44" rx="5"/><text class="s" x="88" y="318" text-anchor="middle">8 Nice to know</text><text class="s m" x="88" y="336" text-anchor="middle">flow, tracks, 3D</text>
<rect class="bx" x="172" y="300" width="136" height="44" rx="5"/><text class="s" x="240" y="318" text-anchor="middle">4 Augmentation</text><text class="s m" x="240" y="336" text-anchor="middle">CutMix, MixUp</text>
<rect class="bxo" x="324" y="300" width="136" height="44" rx="5"/><text class="s" x="392" y="318" text-anchor="middle">7 Interpret</text><text class="s m" x="392" y="336" text-anchor="middle">Grad-CAM, TCAV</text>
<path class="la" d="M240,64 V98" marker-end="url(#b0900b)"/><text class="s ac" x="248" y="86">blocks</text>
<path class="la" d="M210,144 L92,198" marker-end="url(#b0900b)"/><text class="s ac" x="128" y="166" text-anchor="end">backbones</text>
<path class="la" d="M240,144 V198" marker-end="url(#b0900b)"/><text class="s ac" x="246" y="176">pretrained</text>
<path class="la" d="M270,144 L388,198" marker-end="url(#b0900b)"/><text class="s ac" x="352" y="166">ViT</text>
<path class="ln" d="M88,244 V298" marker-end="url(#b0900a)"/><text class="s m" x="94" y="276">detections</text>
<path class="ln" d="M240,244 V298" marker-end="url(#b0900a)"/><text class="s m" x="182" y="276">small</text><text class="s m" x="182" y="290">data</text>
<path class="ln" d="M392,244 V298" marker-end="url(#b0900a)"/><text class="s m" x="398" y="276">attention</text>
<path class="ln dash" d="M340,244 V264 H290 V248" marker-end="url(#b0900a)"/><text class="s m" x="315" y="282" text-anchor="middle">adapt</text>
</svg>
<figcaption>Sections 1 and 2 build the network; 3 to 8 reuse it, and the arrows show which idea each section borrows from another.</figcaption>
</figure>
