"""The three networks this project needs: a small CNN, a U-Net, and torchvision backbones."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SmallCNN(nn.Module):
    """Four conv blocks from scratch. The baseline every pretrained model must beat."""

    def __init__(self, num_classes=37, width=32):
        super().__init__()
        widths = [width, width * 2, width * 4, width * 8]
        blocks, cin = [], 3
        for cout in widths:
            blocks += [conv_block(cin, cout), nn.MaxPool2d(2)]
            cin = cout
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                 nn.Dropout(0.2), nn.Linear(widths[-1], num_classes))

    def forward(self, x):
        return self.head(self.features(x))


class UNet(nn.Module):
    """Four down stages, a bottleneck, four up stages with skip concatenation."""

    def __init__(self, num_classes=3, base=32):
        super().__init__()
        w = [base, base * 2, base * 4, base * 8]
        self.down1, self.down2 = conv_block(3, w[0]), conv_block(w[0], w[1])
        self.down3, self.down4 = conv_block(w[1], w[2]), conv_block(w[2], w[3])
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = conv_block(w[3], w[3] * 2)
        self.up4 = nn.ConvTranspose2d(w[3] * 2, w[3], 2, 2)
        self.dec4 = conv_block(w[3] * 2, w[3])
        self.up3 = nn.ConvTranspose2d(w[3], w[2], 2, 2)
        self.dec3 = conv_block(w[2] * 2, w[2])
        self.up2 = nn.ConvTranspose2d(w[2], w[1], 2, 2)
        self.dec2 = conv_block(w[1] * 2, w[1])
        self.up1 = nn.ConvTranspose2d(w[1], w[0], 2, 2)
        self.dec1 = conv_block(w[0] * 2, w[0])
        self.out = nn.Conv2d(w[0], num_classes, 1)

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(self.pool(d1))
        d3 = self.down3(self.pool(d2))
        d4 = self.down4(self.pool(d3))
        b = self.bottleneck(self.pool(d4))
        u = self.dec4(torch.cat([self.up4(b), d4], 1))
        u = self.dec3(torch.cat([self.up3(u), d3], 1))
        u = self.dec2(torch.cat([self.up2(u), d2], 1))
        u = self.dec1(torch.cat([self.up1(u), d1], 1))
        return self.out(u)


def classifier(name, num_classes=37, pretrained=True):
    weights = "DEFAULT" if pretrained else None
    if name == "small":
        return SmallCNN(num_classes)
    if name == "resnet18":
        m = models.resnet18(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=weights)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    elif name == "convnext_tiny":
        m = models.convnext_tiny(weights=weights)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
    elif name == "vit_b_16":
        m = models.vit_b_16(weights=weights)
        m.heads.head = nn.Linear(m.heads.head.in_features, num_classes)
    else:
        raise ValueError(f"unknown backbone {name}")
    return m


def head_of(model, name):
    """The final linear layer, whatever the backbone wraps it in."""
    if name == "small":
        return model.head[-1]
    if name == "resnet18":
        return model.fc
    if name == "mobilenet_v3_large":
        return model.classifier[3]
    if name == "convnext_tiny":
        return model.classifier[2]
    if name == "vit_b_16":
        return model.heads.head
    raise ValueError(name)


def freeze_backbone(model, name):
    for p in model.parameters():
        p.requires_grad = False
    for p in head_of(model, name).parameters():
        p.requires_grad = True


def target_layer(model, name):
    """Where Grad-CAM reads: the last stage with spatial structure."""
    if name == "vit_b_16":
        return model.encoder.layers[-1]
    if name.startswith("resnet"):
        return model.layer4[-1]
    return model.features[-1]


class Features:
    """Penultimate features: hook the input of the final linear layer."""

    def __init__(self, model, name):
        self.model, self.out = model, None
        head_of(model, name).register_forward_hook(self.hook)

    def hook(self, module, inputs, output):
        self.out = inputs[0]

    @torch.no_grad()
    def __call__(self, x):
        self.model(x)
        return self.out


class GradCAM:
    """Gradient-weighted class activation map, for a CNN or a ViT.

    Works by hooking one module: the last conv stage, or the last ViT block.
    ViT tokens are folded back into a square grid (the CLS token is dropped).
    """

    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(self._forward)
        layer.register_full_backward_hook(self._backward)

    def _forward(self, module, inputs, output):
        self.acts = output

    def _backward(self, module, grad_in, grad_out):
        self.grads = grad_out[0]

    @staticmethod
    def _grid(a):
        if a.dim() == 4:
            return a
        a = a[:, 1:]  # drop the CLS token
        side = int(round(a.shape[1] ** 0.5))
        return a.transpose(1, 2).reshape(a.shape[0], a.shape[2], side, side)

    def __call__(self, x, cls=None):
        self.model.eval()
        self.model.zero_grad()
        logits = self.model(x)
        cls = logits.argmax(1) if cls is None else cls
        logits.gather(1, cls[:, None]).sum().backward()
        weight = self._grid(self.grads).mean((2, 3), keepdim=True)
        cam = (weight * self._grid(self.acts)).sum(1).relu()
        cam = F.interpolate(cam[:, None], x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam / cam.flatten(1).amax(1).clamp(min=1e-8)[:, None, None]
        return cam.detach(), cls.detach()


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
