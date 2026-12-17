import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
import timm


class ResNetClassifier(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        self.channel_adapter = nn.Conv2d(1, 3, kernel_size=1)
        self.backbone = tvm.resnet101(pretrained=pretrained)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x):
        x = self.channel_adapter(x)
        return None, self.backbone(x)


class SwinBClassifier(nn.Module):
    def __init__(self, num_classes, img_size=None, pretrained=True):
        super().__init__()
        self.channel_adapter = nn.Conv2d(1, 3, kernel_size=1)
        kwargs = dict(pretrained=pretrained, in_chans=3, num_classes=num_classes)
        if img_size is not None:
            kwargs["img_size"] = img_size
        self.backbone = timm.create_model("swinv2_base_window8_256", **kwargs)

    def forward(self, x):
        x = self.channel_adapter(x)
        return None, self.backbone(x)


class ViTClassifier(nn.Module):
    def __init__(self, num_classes, img_size=None, pretrained=True):
        super().__init__()
        self.channel_adapter = nn.Conv2d(1, 3, kernel_size=1)
        kwargs = dict(pretrained=pretrained, in_chans=3, num_classes=num_classes)
        if img_size is not None:
            kwargs["img_size"] = img_size
        self.backbone = timm.create_model("vit_base_patch16_224", **kwargs)

    def forward(self, x):
        x = self.channel_adapter(x)
        return None, self.backbone(x)


class UNetClassifier(nn.Module):
    def __init__(self, num_classes, use_decoder=True):
        super().__init__()
        self.use_decoder = use_decoder

        def conv_block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=3, padding=1),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        def upsample_block(cin, cout):
            return nn.Sequential(
                nn.ConvTranspose2d(cin, cout, kernel_size=2, stride=2),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        self.encoder1 = conv_block(1, 64)
        self.encoder2 = conv_block(64, 128)
        self.encoder3 = conv_block(128, 256)
        self.encoder4 = conv_block(256, 512)
        self.bottleneck = conv_block(512, 1024)

        if self.use_decoder:
            self.upconv4 = upsample_block(1024, 512)
            self.decoder4 = conv_block(1024, 512)
            self.upconv3 = upsample_block(512, 256)
            self.decoder3 = conv_block(512, 256)
            self.upconv2 = upsample_block(256, 128)
            self.decoder2 = conv_block(256, 128)
            self.upconv1 = upsample_block(128, 64)
            self.decoder1 = conv_block(128, 64)
            self.final_conv = nn.Conv2d(64, 1, kernel_size=1)

        self.global_pooling = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(1024, num_classes)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        e1 = self.encoder1(x)
        e2 = self.encoder2(F.max_pool2d(e1, 2, 2))
        e3 = self.encoder3(F.max_pool2d(e2, 2, 2))
        e4 = self.encoder4(F.max_pool2d(e3, 2, 2))
        b = self.bottleneck(F.max_pool2d(e4, 2, 2))

        pooled = self.global_pooling(b).flatten(1)
        logits = self.fc(self.dropout(pooled))

        if not self.use_decoder:
            return None, logits

        d4 = F.interpolate(self.upconv4(b), size=e4.shape[2:])
        d4 = self.decoder4(torch.cat([d4, e4], dim=1))
        d3 = F.interpolate(self.upconv3(d4), size=e3.shape[2:])
        d3 = self.decoder3(torch.cat([d3, e3], dim=1))
        d2 = F.interpolate(self.upconv2(d3), size=e2.shape[2:])
        d2 = self.decoder2(torch.cat([d2, e2], dim=1))
        d1 = F.interpolate(self.upconv1(d2), size=e1.shape[2:])
        recon = self.final_conv(self.decoder1(torch.cat([d1, e1], dim=1)))

        return recon, logits


def build_model(name, num_classes, img_size=None, use_decoder=True, pretrained=True):
    if name == "resnet":
        return ResNetClassifier(num_classes, pretrained=pretrained)
    if name == "swinb":
        return SwinBClassifier(num_classes, img_size=img_size, pretrained=pretrained)
    if name == "vit":
        return ViTClassifier(num_classes, img_size=img_size, pretrained=pretrained)
    if name == "unet":
        return UNetClassifier(num_classes, use_decoder=use_decoder)
    raise ValueError(f"unknown model: {name}")
