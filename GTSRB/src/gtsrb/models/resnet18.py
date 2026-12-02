"""ResNet-18 kiểu CIFAR cho ảnh 64x64 (B). skip=False cho ra Plain-18.

Vào (B,3,64,64) đã chuẩn hóa
  stem: conv3x3 s1 -> BN -> ReLU -> MaxPool(3,2,1)      -> 64x32x32
  layers[0..3]: mỗi stage 2 BasicBlock, stride 1,2,2,2    -> 64x32x32, 128x16x16, 256x8x8, 512x4x4
  head: GAP -> Linear(512, num_classes)
Grad-CAM lấy model.net.layers[-1] (stage cuối, 512x4x4).
"""
import torch.nn as nn


class BasicBlock(nn.Module):
    """Hai conv 3x3. skip=True: cộng đầu vào (qua shortcut 1x1 nếu đổi kích thước). skip=False: bỏ hẳn phép cộng."""

    def __init__(self, cin, cout, stride=1, skip=True):
        super().__init__()
        self.skip = skip
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = None
        if skip and (stride != 1 or cin != cout):
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.skip:
            out = out + (x if self.shortcut is None else self.shortcut(x))
        return self.relu(out)


class ResNet18(nn.Module):
    WIDTHS = (64, 128, 256, 512)
    STRIDES = (1, 2, 2, 2)

    def __init__(self, num_classes: int = 43, skip: bool = True):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        stages, cin = [], 64
        for w, s in zip(self.WIDTHS, self.STRIDES):
            stages.append(nn.Sequential(BasicBlock(cin, w, s, skip), BasicBlock(w, w, 1, skip)))
            cin = w
        self.layers = nn.Sequential(*stages)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, num_classes))

        for m in self.modules():  # khởi tạo He cho conv, BN bắt đầu là phép đồng nhất
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.head(self.layers(self.stem(x)))
