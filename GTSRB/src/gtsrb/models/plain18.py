"""Plain-18 (E6): ResNet-18 bỏ phép cộng và các shortcut 1x1, mọi thứ khác giữ nguyên."""
from gtsrb.models.resnet18 import ResNet18


def Plain18(num_classes: int = 43) -> ResNet18:
    return ResNet18(num_classes, skip=False)
