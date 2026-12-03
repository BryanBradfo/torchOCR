"""Backbone networks for torchocr detectors and recognizers."""

from .mobilenet_v3 import MobileNetV3
from .pp_lcnet_v4 import PPLCNetV4
from .resnet_vd import ResNetVd

__all__ = ["MobileNetV3", "PPLCNetV4", "ResNetVd"]
