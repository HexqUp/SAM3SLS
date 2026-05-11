# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

__version__ = "0.1.0"

def build_sam3_image_model(*args, **kwargs):
    from models.model_builder import build_sam3_image_model as _build
    return _build(*args, **kwargs)

__all__ = ["build_sam3_image_model"]
