import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import register
from .sam3.build_sam3 import build_sam3_image_encoder_only

logger = logging.getLogger(__name__)
from .iou_loss import IOU, DiceBoundaryLoss

class BBCEWithLogitLoss(nn.Module):
    '''
    Balanced BCEWithLogitLoss
    '''
    def __init__(self):
        super(BBCEWithLogitLoss, self).__init__()

    def forward(self, pred, gt):
        eps = 1e-10
        count_pos = torch.sum(gt) + eps
        count_neg = torch.sum(1. - gt)
        ratio = count_neg / count_pos
        w_neg = count_pos / (count_pos + count_neg)

        bce1 = nn.BCEWithLogitsLoss(pos_weight=ratio)
        loss = w_neg * bce1(pred, gt)

        return loss

def _iou_loss(pred, target):
    pred = torch.sigmoid(pred)
    inter = (pred * target).sum(dim=(2, 3))
    union = (pred + target).sum(dim=(2, 3)) - inter
    iou = 1 - (inter / (union + 1e-6))

    return iou.mean()


class SegFormerMLPHead(nn.Module):
    """
    SegFormer-style lightweight MLP decoder head for binary segmentation.
    Takes multi-scale FPN features, unifies channels with 1×1 Conv,
    concatenates, and classifies.
    
    Designed to replace SAM's MaskDecoder for simple binary segmentation tasks
    where prompt-based decoding is unnecessary.
    """
    def __init__(self, in_channels_list, channels=256, num_classes=1):
        """
        Args:
            in_channels_list: list of int, channel dims for each input level
            channels: int, unified channel dim after 1×1 conv
            num_classes: int, number of output classes (1 for binary seg)
        """
        super().__init__()
        self.num_inputs = len(in_channels_list)
        
        # 1×1 conv to unify channels for each input level
        self.convs = nn.ModuleList()
        for in_ch in in_channels_list:
            self.convs.append(nn.Sequential(
                nn.Conv2d(in_ch, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            ))
        
        # Fusion conv after concatenation
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(channels * self.num_inputs, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        
        # Classification head
        self.cls_seg = nn.Conv2d(channels, num_classes, kernel_size=1)
    
    def forward(self, inputs):
        """
        Args:
            inputs: list of [B, C, H_i, W_i] tensors (multi-scale FPN features)
        Returns:
            [B, num_classes, H_max, W_max] logits at highest input resolution
        """
        # Find the largest spatial size (first element = highest res)
        target_size = inputs[0].shape[2:]
        
        outs = []
        for i, x in enumerate(inputs):
            x = self.convs[i](x)
            if x.shape[2:] != target_size:
                x = F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)
            outs.append(x)
        
        out = self.fusion_conv(torch.cat(outs, dim=1))
        out = self.cls_seg(out)
        return out


@register('sam')
class SAM(nn.Module):
    def __init__(self, inp_size=None, encoder_mode=None, loss=None,
                 use_high_res_features_in_sam=True, boundary_weight=0.5, **kwargs):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.embed_dim = encoder_mode['embed_dim']

        self.image_encoder = build_sam3_image_encoder_only()

        self.prompt_embed_dim = encoder_mode['prompt_embed_dim']
        self.use_high_res_features_in_sam = use_high_res_features_in_sam
        self.num_feature_levels = 3 if use_high_res_features_in_sam else 1

        # SegFormer MLP Head: lightweight decoder for binary segmentation
        # All FPN output levels are 256ch (= prompt_embed_dim)
        self.seg_head = SegFormerMLPHead(
            in_channels_list=[self.prompt_embed_dim] * self.num_feature_levels,
            channels=256,
            num_classes=1,
        )



        self.boundary_weight = boundary_weight
        self.loss_mode = loss
        if self.loss_mode == 'bce':
            self.criterionBCE = torch.nn.BCEWithLogitsLoss()

        elif self.loss_mode == 'bbce':
            self.criterionBCE = BBCEWithLogitLoss()

        elif self.loss_mode == 'iou':
            self.criterionBCE = torch.nn.BCEWithLogitsLoss()
            self.criterionIOU = IOU()
            self.criterionBoundary = DiceBoundaryLoss(kernel_size=3)

        self.inp_size = inp_size

    def forward(self, input, gt_mask=None):
        self.input = input.to(self.device)
        if gt_mask is not None:
            self.gt_mask = gt_mask.to(self.device)

        # 1. Run Image Encoder → multi-scale FPN features
        features = self.image_encoder(self.input)
        feature_maps = features["backbone_fpn"][-self.num_feature_levels:]

        # 2. SegFormer MLP Head → [B, 1, H_feat, W_feat]
        low_res_masks = self.seg_head(feature_maps)

        # 3. Upscale to original resolution
        self.pred_mask = self.postprocess_masks(low_res_masks, self.inp_size, self.inp_size)

        # 4. Compute loss or return prediction
        if gt_mask is not None:
            loss_G = self.criterionBCE(self.pred_mask, self.gt_mask)
            if self.loss_mode == 'iou':
                loss_G += _iou_loss(self.pred_mask, self.gt_mask)
                loss_G += self.boundary_weight * self.criterionBoundary(self.pred_mask, self.gt_mask)
            self.loss_G = loss_G
            return loss_G
        else:
            return self.pred_mask


    def infer(self, input):
        # 1. Run Image Encoder → multi-scale FPN features
        features = self.image_encoder(input)
        feature_maps = features["backbone_fpn"][-self.num_feature_levels:]

        # 2. SegFormer MLP Head → [B, 1, H_feat, W_feat]
        low_res_masks = self.seg_head(feature_maps)

        # 3. Upscale to original resolution
        masks = self.postprocess_masks(low_res_masks, self.inp_size, self.inp_size)
        return masks


    def postprocess_masks(
        self,
        masks: torch.Tensor,
        input_size: int,      
        original_size: int,
    ) -> torch.Tensor:
        masks = F.interpolate(
            masks,
            (input_size, input_size),
            mode="bilinear",
            align_corners=False,
        )
        return masks
    

