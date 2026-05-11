import torch
import torch.nn as nn
import torch.nn.functional as F

###################################################################
# ########################## iou loss #############################
###################################################################
class IOU(torch.nn.Module):
    def __init__(self):
        super(IOU, self).__init__()

    def _iou(self, pred, target):
        pred = torch.sigmoid(pred)
        inter = (pred * target).sum(dim=(2, 3))
        union = (pred + target).sum(dim=(2, 3)) - inter
        iou = 1 - (inter / (union + 1e-6))

        return iou.mean()

    def forward(self, pred, target):
        return self._iou(pred, target)


###################################################################
# ################### dice boundary loss ##########################
###################################################################
class DiceBoundaryLoss(torch.nn.Module):
    
    def __init__(self, kernel_size=3):
        super(DiceBoundaryLoss, self).__init__()
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2

    def _get_boundary(self, mask):
    
        B, C, H, W = mask.shape
        mask_flat = mask.reshape(B * C, 1, H, W)
        
        dilated = F.max_pool2d(
            mask_flat, kernel_size=self.kernel_size, stride=1, padding=self.pad
        )
        
        eroded = -F.max_pool2d(
            -mask_flat, kernel_size=self.kernel_size, stride=1, padding=self.pad
        )
       
        boundary = dilated - eroded
        return boundary.reshape(B, C, H, W)

    def forward(self, pred, target):
        """
        Args:
            pred:   [B, C, H, W] logits(no sigmoid)
            target: [B, C, H, W] binary GT
        Returns:
            dice boundary loss (scalar)
        """
        pred_prob = torch.sigmoid(pred)

        
        with torch.no_grad():
            gt_boundary = self._get_boundary(target)

       
        pred_boundary = self._get_boundary(pred_prob)

        # Dice Loss
        inter = (pred_boundary * gt_boundary).sum(dim=(2, 3))
        union = pred_boundary.sum(dim=(2, 3)) + gt_boundary.sum(dim=(2, 3))
        dice_loss = 1.0 - (2.0 * inter + 1e-6) / (union + 1e-6)
        return dice_loss.mean()
