import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np

from basicsr.losses.basic_loss import VGGFeatureExtractor
from basicsr.utils.registry import LOSS_REGISTRY


def extract_edge_map_tensor(img, method="sobel", eps=1e-3):
    """提取边缘图 (支持 Sobel / Canny)"""
    if method == "sobel":
        # 灰度
        gray = 0.299 * img[:,0:1,:,:] + 0.587 * img[:,1:2,:,:] + 0.114 * img[:,2:3,:,:]

        # Sobel 核
        sobel_x = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]],
                               dtype=torch.float32, device=img.device).view(1,1,3,3)
        sobel_y = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]],
                               dtype=torch.float32, device=img.device).view(1,1,3,3)

        grad_x = F.conv2d(gray, sobel_x, padding=1)
        grad_y = F.conv2d(gray, sobel_y, padding=1)
        edge = torch.sqrt(grad_x**2 + grad_y**2 + 1e-12)

        # 每个样本归一化，分母 clamp 避免放大
        B = edge.size(0)
        max_per_sample = edge.view(B, -1).max(dim=1)[0].view(B,1,1,1)
        max_per_sample = torch.clamp(max_per_sample, min=eps)
        edge = edge / max_per_sample
        return edge

    elif method == "canny":
        img_np = img.detach().cpu().numpy()
        B = img_np.shape[0]
        edges = []
        for i in range(B):
            img_i = np.transpose(img_np[i], (1,2,0))
            img_i = (img_i * 255.0).astype(np.uint8)
            gray = cv2.cvtColor(img_i, cv2.COLOR_RGB2GRAY)
            edge = cv2.Canny(gray, 100, 200).astype(np.float32) / 255.0
            edges.append(edge[None,...])
        edges = np.stack(edges, axis=0)
        return torch.from_numpy(edges).float().to(img.device)

    else:
        raise ValueError(f"Unknown edge method: {method}")

@LOSS_REGISTRY.register()
class EdgeAwarePerceptualLoss(nn.Module):
    """
    Edge-aware Loss (EA Loss) with optional text mask
    - Pixel-level 边缘监督 (L_EAP)
    - Feature-level 边缘监督 (L_EAF)
    - mask 使用方案与 MaskedCannyPerceptualLoss 一致：
        mask > 0 → 1.0
        mask = 0 → 0.5
    """

    def __init__(self,
                 layer_weights={'conv5_4': 1.0},
                 vgg_type='vgg19',
                 use_input_norm=True,
                 range_norm=False,
                 criterion='l1',
                 lambda_pix=0.5,
                 lambda_feat=0.01,
                 edge_method="sobel",
                 feature_normalize=True):

        super().__init__()
        self.layer_weights = layer_weights
        self.lambda_pix = lambda_pix
        self.lambda_feat = lambda_feat
        self.edge_method = edge_method
        self.feature_normalize = feature_normalize

        self.vgg = VGGFeatureExtractor(
            layer_name_list=list(layer_weights.keys()),
            vgg_type=vgg_type,
            use_input_norm=use_input_norm,
            range_norm=range_norm
        )

        if criterion == 'l1':
            self.criterion = nn.L1Loss(reduction='mean')
        elif criterion == 'l2':
            self.criterion = nn.MSELoss(reduction='mean')
        else:
            raise NotImplementedError(f'{criterion} not supported.')

    def forward(self, sr, hr, mask=None):
        sr = torch.clamp(sr, 0., 1.)
        hr = torch.clamp(hr, 0., 1.)

        # ---------------------
        # (0) mask 处理方式修改为：文本区域=1.0，非文本=0.5
        # ---------------------
        if mask is not None:
            mask = torch.clamp(mask, 0., 1.)
            weight_mask = (mask > 0).float() * 1.0 + (mask == 0).float() * 0.5
        else:
            weight_mask = None

        # ---------------------
        # (1) 计算边缘图
        # ---------------------
        edge_sr = extract_edge_map_tensor(sr, method=self.edge_method, eps=1e-3)
        edge_hr = extract_edge_map_tensor(hr, method=self.edge_method, eps=1e-3)

        # ---------------------
        # (2) Pixel-level edge loss
        # ---------------------
        diff_pix = edge_hr - edge_sr

        if weight_mask is not None:
            diff_pix = diff_pix * weight_mask

        loss_pix = self.criterion(diff_pix, torch.zeros_like(diff_pix)) * self.lambda_pix

        # ---------------------
        # (3) Feature-level perceptual loss
        # ---------------------
        sr_feats = self.vgg(sr)
        hr_feats = self.vgg(hr.detach())
        edge_sr_feats = self.vgg(edge_sr.repeat(1, 3, 1, 1))
        edge_hr_feats = self.vgg(edge_hr.repeat(1, 3, 1, 1))

        loss_feat = 0.
        for k in sr_feats.keys():
            sr_f = sr_feats[k] * edge_sr_feats[k]
            hr_f = hr_feats[k] * edge_hr_feats[k]

            # 特征归一化
            if self.feature_normalize:
                sr_f = F.normalize(sr_f, p=2, dim=1)
                hr_f = F.normalize(hr_f, p=2, dim=1)

            # mask 融入（与 MaskedCannyPerceptualLoss 相同）
            if weight_mask is not None:
                mask_resized = F.interpolate(
                    weight_mask, size=sr_f.shape[2:], mode='nearest'
                )
                sr_f = sr_f * mask_resized
                hr_f = hr_f * mask_resized

            loss_feat += self.criterion(sr_f, hr_f) * self.layer_weights[k]

        loss_feat *= self.lambda_feat

        # ---------------------
        # (4) 总损失
        # ---------------------
        return loss_pix + loss_feat, loss_pix, loss_feat

# @LOSS_REGISTRY.register()
# class EdgeAwarePerceptualLoss(nn.Module):
#     """
#     Edge-aware Loss (EA Loss) —— 去掉 mask 版本
#     - Pixel-level 边缘监督 (L_EAP)
#     - Feature-level 边缘监督 (L_EAF)
#     - 不再使用文本 mask
#     """
#
#     def __init__(self,
#                  layer_weights={'conv5_4': 1.0},
#                  vgg_type='vgg19',
#                  use_input_norm=True,
#                  range_norm=False,
#                  criterion='l1',
#                  lambda_pix=0.5,
#                  lambda_feat=0.01,
#                  edge_method="sobel",
#                  feature_normalize=True):
#
#         super().__init__()
#         self.layer_weights = layer_weights
#         self.lambda_pix = lambda_pix
#         self.lambda_feat = lambda_feat
#         self.edge_method = edge_method
#         self.feature_normalize = feature_normalize
#
#         self.vgg = VGGFeatureExtractor(
#             layer_name_list=list(layer_weights.keys()),
#             vgg_type=vgg_type,
#             use_input_norm=use_input_norm,
#             range_norm=range_norm
#         )
#
#         if criterion == 'l1':
#             self.criterion = nn.L1Loss(reduction='mean')
#         elif criterion == 'l2':
#             self.criterion = nn.MSELoss(reduction='mean')
#         else:
#             raise NotImplementedError(f'{criterion} not supported.')
#
#     def forward(self, sr, hr, mask=None):
#         sr = torch.clamp(sr, 0., 1.)
#         hr = torch.clamp(hr, 0., 1.)
#
#         # ---------------------
#         # (1) 计算边缘图
#         # ---------------------
#         edge_sr = extract_edge_map_tensor(sr, method=self.edge_method, eps=1e-3)
#         edge_hr = extract_edge_map_tensor(hr, method=self.edge_method, eps=1e-3)
#
#         # ---------------------
#         # (2) Pixel-level edge loss（无 mask）
#         # ---------------------
#         diff_pix = edge_hr - edge_sr
#         loss_pix = self.criterion(diff_pix, torch.zeros_like(diff_pix)) * self.lambda_pix
#
#         # ---------------------
#         # (3) Feature-level perceptual loss（无 mask）
#         # ---------------------
#         sr_feats = self.vgg(sr)
#         hr_feats = self.vgg(hr.detach())
#         edge_sr_feats = self.vgg(edge_sr.repeat(1, 3, 1, 1))
#         edge_hr_feats = self.vgg(edge_hr.repeat(1, 3, 1, 1))
#
#         loss_feat = 0.
#         for k in sr_feats.keys():
#             sr_f = sr_feats[k] * edge_sr_feats[k]
#             hr_f = hr_feats[k] * edge_hr_feats[k]
#
#             # 特征归一化
#             if self.feature_normalize:
#                 sr_f = F.normalize(sr_f, p=2, dim=1)
#                 hr_f = F.normalize(hr_f, p=2, dim=1)
#
#             # ⭐ 无 mask 融入
#             loss_feat += self.criterion(sr_f, hr_f) * self.layer_weights[k]
#
#         loss_feat *= self.lambda_feat
#
#         # ---------------------
#         # (4) 总损失
#         # ---------------------
#         return loss_pix + loss_feat, loss_pix, loss_feat





# @LOSS_REGISTRY.register()
# class EdgeAwarePerceptualLoss(nn.Module):
#     """
#     Edge-aware Loss (EA Loss) with optional text mask
#     - Pixel-level 边缘监督 (L_EAP)
#     - Feature-level 边缘监督 (L_EAF)
#     - mask 区域加权，可避免 mask 全 0 时失效
#     """
#
#     def __init__(self,
#                  layer_weights={'conv5_4': 1.0},
#                  vgg_type='vgg19',
#                  use_input_norm=True,
#                  range_norm=False,
#                  criterion='l1',
#                  lambda_pix=0.5,    # pixel loss 权重（默认比原来小）
#                  lambda_feat=0.01,  # feature loss 权重（默认比原来小）
#                  edge_method="sobel",
#                  mask_boost=1.0,    # mask 区域额外加权系数
#                  max_weight=3.0,    # mask 权重上限，避免爆炸
#                  feature_normalize=True):
#         super().__init__()
#         self.layer_weights = layer_weights
#         self.lambda_pix = lambda_pix
#         self.lambda_feat = lambda_feat
#         self.edge_method = edge_method
#         self.mask_boost = mask_boost
#         self.max_weight = max_weight
#         self.feature_normalize = feature_normalize
#
#         self.vgg = VGGFeatureExtractor(
#             layer_name_list=list(layer_weights.keys()),
#             vgg_type=vgg_type,
#             use_input_norm=use_input_norm,
#             range_norm=range_norm
#         )
#
#         if criterion == 'l1':
#             self.criterion = nn.L1Loss(reduction='mean')
#         elif criterion == 'l2':
#             self.criterion = nn.MSELoss(reduction='mean')
#         else:
#             raise NotImplementedError(f'{criterion} not supported.')
#
#     def forward(self, sr, hr, mask=None):
#         sr = torch.clamp(sr, 0., 1.)
#         hr = torch.clamp(hr, 0., 1.)
#         if mask is not None:
#             mask = torch.clamp(mask, 0., 1.)
#
#         # === 1. 提取边缘图 ===
#         edge_sr = extract_edge_map_tensor(sr, method=self.edge_method, eps=1e-3)
#         edge_hr = extract_edge_map_tensor(hr, method=self.edge_method, eps=1e-3)
#
#         # === 2. Pixel-level edge loss ===
#         diff_pix = edge_hr - edge_sr
#         if mask is not None:
#             weight = 1.0 + mask * self.mask_boost
#             weight = torch.clamp(weight, 1.0, self.max_weight)
#             diff_pix = diff_pix * weight
#         loss_pix = self.criterion(diff_pix, torch.zeros_like(diff_pix)) * self.lambda_pix
#
#         # === 3. Feature-level perceptual loss ===
#         sr_feats = self.vgg(sr)
#         hr_feats = self.vgg(hr.detach())
#         edge_sr_feats = self.vgg(edge_sr.repeat(1, 3, 1, 1))
#         edge_hr_feats = self.vgg(edge_hr.repeat(1, 3, 1, 1))
#
#         loss_feat = 0.
#         for k in sr_feats.keys():
#             sr_f = sr_feats[k] * edge_sr_feats[k]
#             hr_f = hr_feats[k] * edge_hr_feats[k]
#
#             if self.feature_normalize:
#                 sr_f = F.normalize(sr_f, p=2, dim=1)
#                 hr_f = F.normalize(hr_f, p=2, dim=1)
#
#             if mask is not None:
#                 mask_resized = F.interpolate(mask, size=sr_f.shape[2:], mode='bilinear', align_corners=False)
#                 weight = 1.0 + mask_resized * self.mask_boost
#                 weight = torch.clamp(weight, 1.0, self.max_weight)
#                 sr_f = sr_f * weight
#                 hr_f = hr_f * weight
#
#             loss_feat += self.criterion(sr_f, hr_f) * self.layer_weights[k]
#
#         loss_feat *= self.lambda_feat
#
#         return loss_pix + loss_feat,loss_pix,loss_feat





# @LOSS_REGISTRY.register()
# class EdgeAwarePerceptualLoss(nn.Module):
#     """
#     Edge + Mask 感知损失 (简化版)
#     - Pixel-level: 在 edge / mask 区域约束像素
#     - Feature-level: 在 edge / mask 区域约束感知特征
#     - 用户只需关心 edge_weight 和 mask_weight
#     """
#
#     def __init__(self,
#                  layer_weights={'conv5_4': 1.0},
#                  vgg_type='vgg19',
#                  use_input_norm=True,
#                  range_norm=False,
#                  criterion='l1',
#                  edge_weight=0.3,  # 边缘区域整体权重
#                  mask_weight=1.0   # 文本区域整体权重
#                  ):
#         super(EdgeAwarePerceptualLoss, self).__init__()
#         self.layer_weights = layer_weights
#         self.edge_weight = edge_weight
#         self.mask_weight = mask_weight
#
#         # VGG 特征提取
#         self.vgg = VGGFeatureExtractor(
#             layer_name_list=list(layer_weights.keys()),
#             vgg_type=vgg_type,
#             use_input_norm=use_input_norm,
#             range_norm=range_norm
#         )
#
#         # 损失函数
#         if criterion == 'l1':
#             self.criterion = nn.L1Loss(reduction='mean')
#         elif criterion == 'l2':
#             self.criterion = nn.MSELoss(reduction='mean')
#         else:
#             raise NotImplementedError(f'{criterion} not supported.')
#
#     def forward(self, x, gt, edge, mask):
#         """
#         Args:
#             x: SR 图像 [B,3,H,W]
#             gt: HR 图像 [B,3,H,W]
#             edge: 边缘图 [B,1,H,W]
#             mask: 文本区域 mask [B,1,H,W]
#         """
#         x = torch.clamp(x, 0., 1.)
#         gt = torch.clamp(gt, 0., 1.)
#         edge = torch.clamp(edge, 0., 1.)
#         mask = torch.clamp(mask, 0., 1.)
#
#         # === 1. Pixel-level loss ===
#         pixel_edge_loss = self.criterion(x * edge, gt * edge)
#         pixel_mask_loss = self.criterion(x * mask, gt * mask)
#
#         # === 2. VGG perceptual loss ===
#         x_feats = self.vgg(x)
#         gt_feats = self.vgg(gt.detach())
#
#         percep_edge_loss, percep_mask_loss = 0., 0.
#         for k in x_feats.keys():
#             sr_f, hr_f = x_feats[k], gt_feats[k]
#
#             edge_resized = F.interpolate(edge, size=sr_f.shape[2:], mode='bilinear', align_corners=False)
#             mask_resized = F.interpolate(mask, size=sr_f.shape[2:], mode='bilinear', align_corners=False)
#
#             percep_edge_loss += self.criterion(sr_f * edge_resized, hr_f * edge_resized) * self.layer_weights[k]
#             percep_mask_loss += self.criterion(sr_f * mask_resized, hr_f * mask_resized) * self.layer_weights[k]
#
#         # === 3. 融合 (固定比例: pixel 0.7, perceptual 0.3) ===
#         edge_loss = 1.0 * pixel_edge_loss + 0.1 * percep_edge_loss
#         mask_loss = 1.0 * pixel_mask_loss + 0.1 * percep_mask_loss
#
#         # === 4. 总损失 ===
#         total_loss = self.edge_weight * edge_loss + self.mask_weight * mask_loss
#         return total_loss






# @LOSS_REGISTRY.register()
# class EdgeAwarePerceptualLoss(nn.Module):
#     """
#     融合 Edge + Mask 的感知损失:
#     - Pixel-level: 在边缘和文本区域内约束像素
#     - Feature-level: 在边缘和文本区域内约束特征
#     """
#
#     def __init__(self,
#                  layer_weights={'conv5_4': 1.0},
#                  vgg_type='vgg19',
#                  use_input_norm=True,
#                  range_norm=False,
#                  criterion='l1',
#                  alpha=1.0,   # pixel-level 权重
#                  beta=0.1):   # feature-level 权重
#         super(EdgeAwarePerceptualLoss, self).__init__()
#         self.layer_weights = layer_weights
#         self.alpha = alpha
#         self.beta = beta
#
#         # VGG 特征提取器
#         self.vgg = VGGFeatureExtractor(
#             layer_name_list=list(layer_weights.keys()),
#             vgg_type=vgg_type,
#             use_input_norm=use_input_norm,
#             range_norm=range_norm
#         )
#
#         # 损失函数
#         if criterion == 'l1':
#             self.criterion = nn.L1Loss(reduction='mean')
#         elif criterion == 'l2':
#             self.criterion = nn.MSELoss(reduction='mean')
#         else:
#             raise NotImplementedError(f'{criterion} not supported.')
#
#     def forward(self, x, gt, edge, mask):
#         """
#         Args:
#             x: SR 图像 [B,3,H,W]
#             gt: HR 图像 [B,3,H,W]
#             edge: 边缘图 [B,1,H,W]
#             mask: 文本区域 mask [B,1,H,W]
#         """
#         x = torch.clamp(x, 0., 1.)
#         gt = torch.clamp(gt, 0., 1.)
#         edge = torch.clamp(edge, 0., 1.)
#         mask = torch.clamp(mask, 0., 1.)
#
#         # === 1. Pixel-level loss (edge + mask 融合) ===
#         combined_weight = torch.clamp(edge + mask, 0., 1.)  # 简单取并集
#         pixel_loss = self.criterion(x * combined_weight, gt * combined_weight) * self.alpha
#
#         # === 2. Feature-level perceptual loss (edge + mask 融合) ===
#         x_feats = self.vgg(x)
#         gt_feats = self.vgg(gt.detach())
#
#         percep_loss = 0.
#         for k in x_feats.keys():
#             sr_f = x_feats[k]
#             hr_f = gt_feats[k]
#
#             # resize 权重 mask 到特征图大小
#             combined_resized = F.interpolate(combined_weight, size=sr_f.shape[2:], mode='bilinear', align_corners=False)
#
#             percep_loss += self.criterion(sr_f * combined_resized, hr_f * combined_resized) * self.layer_weights[k]
#
#         percep_loss = percep_loss * self.beta
#
#         # === 3. 总损失 ===
#         total_loss = pixel_loss + percep_loss
#         return total_loss


# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from basicsr.losses.basic_loss import VGGFeatureExtractor
# from basicsr.utils.registry import LOSS_REGISTRY
#
#
# @LOSS_REGISTRY.register()
# class EdgeAwarePerceptualLoss(nn.Module):
#     """
#     Edge-aware perceptual loss:
#     - Pixel-level edge loss
#     - Feature-level edge-aware perceptual loss
#     """
#
#     def __init__(self,
#                  layer_weights={'conv5_4': 1.0},
#                  vgg_type='vgg19',
#                  use_input_norm=True,
#                  range_norm=False,
#                  criterion='l1',
#                  alpha=1.0,   # pixel-level edge weight
#                  beta=1.0):   # feature-level perceptual weight
#         super(EdgeAwarePerceptualLoss, self).__init__()
#         self.layer_weights = layer_weights
#         self.alpha = alpha
#         self.beta = beta
#
#         # VGG 特征提取
#         self.vgg = VGGFeatureExtractor(
#             layer_name_list=list(layer_weights.keys()),
#             vgg_type=vgg_type,
#             use_input_norm=use_input_norm,
#             range_norm=range_norm
#         )
#
#         # 损失函数
#         if criterion == 'l1':
#             self.criterion = nn.L1Loss(reduction='mean')
#         elif criterion == 'l2':
#             self.criterion = nn.MSELoss(reduction='mean')
#         else:
#             raise NotImplementedError(f'{criterion} not supported.')
#
#     def forward(self, x, gt, edge):
#         """
#         Args:
#             x: SR 图像 [B,3,H,W]
#             gt: HR 图像 [B,3,H,W]
#             edge: HR 边缘图 patch [B,1,H,W]
#         """
#         x = torch.clamp(x, 0., 1.)
#         gt = torch.clamp(gt, 0., 1.)
#         edge = torch.clamp(edge, 0., 1.)
#
#         # === 1. Pixel-level edge loss ===
#         pixel_edge_loss = self.criterion(x * edge, gt * edge) * self.alpha
#
#         # === 2. VGG feature-level perceptual loss (with edge weighting) ===
#         x_feats = self.vgg(x)
#         gt_feats = self.vgg(gt.detach())
#
#         percep_loss = 0.
#         for k in x_feats.keys():
#             sr_f = x_feats[k]
#             hr_f = gt_feats[k]
#
#             # resize edge 到特征图大小
#             edge_resized = F.interpolate(edge, size=sr_f.shape[2:], mode='bilinear', align_corners=False)
#
#             percep_loss += self.criterion(sr_f * edge_resized, hr_f * edge_resized) * self.layer_weights[k]
#
#         percep_loss = percep_loss * self.beta
#
#         # === 3. Total loss ===
#         total_loss = pixel_edge_loss + percep_loss
#         return total_loss
