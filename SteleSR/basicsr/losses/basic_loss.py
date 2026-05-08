import torch
from torch import nn as nn
from torch.nn import functional as F

from basicsr.archs.vgg_arch import VGGFeatureExtractor
from basicsr.utils.registry import LOSS_REGISTRY
from .loss_util import weighted_loss

import cv2
import numpy as np
from torchvision.models import vgg19

_reduction_modes = ['none', 'mean', 'sum']


@weighted_loss
def l1_loss(pred, target):
    return F.l1_loss(pred, target, reduction='none')


@weighted_loss
def mse_loss(pred, target):
    return F.mse_loss(pred, target, reduction='none')


@weighted_loss
def charbonnier_loss(pred, target, eps=1e-12):
    return torch.sqrt((pred - target)**2 + eps)


@LOSS_REGISTRY.register()
class L1Loss(nn.Module):
    """L1 (mean absolute error, MAE) loss.

    Args:
        loss_weight (float): Loss weight for L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(L1Loss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """
        return self.loss_weight * l1_loss(pred, target, weight, reduction=self.reduction)


@LOSS_REGISTRY.register()
class MSELoss(nn.Module):
    """MSE (L2) loss.

    Args:
        loss_weight (float): Loss weight for MSE loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(MSELoss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """
        return self.loss_weight * mse_loss(pred, target, weight, reduction=self.reduction)


@LOSS_REGISTRY.register()
class CharbonnierLoss(nn.Module):
    """Charbonnier loss (one variant of Robust L1Loss, a differentiable
    variant of L1Loss).

    Described in "Deep Laplacian Pyramid Networks for Fast and Accurate
        Super-Resolution".

    Args:
        loss_weight (float): Loss weight for L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
        eps (float): A value used to control the curvature near zero. Default: 1e-12.
    """

    def __init__(self, loss_weight=1.0, reduction='mean', eps=1e-12):
        super(CharbonnierLoss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction
        self.eps = eps

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise weights. Default: None.
        """
        return self.loss_weight * charbonnier_loss(pred, target, weight, eps=self.eps, reduction=self.reduction)


@LOSS_REGISTRY.register()
class WeightedTVLoss(L1Loss):
    """Weighted TV loss.

    Args:
        loss_weight (float): Loss weight. Default: 1.0.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        if reduction not in ['mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: mean | sum')
        super(WeightedTVLoss, self).__init__(loss_weight=loss_weight, reduction=reduction)

    def forward(self, pred, weight=None):
        if weight is None:
            y_weight = None
            x_weight = None
        else:
            y_weight = weight[:, :, :-1, :]
            x_weight = weight[:, :, :, :-1]

        y_diff = super().forward(pred[:, :, :-1, :], pred[:, :, 1:, :], weight=y_weight)
        x_diff = super().forward(pred[:, :, :, :-1], pred[:, :, :, 1:], weight=x_weight)

        loss = x_diff + y_diff

        return loss

@LOSS_REGISTRY.register()
class EdgePerceptualLoss(nn.Module):
    def __init__(self,
                 threshold1=100,
                 threshold2=200,
                 alpha=1.0,
                 beta=0.0005,
                 criterion='l1',
                 vgg_type='vgg19',
                 use_input_norm=True,
                 range_norm=False,
                 perceptual_weight=1.0,
                 style_weight=0.0,
                 **kwargs):
        super(EdgePerceptualLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.threshold1 = threshold1
        self.threshold2 = threshold2
        self.perceptual_weight = perceptual_weight
        self.style_weight = style_weight

        # 初始化 VGG19 conv5_4
        vgg = vgg19(pretrained=True).features
        self.vgg_conv5_4 = nn.Sequential()
        for i in range(35):
            self.vgg_conv5_4.add_module(str(i), vgg[i])
        for param in self.vgg_conv5_4.parameters():
            param.requires_grad = False

        # 设置损失函数
        if criterion == 'l1':
            self.criterion = nn.L1Loss()
        elif criterion == 'l2':
            self.criterion = nn.MSELoss()
        else:
            raise ValueError(f'Unsupported criterion type: {criterion}')

    def extract_canny_edge(self, img_tensor):
        """使用OpenCV精确实现Canny边缘检测"""
        img_np = img_tensor.detach().cpu().numpy()
        batch_edges = []

        for img in img_np:
            if img.shape[0] == 3:  # RGB图像
                img_rgb = np.clip(img.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
                img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
            else:  # 单通道图像
                img_gray = np.clip((img[0] * 255.0), 0, 255).astype(np.uint8)

            # 应用 Canny
            edges = cv2.Canny(img_gray, self.threshold1, self.threshold2)
            edges = (edges > 0).astype(np.float32)
            batch_edges.append(edges)

        edges_tensor = torch.from_numpy(np.stack(batch_edges)).unsqueeze(1).to(img_tensor.device)
        return edges_tensor

    def extract_sobel_edge(self, img_tensor):
        """使用OpenCV实现Sobel边缘检测"""
        img_np = img_tensor.detach().cpu().numpy()
        batch_edges = []

        for img in img_np:
            if img.shape[0] == 3:  # RGB图像
                img_rgb = np.clip(img.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
                img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
            else:  # 单通道图像
                img_gray = np.clip((img[0] * 255.0), 0, 255).astype(np.uint8)

            # 应用 Sobel
            grad_x = cv2.Sobel(img_gray, cv2.CV_32F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(img_gray, cv2.CV_32F, 0, 1, ksize=3)

            grad_magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
            grad_magnitude = (grad_magnitude - grad_magnitude.min()) / (
                        grad_magnitude.max() - grad_magnitude.min() + 1e-6)  # 归一化到0~1

            batch_edges.append(grad_magnitude)

        edges_tensor = torch.from_numpy(np.stack(batch_edges)).unsqueeze(1).to(img_tensor.device)
        return edges_tensor

    def forward(self, sr_img, hr_img, lr_edge=None):
        """
        严格实现论文中的前向计算
        Args:
            sr_img: 超分辨率输出图像 (B,3,H,W)
            hr_img: 高分辨率真实图像 (B,3,H,W)
            lr_edge: 低分辨率边缘图 (B,1,H,W) 如果为None则从hr_img计算
        """
        # 1. 提取边缘图(论文图5)
        with torch.no_grad():
            hr_edge = self.extract_sobel_edge(hr_img)  # 从HR图像提取边缘
            if lr_edge is None:
                lr_edge = self.extract_sobel_edge(F.interpolate(sr_img, scale_factor=0.25))  # 模拟LR边缘

            output_rgb = sr_img[:, :3, :, :]  # 只选择前三个通道
            sr_edge = sr_img[:, 3:4, :, :]  # 只选择第四个通道


        # 2. 像素级边缘损失(论文公式2)
        pixel_edge_loss = self.criterion(sr_edge, hr_edge) * self.alpha

        # 3. 特征级边缘感知损失(论文公式3)
        # 3.1 提取图像特征
        feats_sr = self.vgg_conv5_4(output_rgb)
        feats_hr = self.vgg_conv5_4(hr_img.detach())

        # 3.2 提取边缘特征(将边缘图复制为3通道输入VGG)
        edge_sr_3ch = sr_edge.repeat(1, 3, 1, 1)
        edge_hr_3ch = hr_edge.repeat(1, 3, 1, 1)
        edge_feats_sr = self.vgg_conv5_4(edge_sr_3ch)
        edge_feats_hr = self.vgg_conv5_4(edge_hr_3ch)

        # 3.3 特征加权(论文公式3的点乘操作)
        weighted_feats_sr = feats_sr * edge_feats_sr
        weighted_feats_hr = feats_hr * edge_feats_hr

        # 3.4 计算特征损失
        feature_edge_loss = self.criterion(weighted_feats_sr, weighted_feats_hr) * self.beta


        # 总损失(论文公式4)
        total_loss = pixel_edge_loss + feature_edge_loss

        return total_loss

# @LOSS_REGISTRY.register()
# class EdgePerceptualLoss(nn.Module):
#     """Perceptual loss with optional edge-aware enhancement (pixel-level + feature-level)."""
#     def __init__(self,
#                  layer_weights,
#                  vgg_type='vgg19',
#                  use_input_norm=True,
#                  range_norm=False,
#                  perceptual_weight=1.0,
#                  style_weight=0.,
#                  criterion='l1',
#                  use_edge=False,
#                  edge_method='canny',
#                  alpha=1.0,   # pixel-level edge loss weight
#                  beta=0.0005):   # feature-level edge loss weight
#         super(EdgePerceptualLoss, self).__init__()
#         self.perceptual_weight = perceptual_weight
#         self.style_weight = style_weight
#         self.layer_weights = layer_weights
#         self.use_edge = use_edge
#         self.edge_method = edge_method
#         self.alpha = alpha
#         self.beta = beta
#
#         self.vgg = VGGFeatureExtractor(
#             layer_name_list=list(layer_weights.keys()),
#             vgg_type=vgg_type,
#             use_input_norm=use_input_norm,
#             range_norm=range_norm)
#
#         if criterion == 'l1':
#             self.criterion = torch.nn.L1Loss()
#         elif criterion == 'l2':
#             self.criterion = torch.nn.MSELoss()
#         elif criterion == 'fro':
#             self.criterion = None
#         else:
#             raise NotImplementedError(f'{criterion} criterion has not been supported.')
#
#         self.criterion_type = criterion
#
#     def forward(self, x, gt, weight_mask=None):
#         x = torch.clamp(x, 0., 1.)
#         gt = torch.clamp(gt, 0., 1.)
#
#         # 提取 VGG 特征
#         x_features = self.vgg(x)
#         gt_features = self.vgg(gt.detach())
#
#         # === 1. 可选边缘图（Canny边缘特征） ===
#         with torch.no_grad():
#             # 对原图进行边缘提取
#             edge_x = extract_edge_map_tensor(x, self.edge_method)  # [B, 1, H, W]
#             edge_gt = extract_edge_map_tensor(gt, self.edge_method)  # [B, 1, H, W]
#             edge_weight_map = (edge_x + edge_gt) / 2  # 平均作为加权地图
#
#         # === 2. Pixel-level edge loss ===
#         if self.use_edge:
#             pixel_edge_loss = self.criterion(edge_x, edge_gt) * self.alpha
#         else:
#             pixel_edge_loss = torch.tensor(0.0, device=x.device)
#
#         # === 3. Feature-level perceptual loss with Canny edge weight ===
#         percep_loss = torch.tensor(0.0, device=x.device)
#         for k in x_features.keys():
#             feat_x = x_features[k]
#             feat_gt = gt_features[k]
#
#             # 这里我们不再对 VGG 特征做边缘提取，而是先提取边缘图，再输入 VGG
#             x_canny_feature = self.vgg(edge_x.repeat(1, 3, 1, 1))  # 重复通道维度以适应VGG输入
#             gt_canny_feature = self.vgg(edge_gt.repeat(1, 3, 1, 1))
#
#             # 获取特征图的高宽
#             h_f, w_f = feat_x.shape[2:]
#             if weight_mask is not None:
#                 weight_mask_rescale = F.interpolate(weight_mask, (h_f, w_f), mode="nearest")
#
#                 # 计算损失，确保对字典中的每个特征进行操作
#                 if self.criterion_type == 'fro':
#                     # 从字典中提取对应层的特征并计算
#                     percep_loss += torch.norm(feat_x * x_canny_feature[k] - feat_gt * gt_canny_feature[k], p='fro') * \
#                                    self.layer_weights[k]
#                 else:
#                     # 确保对字典的每个特征图进行乘法操作
#                     percep_loss += self.criterion(feat_x * x_canny_feature[k], feat_gt * gt_canny_feature[k]) * \
#                                    self.layer_weights[k]
#
#         percep_loss *= self.beta
#
#         # === 4. Final total loss ===
#         total_loss = pixel_edge_loss + percep_loss
#
#         return total_loss
#
#     def _gram_mat(self, x):
#         n, c, h, w = x.size()
#         features = x.view(n, c, -1)
#         features_t = features.transpose(1, 2)
#         gram = features.bmm(features_t) / (c * h * w)
#         return gram


# def extract_edge_map_tensor(tensor, method='canny'):
#     """提取 batch 的边缘图，支持 'canny' 或 'sobel'"""
#     edge_list = []
#     tensor_np = tensor.detach().cpu().numpy()  # [B, C, H, W]
#
#     for i in range(tensor_np.shape[0]):
#         img = tensor_np[i].transpose(1, 2, 0)  # [H, W, C]
#         img_gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
#
#         if method == 'canny':
#             edge = cv2.Canny(img_gray, 100, 200)  # [H, W]
#         elif method == 'sobel':
#             sobelx = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
#             sobely = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)
#             edge = np.sqrt(sobelx ** 2 + sobely ** 2)
#             edge = np.clip(edge / edge.max() * 255, 0, 255).astype(np.uint8)
#         else:
#             raise ValueError(f'Unsupported edge method: {method}')
#
#         edge_tensor = torch.from_numpy(edge).float().unsqueeze(0) / 255.0  # [1, H, W]
#         edge_list.append(edge_tensor)
#
#     edge_batch = torch.stack(edge_list, dim=0).to(tensor.device)  # [B, 1, H, W]
#     return edge_batch


@LOSS_REGISTRY.register()
class PerceptualLoss(nn.Module):
    """Perceptual loss with commonly used style loss.

    Args:
        layer_weights (dict): The weight for each layer of vgg feature.
            Here is an example: {'conv5_4': 1.}, which means the conv5_4
            feature layer (before relu5_4) will be extracted with weight
            1.0 in calculating losses.
        vgg_type (str): The type of vgg network used as feature extractor.
            Default: 'vgg19'.
        use_input_norm (bool):  If True, normalize the input image in vgg.
            Default: True.
        range_norm (bool): If True, norm images with range [-1, 1] to [0, 1].
            Default: False.
        perceptual_weight (float): If `perceptual_weight > 0`, the perceptual
            loss will be calculated and the loss will multiplied by the
            weight. Default: 1.0.
        style_weight (float): If `style_weight > 0`, the style loss will be
            calculated and the loss will multiplied by the weight.
            Default: 0.
        criterion (str): Criterion used for perceptual loss. Default: 'l1'.
    """

    def __init__(self,
                 layer_weights,
                 vgg_type='vgg19',
                 use_input_norm=True,
                 range_norm=False,
                 perceptual_weight=1.0,
                 style_weight=0.,
                 criterion='l1'):
        super(PerceptualLoss, self).__init__()
        self.perceptual_weight = perceptual_weight
        self.style_weight = style_weight
        self.layer_weights = layer_weights
        self.vgg = VGGFeatureExtractor(
            layer_name_list=list(layer_weights.keys()),
            vgg_type=vgg_type,
            use_input_norm=use_input_norm,
            range_norm=range_norm)

        self.criterion_type = criterion
        if self.criterion_type == 'l1':
            self.criterion = torch.nn.L1Loss()
        elif self.criterion_type == 'l2':
            self.criterion = torch.nn.MSELoss()
        elif self.criterion_type == 'fro':
            self.criterion = None
        else:
            raise NotImplementedError(f'{criterion} criterion has not been supported.')

    def forward(self, x, gt):
        """Forward function.

        Args:
            x (Tensor): Input tensor with shape (n, c, h, w).
            gt (Tensor): Ground-truth tensor with shape (n, c, h, w).

        Returns:
            Tensor: Forward results.
        """
        x = torch.clamp(x, 0., 1.)  # 限制在 VGG 可接受范围内
        gt = torch.clamp(gt, 0., 1.)

        # extract vgg features
        x_features = self.vgg(x)
        gt_features = self.vgg(gt.detach())

        # calculate perceptual loss
        if self.perceptual_weight > 0:
            percep_loss = 0
            for k in x_features.keys():
                if self.criterion_type == 'fro':
                    percep_loss += torch.norm(x_features[k] - gt_features[k], p='fro') * self.layer_weights[k]
                else:
                    percep_loss += self.criterion(x_features[k], gt_features[k]) * self.layer_weights[k]
            percep_loss *= self.perceptual_weight
        else:
            percep_loss = None

        # calculate style loss
        if self.style_weight > 0:
            style_loss = 0
            for k in x_features.keys():
                if self.criterion_type == 'fro':
                    style_loss += torch.norm(
                        self._gram_mat(x_features[k]) - self._gram_mat(gt_features[k]), p='fro') * self.layer_weights[k]
                else:
                    style_loss += self.criterion(self._gram_mat(x_features[k]), self._gram_mat(
                        gt_features[k])) * self.layer_weights[k]
            style_loss *= self.style_weight
        else:
            style_loss = None

        return percep_loss, style_loss

    def _gram_mat(self, x):
        """Calculate Gram matrix.

        Args:
            x (torch.Tensor): Tensor with shape of (n, c, h, w).

        Returns:
            torch.Tensor: Gram matrix.
        """
        n, c, h, w = x.size()
        features = x.view(n, c, w * h)
        features_t = features.transpose(1, 2)
        gram = features.bmm(features_t) / (c * h * w)
        return gram
