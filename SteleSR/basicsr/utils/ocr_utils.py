import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms
from collections import OrderedDict
from basicsr.utils import get_root_logger

# 屏蔽 ASTER 的 argparse
_original_argv = sys.argv.copy()
sys.argv = [sys.argv[0]]
from ASTER.model.model_builder import ModelBuilder
sys.argv = _original_argv

class ASTERWrapper(nn.Module):
    def __init__(self, pretrained_path=None):
        """
        scene_radical ASTER 中文模型封装
        提取识别语义特征作为文本感知损失监督
        """
        super().__init__()
        self.logger = get_root_logger()
        self.feature_dim = 512

        # 初始化模型结构（注意类别数是中文）
        self.model = ModelBuilder(
            arch='ResNet_ASTER',
            rec_num_classes=7939,
            sDim=512,
            attDim=512,
            max_len_labels=30,
            STN_ON=True,
            tps_inputsize=(32, 100),
            tps_outputsize=(32, 100),
            num_control_points=20,
            tps_margins=(0.05, 0.05),
            stn_activation='none',
            with_lstm=True,
            n_group=1,
        )

        if pretrained_path:
            try:
                checkpoint = torch.load(pretrained_path, map_location='cpu')
                state_dict = checkpoint.get('state_dict', checkpoint)

                new_state_dict = OrderedDict()
                skip_keys = ['radical_decoder', 'decoder.decoder.tgt_embedding', 'decoder.decoder.fc']
                for k, v in state_dict.items():
                    if any(skip_key in k for skip_key in skip_keys):
                        continue
                    if k.startswith('module.'):
                        k = k[7:]
                    new_state_dict[k] = v

                self.model.load_state_dict(new_state_dict, strict=False)
                self.model.eval()
                for p in self.model.parameters():
                    p.requires_grad = False

                self.logger.info(f'[ASTERWrapper] Loaded scene_radical model from {pretrained_path}')
            except Exception as e:
                self.logger.error(f'[ASTERWrapper] Failed to load model: {e}')
                self.model = None
        else:
            self.model = None

        self.transforms = transforms.Compose([
            transforms.Resize((32, 100)),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3)
        ])

    def to(self, device):
        if self.model is not None:
            self.model = self.model.to(device)
        return self

    def forward(self, images):
        """
        输入:
            images: Tensor [B, C, H, W] 或 numpy [B, H, W, C]
        输出:
            Tensor [B, 512] 的 L2 归一化文本语义特征向量（att_map 平均）
        """
        if self.model is None:
            device = next(self.parameters()).device if hasattr(self, 'model') else 'cpu'
            return torch.zeros(len(images), self.feature_dim).to(device)

        with torch.no_grad():
            # 输入预处理
            if isinstance(images, torch.Tensor):
                if images.size(1) == 1:
                    images = images.repeat(1, 3, 1, 1)
                batch = images
            else:
                if images.ndim == 3:
                    images = np.expand_dims(images, axis=0)
                img_list = []
                for img in images:
                    img_pil = Image.fromarray(img).convert('RGB')
                    img_tensor = self.transforms(img_pil)
                    img_list.append(img_tensor)
                batch = torch.stack(img_list)

            batch = batch.to(next(self.model.parameters()).device)

            # 空间矫正
            if self.model.STN_ON:
                stn_input = F.interpolate(batch, size=(32, 100), mode='bilinear', align_corners=False)
                _, ctrl_points = self.model.stn_head(stn_input)
                batch = batch.unsqueeze(1)
                batch, _ = self.model.tps(batch, ctrl_points)
                batch = batch.squeeze(1)

            # 获取 decoder 特征
            rec_pred, att_map = self.model(batch, output_att_map=True)  # att_map: [B, T, 512]

            features = att_map.mean(dim=1)  # 平均注意力特征
            return F.normalize(features, p=2, dim=1)

    @property
    def is_active(self):
        return self.model is not None
