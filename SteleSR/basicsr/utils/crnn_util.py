# -*- coding: utf-8 -*-
"""
CRNNV 推理工具（单文件版）
直接返回 logits 和 CNN 特征
"""

import os
import itertools
import codecs
import numpy as np
from PIL import Image
import torch
from torch import nn
from collections import OrderedDict
import torch.nn.functional as F

# ------------------- Word 类 -------------------
class Word(object):
    def __init__(self,
                 chinese_word=True,
                 alphabet=True,
                 digit=True,
                 punctuation=True,
                 currency=True):
        self.chinese_word = chinese_word
        self.alphabet = alphabet
        self.digit = digit
        self.punctuation = punctuation
        self.currency = currency

    def get_all_words(self):
        cur_dir = os.path.dirname(__file__)
        f = codecs.open(os.path.join(cur_dir, 'all_words.txt'), 'r', encoding='utf-8')
        lines = f.readlines()
        f.close()
        lines = [l.strip() for l in lines]
        return ' '+''.join(lines)  # 开头空格用于 CTC blank

# ------------------- Config -------------------
class Config(object):
    def __init__(self):
        self.word = Word()
cfg = Config()

# ------------------- CRNNV 模型 -------------------
class _ConvBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, bn=False):
        super(_ConvBlock, self).__init__()
        self.add_module('conv', nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding))
        if bn:
            self.add_module('norm', nn.BatchNorm2d(out_channels))
        self.add_module('relu', nn.ReLU(inplace=True))

class CRNNV(nn.Module):
    """垂直版 CRNN"""
    def __init__(self, num_classes):
        super().__init__()
        self.cnn = nn.Sequential(OrderedDict([
            ('conv_block_1', _ConvBlock(1, 64)),
            ('max_pool_1', nn.MaxPool2d(2, 2)),
            ('conv_block_2', _ConvBlock(64, 128)),
            ('max_pool_2', nn.MaxPool2d(2, 2)),
            ('conv_block_3_1', _ConvBlock(128, 256)),
            ('conv_block_3_2', _ConvBlock(256, 256)),
            ('max_pool_3', nn.MaxPool2d((1,2),2)),
            ('conv_block_4_1', _ConvBlock(256, 512, bn=True)),
            ('conv_block_4_2', _ConvBlock(512, 512, bn=True)),
            ('max_pool_4', nn.MaxPool2d((1,2),2)),
            ('conv_block_5', _ConvBlock(512,512,kernel_size=2,padding=0))
        ]))
        self.rnn1 = nn.GRU(512, 256, batch_first=True, bidirectional=True)
        self.rnn2 = nn.GRU(512, 256, batch_first=True, bidirectional=True)
        self.transcript = nn.Linear(512, num_classes)

    def forward(self, x):
        """
        x: [B,1,H,W]
        returns:
            logits: [B,T,C]
            features: [B,C,H_feat,W_feat]
        """
        features = self.cnn(x)  # [B,512,H_feat,W_feat]

        # 假设垂直文本，H_feat 维度 =1
        B, C, H_feat, W_feat = features.shape
        if H_feat != 1:
            # 垂直 CRNN 假设 H_feat=1，如果不等于1，可以做自适应池化
            features = F.adaptive_avg_pool2d(features, (1, W_feat))
            H_feat = 1

        x_rnn = features.squeeze(2)  # [B,C,W_feat]
        x_rnn = x_rnn.permute(0, 2, 1)  # [B, W_feat, C]

        x_rnn, h1 = self.rnn1(x_rnn)
        x_rnn, h2 = self.rnn2(x_rnn, h1)
        logits = self.transcript(x_rnn)  # [B, W_feat, num_classes]

        return logits, features


# ------------------- 图片预处理 -------------------
def load_image(image_path):
    image = np.array(Image.open(image_path).convert('L'))
    h, w = image.shape[:2]
    if h != 32 and h < w:
        new_w = int(w * 32 / h)
        image = np.array(Image.fromarray(image).resize((new_w, 32)))
    if w != 32 and w < h:
        new_h = int(h * 32 / w)
        image = np.array(Image.fromarray(image).resize((32, new_h)))
    if h < w:
        image = np.array(image).T
    image = image.astype(np.float32)/255.
    image = (image - 0.5)/0.5
    image = image[np.newaxis, np.newaxis, :, :]
    return torch.FloatTensor(image)

# ------------------- 推理 -------------------
def inference_image(model, alpha, image_path=None, image_tensor=None):
    """
    model: CRNNV 模型
    alpha: 字符表
    image_path: str, 图片路径 (可选)
    image_tensor: [1,1,H,W]  Tensor (可选)

    Returns:
        text: str
        logits: [1,T,C]
        features: [1,C,H_feat,W_feat]
    """
    if image_path is not None:
        x = load_image(image_path)  # 文件读取逻辑
    elif image_tensor is not None:
        x = image_tensor
    else:
        raise ValueError("Either image_path or image_tensor must be provided.")

    x = x.to(next(model.parameters()).device)
    with torch.no_grad():
        logits, features = model(x)  # 直接返回 logits 和 CNN 特征
        predict = logits[0].cpu().numpy()  # [T,C]
        pred_labels = [alpha[i] for i in predict.argmax(axis=1)]
        # collapse重复
        pred_labels = [k for k, g in itertools.groupby(pred_labels)]
        text = ''.join(pred_labels).replace(' ', '')

    return text, logits, features



