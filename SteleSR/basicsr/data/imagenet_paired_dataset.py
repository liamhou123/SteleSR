import os

import cv2
import numpy as np
import os.path as osp

import torch
import torch.nn.functional as F
from torch.utils import data as data
from torchvision.transforms.functional import normalize
import random
from basicsr.data.data_util import paths_from_lmdb, scandir
from basicsr.data.degradation_HDSN import degrade_image_bsrgan_plus
from basicsr.data.transforms import augment, paired_random_crop
from basicsr.utils import FileClient, imfrombytes, img2tensor
from basicsr.utils.matlab_functions import imresize, rgb2ycbcr
from basicsr.utils.registry import DATASET_REGISTRY
from PIL import Image

def bicubic_downsample(img_gt, scale):
    """
    img_gt: numpy array, HWC, BGR, float32, [0,1]
    scale: 下采样比例 (如 1/4)

    return: numpy array, HWC, BGR
    """

    # -------- numpy(HWC) → torch(NCHW) --------
    img = torch.from_numpy(img_gt).permute(2, 0, 1).unsqueeze(0)  # (1,3,H,W)

    H, W = img.shape[2], img.shape[3]
    new_H = int(H * scale)
    new_W = int(W * scale)

    # -------- Bicubic 下采样 --------
    img_lq = F.interpolate(
        img,
        size=(new_H, new_W),
        mode='bicubic',
        align_corners=False
    )

    # -------- torch → numpy(HWC) --------
    img_lq = img_lq.squeeze(0).permute(1, 2, 0).cpu().numpy()

    return img_lq

# def degrade_image_np(img, scale=4, sigma_bg=3.0, edge_thresh=80):
#     """
#     【高清保持版】降质策略：
#     1. 视觉提升：使用 USM 预锐化 + INTER_AREA 插值，极大提升清晰度。
#     2. 识别保持：INTER_AREA 自带抗锯齿，消除了 Cubic 插值的振铃噪点。
#     """
#     # 转灰度
#     gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
#
#     # --- 1. 边缘检测 (保持不变，这套参数很稳) ---
#     edges = cv2.Canny(gray, 100, 180)
#     kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
#     edge_mask = cv2.dilate(edges, kernel, iterations=2)
#
#     # --- 2. 边界羽化 (稍微收紧) ---
#     # 之前是 (9,9), 2.0 -> 改为 (7, 7), 1.5
#     # 目的：减少文字周围的“光晕”感，让字看起来更“实”
#     edge_mask = edge_mask.astype(np.float32) / 255.0
#     edge_mask = cv2.GaussianBlur(edge_mask, (7, 7), 1.5)
#     edge_mask = edge_mask[..., None]
#
#     # --- 3. 分层处理 ---
#
#     # A. 背景层：保持强模糊
#     blurred_bg = cv2.GaussianBlur(img, (13, 13), sigma_bg)
#
#     # B. 文字层：【核心修改】移除模糊，改为“预锐化”
#     # 之前是 GaussianBlur(0.3) -> 改为 Unsharp Masking
#     # 这步操作突出了笔画骨架，但尚未降采样，所以不会产生混叠
#     gaussian_temp = cv2.GaussianBlur(img, (0, 0), 2.0)
#     text_layer = cv2.addWeighted(img, 1.1, gaussian_temp, -0.1, 0)  # 强度 1.1 (非常轻微的锐化)
#
#     # C. 融合
#     combined = text_layer * edge_mask + blurred_bg * (1 - edge_mask)
#
#     # --- 4. 降采样：【核心修改】改为 INTER_AREA ---
#     h, w = combined.shape[:2]
#     # INTER_AREA 是降采样的最佳算法，它通过像素平均来抗锯齿
#     # 相比 Cubic，它更清晰且噪点更少，对 OCR 极度友好
#     lr_img = cv2.resize(combined, (w // scale, h // scale), interpolation=cv2.INTER_AREA)
#
#     # --- 5. 噪声与压缩 (保持原有逻辑) ---
#     # 保持微量噪声，增加真实感
#     noise_level = random.uniform(0, 2 / 255.0)
#     noise = np.random.normal(0, noise_level, lr_img.shape).astype(np.float32)
#     lr_img = lr_img + noise
#     lr_img = np.clip(lr_img, 0, 1.0)
#
#     if random.random() < 0.7:
#         quality = random.randint(75, 95)
#         encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
#         lr_img_uint8 = (lr_img * 255).astype(np.uint8)
#         _, encimg = cv2.imencode('.jpg', lr_img_uint8, encode_param)
#         lr_img_dec = cv2.imdecode(encimg, 1)
#         lr_img = lr_img_dec.astype(np.float32) / 255.0
#
#     return lr_img

def degrade_image_np(img, scale=4, sigma_bg=2.5, sigma_text=0.5, edge_thresh=100):
    """
    针对文本图像的改进降采样方法：
    - 保留文字区域细节
    - 模糊背景区域
    - 更真实的降质模拟

    参数：
    - img: 输入图像 (HWC, float32, RGB/BGR)
    - scale: 缩放比例
    - sigma_bg: 背景模糊强度（越大越模糊）
    - sigma_text: 文字区域轻模糊（保持结构）
    - edge_thresh: Sobel 边缘强度阈值，用于分离文字区域
    """
    # 灰度图用于边缘检测
    gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)

    # Sobel 计算边缘
    sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_map = np.sqrt(sobelx ** 2 + sobely ** 2)
    edge_mask = (edge_map > edge_thresh).astype(np.float32)

    # 扩展 mask 覆盖整字
    edge_mask = cv2.dilate(edge_mask, np.ones((3, 3), np.uint8), iterations=1)
    edge_mask = cv2.GaussianBlur(edge_mask, (5, 5), 1.5)
    edge_mask = edge_mask[..., None]  # HWC 形状对齐

    # 分别模糊文本区域和背景
    blurred_text = cv2.GaussianBlur(img, (7, 7), sigma_text)
    blurred_bg = cv2.GaussianBlur(img, (11, 11), sigma_bg)

    # 融合：文字区域清晰，背景模糊
    blurred_combined = blurred_text * edge_mask + blurred_bg * (1 - edge_mask)

    # 降采样
    h, w = blurred_combined.shape[:2]
    down = cv2.resize(blurred_combined, (w // scale, h // scale), interpolation=cv2.INTER_CUBIC)

    return down.astype(np.float32)

# @DATASET_REGISTRY.register()
# class ImageNetPairedDataset(data.Dataset):
#     """
#     Patch-based dataset with precomputed tile indices for each image.
#     """
#
#     def __init__(self, opt):
#         super(ImageNetPairedDataset, self).__init__()
#         self.opt = opt
#         self.file_client = None
#
#         # ✅ 不修改原字典，确保每个 worker 拥有独立 copy
#         self.io_backend_opt = opt['io_backend'].copy()
#
#         self.scale = int(opt.get('scale', 4))
#         self.gt_folder = opt['dataroot_gt']
#         self.edge_folder = opt.get('dataroot_edge', None)
#         self.mask_folder = opt.get('dataroot_mask', None)
#         self.text_folder = opt.get('dataroot_text', None)
#         self.mean = opt.get('mean', None)
#         self.std = opt.get('std', None)
#         self.gt_size = int(opt.get('gt_size', 256))
#         self.stride = int(opt.get('stride', self.gt_size))
#         self.keep_last_small = bool(opt.get('keep_last_small', False))
#
#         # ---------- read file list ----------
#         if self.io_backend_opt['type'] == 'lmdb':
#             self.io_backend_opt['db_paths'] = [self.gt_folder]
#             self.io_backend_opt['client_keys'] = ['gt']
#             self.paths = paths_from_lmdb(self.gt_folder)
#         elif 'meta_info_file' in opt:
#             with open(opt['meta_info_file'], 'r') as fin:
#                 self.paths = [line.split(' ')[0] for line in fin]
#         else:
#             self.paths = sorted(list(scandir(self.gt_folder, full_path=True)))
#
#         # ---------- build patch index ----------
#         self.index_table = []
#         self.img_shapes = []
#
#         # ✅ 用 copy 防止 .pop() 修改原 dict
#         io_backend_opt = self.io_backend_opt.copy()
#         file_client_tmp = FileClient(io_backend_opt.pop('type'), **io_backend_opt)
#
#         for idx, p in enumerate(self.paths):
#             try:
#                 img_bytes = file_client_tmp.get(p, 'gt')
#                 img = imfrombytes(img_bytes, float32=True)
#             except Exception:
#                 img = cv2.imread(p, cv2.IMREAD_COLOR).astype(np.float32) / 255.0
#
#             h, w = img.shape[:2]
#             h_crop = h - (h % self.scale)
#             w_crop = w - (w % self.scale)
#
#             ys = list(range(0, h_crop - self.gt_size + 1, self.stride))
#             xs = list(range(0, w_crop - self.gt_size + 1, self.stride))
#
#             if ys and ys[-1] + self.gt_size < h_crop:
#                 ys.append(h_crop - self.gt_size)
#             elif not ys:
#                 ys = [0]
#             if xs and xs[-1] + self.gt_size < w_crop:
#                 xs.append(w_crop - self.gt_size)
#             elif not xs:
#                 xs = [0]
#
#             num_h, num_w = len(ys), len(xs)
#             for y in ys:
#                 for x in xs:
#                     self.index_table.append((idx, y, x, num_h, num_w))
#             self.img_shapes.append((h_crop, w_crop))
#
#         self.total_patches = len(self.index_table)
#         self.file_client = None  # reset after indexing
#
#     def __len__(self):
#         return self.total_patches
#
#     def __getitem__(self, index):
#         # ✅ 重新创建 FileClient 时，用 copy 防止 pop 破坏原始字典
#         if self.file_client is None:
#             io_backend_opt = self.io_backend_opt.copy()
#             self.file_client = FileClient(io_backend_opt.pop('type'), **io_backend_opt)
#
#         img_idx, top, left, num_h, num_w = self.index_table[index]
#         gt_path = self.paths[img_idx]
#
#         img_bytes = self.file_client.get(gt_path, 'gt')
#         img_gt_full = imfrombytes(img_bytes, float32=True)
#         h, w = img_gt_full.shape[:2]
#         h_crop, w_crop = h - (h % self.scale), w - (w % self.scale)
#         img_gt_full = img_gt_full[0:h_crop, 0:w_crop, :]
#
#         y0, x0 = top, left
#         y1, x1 = y0 + self.gt_size, x0 + self.gt_size
#         patch_gt = img_gt_full[y0:y1, x0:x1, :].copy()
#
#         basename = osp.splitext(osp.basename(gt_path))[0]
#         edge_patch, mask_patch = None, None
#
#         if self.edge_folder:
#             edge_path = osp.join(self.edge_folder, basename + '.npy')
#             edge_full = np.load(edge_path).astype(np.float32)
#             edge_patch = edge_full[y0:y1, x0:x1][..., None]
#         if self.mask_folder:
#             mask_path = osp.join(self.mask_folder, basename + '.npy')
#             mask_full = np.load(mask_path).astype(np.float32)
#             mask_patch = mask_full[y0:y1, x0:x1][..., None]
#
#         text_label = ''
#         if self.text_folder:
#             text_path = osp.join(self.text_folder, basename + '.txt')
#             if osp.exists(text_path):
#                 with open(text_path, 'r', encoding='utf-8') as f:
#                     text_label = f.read().strip()
#
#         # ✅ 保证 LQ 对齐 GT
#         img_lq_full = degrade_image_np(img_gt_full, scale=self.scale)
#         lq_top, lq_left = y0 // self.scale, x0 // self.scale
#         lq_h, lq_w = self.gt_size // self.scale, self.gt_size // self.scale
#         patch_lq = img_lq_full[lq_top:lq_top + lq_h, lq_left:lq_left + lq_w, :].copy()
#
#         # 数据增强
#         if self.opt.get('phase', 'train') == 'train':
#             imgs = [patch_gt, patch_lq]
#             if edge_patch is not None: imgs.append(edge_patch)
#             if mask_patch is not None: imgs.append(mask_patch)
#             imgs = augment(imgs, self.opt.get('use_hflip', False), self.opt.get('use_rot', False))
#             patch_gt, patch_lq = imgs[:2]
#             if edge_patch is not None: edge_patch = imgs[2]
#             if mask_patch is not None: mask_patch = imgs[3]
#
#         patch_gt_t, patch_lq_t = img2tensor([patch_gt, patch_lq], bgr2rgb=True, float32=True)
#         edge_t = torch.from_numpy(edge_patch.copy().transpose(2, 0, 1)).float() \
#             if edge_patch is not None else torch.zeros((1, self.gt_size, self.gt_size))
#         mask_t = torch.from_numpy(mask_patch.copy().transpose(2, 0, 1)).float() \
#             if mask_patch is not None else torch.zeros((1, self.gt_size, self.gt_size))
#
#         if self.mean is not None or self.std is not None:
#             normalize(patch_lq_t, self.mean, self.std, inplace=True)
#             normalize(patch_gt_t, self.mean, self.std, inplace=True)
#
#         meta = {
#             'gt_path': gt_path,
#             'full_size': (h_crop, w_crop),
#             'patch_coord': (y0, x0),
#             'patch_size': self.gt_size,
#             'grid_size': (num_h, num_w),
#             'patch_id': index,
#             'img_idx': img_idx
#         }
#
#         return {
#             'lq': patch_lq_t,
#             'gt': patch_gt_t,
#             'edge': edge_t,
#             'mask': mask_t,
#             'text': text_label,
#             **meta
#         }


# @DATASET_REGISTRY.register()
# class ImageNetPairedDataset(data.Dataset):
#
#     def __init__(self, opt):
#         super(ImageNetPairedDataset, self).__init__()
#         self.opt = opt
#         self.file_client = None
#         self.io_backend_opt = opt['io_backend']
#         self.mean = opt.get('mean', None)
#         self.std = opt.get('std', None)
#         self.gt_folder = opt['dataroot_gt']
#         self.edge_folder = opt.get('dataroot_edge', None)   # ✅ 边缘图路径
#         self.mask_folder = opt.get('dataroot_mask', None)   # ✅ 文本区域 mask 路径
#         self.text_folder = opt.get('dataroot_text', None)  # ✅ 文本标签路径
#
#         # 读取路径
#         if self.io_backend_opt['type'] == 'lmdb':
#             self.io_backend_opt['db_paths'] = [self.gt_folder]
#             self.io_backend_opt['client_keys'] = ['gt']
#             self.paths = paths_from_lmdb(self.gt_folder)
#         elif 'meta_info_file' in self.opt:
#             with open(self.opt['meta_info_file'], 'r') as fin:
#                 self.paths = [line.split(' ')[0] for line in fin]
#         else:
#             self.paths = sorted(list(scandir(self.gt_folder, full_path=True)))
#
#         # ========== 从配置文件读取最大数量 ==========
#         self.max_dataset_size = opt.get('max_dataset_size', None)
#         if self.max_dataset_size is not None:
#             self.paths = self.paths[:self.max_dataset_size]
#
#     def __getitem__(self, index):
#         if self.file_client is None:
#             self.file_client = FileClient(self.io_backend_opt.pop('type'), **self.io_backend_opt)
#
#         scale = self.opt['scale']
#         gt_path = self.paths[index]
#
#         # ---------- 1. Load GT ----------
#         img_bytes = self.file_client.get(gt_path, 'gt')
#         img_gt = imfrombytes(img_bytes, float32=True)  # HWC, BGR, [0,1]
#
#         # modcrop
#         h, w, _ = img_gt.shape
#         h, w = h - h % scale, w - w % scale
#         img_gt = img_gt[0:h, 0:w, :]
#
#         # ---------- 2. Load Edge ----------
#         if self.edge_folder is not None:
#             basename = osp.splitext(osp.basename(gt_path))[0]
#             edge_path = osp.join(self.edge_folder, basename + ".npy")
#             edge_full = np.load(edge_path).astype(np.float32)  # HxW
#         else:
#             edge_full = None
#
#         # ---------- 3. Load Mask ----------
#         if self.mask_folder is not None:
#             basename = osp.splitext(osp.basename(gt_path))[0]
#             mask_path = osp.join(self.mask_folder, basename + ".npy")
#             mask_full = np.load(mask_path).astype(np.float32)  # HxW
#         else:
#             mask_full = None
#
#         # ---------- 4. Load Text Label ----------
#         if self.text_folder is not None:
#             basename = osp.splitext(osp.basename(gt_path))[0]
#             text_path = osp.join(self.text_folder, basename + ".txt")
#             if osp.exists(text_path):
#                 with open(text_path, "r", encoding="utf-8") as f:
#                     text_label = f.read().strip()
#             else:
#                 text_label = ""
#         else:
#             text_label = ""
#
#         # ---------- 4. Downsample 生成 LQ ----------
#         img_lq = degrade_image_np(img_gt, scale)
#         #img_lq = imresize(img_gt, 1 / scale)
#
#         # ---------- 5. Patch crop ----------
#         if self.opt['phase'] == 'train':
#             gt_size = self.opt['gt_size']
#             img_gt, img_lq, (top, left) = paired_random_crop(
#                 img_gt, img_lq, gt_size, scale, gt_path, return_coords=True
#             )
#
#             if edge_full is not None:
#                 edge_patch = edge_full[top:top+gt_size, left:left+gt_size]
#                 edge_patch = edge_patch[..., None]  # HWC -> HW1
#             else:
#                 edge_patch = None
#
#             if mask_full is not None:
#                 mask_patch = mask_full[top:top+gt_size, left:left+gt_size]
#                 mask_patch = mask_patch[..., None]
#             else:
#                 mask_patch = None
#
#             # ---------- 6. Augment (同步增强) ----------
#             imgs = [img_gt, img_lq]
#             if edge_patch is not None:
#                 imgs.append(edge_patch)
#             if mask_patch is not None:
#                 imgs.append(mask_patch)
#
#             imgs = augment(imgs, self.opt['use_hflip'], self.opt['use_rot'])
#
#             # 解包
#             img_gt, img_lq = imgs[0], imgs[1]
#             edge_patch = imgs[2] if edge_full is not None else None
#             mask_patch = imgs[3] if mask_full is not None else None
#
#         else:
#             edge_patch = None
#             mask_patch = None
#
#         # ---------- 7. 转 tensor ----------
#         img_gt, img_lq = img2tensor([img_gt, img_lq], bgr2rgb=True, float32=True)
#
#         if edge_patch is not None:
#             edge_patch = torch.from_numpy(edge_patch.copy().transpose(2, 0, 1)).float()
#         else:
#             edge_patch = torch.zeros((1, img_gt.shape[1], img_gt.shape[2]), dtype=torch.float32)
#
#         if mask_patch is not None:
#             mask_patch = torch.from_numpy(mask_patch.copy().transpose(2, 0, 1)).float()
#         else:
#             mask_patch = torch.zeros((1, img_gt.shape[1], img_gt.shape[2]), dtype=torch.float32)
#
#         # normalize
#         if self.mean is not None or self.std is not None:
#             normalize(img_lq, self.mean, self.std, inplace=True)
#             normalize(img_gt, self.mean, self.std, inplace=True)
#
#         return {
#             'lq': img_lq,
#             'gt': img_gt,
#             'edge': edge_patch,  # ✅ 一定是 Tensor
#             'mask': mask_patch,  # ✅ 新增 mask
#             'text': text_label,  # ✅ 新增文本标签
#             'gt_path': gt_path
#         }
#
#     def __len__(self):
#         return len(self.paths)

@DATASET_REGISTRY.register()
class ImageNetPairedDataset(data.Dataset):

    def __init__(self, opt):
        super(ImageNetPairedDataset, self).__init__()
        self.opt = opt
        self.file_client = None
        self.io_backend_opt = opt['io_backend']
        self.mean = opt.get('mean', None)
        self.std = opt.get('std', None)
        self.gt_folder = opt['dataroot_gt']
        self.mask_folder = opt.get('dataroot_mask', None)   # 文本区域 mask 路径
        self.text_folder = opt.get('dataroot_text', None)   # 文本标签路径

        # 读取路径
        if self.io_backend_opt['type'] == 'lmdb':
            self.io_backend_opt['db_paths'] = [self.gt_folder]
            self.io_backend_opt['client_keys'] = ['gt']
            self.paths = paths_from_lmdb(self.gt_folder)
        elif 'meta_info_file' in self.opt:
            with open(self.opt['meta_info_file'], 'r') as fin:
                self.paths = [line.split(' ')[0] for line in fin]
        else:
            self.paths = sorted(list(scandir(self.gt_folder, full_path=True)))

        # ---------- 最大数量 ----------
        self.max_dataset_size = opt.get('max_dataset_size', None)
        if self.max_dataset_size is not None:
            self.paths = self.paths[:self.max_dataset_size]

    def __getitem__(self, index):
        if self.file_client is None:
            self.file_client = FileClient(self.io_backend_opt.pop('type'), **self.io_backend_opt)

        scale = self.opt['scale']
        gt_path = self.paths[index]

        # ---------- 1. Load GT ----------
        img_bytes = self.file_client.get(gt_path, 'gt')
        img_gt = imfrombytes(img_bytes, float32=True)  # HWC, BGR, [0,1]

        # modcrop
        h, w, _ = img_gt.shape
        h, w = h - h % scale, w - w % scale
        img_gt = img_gt[0:h, 0:w, :]

        # ---------- 2. Load Mask ----------
        basename = osp.splitext(osp.basename(gt_path))[0]
        if self.mask_folder is not None:
            mask_path = osp.join(self.mask_folder, basename + ".npy")
            mask_full = np.load(mask_path).astype(np.float32)  # HxW
        else:
            mask_full = None

        # ---------- 3. Load Text Label ----------
        if self.text_folder is not None:
            text_path = osp.join(self.text_folder, basename + ".txt")
            if osp.exists(text_path):
                with open(text_path, "r", encoding="utf-8") as f:
                    text_label = f.read().strip()
            else:
                text_label = ""
        else:
            text_label = ""

        # ---------- 4. Downsample 生成 LQ ----------
        img_lq = degrade_image_np(img_gt, scale)
        #img_lq = imresize(img_gt, 1 / scale)
        #img_lq = bicubic_downsample(img_gt, 1 / scale)

        # ---------- 5. Patch Crop ----------
        if self.opt['phase'] == 'train':
            gt_size = self.opt['gt_size']
            img_gt, img_lq, (top, left) = paired_random_crop(
                img_gt, img_lq, gt_size, scale, gt_path, return_coords=True
            )

            if mask_full is not None:
                mask_patch = mask_full[top:top+gt_size, left:left+gt_size]
                mask_patch = mask_patch[..., None]  # HWC
            else:
                mask_patch = None

            # ---------- 6. Augment ----------
            imgs = [img_gt, img_lq]
            if mask_patch is not None:
                imgs.append(mask_patch)

            imgs = augment(imgs, self.opt['use_hflip'], self.opt['use_rot'])

            # 解包
            img_gt, img_lq = imgs[0], imgs[1]

            # 现在如果 mask 存在，它是 imgs[2]
            if mask_full is not None:
                mask_patch = imgs[2]
            else:
                mask_patch = None

        else:
            mask_patch = None

        # ---------- 7. 转 tensor ----------
        img_gt, img_lq = img2tensor([img_gt, img_lq], bgr2rgb=True, float32=True)

        if mask_patch is not None:
            mask_patch = torch.from_numpy(mask_patch.copy().transpose(2, 0, 1)).float()
        else:
            mask_patch = torch.zeros((1, img_gt.shape[1], img_gt.shape[2]), dtype=torch.float32)

        # normalize
        if self.mean is not None or self.std is not None:
            normalize(img_lq, self.mean, self.std, inplace=True)
            normalize(img_gt, self.mean, self.std, inplace=True)

        return {
            'lq': img_lq,
            'gt': img_gt,
            'mask': mask_patch,
            'text': text_label,
            'gt_path': gt_path
        }

    def __len__(self):
        return len(self.paths)











