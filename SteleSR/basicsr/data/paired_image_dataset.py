import os
import os.path as osp
import numpy as np
import torch
from torch.utils import data as data
from torchvision.transforms.functional import normalize

from basicsr.data.data_util import paired_paths_from_folder, paired_paths_from_lmdb, paired_paths_from_meta_info_file
from basicsr.data.transforms import augment, paired_random_crop
from basicsr.utils import FileClient, bgr2ycbcr, imfrombytes, img2tensor
from basicsr.utils.registry import DATASET_REGISTRY

@DATASET_REGISTRY.register()
class PairedImageDataset(data.Dataset):
    """Paired image dataset for image restoration, with optional text masks and text labels."""

    def __init__(self, opt):
        super(PairedImageDataset, self).__init__()
        self.opt = opt
        self.file_client = None
        self.io_backend_opt = opt['io_backend']
        self.mean = opt.get('mean', None)
        self.std = opt.get('std', None)

        self.gt_folder, self.lq_folder = opt['dataroot_gt'], opt['dataroot_lq']
        self.mask_folder = opt.get('dataroot_mask', None)  # ✅ 仅保留 mask
        self.text_folder = opt.get('dataroot_text', None)

        self.filename_tmpl = opt.get('filename_tmpl', '{}')

        # 读取路径
        if self.io_backend_opt['type'] == 'lmdb':
            self.io_backend_opt['db_paths'] = [self.lq_folder, self.gt_folder]
            self.io_backend_opt['client_keys'] = ['lq', 'gt']
            self.paths = paired_paths_from_lmdb([self.lq_folder, self.gt_folder], ['lq', 'gt'])
        elif 'meta_info_file' in self.opt and self.opt['meta_info_file'] is not None:
            self.paths = paired_paths_from_meta_info_file(
                [self.lq_folder, self.gt_folder], ['lq', 'gt'],
                self.opt['meta_info_file'], self.filename_tmpl
            )
        else:
            self.paths = paired_paths_from_folder(
                [self.lq_folder, self.gt_folder], ['lq', 'gt'], self.filename_tmpl
            )

        # 最大数据量
        self.max_dataset_size = opt.get('max_dataset_size', None)
        if self.max_dataset_size is not None:
            self.paths = self.paths[:self.max_dataset_size]

    def __getitem__(self, index):

        # 初始化 FileClient
        if self.file_client is None:
            self.file_client = FileClient(self.io_backend_opt.pop('type'), **self.io_backend_opt)

        scale = self.opt['scale']

        # ---------- 1. Load GT ----------
        gt_path = self.paths[index]['gt_path']
        img_bytes = self.file_client.get(gt_path, 'gt')
        img_gt = imfrombytes(img_bytes, float32=True)

        # ---------- 2. Load LQ ----------
        lq_path = self.paths[index]['lq_path']
        img_bytes = self.file_client.get(lq_path, 'lq')
        img_lq = imfrombytes(img_bytes, float32=True)

        # ---------- 3. Load Mask ----------
        mask_full = None
        if self.mask_folder is not None:
            basename = osp.splitext(osp.basename(gt_path))[0]
            mask_path = osp.join(self.mask_folder, basename + ".npy")
            if osp.exists(mask_path):
                mask_full = np.load(mask_path).astype(np.float32)

        # ---------- 4. Load Text ----------
        if self.text_folder is not None:
            basename = osp.splitext(osp.basename(gt_path))[0]
            text_path = osp.join(self.text_folder, basename + ".txt")
            if osp.exists(text_path):
                with open(text_path, "r", encoding="utf-8") as f:
                    text_label = f.read().strip()
            else:
                text_label = ""
        else:
            text_label = ""

        # ---------- 5. Train Augmentation ----------
        if self.opt['phase'] == 'train':
            gt_size = self.opt['gt_size']

            # random crop
            img_gt, img_lq, (top, left) = paired_random_crop(
                img_gt, img_lq, gt_size, scale, gt_path, return_coords=True
            )

            # mask crop
            if mask_full is not None:
                mask_patch = mask_full[top:top + gt_size, left:left + gt_size]
                if mask_patch.ndim == 2:
                    mask_patch = mask_patch[..., None]
            else:
                mask_patch = None

            # augment — 现在 imgs 只有三个：
            # [img_gt, img_lq, mask_patch?]
            imgs = [img_gt, img_lq]
            if mask_patch is not None:
                imgs.append(mask_patch)

            imgs = augment(imgs, self.opt['use_hflip'], self.opt['use_rot'])

            img_gt, img_lq = imgs[0], imgs[1]
            mask_patch = imgs[2] if mask_full is not None else None

        else:
            # 非训练：不 crop
            mask_patch = None
            if mask_full is not None:
                h_lq, w_lq = img_lq.shape[:2]
                mask_patch = mask_full[0:h_lq * scale, 0:w_lq * scale]
                if mask_patch.ndim == 2:
                    mask_patch = mask_patch[..., None]

        # ---------- 6. 转 Tensor ----------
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
            'mask': mask_patch,   # only mask kept
            'text': text_label,   # text label
            'lq_path': lq_path,
            'gt_path': gt_path
        }

    def __len__(self):
        return len(self.paths)


# @DATASET_REGISTRY.register()
# class PairedImageDataset(data.Dataset):
#     """Paired image dataset for image restoration, with optional edge maps and text masks."""
#
#     def __init__(self, opt):
#         super(PairedImageDataset, self).__init__()
#         self.opt = opt
#         self.file_client = None
#         self.io_backend_opt = opt['io_backend']
#         self.mean = opt.get('mean', None)
#         self.std = opt.get('std', None)
#
#         self.gt_folder, self.lq_folder = opt['dataroot_gt'], opt['dataroot_lq']
#         self.edge_folder = opt.get('dataroot_edge', None)  # ✅ 边缘图路径
#         self.mask_folder = opt.get('dataroot_mask', None)  # ✅ 文本区域 mask 路径
#         self.text_folder = opt.get('dataroot_text', None)  # ✅ 文本标签路径
#
#         if 'filename_tmpl' in opt:
#             self.filename_tmpl = opt['filename_tmpl']
#         else:
#             self.filename_tmpl = '{}'
#
#         # 读取路径
#         if self.io_backend_opt['type'] == 'lmdb':
#             self.io_backend_opt['db_paths'] = [self.lq_folder, self.gt_folder]
#             self.io_backend_opt['client_keys'] = ['lq', 'gt']
#             self.paths = paired_paths_from_lmdb([self.lq_folder, self.gt_folder], ['lq', 'gt'])
#         elif 'meta_info_file' in self.opt and self.opt['meta_info_file'] is not None:
#             self.paths = paired_paths_from_meta_info_file(
#                 [self.lq_folder, self.gt_folder], ['lq', 'gt'],
#                 self.opt['meta_info_file'], self.filename_tmpl
#             )
#         else:
#             self.paths = paired_paths_from_folder(
#                 [self.lq_folder, self.gt_folder], ['lq', 'gt'], self.filename_tmpl
#             )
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
#
#         # ---------- 1. Load GT ----------
#         gt_path = self.paths[index]['gt_path']
#         img_bytes = self.file_client.get(gt_path, 'gt')
#         img_gt = imfrombytes(img_bytes, float32=True)  # HWC, BGR, [0,1]
#
#         # ---------- 2. Load LQ ----------
#         lq_path = self.paths[index]['lq_path']
#         img_bytes = self.file_client.get(lq_path, 'lq')
#         img_lq = imfrombytes(img_bytes, float32=True)  # HWC, BGR, [0,1]
#
#         # ---------- 3. Load Edge ----------
#         edge_full = None
#         if self.edge_folder is not None:
#             basename = osp.splitext(osp.basename(gt_path))[0]
#             edge_path = osp.join(self.edge_folder, basename + ".npy")
#             if osp.exists(edge_path):
#                 edge_full = np.load(edge_path).astype(np.float32)
#
#         # ---------- 4. Load Mask ----------
#         mask_full = None
#         if self.mask_folder is not None:
#             basename = osp.splitext(osp.basename(gt_path))[0]
#             mask_path = osp.join(self.mask_folder, basename + ".npy")
#             if osp.exists(mask_path):
#                 mask_full = np.load(mask_path).astype(np.float32)
#
#         # --- Load Text Label ---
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
#         # ---------- 5. Training Augmentation ----------
#         if self.opt['phase'] == 'train':
#             gt_size = self.opt['gt_size']
#             # random crop
#             img_gt, img_lq, (top, left) = paired_random_crop(
#                 img_gt, img_lq, gt_size, scale, gt_path, return_coords=True
#             )
#
#             # 同步裁剪 edge
#             if edge_full is not None:
#                 edge_patch = edge_full[top:top + gt_size, left:left + gt_size]
#                 if edge_patch.ndim == 2:
#                     edge_patch = edge_patch[..., None]
#             else:
#                 edge_patch = None
#
#             # 同步裁剪 mask
#             if mask_full is not None:
#                 mask_patch = mask_full[top:top + gt_size, left:left + gt_size]
#                 if mask_patch.ndim == 2:
#                     mask_patch = mask_patch[..., None]
#             else:
#                 mask_patch = None
#
#             # flip, rotation (同步增强)
#             imgs = [img_gt, img_lq]
#             if edge_patch is not None:
#                 imgs.append(edge_patch)
#             if mask_patch is not None:
#                 imgs.append(mask_patch)
#
#             imgs = augment(imgs, self.opt['use_hflip'], self.opt['use_rot'])
#
#             img_gt, img_lq = imgs[0], imgs[1]
#             edge_patch = imgs[2] if edge_full is not None else None
#             mask_patch = imgs[3] if mask_full is not None else None
#
#         else:
#             edge_patch = None
#             mask_patch = None
#             if edge_full is not None:
#                 h_lq, w_lq = img_lq.shape[:2]
#                 edge_patch = edge_full[0:h_lq * scale, 0:w_lq * scale]
#                 if edge_patch.ndim == 2:
#                     edge_patch = edge_patch[..., None]
#             if mask_full is not None:
#                 h_lq, w_lq = img_lq.shape[:2]
#                 mask_patch = mask_full[0:h_lq * scale, 0:w_lq * scale]
#                 if mask_patch.ndim == 2:
#                     mask_patch = mask_patch[..., None]
#
#         # ---------- 6. 转 tensor ----------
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
#             'edge': edge_patch,      # ✅ 边缘图
#             'mask': mask_patch, # ✅ 文本区域 mask
#             'text': text_label,  # ✅ 新增文本标签
#             'lq_path': lq_path,
#             'gt_path': gt_path
#         }
#
#     def __len__(self):
#         return len(self.paths)

