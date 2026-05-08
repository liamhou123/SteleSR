import os
import os.path as osp
import numpy as np
import torch
from torch.utils import data as data
from torchvision.transforms.functional import normalize

from basicsr.data.data_util import paired_paths_from_folder, paired_paths_from_lmdb
from basicsr.data.transforms import augment, paired_random_crop
from basicsr.utils import FileClient, imfrombytes, img2tensor
from basicsr.utils.registry import DATASET_REGISTRY

@DATASET_REGISTRY.register(suffix='basicsr')
class RealESRGANPairedDataset(data.Dataset):
    """Paired image dataset for image restoration (mask + text only)."""

    def __init__(self, opt):
        super(RealESRGANPairedDataset, self).__init__()
        self.opt = opt
        self.file_client = None
        self.io_backend_opt = opt['io_backend']

        # normalization
        self.mean = opt.get('mean', None)
        self.std = opt.get('std', None)

        # dataset roots
        self.gt_folder = opt['dataroot_gt']
        self.lq_folder = opt['dataroot_lq']
        self.mask_folder = opt.get('dataroot_mask', None)   # 只保留 mask
        self.text_folder = opt.get('dataroot_text', None)

        self.filename_tmpl = opt.get('filename_tmpl', '{}')

        # ----- construct paths -----
        if self.io_backend_opt['type'] == 'lmdb':
            self.io_backend_opt['db_paths'] = [self.lq_folder, self.gt_folder]
            self.io_backend_opt['client_keys'] = ['lq', 'gt']
            self.paths = paired_paths_from_lmdb([self.lq_folder, self.gt_folder], ['lq', 'gt'])
        elif 'meta_info' in self.opt and self.opt['meta_info'] is not None:
            with open(self.opt['meta_info']) as fin:
                paths = [line.strip() for line in fin]
            self.paths = []
            for path in paths:
                gt_path, lq_path = path.split(', ')
                gt_path = osp.join(self.gt_folder, gt_path)
                lq_path = osp.join(self.lq_folder, lq_path)
                self.paths.append(dict(gt_path=gt_path, lq_path=lq_path))
        else:
            self.paths = paired_paths_from_folder(
                [self.lq_folder, self.gt_folder], ['lq', 'gt'], self.filename_tmpl)

        # max dataset size
        self.max_dataset_size = opt.get('max_dataset_size', None)
        if self.max_dataset_size is not None:
            self.paths = self.paths[:self.max_dataset_size]

    def __getitem__(self, index):

        if self.file_client is None:
            self.file_client = FileClient(self.io_backend_opt.pop('type'), **self.io_backend_opt)

        scale = self.opt['scale']
        gt_path = self.paths[index]['gt_path']
        lq_path = self.paths[index]['lq_path']

        # ---------- 1. Load GT/LQ ----------
        img_bytes = self.file_client.get(gt_path, 'gt')
        img_gt = imfrombytes(img_bytes, float32=True)
        img_bytes = self.file_client.get(lq_path, 'lq')
        img_lq = imfrombytes(img_bytes, float32=True)

        # ---------- 2. Load Mask ----------
        basename = osp.splitext(osp.basename(gt_path))[0]

        if self.mask_folder is not None:
            mask_path = osp.join(self.mask_folder, basename + ".npy")
            if osp.exists(mask_path):
                mask_full = np.load(mask_path).astype(np.float32)
            else:
                mask_full = None
        else:
            mask_full = None

        # ---------- 3. Load Text Label ----------
        if self.text_folder is not None:
            text_path = osp.join(self.text_folder, basename + ".txt")
            if osp.exists(text_path):
                with open(text_path, 'r', encoding='utf-8') as f:
                    text_label = f.read().strip()
            else:
                text_label = ""
        else:
            text_label = ""

        # ---------- 4. Training Crop/Augment ----------
        if self.opt['phase'] == 'train':
            gt_size = self.opt['gt_size']
            img_gt, img_lq, (top, left) = paired_random_crop(
                img_gt, img_lq, gt_size, scale, gt_path, return_coords=True)

            # crop mask only
            if mask_full is not None:
                mask_patch = mask_full[top:top + gt_size, left:left + gt_size]
                mask_patch = np.ascontiguousarray(mask_patch[..., None])
            else:
                mask_patch = None

            # augment - 只有 gt/lq/mask
            imgs = [img_gt, img_lq]
            if mask_patch is not None:
                imgs.append(mask_patch)

            imgs = augment(imgs, self.opt['use_hflip'], self.opt['use_rot'])

            img_gt = imgs[0]
            img_lq = imgs[1]
            mask_patch = imgs[2] if mask_patch is not None else None

        else:
            mask_patch = None

        # ---------- 5. To Tensor ----------
        img_gt, img_lq = img2tensor([img_gt, img_lq], bgr2rgb=True, float32=True)

        if mask_patch is not None:
            mask_patch = torch.from_numpy(
                np.ascontiguousarray(mask_patch.transpose(2, 0, 1))
            ).float()
        else:
            # default to zero mask
            mask_patch = torch.zeros((1, img_gt.shape[1], img_gt.shape[2]), dtype=torch.float32)

        # ---------- 6. Normalize ----------
        if self.mean is not None or self.std is not None:
            normalize(img_lq, self.mean, self.std, inplace=True)
            normalize(img_gt, self.mean, self.std, inplace=True)

        # ---------- 7. Return ----------
        return {
            'lq': img_lq,
            'gt': img_gt,
            'mask': mask_patch,      # ← 只保留 mask
            'text': text_label,      # ← 文本标签
            'lq_path': lq_path,
            'gt_path': gt_path
        }

    def __len__(self):
        return len(self.paths)


# @DATASET_REGISTRY.register(suffix='basicsr')
# class RealESRGANPairedDataset(data.Dataset):
#     """Paired image dataset for image restoration (extended with edge/mask/text support)."""
#
#     def __init__(self, opt):
#         super(RealESRGANPairedDataset, self).__init__()
#         self.opt = opt
#         self.file_client = None
#         self.io_backend_opt = opt['io_backend']
#
#         # normalization
#         self.mean = opt.get('mean', None)
#         self.std = opt.get('std', None)
#
#         # dataset roots
#         self.gt_folder = opt['dataroot_gt']
#         self.lq_folder = opt['dataroot_lq']
#         self.edge_folder = opt.get('dataroot_edge', None)   # ✅ 边缘图路径
#         self.mask_folder = opt.get('dataroot_mask', None)   # ✅ 文本区域 mask 路径
#         self.text_folder = opt.get('dataroot_text', None)   # ✅ 文本标签路径
#
#         self.filename_tmpl = opt.get('filename_tmpl', '{}')
#
#         # ----- construct paths -----
#         if self.io_backend_opt['type'] == 'lmdb':
#             self.io_backend_opt['db_paths'] = [self.lq_folder, self.gt_folder]
#             self.io_backend_opt['client_keys'] = ['lq', 'gt']
#             self.paths = paired_paths_from_lmdb([self.lq_folder, self.gt_folder], ['lq', 'gt'])
#         elif 'meta_info' in self.opt and self.opt['meta_info'] is not None:
#             with open(self.opt['meta_info']) as fin:
#                 paths = [line.strip() for line in fin]
#             self.paths = []
#             for path in paths:
#                 gt_path, lq_path = path.split(', ')
#                 gt_path = osp.join(self.gt_folder, gt_path)
#                 lq_path = osp.join(self.lq_folder, lq_path)
#                 self.paths.append(dict(gt_path=gt_path, lq_path=lq_path))
#         else:
#             self.paths = paired_paths_from_folder([self.lq_folder, self.gt_folder], ['lq', 'gt'], self.filename_tmpl)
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
#         gt_path = self.paths[index]['gt_path']
#         lq_path = self.paths[index]['lq_path']
#
#         # ---------- 1. Load GT/LQ ----------
#         img_bytes = self.file_client.get(gt_path, 'gt')
#         img_gt = imfrombytes(img_bytes, float32=True)
#         img_bytes = self.file_client.get(lq_path, 'lq')
#         img_lq = imfrombytes(img_bytes, float32=True)
#
#         # ---------- 2. Load Edge Map ----------
#         basename = osp.splitext(osp.basename(gt_path))[0]
#         if self.edge_folder is not None:
#             edge_path = osp.join(self.edge_folder, basename + ".npy")
#             if osp.exists(edge_path):
#                 edge_full = np.load(edge_path).astype(np.float32)
#             else:
#                 edge_full = None
#         else:
#             edge_full = None
#
#         # ---------- 3. Load Mask ----------
#         if self.mask_folder is not None:
#             mask_path = osp.join(self.mask_folder, basename + ".npy")
#             if osp.exists(mask_path):
#                 mask_full = np.load(mask_path).astype(np.float32)
#             else:
#                 mask_full = None
#         else:
#             mask_full = None
#
#         # ---------- 4. Load Text Label ----------
#         if self.text_folder is not None:
#             text_path = osp.join(self.text_folder, basename + ".txt")
#             if osp.exists(text_path):
#                 with open(text_path, 'r', encoding='utf-8') as f:
#                     text_label = f.read().strip()
#             else:
#                 text_label = ""
#         else:
#             text_label = ""
#
#         # ---------- 5. Training Crop/Augment ----------
#         if self.opt['phase'] == 'train':
#             gt_size = self.opt['gt_size']
#             img_gt, img_lq, (top, left) = paired_random_crop(
#                 img_gt, img_lq, gt_size, scale, gt_path, return_coords=True
#             )
#
#             # crop edge/mask
#             if edge_full is not None:
#                 edge_patch = edge_full[top:top + gt_size, left:left + gt_size]
#                 edge_patch = np.ascontiguousarray(edge_patch[..., None])
#             else:
#                 edge_patch = None
#
#             if mask_full is not None:
#                 mask_patch = mask_full[top:top + gt_size, left:left + gt_size]
#                 mask_patch = np.ascontiguousarray(mask_patch[..., None])
#             else:
#                 mask_patch = None
#
#             # augment (同步翻转/旋转)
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
#             edge_patch, mask_patch = None, None
#
#         # ---------- 6. To Tensor ----------
#         img_gt, img_lq = img2tensor([img_gt, img_lq], bgr2rgb=True, float32=True)
#
#         if edge_patch is not None:
#             #edge_patch = torch.from_numpy(edge_patch.transpose(2, 0, 1)).float()
#             edge_patch = torch.from_numpy(np.ascontiguousarray(edge_patch.transpose(2, 0, 1))).float()
#
#         else:
#             edge_patch = torch.zeros((1, img_gt.shape[1], img_gt.shape[2]), dtype=torch.float32)
#
#         if mask_patch is not None:
#             #mask_patch = torch.from_numpy(mask_patch.transpose(2, 0, 1)).float()
#             mask_patch = torch.from_numpy(np.ascontiguousarray(mask_patch.transpose(2, 0, 1))).float()
#         else:
#             mask_patch = torch.zeros((1, img_gt.shape[1], img_gt.shape[2]), dtype=torch.float32)
#
#         # ---------- 7. Normalize ----------
#         if self.mean is not None or self.std is not None:
#             normalize(img_lq, self.mean, self.std, inplace=True)
#             normalize(img_gt, self.mean, self.std, inplace=True)
#
#         # ---------- 8. Return ----------
#         return {
#             'lq': img_lq,
#             'gt': img_gt,
#             'edge': edge_patch,  # ✅ 边缘图
#             'mask': mask_patch,  # ✅ 文本区域 mask
#             'text': text_label,  # ✅ 文本标签
#             'lq_path': lq_path,
#             'gt_path': gt_path
#         }
#
#     def __len__(self):
#         return len(self.paths)


# import os
# from torch.utils import data as data
# from torchvision.transforms.functional import normalize
#
# from basicsr.data.data_util import paired_paths_from_folder, paired_paths_from_lmdb
# from basicsr.data.transforms import augment, paired_random_crop
# from basicsr.utils import FileClient, imfrombytes, img2tensor
# from basicsr.utils.registry import DATASET_REGISTRY
#
#
# @DATASET_REGISTRY.register(suffix='basicsr')
# class RealESRGANPairedDataset(data.Dataset):
#     """Paired image dataset for image restoration.
#
#     Read LQ (Low Quality, e.g. LR (Low Resolution), blurry, noisy, etc) and GT image pairs.
#
#     There are three modes:
#
#     1. **lmdb**: Use lmdb files. If opt['io_backend'] == lmdb.
#     2. **meta_info_file**: Use meta information file to generate paths. \
#         If opt['io_backend'] != lmdb and opt['meta_info_file'] is not None.
#     3. **folder**: Scan folders to generate paths. The rest.
#
#     Args:
#         opt (dict): Config for train datasets. It contains the following keys:
#         dataroot_gt (str): Data root path for gt.
#         dataroot_lq (str): Data root path for lq.
#         meta_info (str): Path for meta information file.
#         io_backend (dict): IO backend type and other kwarg.
#         filename_tmpl (str): Template for each filename. Note that the template excludes the file extension.
#             Default: '{}'.
#         gt_size (int): Cropped patched size for gt patches.
#         use_hflip (bool): Use horizontal flips.
#         use_rot (bool): Use rotation (use vertical flip and transposing h and w for implementation).
#         scale (bool): Scale, which will be added automatically.
#         phase (str): 'train' or 'val'.
#     """
#
#     def __init__(self, opt):
#         super(RealESRGANPairedDataset, self).__init__()
#         self.opt = opt
#         self.file_client = None
#         self.io_backend_opt = opt['io_backend']
#         # mean and std for normalizing the input images
#         self.mean = opt['mean'] if 'mean' in opt else None
#         self.std = opt['std'] if 'std' in opt else None
#
#         self.gt_folder, self.lq_folder = opt['dataroot_gt'], opt['dataroot_lq']
#         self.filename_tmpl = opt['filename_tmpl'] if 'filename_tmpl' in opt else '{}'
#
#         # file client (lmdb io backend)
#         if self.io_backend_opt['type'] == 'lmdb':
#             self.io_backend_opt['db_paths'] = [self.lq_folder, self.gt_folder]
#             self.io_backend_opt['client_keys'] = ['lq', 'gt']
#             self.paths = paired_paths_from_lmdb([self.lq_folder, self.gt_folder], ['lq', 'gt'])
#         elif 'meta_info' in self.opt and self.opt['meta_info'] is not None:
#             # disk backend with meta_info
#             # Each line in the meta_info describes the relative path to an image
#             with open(self.opt['meta_info']) as fin:
#                 paths = [line.strip() for line in fin]
#             self.paths = []
#             for path in paths:
#                 gt_path, lq_path = path.split(', ')
#                 gt_path = os.path.join(self.gt_folder, gt_path)
#                 lq_path = os.path.join(self.lq_folder, lq_path)
#                 self.paths.append(dict([('gt_path', gt_path), ('lq_path', lq_path)]))
#         else:
#             # disk backend
#             # it will scan the whole folder to get meta info
#             # it will be time-consuming for folders with too many files. It is recommended using an extra meta txt file
#             self.paths = paired_paths_from_folder([self.lq_folder, self.gt_folder], ['lq', 'gt'], self.filename_tmpl)
#
#     def __getitem__(self, index):
#         if self.file_client is None:
#             self.file_client = FileClient(self.io_backend_opt.pop('type'), **self.io_backend_opt)
#
#         scale = self.opt['scale']
#
#         # Load gt and lq images. Dimension order: HWC; channel order: BGR;
#         # image range: [0, 1], float32.
#         gt_path = self.paths[index]['gt_path']
#         img_bytes = self.file_client.get(gt_path, 'gt')
#         img_gt = imfrombytes(img_bytes, float32=True)
#         lq_path = self.paths[index]['lq_path']
#         img_bytes = self.file_client.get(lq_path, 'lq')
#         img_lq = imfrombytes(img_bytes, float32=True)
#
#         # augmentation for training
#         if self.opt['phase'] == 'train':
#             gt_size = self.opt['gt_size']
#             # random crop
#             img_gt, img_lq = paired_random_crop(img_gt, img_lq, gt_size, scale, gt_path)
#             # flip, rotation
#             img_gt, img_lq = augment([img_gt, img_lq], self.opt['use_hflip'], self.opt['use_rot'])
#
#         # BGR to RGB, HWC to CHW, numpy to tensor
#         img_gt, img_lq = img2tensor([img_gt, img_lq], bgr2rgb=True, float32=True)
#         # normalize
#         if self.mean is not None or self.std is not None:
#             normalize(img_lq, self.mean, self.std, inplace=True)
#             normalize(img_gt, self.mean, self.std, inplace=True)
#
#         return {'lq': img_lq, 'gt': img_gt, 'lq_path': lq_path, 'gt_path': gt_path}
#
#     def __len__(self):
#         return len(self.paths)
