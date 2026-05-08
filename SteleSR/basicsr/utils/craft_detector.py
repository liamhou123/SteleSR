import cv2
import torch
import numpy as np
from torchvision import transforms
from CRAFT.craft import CRAFT  # 你需从官方仓库引入 craft.py 并放到 basicsr/utils/
from CRAFT.craft_utils import getDetBoxes


class CraftDetector:
    def __init__(self,
                 model_path='/homes/hwj/code/BasicSR-master/CRAFT/craft_mlt_25k.pth',
                 use_cuda=True,
                 canvas_size=1280,
                 mag_ratio=1.5,
                 text_threshold=0.7,
                 link_threshold=0.4,
                 low_text=0.4):
        self.use_cuda = use_cuda and torch.cuda.is_available()
        self.canvas_size = canvas_size
        self.mag_ratio = mag_ratio
        self.text_threshold = text_threshold
        self.link_threshold = link_threshold
        self.low_text = low_text

        self.model = CRAFT()
        self.model.load_state_dict(self.copy_state_dict(torch.load(model_path, map_location='cpu')))
        self.model.eval()
        if self.use_cuda:
            self.model = self.model.cuda()

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def detect_boxes(self, image):
        """输入 RGB 图像（numpy），输出字符区域 box list"""
        # ✅ 如果是 4 通道图像（如 SR 输出），只保留 RGB 三通道
        if image.shape[-1] == 4:
            image = image[:, :, :3]

        image_np = np.array(image)
        # resize image
        img_resized, target_ratio, _ = self.resize_aspect_ratio(image_np, self.canvas_size, self.mag_ratio)
        ratio_h = ratio_w = 1 / target_ratio

        # preprocess
        x = self.transform(img_resized).unsqueeze(0)
        if self.use_cuda:
            x = x.cuda()

        # forward
        with torch.no_grad():
            y, _ = self.model(x)

        score_text = y[0, :, :, 0].cpu().numpy()
        score_link = y[0, :, :, 1].cpu().numpy()

        # get boxes
        boxes, _ = getDetBoxes(score_text, score_link, self.text_threshold, self.link_threshold, self.low_text)

        # coordinate adjustment
        boxes = self.adjust_result_coordinates(boxes, ratio_w, ratio_h)
        return boxes

    def detect_mask(self, image: np.ndarray) -> np.ndarray:
        """检测文本区域，返回二值 mask 图"""
        if image.shape[-1] > 3:
            image = image[:, :, :3]  # 去除 alpha 通道

        if image.dtype != np.uint8:
            image = (image.astype(np.float32) * 255).clip(0, 255).astype(np.uint8)

        boxes = self.detect_boxes(image)  # 此处应返回 polygon list

        if len(boxes) == 0:
            return np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)

        mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
        for box in boxes:
            cv2.fillPoly(mask, [np.array(box, dtype=np.int32)], 1)

        return mask
    @staticmethod
    def resize_aspect_ratio(img, canvas_size, mag_ratio=1):
        """Resize keeping aspect ratio"""
        height, width, _ = img.shape
        target_size = mag_ratio * max(height, width)
        if target_size > canvas_size:
            target_size = canvas_size

        ratio = target_size / max(height, width)
        target_h, target_w = int(height * ratio), int(width * ratio)
        proc = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        # make canvas
        target_h32 = target_h + (32 - target_h % 32) if target_h % 32 != 0 else target_h
        target_w32 = target_w + (32 - target_w % 32) if target_w % 32 != 0 else target_w
        canvas = np.zeros((target_h32, target_w32, 3), dtype=np.uint8)
        canvas[:target_h, :target_w, :] = proc

        return canvas, ratio, (target_h32, target_w32)

    @staticmethod
    def adjust_result_coordinates(boxes, ratio_w, ratio_h):
        adjusted = []
        for box in boxes:
            box = np.array(box)
            box[:, 0] *= ratio_w
            box[:, 1] *= ratio_h
            adjusted.append(box)
        return adjusted

    @staticmethod
    def copy_state_dict(state_dict):
        if list(state_dict.keys())[0].startswith("module"):
            new_state_dict = {}
            for k, v in state_dict.items():
                new_state_dict[k.replace("module.", "")] = v
            return new_state_dict
        else:
            return state_dict
