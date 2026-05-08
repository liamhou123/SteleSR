import numpy as np
from paddleocr import PaddleOCR, draw_ocr
from PIL import Image
import cv2

# ocr = PaddleOCR(use_angle_cls=False, lang='ch', use_gpu=False, det_algorithm='DB')
# img_path = '/homes/hwj/data/finetune/truedata/test/HR/重修關帝廟六祖殿並金妝火神廟三殿神像碑記.jpg'
# result = ocr.ocr(img_path, cls=False)
#
# # 可视化
# boxes = [line[0] for line in result[0]]
# image = Image.open(img_path).convert("RGB")
# image_with_box = draw_ocr(np.array(image), boxes)
# Image.fromarray(image_with_box).save("dbnet_output.jpg")
print("✅ 检测完成，输出保存为 dbnet_output.jpg")
