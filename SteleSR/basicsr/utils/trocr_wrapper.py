import torch
from torchvision import transforms
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

class TrOCRWrapper:
    def __init__(self, model_name="microsoft/trocr-base-handwritten", device="cuda"):
        self.device = device
        self.processor = TrOCRProcessor.from_pretrained(model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name).to(device)
        self.model.eval()

    @torch.no_grad()
    def infer(self, image):
        """
        Args:
            image: tensor, shape [C,H,W], range ~[0,1]
        Returns:
            text: decoded string
            probs: tensor [T, V], softmax probability distribution
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)  # [1,C,H,W]

        # ---- 修复点：clip + 转 PIL ----
        image = torch.clamp(image, 0.0, 1.0)  # 防止越界
        to_pil = transforms.ToPILImage()
        pil_image = [to_pil(image[0].cpu())]  # batch size = 1，TrOCRProcessor 需要 list[Image]

        # ---- 调用 processor ----
        pixel_values = self.processor(images=pil_image, return_tensors="pt").pixel_values.to(self.device)

        # ---- 推理 ----
        outputs = self.model.generate(
            pixel_values,
            output_scores=True,
            return_dict_in_generate=True
        )

        # 解码文本
        text = self.processor.batch_decode(outputs.sequences, skip_special_tokens=True)[0]

        # 概率分布 [T,V]
        logits = torch.stack(outputs.scores, dim=1)[0]  # [T,V]  # [B,T,V]
        #probs = torch.nn.functional.softmax(logits, dim=-1)[0]  # [T,V]

        return text, logits
