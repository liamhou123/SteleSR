import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from basicsr.utils.registry import LOSS_REGISTRY
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ---------------- TrOCR Wrapper ----------------
class TrOCRWrapper:
    """
    Wrapper around HuggingFace TrOCR VisionEncoderDecoderModel.
    infer(...) 返回:
      texts: list[str] (len == batch_size)
      logits: torch.Tensor, shape (B, T, V)  -- raw logits (未 softmax)
    """
    def __init__(self, model_name="/homes/hwj/code/BasicSR-master/trocr/cust-data/weights", device="cuda"):
        self.device = device
        self.processor = TrOCRProcessor.from_pretrained(model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name).to(device)
        self.model.eval()
        self.to_pil = transforms.ToPILImage()

    @torch.no_grad()
    def infer(self, images):
        """
        Args:
            images:
                - torch.Tensor [C,H,W]  (单张)
                - torch.Tensor [B,C,H,W] (批量)
                - list[PIL.Image]        (批量 PIL)
        Returns:
            (texts, logits)
              texts: list[str] (len=B)
              logits: torch.Tensor (B, T, V)  (未归一化 logits)
        """
        # --- normalize input types ---
        pil_images = []
        if isinstance(images, torch.Tensor):
            if images.dim() == 3:
                images = images.unsqueeze(0)
            for i in range(images.size(0)):
                pil_images.append(self.to_pil(images[i].cpu().clamp(0.0,1.0)))
            batch_size = images.size(0)
        elif isinstance(images, (list, tuple)):
            for im in images:
                if isinstance(im, Image.Image):
                    pil_images.append(im)
                elif isinstance(im, torch.Tensor):
                    pil_images.append(self.to_pil(im.cpu().clamp(0.0,1.0)))
                else:
                    raise ValueError("Unsupported image type in list for TrOCRWrapper.infer")
            batch_size = len(pil_images)
        else:
            raise ValueError("Unsupported images input to TrOCRWrapper.infer")

        # processor -> pixel_values
        pixel_values = self.processor(images=pil_images, return_tensors="pt").pixel_values.to(self.device)

        # generate with scores
        outputs = self.model.generate(
            pixel_values,
            output_scores=True,
            return_dict_in_generate=True,
            max_new_tokens=512,
            do_sample=False
        )

        # decode texts
        texts = self.processor.batch_decode(outputs.sequences, skip_special_tokens=True)

        # logits: (B, T, V)
        if hasattr(outputs, "scores") and outputs.scores is not None and len(outputs.scores) > 0:
            logits = torch.stack(outputs.scores, dim=1).to(self.device)
        else:
            # fallback
            encoder_outputs = self.model.encoder(pixel_values=pixel_values, return_dict=True)
            with torch.no_grad():
                dec_inputs = outputs.sequences[:, :-1].to(self.device)
                model_out = self.model(encoder_outputs=encoder_outputs, decoder_input_ids=dec_inputs, return_dict=True)
                logits = model_out.logits

        # 保证长度一致
        if len(texts) < batch_size:
            texts += [""] * (batch_size - len(texts))

        return texts, logits

@LOSS_REGISTRY.register()
class OCRTextLoss(nn.Module):
    """
    Column-level OCR Text Loss using pseudo labels from fuzzy match.
    - Inputs: SR images, HR images, masks [B,1,H,W], full_text_labels (list[str])
    - Masks indicate text columns.
    - For each column, perform OCR -> fuzzy_match -> CE+KL loss
    - Final loss: mean across all columns and batch.
    """
    def __init__(self, trocr_path, device="cuda", lambda_ce=1.0, lambda_kl=0.1, tau=4.0):
        super().__init__()
        self.device = device
        self.lambda_ce = float(lambda_ce)
        self.lambda_kl = float(lambda_kl)
        self.tau = float(tau)
        self.ignore_index = -100

        # TrOCR wrapper
        self.ocr = TrOCRWrapper(trocr_path, device=device)
        self.model = self.ocr.model
        self.processor = self.ocr.processor
        self.tokenizer = self.processor.tokenizer

        # freeze OCR model
        for p in self.model.parameters():
            p.requires_grad = False
        self.model.eval()

        # CE loss
        self.ce_loss_f = nn.CrossEntropyLoss(ignore_index=self.ignore_index, reduction="mean")

        # Image preprocessing params
        fe = getattr(self.processor, "feature_extractor", None)
        if fe:
            self.image_mean = getattr(fe, "image_mean", [0.5,0.5,0.5])
            self.image_std = getattr(fe, "image_std", [0.5,0.5,0.5])
            size = getattr(fe, "size", {"height":224,"width":224})
            self.size = (size["height"], size["width"])
        else:
            self.image_mean = [0.5,0.5,0.5]
            self.image_std = [0.5,0.5,0.5]
            self.size = (224,224)

    def prepare_pixel_values(self, imgs: torch.Tensor) -> torch.Tensor:
        """
        imgs: [B,3,H,W]
        """
        imgs_resized = F.interpolate(imgs, size=self.size, mode='bilinear', align_corners=False)
        mean = torch.tensor(self.image_mean, device=imgs.device).view(1,-1,1,1)
        std = torch.tensor(self.image_std, device=imgs.device).view(1,-1,1,1)
        return (imgs_resized - mean) / std

    @staticmethod
    def fuzzy_match(pred: str, full_text: str) -> str:
        from rapidfuzz import fuzz
        if not pred or not full_text:
            return ""
        best_score, best_sub = 0, ""
        Lp = len(pred)
        if Lp > len(full_text):
            return full_text
        for i in range(len(full_text)-Lp+1):
            sub = full_text[i:i+Lp]
            score = fuzz.ratio(pred, sub)
            if score > best_score:
                best_score, best_sub = score, sub
        return best_sub

    def forward(self, sr_images: torch.Tensor, hr_images: torch.Tensor, full_text_labels=None, masks=None):
        """
        sr_images, hr_images: [B,3,H,W]
        masks: [B,1,H,W] each channel indicates column-level mask (same shape as image)
        """
        device = self.device
        sr_images = sr_images.to(device)
        hr_images = hr_images.to(device)
        B = sr_images.size(0)

        ce_losses, kl_losses = [], []

        for i in range(B):
            sr_img = sr_images[i:i+1]  # [1,3,H,W]
            hr_img = hr_images[i:i+1]
            mask = masks[i] if masks is not None else None  # [1,H,W]
            full_text = full_text_labels[i] if full_text_labels is not None else ""

            # 获取连续列段
            if mask is not None:
                col_ids = mask.squeeze(0).sum(dim=0).nonzero(as_tuple=False).squeeze(1)
                if len(col_ids) == 0:
                    splits = [(0, sr_img.shape[3]-1)]
                else:
                    splits = []
                    start = col_ids[0].item()
                    for j in range(1, len(col_ids)):
                        if col_ids[j].item() != col_ids[j-1].item() + 1:
                            splits.append((start, col_ids[j-1].item()))
                            start = col_ids[j].item()
                    splits.append((start, col_ids[-1].item()))
            else:
                splits = [(0, sr_img.shape[3]-1)]

            # 每列单独 forward OCR
            for start, end in splits:
                sr_col = sr_img[:,:,:,start:end+1]  # [1,3,H,W]
                hr_col = hr_img[:,:,:,start:end+1]

                sr_pv = self.prepare_pixel_values(sr_col)
                hr_pv = self.prepare_pixel_values(hr_col)

                # OCR inference
                sr_text, _ = self.ocr.infer(sr_col)
                pseudo_label = self.fuzzy_match(sr_text[0], full_text)
                if not pseudo_label:
                    continue

                # tokenizer
                enc = self.tokenizer([pseudo_label], padding='longest', return_tensors='pt', add_special_tokens=True)
                input_ids = enc['input_ids'].to(device)
                decoder_input_ids = input_ids[:, :-1].contiguous()
                decoder_target_ids = input_ids[:, 1:].contiguous()
                pad_id = self.tokenizer.pad_token_id or 0
                decoder_target_ids[decoder_target_ids==pad_id] = self.ignore_index

                # encoder SR
                encoder_sr = self.model.encoder(pixel_values=sr_pv, return_dict=True)
                logits_sr = self.model(encoder_outputs=encoder_sr, decoder_input_ids=decoder_input_ids, return_dict=True).logits

                # CE loss
                M,T,V = logits_sr.shape
                ce = self.ce_loss_f(logits_sr.view(-1,V), decoder_target_ids.view(-1))
                ce_losses.append(ce)

                # encoder HR for KL
                with torch.no_grad():
                    encoder_hr = self.model.encoder(pixel_values=hr_pv, return_dict=True)
                    logits_hr = self.model(encoder_outputs=encoder_hr, decoder_input_ids=decoder_input_ids, return_dict=True).logits
                T_min = min(logits_sr.size(1), logits_hr.size(1))
                if T_min > 0:
                    sr_log = F.log_softmax(logits_sr[:, :T_min, :]/self.tau, dim=-1)
                    hr_prob = F.softmax(logits_hr[:, :T_min, :]/self.tau, dim=-1)
                    kl = F.kl_div(sr_log, hr_prob, reduction="batchmean") * (self.tau**2)
                else:
                    kl = torch.tensor(0., device=device)
                kl_losses.append(kl)

        # 总损失
        total_ce = torch.stack(ce_losses).mean()*self.lambda_ce if ce_losses else torch.tensor(0.,device=device)
        total_kl = torch.stack(kl_losses).mean()*self.lambda_kl if kl_losses else torch.tensor(0.,device=device)
        total_loss = total_ce + total_kl

        return total_loss, {"ce": total_ce.detach(), "kl": total_kl.detach()}

# ---------------- OCR Text Loss ----------------
# @LOSS_REGISTRY.register()
# class OCRTextLoss(nn.Module):
#     """
#     OCR Text Loss = lambda_kl * KL + lambda_ctc * CTC
#     - KL: softmax(sr_logits) || softmax(hr_logits)
#     - CTC: log_softmax(sr_logits) vs pseudo-label (fuzzy match SR->full_text)
#     """
#     def __init__(self, trocr_path, device="cuda", lambda_kl=1.0, lambda_ctc=1.0, blank_id=0):
#         super(OCRTextLoss, self).__init__()
#         self.ocr = TrOCRWrapper(trocr_path, device=device)
#         self.lambda_kl = lambda_kl
#         self.lambda_ctc = lambda_ctc
#         self.blank_id = blank_id
#         self.ctc_loss = nn.CTCLoss(blank=blank_id, zero_infinity=True)
#         self.device = device
#
#     def fuzzy_match(self, pred, full_text):
#         """用 fuzzy string 匹配找到最佳伪标签子串"""
#         from rapidfuzz import fuzz
#         if not full_text or not pred:
#             return ""
#         best_score, best_sub = 0, pred
#         for i in range(len(full_text) - len(pred) + 1):
#             sub = full_text[i:i+len(pred)]
#             score = fuzz.ratio(pred, sub)
#             if score > best_score:
#                 best_score, best_sub = score, sub
#         return best_sub
#
#     def forward(self, sr_images, hr_images, full_text_labels=None):
#         eps = 1e-8
#         device = self.device
#
#         # ---------------- get logits ----------------
#         sr_texts, sr_logits = self.ocr.infer(sr_images)
#         hr_texts, hr_logits = self.ocr.infer(hr_images)
#
#         sr_logits = sr_logits.to(device=device, dtype=torch.float32)
#         hr_logits = hr_logits.to(device=device, dtype=torch.float32)
#
#         # ---------------- KL loss ----------------
#         kl_loss = torch.tensor(0.0, device=device)
#         if sr_logits.dim() == 2:
#             sr_logits = sr_logits.unsqueeze(0)
#         if hr_logits.dim() == 2:
#             hr_logits = hr_logits.unsqueeze(0)
#         min_T = min(sr_logits.size(1), hr_logits.size(1))
#         if min_T > 0:
#             sr_probs = F.softmax(sr_logits[:, :min_T, :], dim=-1)
#             hr_probs = F.softmax(hr_logits[:, :min_T, :], dim=-1)
#             kl_loss = F.kl_div(torch.log(sr_probs + eps), hr_probs, reduction="batchmean")
#
#         # ---------------- CTC loss ----------------
#         ctc_loss = torch.tensor(0.0, device=device)
#         if full_text_labels is not None:
#             B = sr_logits.size(0)
#             tokenizer = self.ocr.processor.tokenizer
#             concat_targets, target_lengths, valid_indices = [], [], []
#             for i in range(B):
#                 sr_pred = sr_texts[i] if i < len(sr_texts) else ""
#                 full_text = full_text_labels[i] if i < len(full_text_labels) else ""
#                 pseudo_label = self.fuzzy_match(sr_pred, full_text)
#                 if not pseudo_label:
#                     continue
#                 ids = tokenizer.encode(pseudo_label, add_special_tokens=False)
#                 concat_targets.extend(ids)
#                 target_lengths.append(len(ids))
#                 valid_indices.append(i)
#
#             if len(valid_indices) > 0:
#                 targets = torch.tensor(concat_targets, dtype=torch.long, device=device)
#                 target_lengths_tensor = torch.tensor(target_lengths, dtype=torch.long, device=device)
#                 sr_log_probs_valid = F.log_softmax(sr_logits[valid_indices], dim=-1).permute(1,0,2).contiguous()
#                 input_lengths = torch.full((len(valid_indices),), fill_value=sr_log_probs_valid.size(0), dtype=torch.long, device=device)
#                 try:
#                     ctc_loss = self.ctc_loss(sr_log_probs_valid, targets, input_lengths, target_lengths_tensor)
#                 except Exception as e:
#                     print("[Warning][OCRTextLoss] CTC compute failed:", e)
#                     ctc_loss = torch.tensor(0.0, device=device)
#
#         # ---------------- total loss ----------------
#         # total_loss = self.lambda_kl * kl_loss + self.lambda_ctc * ctc_loss
#         # return total_loss, {"kl": self.lambda_kl * kl_loss, "ctc": self.lambda_ctc * ctc_loss}
#         total_loss = self.lambda_ctc * ctc_loss
#         return total_loss, {"ctc": self.lambda_ctc * ctc_loss}

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torchvision import transforms
# from PIL import Image
# from transformers import TrOCRProcessor, VisionEncoderDecoderModel
# from basicsr.utils.registry import LOSS_REGISTRY
# import os
# os.environ["TOKENIZERS_PARALLELISM"] = "false"
#
# # ---------------- TrOCR Wrapper ----------------
# class TrOCRWrapper:
#     """
#     Wrapper around HuggingFace TrOCR VisionEncoderDecoderModel.
#     infer(...) 返回:
#       texts: list[str] (len == batch_size)
#       logits: torch.Tensor, shape (B, T, V)  -- raw logits (未 softmax)
#     """
#     def __init__(self, model_name="/homes/hwj/code/BasicSR-master/trocr/cust-data/weights", device="cuda"):
#         self.device = device
#         self.processor = TrOCRProcessor.from_pretrained(model_name)
#         self.model = VisionEncoderDecoderModel.from_pretrained(model_name).to(device)
#         self.model.eval()
#         self.to_pil = transforms.ToPILImage()
#
#     @torch.no_grad()
#     def infer(self, images):
#         """
#         Args:
#             images:
#                 - torch.Tensor [C,H,W]  (单张)
#                 - torch.Tensor [B,C,H,W] (批量)
#                 - list[PIL.Image]        (批量 PIL)
#         Returns:
#             (texts, logits)
#               texts: list[str] (len=B)
#               logits: torch.Tensor (B, T, V)  (未归一化 logits)
#         """
#         # --- normalize input types ---
#         pil_images = []
#         if isinstance(images, torch.Tensor):
#             if images.dim() == 3:
#                 images = images.unsqueeze(0)
#             for i in range(images.size(0)):
#                 pil_images.append(self.to_pil(images[i].cpu().clamp(0.0,1.0)))
#             batch_size = images.size(0)
#         elif isinstance(images, (list, tuple)):
#             for im in images:
#                 if isinstance(im, Image.Image):
#                     pil_images.append(im)
#                 elif isinstance(im, torch.Tensor):
#                     pil_images.append(self.to_pil(im.cpu().clamp(0.0,1.0)))
#                 else:
#                     raise ValueError("Unsupported image type in list for TrOCRWrapper.infer")
#             batch_size = len(pil_images)
#         else:
#             raise ValueError("Unsupported images input to TrOCRWrapper.infer")
#
#         # processor -> pixel_values
#         pixel_values = self.processor(images=pil_images, return_tensors="pt").pixel_values.to(self.device)
#
#         # generate with scores
#         outputs = self.model.generate(
#             pixel_values,
#             output_scores=True,
#             return_dict_in_generate=True,
#             max_new_tokens=512,
#             do_sample=False
#         )
#
#         # decode texts
#         texts = self.processor.batch_decode(outputs.sequences, skip_special_tokens=True)
#
#         # logits: (B, T, V)
#         if hasattr(outputs, "scores") and outputs.scores is not None and len(outputs.scores) > 0:
#             logits = torch.stack(outputs.scores, dim=1).to(self.device)
#         else:
#             # fallback
#             encoder_outputs = self.model.encoder(pixel_values=pixel_values, return_dict=True)
#             with torch.no_grad():
#                 dec_inputs = outputs.sequences[:, :-1].to(self.device)
#                 model_out = self.model(encoder_outputs=encoder_outputs, decoder_input_ids=dec_inputs, return_dict=True)
#                 logits = model_out.logits
#
#         # 保证长度一致
#         if len(texts) < batch_size:
#             texts += [""] * (batch_size - len(texts))
#
#         return texts, logits
#
# @LOSS_REGISTRY.register()
# class OCRTextLoss(nn.Module):
#     """
#     Final corrected OCRTextLoss: CE (pseudo_label via fuzzy match) + KL (sr_logits || hr_logits)
#     - Only compute CE+KL on samples that have a pseudo_label (from fuzzy_match).
#     - Reuse SR encoder outputs (avoid duplicate forward).
#     - Use same decoder_input_ids for CE and KL to ensure alignment.
#     - Map tokenizer.pad_token_id -> -100 in targets and use ignore_index=-100.
#     """
#     def __init__(self, trocr_path, device="cuda", lambda_ce=1.0, lambda_kl=0.1, tau=4.0):
#         super().__init__()
#         self.device = device
#         self.lambda_ce = float(lambda_ce)
#         self.lambda_kl = float(lambda_kl)
#         self.tau = float(tau)
#
#         # wrapper for quick text inference
#         self.ocr = TrOCRWrapper(trocr_path, device=device)
#         self.model = self.ocr.model
#         self.processor = self.ocr.processor
#         self.tokenizer = self.processor.tokenizer
#
#         # freeze OCR model params
#         for p in self.model.parameters():
#             p.requires_grad = False
#         self.model.eval()
#
#         # prepare CE loss: use ignore_index=-100
#         self.ignore_index = -100
#         self.ce_loss_f = nn.CrossEntropyLoss(ignore_index=self.ignore_index, reduction="mean")
#
#         # image preprocessing params
#         fe = getattr(self.processor, "feature_extractor", None)
#         if fe is not None:
#             self.image_mean = fe.image_mean if hasattr(fe, "image_mean") else [0.5, 0.5, 0.5]
#             self.image_std = fe.image_std if hasattr(fe, "image_std") else [0.5, 0.5, 0.5]
#             size = getattr(fe, "size", None)
#             if isinstance(size, dict) and "height" in size:
#                 self.size = (size["height"], size["width"])
#             else:
#                 self.size = (224, 224)
#         else:
#             self.image_mean = [0.5, 0.5, 0.5]
#             self.image_std = [0.5, 0.5, 0.5]
#             self.size = (224, 224)
#
#     def prepare_pixel_values(self, imgs: torch.Tensor) -> torch.Tensor:
#         imgs_resized = F.interpolate(imgs, size=self.size, mode='bilinear', align_corners=False)
#         mean = torch.tensor(self.image_mean, device=imgs.device).view(1, -1, 1, 1)
#         std = torch.tensor(self.image_std, device=imgs.device).view(1, -1, 1, 1)
#         pixel_values = (imgs_resized - mean) / std
#         return pixel_values
#
#     def fuzzy_match(self, pred: str, full_text: str) -> str:
#         from rapidfuzz import fuzz
#         if not pred or not full_text:
#             return ""
#         best_score, best_sub = 0, ""
#         Lp = len(pred)
#         if Lp > len(full_text):
#             return full_text
#         for i in range(len(full_text) - Lp + 1):
#             sub = full_text[i:i+Lp]
#             score = fuzz.ratio(pred, sub)
#             if score > best_score:
#                 best_score, best_sub = score, sub
#         return best_sub
#
#     def forward(self, sr_images: torch.Tensor, hr_images: torch.Tensor, full_text_labels=None):
#         device = self.device
#         sr_images = sr_images.to(device)
#         hr_images = hr_images.to(device)
#         B = sr_images.size(0)
#
#         # 0. infer sr_texts via wrapper for fuzzy-match (wrapper uses PIL & no_grad)
#         sr_texts, _ = self.ocr.infer(sr_images)
#
#         # 1. build pseudo_labels via fuzzy_match
#         pseudo_labels = [""] * B
#         if full_text_labels is not None:
#             for i in range(B):
#                 sr_pred = sr_texts[i] if i < len(sr_texts) else ""
#                 full_text = full_text_labels[i] if i < len(full_text_labels) else ""
#                 pseudo_labels[i] = self.fuzzy_match(sr_pred, full_text)
#
#         valid_indices = [i for i, p in enumerate(pseudo_labels) if p]
#         if len(valid_indices) == 0:
#             zero = torch.tensor(0., device=device)
#             return zero, {"ce": zero.detach(), "kl": zero.detach()}
#
#         # 2. prepare pixel_values
#         sr_pv_full = self.prepare_pixel_values(sr_images)
#         hr_pv_full = self.prepare_pixel_values(hr_images)
#
#         sr_pv = sr_pv_full[valid_indices]
#         hr_pv = hr_pv_full[valid_indices]
#
#         # 3. build decoder_input_ids & targets from pseudo_labels
#         pseudo_texts_valid = [pseudo_labels[i] for i in valid_indices]
#         enc = self.tokenizer(pseudo_texts_valid, padding='longest', return_tensors='pt', add_special_tokens=True)
#         input_ids = enc['input_ids'].to(device)
#         decoder_input_ids = input_ids[:, :-1].contiguous()
#         decoder_target_ids = input_ids[:, 1:].contiguous()
#
#         pad_id = self.tokenizer.pad_token_id
#         if pad_id is None:
#             pad_id = 0
#         decoder_target_ids_masked = decoder_target_ids.clone()
#         decoder_target_ids_masked[decoder_target_ids_masked == pad_id] = self.ignore_index
#
#         # 4. forward encoder for SR ONCE (kept grad)
#         encoder_outputs_sr = self.model.encoder(pixel_values=sr_pv, return_dict=True)
#
#         # --- REPLACED: use model(...) to get logits instead of model.lm_head(...) ---
#         # forward decoder for SR (teacher forcing) -> logits for CE
#         decoder_forward_sr = self.model(encoder_outputs=encoder_outputs_sr, decoder_input_ids=decoder_input_ids, return_dict=True)
#         logits_sr = decoder_forward_sr.logits  # [M, T, V]
#
#         # 5. CE loss (flatten)
#         M, T, V = logits_sr.shape
#         logits_flat = logits_sr.view(-1, V)
#         targets_flat = decoder_target_ids_masked.view(-1)
#         ce_loss = self.ce_loss_f(logits_flat, targets_flat)
#
#         # 6. HR logits for KL: compute with same decoder_input_ids but under no_grad
#         with torch.no_grad():
#             encoder_outputs_hr = self.model.encoder(pixel_values=hr_pv, return_dict=True)
#             decoder_forward_hr = self.model(encoder_outputs=encoder_outputs_hr, decoder_input_ids=decoder_input_ids, return_dict=True)
#             logits_hr = decoder_forward_hr.logits.detach()  # [M, T, V]
#
#         # 7. KL loss with temperature
#         T_min = min(logits_sr.size(1), logits_hr.size(1))
#         if T_min > 0:
#             sr_log = F.log_softmax(logits_sr[:, :T_min, :] / max(self.tau, 1e-6), dim=-1)
#             hr_prob = F.softmax(logits_hr[:, :T_min, :] / max(self.tau, 1e-6), dim=-1)
#             kl_loss = F.kl_div(sr_log, hr_prob, reduction="batchmean") * (self.tau ** 2)
#         else:
#             kl_loss = torch.tensor(0., device=device)
#
#         total_loss = self.lambda_ce * ce_loss + self.lambda_kl * kl_loss
#
#         return total_loss, {
#             "ce": (self.lambda_ce * ce_loss).detach(),
#             "kl": (self.lambda_kl * kl_loss).detach()
#         }





# @LOSS_REGISTRY.register()
# class OCRTextLoss(nn.Module):
#     """
#     OCRTextLoss (CTC version, corrected):
#     - 使用 TrOCR encoder 特征 + CTC
#     - 不再调用 decoder（避免 decoder_input_ids 的报错）
#     - KL 同样基于 encoder-logits（与 CTC 对齐）
#     """
#
#     def __init__(self, trocr_path, device="cuda",
#                  lambda_ce=1.0, lambda_kl=0.1, tau=4.0):
#         super().__init__()
#         self.device = device
#         self.lambda_ce = float(lambda_ce)
#         self.lambda_kl = float(lambda_kl)
#         self.tau = float(tau)
#
#         # load TrOCR
#         self.ocr = TrOCRWrapper(trocr_path, device=device)
#         self.model = self.ocr.model
#         self.processor = self.ocr.processor
#         self.tokenizer = self.processor.tokenizer
#
#         # freeze entire model
#         for p in self.model.parameters():
#             p.requires_grad = False
#         self.model.eval()
#
#         # image norm
#         fe = getattr(self.processor, "feature_extractor", None)
#         if fe:
#             self.image_mean = fe.image_mean
#             self.image_std = fe.image_std
#             size = getattr(fe, "size", None)
#             self.size = (size["height"], size["width"]) if isinstance(size, dict) else (224, 224)
#         else:
#             self.image_mean = [0.5]*3
#             self.image_std = [0.5]*3
#             self.size = (224, 224)
#
#         # CTC head （重要）
#         # hidden_size = self.model.config.d_model
#         # vocab_size = self.model.config.decoder.vocab_size
#         # self.ctc_head = nn.Linear(hidden_size, vocab_size)
#
#         self.ctc_loss_f = nn.CTCLoss(
#             blank=self.tokenizer.pad_token_id,
#             reduction="mean",
#             zero_infinity=True
#         )
#
#     def prepare_pixel_values(self, imgs):
#         imgs = F.interpolate(imgs, size=self.size, mode="bilinear", align_corners=False)
#         mean = torch.tensor(self.image_mean, device=imgs.device).view(1,-1,1,1)
#         std = torch.tensor(self.image_std, device=imgs.device).view(1,-1,1,1)
#         return (imgs - mean) / std
#
#     def fuzzy_match(self, pred, full_text):
#         from rapidfuzz import fuzz
#         if not pred or not full_text:
#             return ""
#         best, best_sub = 0, ""
#         lp = len(pred)
#         for i in range(len(full_text)-lp+1):
#             sub = full_text[i:i+lp]
#             score = fuzz.ratio(pred, sub)
#             if score > best:
#                 best, best_sub = score, sub
#         return best_sub
#
#     def forward(self, sr_images, hr_images, full_text_labels=None):
#         device = self.device
#         B = sr_images.size(0)
#
#         sr_texts, _ = self.ocr.infer(sr_images)
#
#         # fuzzy labels
#         pseudo = []
#         for i in range(B):
#             pred = sr_texts[i]
#             full = full_text_labels[i] if full_text_labels is not None else ""
#             pseudo.append(self.fuzzy_match(pred, full))
#
#         valid = [i for i,p in enumerate(pseudo) if p]
#         if len(valid)==0:
#             z = torch.tensor(0., device=device)
#             return z, {"ctc": z, "kl": z}
#
#         sr_pv = self.prepare_pixel_values(sr_images)[valid]
#         hr_pv = self.prepare_pixel_values(hr_images)[valid]
#
#         # tokenize pseudo text
#         pseudo_texts = [pseudo[i] for i in valid]
#         t = self.tokenizer(
#             pseudo_texts,
#             padding=True,
#             add_special_tokens=False,
#             return_tensors="pt"
#         )
#         targets = t["input_ids"].to(device)
#         target_lengths = t["attention_mask"].sum(dim=1).to(device)
#
#         # ---- Encoder 前向（SR）----
#         enc_sr = self.model.encoder(pixel_values=sr_pv, return_dict=True).last_hidden_state
#         logits_sr = self.ctc_head(enc_sr)              # [M, T, V]
#         logits_sr = logits_sr.permute(1,0,2).contiguous()   # CTC 需要 [T, M, V]
#         input_lengths = torch.full(
#             (logits_sr.size(1),),
#             fill_value=logits_sr.size(0),
#             dtype=torch.long,
#             device=device
#         )
#
#         # ---- CTC ----
#         ctc_loss = self.ctc_loss_f(
#             logits_sr,
#             targets,
#             input_lengths,
#             target_lengths
#         )
#
#         # ---- HR logits for KL ----
#         with torch.no_grad():
#             enc_hr = self.model.encoder(pixel_values=hr_pv, return_dict=True).last_hidden_state
#             logits_hr = self.ctc_head(enc_hr).permute(1,0,2)
#
#         # KL
#         T_min = min(logits_sr.size(0), logits_hr.size(0))
#         sr_log = F.log_softmax(logits_sr[:T_min] / self.tau, dim=-1)
#         hr_prob = F.softmax(logits_hr[:T_min] / self.tau, dim=-1)
#         kl_loss = F.kl_div(sr_log, hr_prob, reduction="batchmean") * (self.tau**2)
#
#         total = self.lambda_ce*ctc_loss + self.lambda_kl*kl_loss
#         return total, {
#             "ctc": (self.lambda_ce*ctc_loss).detach(),
#             "kl": (self.lambda_kl*kl_loss).detach()
#         }




