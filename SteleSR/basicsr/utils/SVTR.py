import cv2
import numpy as np
from paddle import inference

class SVTRInspector:
    def __init__(self, model_path, use_gpu=False):
        config = inference.Config(model_path + ".pdmodel", model_path + ".pdiparams")

        if use_gpu:
            config.enable_use_gpu(100, 0)
        else:
            config.disable_gpu()

        config.switch_ir_optim(True)
        config.enable_memory_optim()
        config.disable_glog_info()

        self.predictor = inference.create_predictor(config)
        self.input_names = self.predictor.get_input_names()
        self.output_names = self.predictor.get_output_names()

    def preprocess(self, img, target_size=(100, 32)):
        """resize + normalize"""
        h, w = img.shape[:2]
        target_w, target_h = target_size
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_img = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        pad_img[:new_h, :new_w] = img_resized

        img = pad_img.astype("float32") / 255.0
        mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        img = (img - mean) / std
        img = img.transpose((2, 0, 1))  # HWC -> CHW
        return np.expand_dims(img, axis=0)  # NCHW

    def predict(self, img_path):
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"❌ 无法读取图像: {img_path}")
        batch = self.preprocess(img)

        # 输入
        input_tensor = self.predictor.get_input_handle(self.input_names[0])
        input_tensor.copy_from_cpu(batch)

        # 推理
        self.predictor.run()
        results = []
        for name in self.output_names:
            out = self.predictor.get_output_handle(name).copy_to_cpu()
            results.append((name, out))

        # 判断输出类型
        for name, out in results:
            print(f"🔹 输出 {name}: shape={out.shape}, dtype={out.dtype}")
            flat = out.flatten()
            preview = flat[:10]
            print("   前10个值:", preview)

            if len(out.shape) == 3 and np.allclose(out.sum(axis=-1), 1, atol=1e-3):
                print("✅ 这是概率分布 (logits softmax)")
            elif len(out.shape) == 2 and out.shape[1] < 2048:
                print("✅ 这是 encoder embedding 特征")
            else:
                print("⚠️ 输出类型不确定")

        return results

if __name__ == "__main__":
    model_path = "/homes/hwj/.paddleocr/whl/rec/ch/ch_PP-OCRv4_rec_infer/inference"  # 不要加后缀
    inspector = SVTRInspector(model_path, use_gpu=False)

    img_path = "/hwj/石刻数据/test/修建關帝廟施捨大殿柱碑記_017.jpg"
    inspector.predict(img_path)