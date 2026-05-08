import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
from tqdm import tqdm

def adjust_image_size_to_multiple_of_4(size):
    width, height = size
    return ((width // 4) * 4, (height // 4) * 4)

def random_rgb_color():
    return tuple(random.randint(0, 255) for _ in range(3))

def apply_random_lighting(img):
    img_np = np.array(img).astype(np.float32)
    brightness = random.uniform(0.8, 1.2)
    gamma = random.uniform(0.9, 1.2)
    img_np *= brightness
    img_np = 255.0 * (img_np / 255.0) ** gamma
    img_np += np.random.normal(0, 3, img_np.shape)
    return Image.fromarray(np.clip(img_np, 0, 255).astype(np.uint8))

def apply_random_perspective(img):
    w, h = img.size
    dx, dy = w * 0.05, h * 0.05
    pts1 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    pts2 = np.float32([
        [random.uniform(-dx, dx), random.uniform(-dy, dy)],
        [w + random.uniform(-dx, dx), random.uniform(-dy, dy)],
        [random.uniform(-dx, dx), h + random.uniform(-dy, dy)],
        [w + random.uniform(-dx, dx), h + random.uniform(-dy, dy)]
    ])
    M = cv2.getPerspectiveTransform(pts1, pts2)
    img_np = cv2.warpPerspective(np.array(img), M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(img_np)

def generate_gradient_background(width, height):
    top_color = np.array(random_rgb_color())
    bottom_color = np.array(random_rgb_color())
    gradient = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        ratio = y / height
        color = (1 - ratio) * top_color + ratio * bottom_color
        gradient[y, :, :] = color
    return Image.fromarray(gradient)

def add_texture_noise(img_pil, std=6):
    img_np = np.array(img_pil).astype(np.float32)
    noise = np.random.normal(0, std, img_np.shape)
    img_np += noise
    img_np = np.clip(img_np, 0, 255)
    return Image.fromarray(img_np.astype(np.uint8))

def render_text_image(text, font_paths, output_base, index,
                      image_size=(1024, 1024),
                      base_font_size=50):
    width, height = adjust_image_size_to_multiple_of_4(image_size)

    # 自然渐变背景 + 纹理
    background = generate_gradient_background(width, height)
    background = add_texture_noise(background, std=4)
    draw = ImageDraw.Draw(background)

    max_rows = height // int(base_font_size * 1.4)
    max_cols = width // int(base_font_size * 1.6)
    max_chars = max_rows * max_cols
    text = text[:max_chars]
    columns = [text[i:i + max_rows] for i in range(0, len(text), max_rows)]

    num_cols = len(columns)
    total_text_width = num_cols * int(base_font_size * 1.6)
    start_x = (width - total_text_width) // 2 + total_text_width - 40
    x = start_x

    for col_chars in columns:
        y = 0
        for char in col_chars:
            if not char.strip():
                y += base_font_size
                continue
            font_size = base_font_size + random.randint(-20, 20)
            font_size = max(16, min(80, font_size))
            font_path = random.choice(font_paths)
            font = ImageFont.truetype(font_path, font_size)
            font_color = random_rgb_color()
            draw.text((x, y), char, font=font, fill=font_color)
            y += int(font_size * 1.4)
        x -= int(base_font_size * 1.6)

    background = apply_random_lighting(background)
    background = apply_random_perspective(background)

    base_name = f"img_{index:06d}"
    save_path = os.path.join(output_base, 'HR', base_name + '.png')
    background.save(save_path)
    return base_name + '.png'

def generate_synthetic_realce_full(text_files, font_paths, output_dir,
                                   image_size=(1024, 1024)):
    os.makedirs(os.path.join(output_dir, 'HR'), exist_ok=True)
    label_file = open(os.path.join(output_dir, 'label.txt'), 'w', encoding='utf-8')

    # 合并所有文本文件内容
    lines = []
    for text_file in text_files:
        with open(text_file, 'r', encoding='utf-8') as f:
            lines.extend([line.strip() for line in f if line.strip()])

    # 生成图片
    for i, text in enumerate(tqdm(lines, desc="Generating synthetic text images")):
        filename = render_text_image(
            text=text,
            font_paths=font_paths,
            output_base=output_dir,
            index=i,
            image_size=image_size
        )
        label_file.write(f"{filename}\t{text}\n")
    label_file.close()

# === 主程序入口 ===
if __name__ == '__main__':
    text_files = [
        '/hwj/Code/handledoc/三国演义.txt',
        '/hwj/Code/handledoc/西游记.txt',
    ]
    font_paths = [
        '/homes/hwj/data/wordtype/I-Ming-5-10-2.ttf',
        '/homes/hwj/data/wordtype/I-PenCrane-B-2.ttf',
        '/homes/hwj/data/wordtype/SanJiXinWeiBeiJian-2.ttf',
        '/homes/hwj/data/wordtype/ShanHaiJiGuJiangNanSongKeW-2.ttf',
        '/homes/hwj/data/wordtype/YanZhenQingDuoBaoTaBei-2.ttf',
        '/homes/hwj/data/wordtype/ZiXinFangMingKeBen(GuJiBan)-2.ttf'
    ]
    output_dir = '/homes/hwj/data/generateimage_test1'

    generate_synthetic_realce_full(
        text_files=text_files,
        font_paths=font_paths,
        output_dir=output_dir,
        image_size=(1024, 1024)
    )
