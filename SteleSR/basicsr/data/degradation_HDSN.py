# degradation.py
import random
import numpy as np
import cv2
from scipy import ndimage
from scipy import stats as ss
from scipy.linalg import orth


def uint2single(img):
    return np.float32(img / 255.)

def single2uint(img):
    return np.uint8((img.clip(0, 1) * 255.).round())

def anisotropic_Gaussian(ksize=15, theta=np.pi, l1=6, l2=6):
    v = np.dot(np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]), np.array([1., 0.]))
    V = np.array([[v[0], v[1]], [v[1], -v[0]]])
    D = np.array([[l1, 0], [0, l2]])
    Sigma = np.dot(np.dot(V, D), np.linalg.inv(V))
    return gm_blur_kernel(mean=[0, 0], cov=Sigma, size=ksize)

def gm_blur_kernel(mean, cov, size=15):
    center = size / 2.0 + 0.5
    k = np.zeros([size, size])
    for y in range(size):
        for x in range(size):
            cy = y - center + 1
            cx = x - center + 1
            k[y, x] = ss.multivariate_normal.pdf([cx, cy], mean=mean, cov=cov)
    return k / np.sum(k)

def add_blur(img, sf=2):
    wd2 = 4.0 + sf
    wd = 2.0 + 0.2 * sf
    if random.random() < 0.5:
        l1 = wd2 * random.random()
        l2 = wd2 * random.random()
        k = anisotropic_Gaussian(ksize=2 * random.randint(2, 11) + 3, theta=random.random() * np.pi, l1=l1, l2=l2)
    else:
        sigma = wd * random.random()
        k = cv2.getGaussianKernel(2 * random.randint(2, 11) + 3, sigma)
        k = np.dot(k, k.T)
    img = ndimage.filters.convolve(img, np.expand_dims(k, axis=2), mode='mirror')
    return img

def add_Gaussian_noise(img, noise_level1=1, noise_level2=5):
    noise_level = random.randint(noise_level1, noise_level2)
    rnum = np.random.rand()
    if rnum > 0.6:
        img += np.random.normal(0, noise_level / 255.0, img.shape).astype(np.float32)
    elif rnum < 0.4:
        img += np.random.normal(0, noise_level / 255.0, (*img.shape[:2], 1)).astype(np.float32)
    else:
        L = noise_level2 / 255.
        D = np.diag(np.random.rand(3))
        U = orth(np.random.rand(3, 3))
        conv = np.dot(np.dot(np.transpose(U), D), U)
        img += np.random.multivariate_normal([0, 0, 0], np.abs(L**2 * conv), img.shape[:2]).astype(np.float32)
    return np.clip(img, 0.0, 1.0)

def add_Poisson_noise(img):
    img = np.clip((img * 255.0).round(), 0, 255) / 255.
    vals = 10**(2 * random.random() + 2.0)
    if random.random() < 0.5:
        img = np.random.poisson(img * vals).astype(np.float32) / vals
    else:
        img_gray = np.dot(img[...,:3], [0.299, 0.587, 0.114])
        img_gray = np.clip((img_gray * 255.0).round(), 0, 255) / 255.
        noise_gray = np.random.poisson(img_gray * vals).astype(np.float32) / vals - img_gray
        img += noise_gray[:, :, np.newaxis]
    return np.clip(img, 0.0, 1.0)

def add_speckle_noise(img, noise_level1=1, noise_level2=5):
    noise_level = random.randint(noise_level1, noise_level2)
    rnum = random.random()
    if rnum > 0.6:
        img += img * np.random.normal(0, noise_level / 255.0, img.shape).astype(np.float32)
    elif rnum < 0.4:
        img += img * np.random.normal(0, noise_level / 255.0, (*img.shape[:2], 1)).astype(np.float32)
    else:
        L = noise_level2 / 255.
        D = np.diag(np.random.rand(3))
        U = orth(np.random.rand(3, 3))
        conv = np.dot(np.dot(np.transpose(U), D), U)
        img += img * np.random.multivariate_normal([0, 0, 0], np.abs(L**2 * conv), img.shape[:2]).astype(np.float32)
    return np.clip(img, 0.0, 1.0)

def add_JPEG_noise(img):
    quality_factor = random.randint(20, 40)
    img = cv2.cvtColor(single2uint(img), cv2.COLOR_RGB2BGR)
    _, encimg = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), quality_factor])
    img = cv2.imdecode(encimg, 1)
    img = cv2.cvtColor(uint2single(img), cv2.COLOR_BGR2RGB)
    return img

def degradation_bsrgan_plus(img, sf=2):
    img = uint2single(img)
    shuffle_order = random.sample(range(7), 7)
    for i in shuffle_order:
        if i == 0 or i == 1:
            img = add_blur(img, sf=sf)
        elif i == 2:
            img = add_Gaussian_noise(img, 1, 4)
        elif i == 3:
            if random.random() < 0.1:
                img = add_Poisson_noise(img)
        elif i == 4:
            if random.random() < 0.1:
                img = add_speckle_noise(img)
        elif i == 5:
            img = add_JPEG_noise(img)
        elif i == 6:
            img = add_blur(img, sf=sf)
    return single2uint(img)

def degrade_image_bsrgan_plus(img_gt, scale):
    # 1. 图像质量退化：模糊 + 噪声 + JPEG
    img_degraded = degradation_bsrgan_plus(img_gt, sf=scale)

    # 2. 分辨率降低（尺寸缩小）- Bicubic 下采样
    h, w = img_degraded.shape[:2]
    h_lr, w_lr = h // scale, w // scale
    img_lq = cv2.resize(img_degraded, (w_lr, h_lr), interpolation=cv2.INTER_CUBIC)

    return img_lq

