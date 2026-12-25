import cv2
import numpy as np
TARGET_MEAN = 107.0
TARGET_STD = 42.0


def standardize(frames, mean=TARGET_MEAN, std=TARGET_STD):
    x = frames.astype(np.float32)
    m, s = float(x.mean()), max(float(x.std()), 1.0)
    return np.clip((x - m) * (std / s) + mean + 0.5, 0, 255).astype(np.uint8)


def gamma(frames, g):
    lut = np.clip(((np.arange(256) / 255.0) ** g) * 255 + 0.5, 0, 255).astype(np.uint8)
    return lut[frames]


def clahe(frames, clip=2.0, tile=8):
    op = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    return np.stack([op.apply(f) for f in frames])


def histeq(frames):
    return np.stack([cv2.equalizeHist(f) for f in frames])


def zoom(frames, factor):
    h, w = frames.shape[1:]
    matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), 0, factor)
    return np.stack([cv2.warpAffine(f, matrix, (w, h), borderMode=cv2.BORDER_REFLECT) for f in frames])


def video_mouth(path, g=2.0):
    import align_mouth
    frames = align_mouth.read_video_mouth(path)
    if g:
        frames = gamma(frames, g)
    return standardize(frames)
