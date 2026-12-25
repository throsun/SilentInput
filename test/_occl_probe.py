import cv2, numpy as np, os

DET = cv2.FaceDetectorYN.create(r"C:\git\SilentInput\data\checkpoints\yunet.onnx", "", (320, 320), 0.8, 0.3)


def stats(path, step=4):
    cap = cv2.VideoCapture(path)
    i = 0
    rows = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            h, w = frame.shape[:2]
            sc = min(640 / max(h, w), 1)
            small = cv2.resize(frame, (round(w * sc), round(h * sc)), interpolation=cv2.INTER_AREA)
            DET.setInputSize((small.shape[1], small.shape[0]))
            _, faces = DET.detect(small)
            if faces is not None and len(faces) == 1:
                pts = (faces[0][4:14] / sc).reshape(5, 2)
                center = (pts[3] + pts[4]) / 2
                eyed = float(np.linalg.norm(pts[1] - pts[0]))
                if eyed > 20:
                    side = int(round(eyed * 96 / 54 * 1.15))
                    side = max(side, 40)
                    x0 = int(center[0] - side / 2)
                    y0 = int(center[1] - side / 2)
                    crop = frame[max(0, y0):y0 + side, max(0, x0):x0 + side]
                    if crop.size == 0:
                        i += 1
                        continue
                    crop = cv2.resize(crop, (96, 96))
                    ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
                    Y, Cr, Cb = ycrcb[..., 0], ycrcb[..., 1], ycrcb[..., 2]
                    skin = (Cr >= 133) & (Cr <= 180) & (Cb >= 77) & (Cb <= 135) & (Y > 40)
                    b, g, r = crop[..., 0].astype(int), crop[..., 1].astype(int), crop[..., 2].astype(int)
                    white = (b > 190) & (g > 190) & (r > 190) & (np.abs(r - b) < 40)
                    inner = (slice(20, 90), slice(15, 81))
                    rows.append((float(skin[inner].mean()), float(white[inner].mean()), float(Y[inner].mean()), float(crop.std())))
        i += 1
    cap.release()
    if not rows:
        return None
    a = np.array(rows)
    return {
        "n": len(a),
        "skin_mean": round(float(a[:, 0].mean()), 3),
        "skin_p10": round(float(np.percentile(a[:, 0], 10)), 3),
        "white_mean": round(float(a[:, 1].mean()), 3),
        "white_p90": round(float(np.percentile(a[:, 1], 90)), 3),
        "Y_mean": round(float(a[:, 2].mean()), 1),
        "std": round(float(a[:, 3].mean()), 1),
    }


if __name__ == "__main__":
    base = r"C:\git\silentinput-data"
    tests = [
        base + r"\video_eval\BV1am4y1x7PX_07.mp4",
        base + r"\video_eval\BV1am4y1x7PX_08.mp4",
        base + r"\video_eval\BV1am4y1x7PX_05.mp4",
        base + r"\video_eval\BV1q64y1v73N_07.mp4",
        base + r"\video_eval\BV1QQ4y1B7UY_10.mp4",
        base + r"\video_eval\BV1WZ4y1A7EF_05.mp4",
        base + r"\video_train\BV1BK411L7DJ_07.mp4",
        base + r"\video_train\BV1EkkXBXEe8_05.mp4",
    ]
    for p in tests:
        if os.path.exists(p):
            print(os.path.basename(p), stats(p), flush=True)
        else:
            print(os.path.basename(p), "missing", flush=True)
