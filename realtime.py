import cv2
import numpy as np
import onnxruntime as ort
import time

# -------------------------
# Config
# -------------------------
MODEL_PATH = "models/AnimeGANv3_Hayao_STYLE_36.onnx"
CAMERA_INDEX = 0
TARGET_W = 640
TARGET_H = 360


# -------------------------
# Load ONNX (TensorRT EP)
# -------------------------
providers = [
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
]

sess = ort.InferenceSession(MODEL_PATH, providers=providers)
input_name = sess.get_inputs()[0].name
output_names = [o.name for o in sess.get_outputs()]

print("Providers:", sess.get_providers())

# -------------------------
# Webcam
# -------------------------
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, TARGET_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, TARGET_H)
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

# -------------------------
# Simple temporal smoothing
# -------------------------
prev_frame = None
alpha = 0.6  # higher = smoother, more lag

# -------------------------
# Main loop
# -------------------------
prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # BGR -> RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Resize (model expects dynamic HxW, keep it reasonable)
    rgb = cv2.resize(rgb, (TARGET_W, TARGET_H))

    # Normalize to [-1, 1]
    inp = rgb.astype(np.float32) / 127.5 - 1.0
    inp = np.expand_dims(inp, axis=0)

    # Inference
    out = sess.run(output_names, {input_name: inp})[0]

    # [-1, 1] -> [0, 255]
    out = (out.squeeze() + 1.0) * 127.5
    out = np.clip(out, 0, 255).astype(np.uint8)

    # Temporal smoothing
    if prev_frame is None:
        smooth = out
    else:
        smooth = cv2.addWeighted(out, alpha, prev_frame, 1 - alpha, 0)

    prev_frame = smooth

    # RGB -> BGR for OpenCV
    show = cv2.cvtColor(smooth, cv2.COLOR_RGB2BGR)

    # FPS counter
    now = time.time()
    fps = 1.0 / (now - prev_time)
    prev_time = now

    cv2.putText(
        show,
        f"{fps:.1f} FPS",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )

    cv2.imshow("AnimeLens (ESC to quit)", show)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
