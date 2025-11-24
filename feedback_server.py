# feedback_server.py
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse, HTMLResponse
import uvicorn
import numpy as np
import cv2
import mediapipe as mp
import math
import random
import os
from typing import Optional

import torch
import torch.nn as nn
from torchvision import models, transforms
from transformers import ViTForImageClassification, ViTConfig
from PIL import Image


app = FastAPI(title="Live Emotion Feedback")

# CONFIG 

CHECKPOINT_PATH = "final_emotion_model_cgan.pth"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)

# Same label order as in your training LABEL_MAP
IDX2LABEL = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Neutral",
    5: "Sad",
    6: "Surprise"
}
NUM_CLASSES = len(IDX2LABEL)

# -------------------- MediaPipe --------------------
mp_face_mesh = mp.solutions.face_mesh
FACE_MESH_CONFIG = dict(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
)

# -------------------- Emotion mapping --------------------
EMOTION_MAP = {
    1: "Angry",
    2: "Disgust",
    3: "Fear",
    4: "Happy",
    5: "Neutral",
    6: "Sad",
    7: "Surprise",
}

# For model output 
LABELS = IDX2LABEL

# -------------------- Landmark groups --------------------
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [263, 387, 385, 362, 373, 380]
LEFT_EYEBROW = [70, 63, 105, 66, 107]
RIGHT_EYEBROW = [300, 293, 334, 296, 336]
MOUTH_OUTER = [61, 291]
MOUTH_INNER_TOP = 13
MOUTH_INNER_BOTTOM = 14

# -------------------- Suggestion bank --------------------
SUGGESTION_BANK = {
    "Angry": [
        "Relax your eyebrows a bit—soften the tension between them.",
        "Loosen your jaw; avoid clenching your teeth.",
        "Take a deep breath and release slowly to relax facial muscles.",
        "Lift the corners of your mouth slightly for a neutral look.",
        "Unfrown by gently smoothing the forehead.",
        "Relax the area between your eyes—think calm.",
        "Soften your gaze: avoid tightening around the eyes.",
        "Drop your brow slightly to look less intense.",
        "Relax your shoulders—facial tension often follows posture.",
        "Try a small, gentle smile to shift the mood.",
        "Increase eye openness a little to reduce the angry look.",
        "Relax the muscles at the sides of your mouth.",
        "Imagine something pleasant to naturally ease expression.",
        "Slightly tilt your head down to soften your expression.",
        "Blink slowly to help relax tight facial muscles.",
        "Keep your lips slightly parted, not compressed.",
        "Run a fingertip over your brow to remind it to relax.",
        "Think of a calming scene and let your face mirror it.",
        "Gently massage the area between your eyebrows to loosen it.",
        "Speak softly — voice affects facial tension.",
    ],
    "Disgust": [
        "Relax your nose and upper lip area—avoid crinkling.",
        "Let your lips fall naturally instead of curling up.",
        "Soften the muscles around your nostrils.",
        "Open your eyes slightly wider to neutralize the look.",
        "Calm your brow and lower it into a neutral position.",
        "Breathe in slowly and exhale; relax the upper lip.",
        "Think of something neutral or pleasing to reset expression.",
        "Smooth your forehead and relax cheek muscles.",
        "Let your jaw relax and unclench.",
        "Avoid wrinkling your nose—relax that area deliberately.",
        "Practice a small smile to counter the disgust.",
        "Lower any raised lip corners and relax cheeks.",
        "Relax the tension in your nostrils and mouth.",
        "Take a calming breath and release facial tension.",
        "Think of a pleasant smell to counteract the reaction.",
        "Gently part your lips to relax the upper lip area.",
        "Soften the eyes and let them rest naturally.",
        "Hold a neutral mouth position for a few seconds.",
        "Imagine a calm place and let facial muscles follow.",
        "Tilt your head slightly and breathe to release tension.",
    ],
    "Fear": [
        "Lower your brows a little to look calmer.",
        "Relax your eyes; avoid opening them too wide.",
        "Close your mouth gently to reduce tension.",
        "Take slow, steady breaths to calm expression.",
        "Relax your forehead by consciously unclenching it.",
        "Soften your gaze and look straight ahead calmly.",
        "Slightly lift the corners of your mouth for warmth.",
        "Think of a safe place to reduce startled look.",
        "Blink deliberately once or twice to reset your eyes.",
        "Relax your jaw and let lips rest naturally.",
        "Drop your shoulders, it helps your facial muscles.",
        "Gentle smile practice can reduce fear expression.",
        "Relax cheeks and soften the area around your eyes.",
        "Keep your head steady to avoid startled tilts.",
        "Slowly exhale and let face relax.",
        "Bring attention to neutralizing any flared nostrils.",
        "Soften the inner corners of your eyebrows.",
        "Keep mouth closed and lips neutral for a calm look.",
        "Focus on smooth breathing to relax face.",
        "Imagine a comforting image to relax expressions.",
    ],
    "Happy": [
        "Maintain the natural smile and keep jaw relaxed.",
        "Slightly crinkle the outer corners of your eyes for genuineness.",
        "Lift the corners of the mouth a bit more for clarity.",
        "Ensure both sides of the smile are balanced.",
        "Open eyes a tiny bit to match the smile's energy.",
        "Relax your forehead so the smile looks effortless.",
        "Tilt your head a bit for a friendlier look.",
        "Think of something genuinely pleasant to deepen the smile.",
        "Keep your lips soft, not forced, for a natural smile.",
        "Allow cheeks to rise slightly to emphasize the smile.",
        "Keep symmetrical eye-crinkling for a warm smile.",
        "Let the smile reach the eyes for a genuine expression.",
        "Relax the jaw and show teeth gently if natural.",
        "Hold the warm smile steadily for better effect.",
        "Avoid over-exaggeration—soft and genuine is best.",
        "Bring shoulders back slightly to show confidence.",
        "Imagine a kind memory to maintain authenticity.",
        "Use small head nods to convey engagement with the smile.",
        "Keep your chin slightly up for a confident warmth.",
        "Balance eye openness and mouth for a natural look.",
    ],
    "Neutral": [
        "Keep facial muscles relaxed and jaw soft.",
        "Return eyebrows to their natural resting line.",
        "Keep eyes relaxed and steady, not overly wide.",
        "Ensure lips are gently closed or lightly parted.",
        "Maintain a straight head and steady gaze.",
        "Avoid raising your eyebrows unnecessarily.",
        "Relax forehead and avoid wrinkling it.",
        "Keep cheeks at a neutral tone—no forced tension.",
        "Blink naturally to maintain a calm face.",
        "Let mouth remain symmetrical and relaxed.",
        "Keep your chin level and avoid tilt.",
        "Hold a gentle, relaxed expression for neutrality.",
        "Avoid clenching your jaw or tightening lips.",
        "Slow breathing helps keep your face neutral.",
        "Relax corners of the mouth to avoid expression.",
        "Keep gaze at camera level for even expression.",
        "Avoid dramatic facial movements to remain neutral.",
        "Release any forehead tension regularly.",
        "Let the face rest between expressions.",
        "Maintain a calm and composed demeanor.",
    ],
    "Sad": [
        "Lift the corners of your mouth slightly to reduce sadness.",
        "Open your eyes a little more to neutralize droop.",
        "Relax the muscles around your mouth.",
        "Lift your chin to avoid a downward face tilt.",
        "Release tension in the jaw and mouth.",
        "Think of a small pleasant memory to lift mood.",
        "Hold a gentle smile practice to shift expression.",
        "Soften the inner corners of your eyebrows.",
        "Blink slowly to refresh your expression.",
        "Relax the forehead and avoid furrowing.",
        "Maintain steady breathing to ease facial muscles.",
        "Slightly raise the cheeks for a softer look.",
        "Bring shoulders up and back for confidence.",
        "Balance mouth corners by lifting them slightly.",
        "Keep gaze forward and avoid downward-looking posture.",
        "Smile gently to reduce the sad cues.",
        "Take a calm breath and relax face.",
        "Avoid frowning; consciously relax brow area.",
        "Straighten head position to appear more engaged.",
        "Imagine a bright scene to help lift expression.",
    ],
    "Surprise": [
        "Lower raised eyebrows slightly to calm the expression.",
        "Close your mouth a bit to reduce surprise.",
        "Relax eyes so they are not overly wide.",
        "Breathe normally to stabilize the face.",
        "Return eyebrows to neutral position gently.",
        "Relax jaw and soften mouth shape.",
        "Blink to reset eye openness.",
        "Tilt head slightly for a softer appearance.",
        "Practise a small smile to transition to happy.",
        "Soften the inner eyebrow arch to reduce shock.",
        "Think of something familiar to settle expression.",
        "Bring lips together gently to neutralize.",
        "Keep eyes steady and avoid startled stares.",
        "Lower upper eyelids a bit for calmness.",
        "Relax cheek muscles to reduce emotional tension.",
        "Smooth forehead muscles to look settled.",
        "Return brows slowly to natural resting position.",
        "Allow a small smile to replace the shock glimpse.",
        "Hold a relaxed jaw and breathe evenly.",
        "Focus on regular breathing to reduce surprise.",
    ],
}

# -------------------- Utility helpers --------------------


def read_imagefile_to_bgr(data: bytes):
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def landmarks_to_array(landmarks, img_w, img_h):
    pts = []
    for lm in landmarks:
        pts.append([lm.x * img_w, lm.y * img_h, lm.z * (img_w + img_h) / 2.0])
    return np.array(pts)  


def eye_aspect_ratio(pts):
    if pts.size == 0:
        return 0.0
    ys = pts[:, 1]
    xs = pts[:, 0]
    h = ys.max() - ys.min()
    w = xs.max() - xs.min() + 1e-6
    return float(h / w)


def mouth_openness_val(pts, img_h):
    top = pts[MOUTH_INNER_TOP] if MOUTH_INNER_TOP < len(pts) else None
    bottom = pts[MOUTH_INNER_BOTTOM] if MOUTH_INNER_BOTTOM < len(pts) else None
    if top is None or bottom is None:
        return 0.0
    return float(abs(bottom[1] - top[1]) / img_h)


def eyebrow_height(eye_pts, brow_pts, face_h):
    if eye_pts.size == 0 or brow_pts.size == 0:
        return 0.0
    eye_y = eye_pts[:, 1].mean()
    brow_y = brow_pts[:, 1].mean()
    return float((eye_y - brow_y) / face_h)


def lip_corner_distance(pts):
    if len(pts) <= max(MOUTH_OUTER):
        return 0.0
    a = pts[MOUTH_OUTER[0]][:2]
    b = pts[MOUTH_OUTER[1]][:2]
    return float(np.linalg.norm(a - b))


def head_tilt_deg(eye_left_corner, eye_right_corner):
    dx = eye_right_corner[0] - eye_left_corner[0]
    dy = eye_right_corner[1] - eye_left_corner[1]
    if abs(dx) < 1e-6:
        return 0.0
    return float(math.degrees(math.atan2(dy, dx)))


def pick_one_suggestion(emotion, features):
    bank = SUGGESTION_BANK.get(emotion, [])
    if not bank:
        return "Hold a neutral expression and maintain eye contact."

    candidate_idxs = list(range(len(bank)))
    random.shuffle(candidate_idxs)

    mouth = features.get("mouth_openness", 0.0)
    left_eye = features.get("left_eye_aspect", 0.0)
    right_eye = features.get("right_eye_aspect", 0.0)
    brow_l = features.get("brow_height_left", 0.0)
    brow_r = features.get("brow_height_right", 0.0)
    lip_w = features.get("lip_corner_dist", 0.0)

    importance_tags = []
    if mouth > 0.04:
        importance_tags.append("mouth")
    if (left_eye + right_eye) / 2.0 > 0.06:
        importance_tags.append("eyes")
    if abs(brow_l) > 0.02 or abs(brow_r) > 0.02:
        importance_tags.append("brow")
    if lip_w > 0.03:
        importance_tags.append("smile")

    for idx in candidate_idxs:
        s = bank[idx]
        ls = s.lower()
        for tag in importance_tags:
            if tag in ls:
                return s

    return bank[candidate_idxs[0]]



# MODEL DEFINITION 


class HybridEmotionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet34(weights=None)
        self.backbone.fc = nn.Identity()  

        self.fc = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, NUM_CLASSES),
        )

    def forward(self, x):
        f = self.backbone(x)
        out = self.fc(f)
        return out


# LOAD TRAINED WEIGHTS


model = HybridEmotionNet().to(DEVICE)

try:
    state_dict = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.eval()
    print("✅ Loaded model weights from:", CHECKPOINT_PATH)
except FileNotFoundError:
    print(f"❌ Model file '{CHECKPOINT_PATH}' not found! Please place it next to feedback_server.py.")
except Exception as e:
    print("❌ Error loading model:", e)


# TRANSFORMS 


transform_model = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])


# HELPER: PREDICT EMOTION 


@torch.no_grad()
def predict_emotion(face_bgr):
    """
    face_bgr: cropped face image in BGR (as from OpenCV)
    returns: (label_str, confidence_float)
    """
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(face_rgb)

    img_t = transform_model(pil_img).unsqueeze(0).to(DEVICE) 

    logits = model(img_t)
    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    pred_idx = int(np.argmax(probs))
    pred_label = IDX2LABEL[pred_idx]
    confidence = float(probs[pred_idx])

    return pred_label, confidence


def predict_emotion_with_model(bgr_img, face_pts=None):
    """
    Wrapper used by the backend:
    - crops using MediaPipe landmarks
    - calls predict_emotion(face_bgr)
    """
    if face_pts is not None:
        xs = face_pts[:, 0]
        ys = face_pts[:, 1]
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        h, w, _ = bgr_img.shape
        x1 = max(0, min(x1, w - 1))
        x2 = max(0, min(x2, w))
        y1 = max(0, min(y1, h - 1))
        y2 = max(0, min(y2, h))
        if x2 <= x1 or y2 <= y1:
            face_bgr = bgr_img
        else:
            face_bgr = bgr_img[y1:y2, x1:x2]
    else:
        face_bgr = bgr_img

    if face_bgr is None or face_bgr.size == 0:
        return "Unknown", 0.0

    return predict_emotion(face_bgr)

# API ENDPOINTS

@app.post("/feedback")
async def feedback(
    image: UploadFile = File(...),
    emotion_name: Optional[str] = Form(None),
    emotion_id: Optional[int] = Form(None),
):
    img_bytes = await image.read()
    img = read_imagefile_to_bgr(img_bytes)
    if img is None:
        return JSONResponse({"error": "Could not decode image."}, status_code=400)

    h, w, _ = img.shape

    # FaceMesh
    with mp_face_mesh.FaceMesh(**FACE_MESH_CONFIG) as fm:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = fm.process(rgb)

    if not results.multi_face_landmarks:
        return JSONResponse(
            {"detected_face": False, "message": "No face detected in the image."},
            status_code=200,
        )

    landmarks = results.multi_face_landmarks[0].landmark
    pts = landmarks_to_array(landmarks, w, h)

    xs = pts[:, 0]
    ys = pts[:, 1]
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    face_h = max(1.0, float(y2 - y1))

    # Features for suggestions
    features = {}
    features["mouth_openness"] = mouth_openness_val(pts, h)
    features["left_eye_aspect"] = eye_aspect_ratio(
        pts[[i for i in LEFT_EYE if i < len(pts)], :]
    )
    features["right_eye_aspect"] = eye_aspect_ratio(
        pts[[i for i in RIGHT_EYE if i < len(pts)], :]
    )

    eye_left_pts = pts[[i for i in LEFT_EYE if i < len(pts)], :2]
    eye_right_pts = pts[[i for i in RIGHT_EYE if i < len(pts)], :2]
    brow_left_pts = pts[[i for i in LEFT_EYEBROW if i < len(pts)], :2]
    brow_right_pts = pts[[i for i in RIGHT_EYEBROW if i < len(pts)], :2]

    features["brow_height_left"] = (
        eyebrow_height(eye_left_pts, brow_left_pts, face_h) if brow_left_pts.size else 0.0
    )
    features["brow_height_right"] = (
        eyebrow_height(eye_right_pts, brow_right_pts, face_h)
        if brow_right_pts.size
        else 0.0
    )
    features["lip_corner_dist"] = (
        lip_corner_distance(pts) / face_h if pts.shape[0] > max(MOUTH_OUTER) else 0.0
    )

    left_eye_corner = pts[33][:2] if 33 < len(pts) else (0, 0)
    right_eye_corner = pts[263][:2] if 263 < len(pts) else (0, 0)
    features["head_tilt_deg"] = head_tilt_deg(left_eye_corner, right_eye_corner)


    provided_emotion = None
    confidence = None

    if emotion_id is not None:
        provided_emotion = EMOTION_MAP.get(int(emotion_id), None)
    if emotion_name:
        provided_emotion = str(emotion_name).strip().title()

    if provided_emotion is None:
        model_emotion, model_conf = predict_emotion_with_model(img, pts)
        provided_emotion = model_emotion
        confidence = model_conf
    else:
        confidence = 0.85

    suggestion = pick_one_suggestion(provided_emotion, features)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean_b = float(gray.mean())
    camera_tip = None
    if mean_b < 45:
        camera_tip = "Image is dark. Increase lighting or face a light source."
    elif mean_b > 230:
        camera_tip = "Image is very bright. Reduce backlight or lower brightness."

    resp = {
        "detected_face": True,
        "emotion": provided_emotion,
        "confidence": float(confidence),
        "features": {
            "mouth_openness": round(features["mouth_openness"], 4),
            "left_eye_aspect": round(features["left_eye_aspect"], 4),
            "right_eye_aspect": round(features["right_eye_aspect"], 4),
            "brow_height_left": round(features["brow_height_left"], 4),
            "brow_height_right": round(features["brow_height_right"], 4),
            "lip_corner_dist": round(features["lip_corner_dist"], 4),
            "head_tilt_deg": round(features["head_tilt_deg"], 2),
        },
        "suggestion": suggestion,
        "camera_tip": camera_tip,
    }
    return JSONResponse(resp, status_code=200)


@app.get("/", response_class=HTMLResponse)
def root():
    try:
        with open("index.html", "r", encoding="utf-8") as f:
            return HTMLResponse(f.read())
    except Exception:
        html = "<html><body><h3>Frontend not found. Place index.html in same folder.</h3></body></html>"
        return HTMLResponse(html)


if __name__ == "__main__":
    uvicorn.run("feedback_server:app", host="0.0.0.0", port=8000, reload=True)
