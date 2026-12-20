# features.py  -- shared by collect_data.py, train_model.py, predict_live.py
# One source of truth for feature extraction so training and live prediction can never drift apart.

import numpy as np

NUM_LANDMARKS = 21
CHAINS = [
    [1, 2, 3, 4],      # thumb
    [5, 6, 7, 8],      # index
    [9, 10, 11, 12],   # middle
    [13, 14, 15, 16],  # ring
    [17, 18, 19, 20],  # pinky
]
TIPS = [4, 8, 12, 16, 20]


def normalize_landmarks(lm_list, img_w, img_h, is_left=False, mirror_left=True):
    """MediaPipe landmarks -> (21,3) array: wrist at origin, palm-size scaled,
    aspect-ratio corrected, left hand optionally mirrored to look like a right hand."""
    pts = np.array([[p.x, p.y, p.z] for p in lm_list], dtype=np.float32)
    pts[:, 0] *= img_w
    pts[:, 1] *= img_h
    pts[:, 2] *= img_w          # MediaPipe z uses roughly the same scale as x
    pts -= pts[0]               # wrist -> origin (translation invariance)
    scale = np.mean([np.linalg.norm(pts[5]), np.linalg.norm(pts[9]), np.linalg.norm(pts[17])])
    pts /= max(scale, 1e-6)     # distance-from-camera invariance
    if is_left and mirror_left:
        pts[:, 0] *= -1.0
    return pts


def _angle(a, b, c):
    """Angle at b between segments b->a and b->c (cosine, in [-1, 1])."""
    v1, v2 = a - b, c - b
    d = np.linalg.norm(v1) * np.linalg.norm(v2)
    return float(np.dot(v1, v2) / d) if d > 1e-9 else 0.0


def features_from_pts(pts):
    """(21,3) normalized landmarks -> 85-dim feature vector."""
    feats = list(pts[1:].ravel())                                   # 60 coordinates

    feats += [float(np.linalg.norm(pts[t])) for t in TIPS]          # 5 tip-to-wrist distances

    for i in range(len(TIPS)):                                      # 10 tip-to-tip distances
        for j in range(i + 1, len(TIPS)):
            feats.append(float(np.linalg.norm(pts[TIPS[i]] - pts[TIPS[j]])))

    for ch in CHAINS:                                               # 10 finger-bend cosines
        feats.append(_angle(pts[ch[0]], pts[ch[1]], pts[ch[2]]))
        feats.append(_angle(pts[ch[1]], pts[ch[2]], pts[ch[3]]))

    return np.array(feats, dtype=np.float32)


NUM_FEATURES = 85


def augment_pts(pts, rng, max_rot_deg=15.0, scale_jitter=0.06, noise=0.015):
    """Random small in-plane rotation, anisotropic scale and landmark jitter."""
    th = np.deg2rad(rng.uniform(-max_rot_deg, max_rot_deg))
    c, s = np.cos(th), np.sin(th)
    out = pts.copy()
    x, y = out[:, 0].copy(), out[:, 1].copy()
    out[:, 0] = c * x - s * y
    out[:, 1] = s * x + c * y
    out[:, 0] *= 1.0 + rng.uniform(-scale_jitter, scale_jitter)
    out[:, 1] *= 1.0 + rng.uniform(-scale_jitter, scale_jitter)
    out += rng.normal(0.0, noise, out.shape).astype(np.float32)
    out -= out[0]
    return out