from pathlib import Path
import cv2
import numpy as np
import json
import os

# Input folder path
img_dir = Path(r"C:\Users\vasan\Downloads\QR_Dataset\QR_Dataset\train_images")
out_json = Path("submission_detection_demo.json")

def nms_boxes_py(boxes, iou_thresh=0.3):
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda x: x[4] if len(x) > 4 else 1.0, reverse=True)
    keep = []
    while boxes:
        cur = boxes.pop(0)
        keep.append(cur)
        rem = []
        x1, y1, x2, y2 = cur[0], cur[1], cur[2], cur[3]
        area1 = (x2 - x1 + 1) * (y2 - y1 + 1)
        for b in boxes:
            xx1 = max(x1, b[0])
            yy1 = max(y1, b[1])
            xx2 = min(x2, b[2])
            yy2 = min(y2, b[3])
            w = max(0, xx2 - xx1 + 1)
            h = max(0, yy2 - yy1 + 1)
            inter = w * h
            area2 = (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
            iou = inter / float(area1 + area2 - inter + 1e-9)
            if iou <= iou_thresh:
                rem.append(b)
        boxes = rem
    return keep

def detect_qrs(img_bgr):
    results = []
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    detector = cv2.QRCodeDetector()
    boxes = []

    # Try cv2 multi
    try:
        res = detector.detectAndDecodeMulti(img_bgr)
    except Exception:
        res = None
    if res is not None:
        if len(res) == 3:
            decoded_info, points, _ = res
        elif len(res) == 4:
            _, decoded_info, points, _ = res
        else:
            decoded_info, points = None, None
        if points is not None:
            for idx, pts in enumerate(points):
                if pts is None:
                    continue
                pts = pts.reshape(-1, 2)
                x_min = int(np.clip(np.min(pts[:, 0]), 0, w - 1))
                y_min = int(np.clip(np.min(pts[:, 1]), 0, h - 1))
                x_max = int(np.clip(np.max(pts[:, 0]), 0, w - 1))
                y_max = int(np.clip(np.max(pts[:, 1]), 0, h - 1))
                val = ""
                try:
                    val = decoded_info[idx] if idx < len(decoded_info) else ""
                    if val is None:
                        val = ""
                except:
                    val = ""
                boxes.append([x_min, y_min, x_max, y_max, 1.0, val])

    # fallback single-scale multi-pass
    if not boxes:
        scales = [1.0, 0.8, 0.6, 1.2]
        for s in scales:
            if s != 1.0:
                img_s = cv2.resize(img_bgr, (0, 0), fx=s, fy=s)
            else:
                img_s = img_bgr.copy()
            try:
                data, pts, _ = detector.detectAndDecode(img_s)
            except Exception:
                data, pts = "", None
            if pts is not None and pts.any():
                pts = pts.reshape(-1, 2)
                x_min = int(np.clip(np.min(pts[:, 0]) / s, 0, w - 1))
                y_min = int(np.clip(np.min(pts[:, 1]) / s, 0, h - 1))
                x_max = int(np.clip(np.max(pts[:, 0]) / s, 0, w - 1))
                y_max = int(np.clip(np.max(pts[:, 1]) / s, 0, h - 1))
                boxes.append([x_min, y_min, x_max, y_max, 0.9, data if data else ""])

    # fallback pyzbar
    try:
        from pyzbar.pyzbar import decode as pyzbar_decode
        zres = pyzbar_decode(img_bgr)
        for z in zres:
            pts = z.polygon
            if pts:
                xs = [p.x for p in pts]
                ys = [p.y for p in pts]
                x_min = max(0, min(xs))
                y_min = max(0, min(ys))
                x_max = min(w - 1, max(xs))
                y_max = min(h - 1, max(ys))
                boxes.append([int(x_min), int(y_min), int(x_max), int(y_max), 0.8,
                              z.data.decode("utf-8") if z.data else ""])
    except Exception:
        pass

    # fallback contour-based
    if not boxes:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray2 = clahe.apply(gray)
        blur = cv2.GaussianBlur(gray2, (5, 5), 0)
        th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 51, 9)
        edges = cv2.Canny(th, 50, 200)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        edges = cv2.dilate(edges, kernel, iterations=1)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 800:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) == 4:
                x, y, wc, hc = cv2.boundingRect(approx)
                ar = wc / (hc + 1e-6)
                if 0.5 < ar < 2.5 and wc * hc > 1000:
                    boxes.append([x, y, x + wc, y + hc, 0.5, ""])

    # NMS
    numeric_boxes = [[b[0], b[1], b[2], b[3], b[4]] for b in boxes]
    kept = nms_boxes_py(numeric_boxes, iou_thresh=0.3)
    final = []
    for kb in kept:
        match = None
        for b in boxes:
            if b[0] == kb[0] and b[1] == kb[1] and b[2] == kb[2] and b[3] == kb[3]:
                match = b
                break
        if match is None:
            final.append({"bbox": [int(kb[0]), int(kb[1]), int(kb[2]), int(kb[3])],
                          "value": ""})
        else:
            final.append({"bbox": [int(match[0]), int(match[1]), int(match[2]), int(match[3])],
                          "value": match[5] if len(match) > 5 else ""})
    return final


# --- Process all images ---
results = []
for img_path in img_dir.glob("*.jpg"):   # change extension if needed
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"Warning: could not read {img_path}")
        continue
    detected = detect_qrs(img)
    entry = {"image_id": img_path.name, "qrs": []}
    for q in detected:
        entry["qrs"].append({"bbox": q["bbox"], "value": q.get("value", "")})
    results.append(entry)
    print(f"Processed: {img_path.name}, found {len(detected)} QRs")

# Save JSON
with open(str(out_json), "w") as f:
    json.dump(results, f, indent=2)

print("Detection results written to:", out_json)
