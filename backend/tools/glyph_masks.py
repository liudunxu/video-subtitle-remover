"""OCR-constrained white subtitle masks and scene-local temporal windows.

Glyph extraction is guarded by local outlined-pixel recovery inside OCR lines.
This is still not a general model for colored/moving subtitles.
Coordinates are (xmin, xmax, ymin, ymax), intervals are zero-based [start, stop).
"""
from collections import deque

import cv2
import numpy as np

def box_iou(a, b):
    x0,x1,y0,y1=a; u0,u1,v0,v1=b
    intersect=max(0,min(x1,u1)-max(x0,u0))*max(0,min(y1,v1)-max(y0,v0))
    return intersect / max(1,(x1-x0)*(y1-y0)+(u1-u0)*(v1-v0)-intersect)

def same_layout(a,b):
    return len(a) == len(b) and all(
        max((box_iou(x, y) for y in right), default=0) >= .8
        for left, right in ((a, b), (b, a)) for x in left
    )

def merge_line_boxes(boxes):
    """Unify word/character detections before pixel segmentation, not a fill mask.

    The glyph filter rejects dense blobs in tiny single-character boxes (e.g. I).
    A shared text-line candidate region makes that test independent of OCR splits.
    """
    boxes=[list(b) for b in boxes]
    changed=True
    while changed:
        changed=False
        for i,a in enumerate(boxes):
            for j in range(i+1,len(boxes)):
                b=boxes[j]
                heights = (a[3]-a[2], b[3]-b[2])
                # Tall background detections may overlap a subtitle row without
                # belonging to it. Merging them hides an otherwise valid line
                # from downstream short/normal-caption checks.
                if max(heights) > 2*min(heights):
                    continue
                overlap=max(0,min(a[3],b[3])-max(a[2],b[2]))
                gap=max(0,max(a[0],b[0])-min(a[1],b[1]))
                if overlap>=.5*min(a[3]-a[2],b[3]-b[2]) and gap<=2*max(a[3]-a[2],b[3]-b[2]):
                    boxes[i]=[min(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),max(a[3],b[3])]
                    boxes.pop(j);changed=True;break
            if changed:break
    return sorted(boxes)


def find_shrunk_lines(boxes, shots):
    """Find brief line shrinkage bracketed by agreeing wider OCR detections.

    Neighbor boxes only select frames for real OCR retries. They must never
    become erase masks: a shorter caption may be a legitimate text change.
    Empty frames and shot edges are deliberately not inferred from neighbors.
    """
    targets = {}
    for start, stop in shots:
        for i in range(start+1, stop-1):
            for line in boxes[i]:
                x0, x1, y0, y1 = line
                def wider(other):
                    width = other[1]-other[0]
                    return (x1-x0 <= .85*width and
                            min(x1, other[1])-max(x0, other[0]) >= .9*(x1-x0) and
                            min(y1, other[3])-max(y0, other[2]) >= .7*(y1-y0))
                before = [b for j in range(max(start, i-2), i) for b in boxes[j] if wider(b)]
                after = [b for j in range(i+1, min(stop, i+3)) for b in boxes[j] if wider(b)]
                pairs = [(a, b) for a in before for b in after if box_iou(a, b) >= .8]
                if pairs:
                    a, b = max(pairs, key=lambda pair: box_iou(*pair))
                    bounds = [min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])]
                    targets.setdefault(i, []).append((line, bounds))
    return targets

def _glyph_mask_core(frame, boxes, radius=5):
    """Require a bright interior and a nearby dark outline inside the OCR line."""
    mask = np.zeros(frame.shape[:2], np.uint8)
    for x0, x1, y0, y1 in boxes:
        x0, y0 = max(0, x0-3), max(0, y0-3)
        x1, y1 = min(frame.shape[1], x1+4), min(frame.shape[0], y1+4)
        crop = frame[y0:y1, x0:x1]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        saturation, value = hsv[:, :, 1], hsv[:, :, 2]
        seeds = (value >= 210) & (saturation <= 55)
        support = ((value >= 165) & (saturation <= 80)).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(support, 8)
        dark_near = cv2.dilate((value < 140).astype(np.uint8), np.ones((9, 9), np.uint8))
        # Count evidence once per crop instead of rescanning it for every component.
        x, y, w, h, area = stats.T
        seed_count = np.bincount(labels[seeds], minlength=n)
        dark_count = np.bincount(labels[dark_near > 0], minlength=n)
        keep = ((area >= 4) & (seed_count >= 3) & (h >= 3) &
                (x > 0) & (y > 0) & (x+w < crop.shape[1]) & (y+h < crop.shape[0]) &
                (area <= .25*support.size) & (dark_count >= .15*area))
        keep[0] = False
        mask[y0:y1, x0:x1] |= keep[labels].astype(np.uint8)*255
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1)))


def glyph_mask(frame, boxes, radius=5):
    """Preserve glyph gaps and locally recover uncovered outlined strokes.

    Disconnected accents can lie outside the OCR box. Bright skin/clothing can
    also join a white letter into a component rejected by the core extractor.
    Recover small outlined components first. If outlined bright pixels still
    escape the mask inside an OCR line, grow those pixels locally, without
    turning the entire line (and its glyph gaps) into a repaint rectangle.
    Uniform highlights alone do not trigger this coverage guard.
    """
    if not boxes:
        return np.zeros(frame.shape[:2], np.uint8)
    mask = _glyph_mask_core(frame, boxes, radius)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
    for bx0, bx1, by0, by1 in boxes:
        height = by1-by0
        pad_y = max(12, round(height*.22))
        x0, x1 = max(0, bx0-8), min(frame.shape[1], bx1+8)
        y0, y1 = max(0, by0-pad_y), min(frame.shape[0], by1+pad_y)
        crop = frame[y0:y1, x0:x1]
        if not crop.size:
            continue
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        saturation, value = hsv[:, :, 1], hsv[:, :, 2]
        seeds = (value >= 200) & (saturation <= 80)
        contrast = value.astype(np.int16)-cv2.erode(value, np.ones((7, 7), np.uint8)).astype(np.int16)
        outlined = seeds & (contrast >= 30)
        support = ((value >= 165) & (saturation <= 80)).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(support, 8)
        x, y, w, h, area = stats.T
        keep = ((area >= 2) & (h <= .6*height) & (area <= .1*height*(bx1-bx0)) &
                (x > 0) & (y > 0) & (x+w < crop.shape[1]) & (y+h < crop.shape[0]) &
                (np.bincount(labels[outlined], minlength=n) > 0))
        keep[0] = False
        symbols = keep[labels].astype(np.uint8)*255
        local = mask[y0:y1, x0:x1]
        local |= cv2.dilate(symbols, kernel)
        iy0, iy1 = max(0, by0-y0), min(y1-y0, by1-y0)
        ix0, ix1 = max(0, bx0-x0), min(x1-x0, bx1-x0)
        missing = outlined[iy0:iy1, ix0:ix1] & (local[iy0:iy1, ix0:ix1] == 0)
        if np.count_nonzero(missing) >= max(6, .003*(bx1-bx0)*height):
            guard = np.zeros_like(support)
            guard[iy0:iy1, ix0:ix1] = missing.astype(np.uint8)*255
            local |= cv2.dilate(guard, kernel)
    return _recover_clipped_symbols(frame, boxes, mask, radius)


def _recover_clipped_symbols(frame, boxes, base, radius):
    """Recover white accents clipped by the first glyph search window.

    Only small outlined components crossing its top/bottom edge qualify. Keep
    a strong white core and alignment with existing glyphs to reject pale fabric.
    """
    extra = np.zeros_like(base)
    for bx0, bx1, by0, by1 in boxes:
        height = by1 - by0
        if height < 10:
            continue
        old_pad = max(12, round(height * .22))
        new_pad = max(old_pad + 12, round(height * .6))
        x0, x1 = max(0, bx0 - 8), min(frame.shape[1], bx1 + 8)
        y0, y1 = max(0, by0 - new_pad), min(frame.shape[0], by1 + new_pad)
        crop = frame[y0:y1, x0:x1]
        if not crop.size:
            continue
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        saturation, value = hsv[:, :, 1], hsv[:, :, 2]
        support = ((value >= 165) & (saturation <= 80)).astype(np.uint8)
        contrast = value.astype(np.int16) - cv2.erode(value, np.ones((7, 7), np.uint8)).astype(np.int16)
        outlined = (value >= 200) & (saturation <= 80) & (contrast >= 30)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(support, 8)
        old_top, old_bottom = by0 - old_pad - y0, by1 + old_pad - y0 - 1
        for k in range(1, n):
            x, y, w, h, area = stats[k]
            if area < 2 or h > .6 * height or w > height or area > .1 * height * (bx1 - bx0):
                continue
            if x == 0 or y == 0 or x + w >= crop.shape[1] or y + h >= crop.shape[0]:
                continue
            if not any(y <= edge < y + h for edge in (old_top, old_bottom)):
                continue
            pixels = labels == k
            # White subtitle interiors dominate a symbol; pale fabric threads
            # can have local contrast but lack a substantial bright white core.
            strong_white = pixels & (value >= 230) & (saturation <= 55)
            if np.count_nonzero(strong_white) < max(3, .3 * area):
                continue
            if np.count_nonzero(pixels & outlined) < 3:
                continue
            # A candidate must align with a known glyph column in this OCR line.
            if not np.any(base[by0:by1, x0+x:x0+x+w]):
                continue
            extra[y0:y1, x0:x1][pixels] = 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius*2+1, radius*2+1))
    if not extra.any():
        return base
    return base | cv2.dilate(extra, kernel)


def resize_model_mask(mask, size=(432, 240)):
    """Conservative coverage through resizing and the output interpolation edge."""
    small = cv2.resize((mask > 0).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    return cv2.dilate((small > 0).astype(np.uint8)*255, np.ones((3, 3), np.uint8))


def recover_vertical_border(frame, boxes, existing):
    """Recover only components crossing the original padded OCR border."""
    result = np.zeros(frame.shape[:2], np.uint8)
    for bx0, bx1, by0, by1 in boxes:
        x0, x1 = max(0, bx0-3), min(frame.shape[1], bx1+4)
        y0, y1 = max(0, by0-12), min(frame.shape[0], by1+13)
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        saturation, value = hsv[:, :, 1], hsv[:, :, 2]
        seeds = (value >= 210) & (saturation <= 55)
        support = ((value >= 165) & (saturation <= 80)).astype(np.uint8)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(support, 8)
        borders = [r for r in (by0-3-y0, by1+3-y0) if 0 <= r < len(labels)]
        candidates = np.unique(labels[borders])
        if not candidates.any():
            continue
        dark = cv2.dilate((value < 140).astype(np.uint8), np.ones((9, 9), np.uint8))
        for k in candidates:
            if k == 0:
                continue
            x, y, w, h, area = stats[k]
            if area < 4 or h < max(3, .5*(by1-by0)) or not by0 <= y0+y+h/2 <= by1:
                continue
            if x == 0 or y == 0 or x+w >= labels.shape[1] or y+h >= labels.shape[0]:
                continue
            if area > .25*support.size:
                continue
            pixels = labels == k
            inside = np.s_[by0-y0:by1-y0, bx0-x0:bx1-x0]
            if np.count_nonzero(pixels[inside] & seeds[inside]) < 3:
                continue
            if np.count_nonzero(pixels & (dark > 0))/area < .15:
                continue
            if not np.all(existing[y0:y1, x0:x1][pixels]):
                result[y0:y1, x0:x1][pixels] = 255
    if not result.any():
        return result
    return cv2.dilate(result, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))


def stabilize_masks(raw, shots, destination, recover=None):
    """Compare each pair once, retaining only two previous unpropagated masks.

    The border pass reads the first pass at i before updating it. Only new
    border pixels may propagate, never a previous neighbor's contribution.
    """
    for a, b in shots:
        previous = deque(maxlen=2)
        for i in range(a, b):
            current = raw[i]
            if recover is None:
                destination[i] = current
                delta = current
            else:
                delta = recover(i)
                if delta is not None:
                    delta = delta & ~current
                    if delta.any():
                        current = current | delta
                        destination[i] |= delta
                    else:
                        delta = None
            count = cv2.countNonZero(current)
            for j, other, other_count, other_delta in previous:
                if not count or not other_count or (delta is None and other_delta is None):
                    continue
                if min(count, other_count) < .75 * max(count, other_count):
                    continue
                overlap = cv2.countNonZero(cv2.bitwise_and(current, other))
                if overlap >= .75 * (count + other_count - overlap):
                    if other_delta is not None:
                        destination[i] |= other_delta
                    if delta is not None:
                        destination[j] |= delta
            previous.append((i, current, count, delta))


def build_windows(masks, shots, band_y, margin=80):
    """At most 80 frames, 20 overlap; one crop per shot, 10 context frames."""
    jobs = []
    for shot, (a, b) in enumerate(shots):
        rows = np.zeros(masks.shape[1], bool)
        active = np.zeros(b-a, bool)
        for i in range(a, b):
            occupied = np.any(masks[i], axis=1)
            rows |= occupied
            active[i-a] = occupied.any()
        indices = np.flatnonzero(active)
        if not len(indices):
            continue
        ys = np.flatnonzero(rows)
        y0, y1 = int(ys[0])-margin, int(ys[-1])+margin+1
        if y1-y0 < 240:
            mid = (y0+y1)//2
            y0, y1 = mid-120, mid+120
        y0, y1 = max(0, y0), min(masks.shape[1], y1)
        first, last = max(a, a+int(indices[0])-10), min(b, a+int(indices[-1])+11)
        for start in range(first, last, 60):
            stop = min(start+80, last)
            if not active[start-a:stop-a].any():
                continue
            jobs.append(dict(id=len(jobs), shot=shot, start=start, stop=stop,
                             active_span=[first, last], crop_y=[y0+band_y, y1+band_y]))
            if stop == last:
                break
    return jobs


def overlap_weight(index, job):
    weight = 1.0
    if job['start'] > job['active_span'][0]:
        weight = min(weight, (index-job['start']+1)/21)
    if job['stop'] < job['active_span'][1]:
        weight = min(weight, (job['stop']-index)/21)
    return weight


def blend_prediction(source, prediction, mask):
    """Only modify glyph pixels and their sigma-2 feather; BGR in and out."""
    if not np.any(mask):
        return source.copy()
    fill = cv2.resize(prediction, (source.shape[1], source.shape[0]))
    core = (mask > 127).astype(np.float32)
    # Feather outside the erase region. Blurring inward used to mix original
    # subtitle pixels back into narrow strokes and disconnected accents.
    alpha = np.maximum(core, cv2.GaussianBlur(core, (0, 0), 2))[:, :, None]
    return np.clip(alpha*fill + (1-alpha)*source, 0, 255).astype(np.uint8)
