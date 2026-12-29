"""Conservative local OCR recovery and model context safeguards."""
from bisect import bisect_left, bisect_right
from heapq import heappush, heappushpop
from operator import itemgetter

import cv2
import numpy as np


def subtitle_line_shape(box, frame_height, min_aspect=2):
    width, height = box[1]-box[0], box[3]-box[2]
    return 10 <= height <= .08*frame_height and width >= min_aspect*height


def matches_text_row(box, row):
    """仅比较行高和纵向位置，允许同一行正常换句或变成单字。"""
    height = row[3]-row[2]
    return (.65*height <= box[3]-box[2] <= 1.5*height and
            abs((box[2]+box[3]-row[2]-row[3])/2) <= .45*height)


def _group_rows(samples, *, bilingual):
    """Track exact top and bottom medians over the full history of each row."""
    groups = []
    for i, box in samples:
        y0, y1 = box[2:]
        height = y1-y0
        for group, edges in groups:
            top, bottom = (-low[0] if len(low) > len(high) else (high[0]-low[0])/2
                           for low, high in edges)
            old_height = bottom-top
            if bilingual:
                matches = (abs((y0+y1-top-bottom)/2) < .4*min(height, old_height)
                           and .65 < height/old_height < 1.5)
            else:
                matches = (abs((y0+y1)/2-(top+bottom)/2) <= .3*min(height, old_height)
                           and .65 <= height/old_height <= 1.5)
            if matches:
                break
        else:
            group, edges = [], [([], []), ([], [])]
            groups.append((group, edges))
        group.append((i, box))
        # The lower half is a max-heap with at most one extra value.
        for value, (low, high) in zip((y0, y1), edges):
            if len(low) == len(high):
                heappush(low, -heappushpop(high, float(value)))
            else:
                heappush(high, -heappushpop(low, -float(value)))
    return [group for group, _ in groups]


def missing_bilingual_rows(boxes, shots, area, frame_height, fps, excluded=()):
    """同镜头双行字幕缺一行时提出补检目标，邻帧不提供替换掩膜。"""
    ay0, ay1, ax0, ax1 = area
    if ay1-ay0 <= .15*frame_height:
        return {}
    excluded = set(excluded)
    radius = max(1, min(15, round(fps*.5)))
    targets = {}
    for start, stop in shots:
        samples = ((i, b) for i in range(start, stop) if i not in excluded for b in boxes[i]
                   if subtitle_line_shape(b, frame_height, min_aspect=.3)
                   and ax0 <= b[0] < b[1] <= ax1 and ay0 <= b[2] < b[3] <= ay1)
        groups = _group_rows(samples, bilingual=True)
        supported = [g for g in groups if len({i for i, _ in g}) >= 3]
        if len(supported) != 2:
            continue
        rows = [np.median([b for _, b in g], axis=0).tolist() for g in supported]
        # 同一行上下抖动不能当成双语两行；多行或行位不明确时保持原流程。
        if abs(sum(rows[0][2:])/2-sum(rows[1][2:])/2) < 1.8*max(b[3]-b[2] for b in rows):
            continue
        for i in range(start, stop):
            if i in excluded or not boxes[i]:
                continue
            for k, row in enumerate(rows):
                if any(matches_text_row(b, row) for b in boxes[i]):
                    continue
                if not any(matches_text_row(b, rows[1-k]) for b in boxes[i]):
                    continue
                group = supported[k]
                first = bisect_left(group, i-radius, key=itemgetter(0))
                last = bisect_right(group, i+radius, key=itemgetter(0))
                nearby = group[first:last]
                if len({j for j, _ in nearby}) >= 3:
                    targets.setdefault(i, []).append(np.median([b for _, b in nearby], axis=0).tolist())
    return targets


def narrow_text_regions(anchors, shots, area):
    """Derive one row per shot from pixel-verified repeated horizontal lines.

    Ambiguous/multiple rows retain the existing path. Coordinates are relative
    to the OCR band, and even a full-width retry stays inside the caller's area.
    """
    regions = []
    for shot, (start, stop) in enumerate(shots):
        samples = ((i, b) for i in range(start, stop) for b in anchors.get(i, []))
        groups = _group_rows(samples, bilingual=False)
        supported = [g for g in groups if len({i for i, _ in g}) >= 2]
        if len(supported) != 1:
            continue
        group = supported[0]
        box = np.median([b for _, b in group], axis=0)
        pad = max(12, round((box[3]-box[2])*.25))
        region = [max(area[0], int(box[2])-pad), min(area[1], int(box[3])+pad), area[2], area[3]]
        if region[0] < region[1] and region[2] < region[3]:
            regions.append(dict(shot=shot, bounds=[start, stop], region=region,
                                anchor_frames=sorted({i for i, _ in group}), median_box=box.tolist()))
    return regions


def short_text_regions(boxes, shots, area, frame_height, fps, excluded=()):
    """Propose bounded OCR crops from repeated short detections in the same shot.

    A neighboring box only proposes a search, never supplies replacement text.
    Entirely undetected captions have no anchor and are intentionally not guessed.
    """
    radius = max(1, min(15, round(fps*.5)))
    def short(b):
        h, w = b[3]-b[2], b[1]-b[0]
        return 10 <= h <= .08*frame_height and .3*h <= w <= 1.5*h
    regions = {}
    for start, stop in shots:
        anchors = {i: [b for b in boxes[i] if short(b)]
                   for i in range(start, stop) if i not in excluded}
        for i in range(start, stop):
            if i in excluded or any(not short(b) for b in boxes[i]):
                continue
            nearby = [(j, b) for j in range(max(start, i-radius), min(stop, i+radius+1))
                      for b in anchors.get(j, [])]
            if not nearby:
                continue
            _, nearest = min(nearby, key=lambda pair: abs(pair[0]-i))
            h = nearest[3]-nearest[2]
            aligned = [(j, b) for j, b in nearby
                       if abs((b[0]+b[1]-nearest[0]-nearest[1])/2) <= h
                       and abs((b[2]+b[3]-nearest[2]-nearest[3])/2) <= h]
            if len({j for j, _ in aligned}) < 2:
                continue
            x0, x1, y0, y1 = np.median([b for _, b in aligned], axis=0)
            h = y1-y0
            region = [max(area[0], int(y0-1.5*h)), min(area[1], int(y1+h)),
                      max(area[2], int(x0-1.4*h)), min(area[3], int(x1+1.4*h))]
            if region[0] < region[1] and region[2] < region[3]:
                regions[i] = region
    return regions


def short_text_mask(frame, detector, area):
    """Re-detect current pixels and cover outlined short glyphs plus upper marks."""
    ay0, ay1, ax0, ax1 = area
    search = frame[ay0:ay1, ax0:ax1]
    boxes = []
    # Tiny crops are sensitive to detector resizing/rounding. One enlarged
    # retry may recover a missed body; all pixel tests still use the source.
    for calls, scale in enumerate((1, 2), 1):
        image = search if scale == 1 else cv2.resize(search, None, fx=scale, fy=scale)
        for coords in detector.detect_subtitle(image):
            x0, x1, y0, y1 = (v/scale for v in coords)
            h, w = y1-y0, x1-x0
            if (min(x0, y0) >= 3 and x1 <= ax1-ax0-3 and y1 <= ay1-ay0-3
                    and h >= 10 and .3*h < w < 1.5*h):
                boxes.append([int(x0+ax0), int(x1+ax0), int(y0+ay0), int(y1+ay0)])
        if boxes:
            break
    mask = np.zeros(frame.shape[:2], np.uint8)
    accepted = []
    for bx0, bx1, by0, by1 in boxes:
        h = by1-by0
        x0, x1 = max(ax0, bx0-10), min(ax1, bx1+10)
        y0, y1 = max(ay0, by0-h), min(ay1, by1+10)
        crop = frame[y0:y1, x0:x1]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        s, v = hsv[:, :, 1], hsv[:, :, 2]
        n, labels, stats, _ = cv2.connectedComponentsWithStats(((v >= 165) & (s <= 80)).astype('uint8'), 8)
        keep = np.zeros(crop.shape[:2], np.uint8)
        for k in range(1, n):
            x, y, w, ch, size = stats[k]
            if size < 3 or w > 1.5*h or ch > 1.5*h:
                continue
            if x == 0 or y == 0 or x+w >= crop.shape[1] or y+ch >= crop.shape[0]:
                continue
            pixels = (labels == k).astype('uint8')
            if np.count_nonzero((v >= 230) & (s <= 55) & (pixels > 0)) < max(3, .3*size):
                continue
            ring = (cv2.dilate(pixels, np.ones((5, 5), np.uint8)) > 0) & (pixels == 0)
            if np.mean(v[ring] < 120) < .5:
                continue
            keep[pixels > 0] = 255
        # Detached marks alone cannot confirm an otherwise absent subtitle.
        if not keep[by0-y0:by1-y0, bx0-x0:bx1-x0].any():
            continue
        accepted.append([bx0, bx1, by0, by1])
        mask[y0:y1, x0:x1] |= keep
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    mask[:ay0] = mask[ay1:] = 0
    mask[:, :ax0] = mask[:, ax1:] = 0
    return accepted, mask, calls


def photometric_boundaries(frames, masks):
    """Separate coherent brightness transitions, not ordinary local object motion.

    Use unmasked model-input pixels so changing subtitle text cannot trigger cuts.
    Returning boundaries within a window also isolates gradual flash transitions
    whose individual frames are below the ordinary scene-cut threshold.
    """
    cuts = [0]
    previous = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
    for i in range(1, len(frames)):
        gray = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY).astype(np.float32)
        valid = (np.asarray(masks[i-1]) == 0) & (np.asarray(masks[i]) == 0)
        delta = (gray-previous)[valid]
        if len(delta) >= .2*gray.size:
            shift = float(np.median(delta))
            if abs(shift) > 6 and np.mean(delta*np.sign(shift) > 3) >= .75:
                cuts.append(i)
        previous = gray
    return cuts+[len(frames)]


def select_reference(frames, masks, eligible,
                     min_edge_recall=.65, max_context_mae=25.,
                     max_subtitle_retention=.20):
    # Caller supplies one shot-local model window (at most 80 resized frames).
    masks = np.asarray(masks)
    active = np.any(masks, axis=(1, 2))
    indices = np.flatnonzero(active)
    if not len(indices):
        return None, []
    anchor = int(indices[len(indices) // 2])
    # Different subtitles within a window are not a reliable common template.
    template_mask = masks[anchor] > 0
    for i in indices:
        current = masks[i] > 0
        if np.count_nonzero(current & template_mask) / max(1, np.count_nonzero(current | template_mask)) < .65:
            return None, [dict(reason='changing_subtitle_layout', accepted=False)]
    template = frames[anchor]
    union = np.any(masks[active], axis=0).astype('uint8')
    ys, xs = np.where(union)
    roi = np.zeros(union.shape, np.uint8)
    roi[max(0, ys.min()-80):ys.max()+81,
        max(0, xs.min()-80):xs.max()+81] = 1
    outside = (roi > 0) & (cv2.dilate(union, np.ones((15, 15), np.uint8)) == 0)
    gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    edges = (cv2.Canny(gray, 80, 160) > 0) & outside
    hp = gray.astype(float) - cv2.GaussianBlur(gray, (0, 0), 3)
    core = (masks[anchor] > 0) & (hp > 30)
    ring = (masks[anchor] > 0) & (hp < -30)
    if edges.sum() < 50 or core.sum() < 30 or ring.sum() < 30:
        return None, []
    rows = []
    for index, candidate in enumerate(frames):
        if masks[index].any():
            continue
        row = dict(index=index, anchor=anchor)
        if index not in eligible:
            rows.append(dict(row, accepted=False, reason='not_verified_by_local_ocr'))
            continue
        gray = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY)
        nearby_edges = cv2.dilate(cv2.Canny(gray, 80, 160), np.ones((5, 5), np.uint8)) > 0
        recall = float(np.mean(nearby_edges[edges]))
        mae = float(np.mean(np.abs(template.astype(float)-candidate)[outside]))
        hp = gray.astype(float) - cv2.GaussianBlur(gray, (0, 0), 3)
        # Independent of the candidate mask: an OCR miss must not imply clean.
        retention = float(max(np.mean(hp[core] > 30), np.mean(hp[ring] < -30)))
        reason = ('subtitle_pattern_remains' if retention > max_subtitle_retention
                  else 'background_changed' if recall < min_edge_recall or mae > max_context_mae
                  else 'accepted')
        rows.append(dict(row, edge_recall=recall, context_mae=mae,
                         subtitle_retention=retention,
                         accepted=reason == 'accepted', reason=reason,
                         score=recall-mae/255.))
    accepted = [r for r in rows if r['accepted']]
    selected = max(accepted, key=lambda r: r['score'])['index'] if accepted else None
    return selected, rows


def needs_local_ocr(coords, area):
    """A tall detection crossing the selection may merge subtitle/background text.

    Coordinates and area are both relative to the OCR band. An ordinary small
    box just outside the selection must not activate recovery for the shot.
    """
    ay0, ay1, ax0, ax1 = area
    for x0, x1, y0, y1 in coords:
        overlap_x = max(0, min(x1, ax1)-max(x0, ax0))
        overlap_y = max(0, min(y1, ay1)-max(y0, ay0))
        if (y0 < ay0 or y1 > ay1) and y1-y0 >= ay1-ay0 and (
                overlap_y >= .5*(ay1-ay0) and overlap_x >= .5*max(1, x1-x0)):
            return True
    return False


def local_ocr_boxes(frame, detector, area):
    """Crop to the selection before detection; reject clipped/background boxes."""
    y0, y1, x0, x1 = area
    height = y1-y0
    coords = detector.detect_subtitle(frame[y0:y1, x0:x1])
    return [[int(a+x0), int(b+x0), int(c+y0), int(d+y0)]
            for a, b, c, d in coords
            if a >= 0 and b <= x1-x0 and c > 2 and d < height-2
            and 0 < d-c <= .84*height and b-a > 1.5*(d-c)]


def _has_dark_outline(labels, k, stats, s, v):
    x, y, w, h, size = stats[k]
    # A 5x5 dilation only reaches two pixels beyond the component.
    roi = np.s_[max(0, y-2):y+h+2, max(0, x-2):x+w+2]
    pixels = (labels[roi] == k).astype(np.uint8)
    if np.count_nonzero((v[roi] >= 210) & (s[roi] <= 55) & (pixels > 0)) < max(3, .25*size):
        return False
    ring = (cv2.dilate(pixels, np.ones((5, 5), np.uint8)) > 0) & (pixels == 0)
    return np.mean(v[roi][ring] < 100) >= .6


def outlined_text_regions(frame, area):
    """Propose current-frame rows when background lettering confuses local OCR.

    Small aligned white components with dark outlines only propose a crop;
    actual OCR and outlined_local_mask must still confirm its editable pixels.
    No neighboring frame, recognized text or fixed subtitle position is used.
    """
    ay0, ay1, ax0, ax1 = area
    crop = frame[ay0:ay1, ax0:ax1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(((v >= 165) & (s <= 80)).astype('uint8'), 8)
    parts = []
    for k in range(1, n):
        x, y, w, h, size = map(int, stats[k])
        if h < 12 or h > .65*(ay1-ay0) or size < 8 or w > 1.6*h:
            continue
        if x == 0 or y == 0 or x+w >= crop.shape[1] or y+h >= crop.shape[0]:
            continue
        if not _has_dark_outline(labels, k, stats, s, v):
            continue
        parts.append([x+ax0, x+w+ax0, y+ay0, y+h+ay0])
    groups = []
    for part in sorted(parts, key=lambda b: b[3]-b[2], reverse=True):
        for group in groups:
            height = float(np.median([b[3]-b[2] for b in group]))
            center = float(np.median([(b[2]+b[3])/2 for b in group]))
            if .6 <= (part[3]-part[2])/height <= 1.6 and abs((part[2]+part[3])/2-center) <= .45*height:
                group.append(part)
                break
        else:
            groups.append([part])
    regions = []
    for group in groups:
        if len(group) < 3:
            continue
        height = float(np.median([b[3]-b[2] for b in group]))
        if max(b[1] for b in group)-min(b[0] for b in group) < 3*height:
            continue
        pad = max(12, round(.35*height))
        regions.append([max(ay0, min(b[2] for b in group)-pad),
                        min(ay1, max(b[3] for b in group)+pad), ax0, ax1])
    return regions


def outlined_local_mask(frame, boxes, area, radius=5):
    """Keep small white components surrounded by a dark outline, within area."""
    ay0, ay1, ax0, ax1 = area
    mask = np.zeros(frame.shape[:2], np.uint8)
    for bx0, bx1, by0, by1 in boxes:
        h = by1-by0
        pad = max(12, round(h*.4))
        x0, x1 = max(ax0, bx0-pad), min(ax1, bx1+pad)
        y0, y1 = max(ay0, by0-12), min(ay1, by1+12)
        crop = frame[y0:y1, x0:x1]
        if not crop.size:
            continue
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        s, v = hsv[:, :, 1], hsv[:, :, 2]
        n, labels, stats, _ = cv2.connectedComponentsWithStats(((v >= 165) & (s <= 80)).astype('uint8'), 8)
        for k in range(1, n):
            x, y, w, ch, size = stats[k]
            if size < 3 or ch > 1.25*h or w > 1.25*h:
                continue
            if x == 0 or y == 0 or x+w >= crop.shape[1] or y+ch >= crop.shape[0]:
                continue
            if not by0-3 <= y0+y+ch/2 <= by1+3:
                continue
            if not _has_dark_outline(labels, k, stats, s, v):
                continue
            mask[y0+y:y0+y+ch, x0+x:x0+x+w][labels[y:y+ch, x:x+w] == k] = 255
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1)))
    mask[:ay0] = 0
    mask[ay1:] = 0
    mask[:, :ax0] = 0
    mask[:, ax1:] = 0
    return mask
