import os
import cv2
import numpy as np

from backend.config import config

def batch_generator(data, max_batch_size):
    """
    根据data大小，生成最大长度不超过max_batch_size的均匀批次数据
    """
    if max_batch_size <= 0:
        raise ValueError('Batch size must be positive')
    if not len(data):
        return
    batches = (len(data) + max_batch_size - 1) // max_batch_size
    size, extra = divmod(len(data), batches)
    start = 0
    for i in range(batches):
        stop = start + size + (i < extra)
        yield data[start:stop]
        start = stop


def create_mask(size, coords_list):
    """Build inpaint mask from detected subtitle bboxes.

    Two phases:
      1. Axis-aware rectangle expansion using independent X / Y deviation pixels,
         with frame-edge clipping.
      2. Per-axis morphology (cv2.dilate) to absorb anti-aliased edge pixels,
         ascender/descender artifacts, and the STTN model's reduced inpainting
         quality near the mask boundary.  Kernel size and iterations scale with
         deviation so taller (3+ line) subtitles — which need a larger dev_y —
         automatically get wider morphology:
           vertical: kernel (1, 1 + 2*max(1, dev_y//8)), iter=2 (dev_y<=30)
                     or iter=3 (dev_y>30).  At dev_y=22 → (1,5)/iter=2, the
                     same as the previous hardcoded values.
           horizontal: kernel (1 + 2*max(1, dev_x//8), 1), iter=1.  Catches
                     CJK stroke-end and ā/ě/ó fringe on the left/right edges.

    Both phases are skipped when the corresponding dev is 0.
    """
    mask = np.zeros(size, dtype="uint8")
    if not coords_list:
        return mask

    dev_x = config.subtitleAreaDeviationPixelX.value
    dev_y = config.subtitleAreaDeviationPixelY.value

    h, w = mask.shape[:2]
    for coords in coords_list:
        xmin, xmax, ymin, ymax = coords
        x1 = max(0, xmin - dev_x)
        y1 = max(0, ymin - dev_y)
        x2 = min(w - 1, xmax + dev_x)
        y2 = min(h - 1, ymax + dev_y)
        cv2.rectangle(mask, (x1, y1), (x2, y2), (255, 255, 255), thickness=-1)

    # Per-axis morphology.  Each axis is gated on its own dev so a user
    # who sets dev_x=0 to keep the mask tight horizontally isn't paying
    # for an unwanted horizontal dilate.  Growth is continuous in `dev`
    # (no upper cap) — at very large dev values the morphology extends
    # further, which is desirable for tall multi-line subtitles whose
    # descender/ascender edges need proportionally more padding.
    if dev_y > 0:
        morph_h = 1 + 2 * max(1, dev_y // 8)
        morph_iters = 2 if dev_y <= 30 else 3
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, morph_h))
        mask = cv2.dilate(mask, kernel, iterations=morph_iters)
    if dev_x > 0:
        morph_w = 1 + 2 * max(1, dev_x // 8)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (morph_w, 1))
        mask = cv2.dilate(mask, kernel, iterations=1)

    # Vertical close: fill small gaps between multi-line subtitle rows.
    # When 3+ lines of text are detected, the per-bbox expansion (dev_y on
    # each side) may not fully bridge the gap between adjacent lines if
    # the inter-line spacing exceeds 2*dev_y.  A vertical close with a
    # tall kernel merges these gaps so STTN processes the entire subtitle
    # block as one inpaint region instead of splitting into separate
    # areas (which reduces per-line context and inpaint quality).
    # The kernel height is scaled to dev_y: at dev_y=22 → close_h=25,
    # which bridges gaps up to ~25px (typical for 1080p 3-line subs).
    if len(coords_list) >= 2 and dev_y > 0:
        close_h = max(5, dev_y + 3)
        if close_h % 2 == 0:
            close_h += 1
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, close_h))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)

    return mask

def resize_mask_coverage(mask, size):
    """Keep every nonzero source pixel when mapping a mask into model space."""
    coverage = (mask > 0).astype(np.float32)
    h, w = mask.shape
    # OpenCV skips area averaging if either axis grows. Shrink first in that case.
    if (w - size[0]) * (h - size[1]) < 0:
        coverage = cv2.resize(coverage, (min(w, size[0]), min(h, size[1])), interpolation=cv2.INTER_AREA)
    coverage = cv2.resize(coverage, size, interpolation=cv2.INTER_AREA)
    return (coverage > 0).astype(np.uint8) * 255


def get_band_driven_split_h(mask, frame_h, frame_w, margin, min_h=96):
    """根据 mask 非零行的纵向分布计算 STTN crop 高度（split_h）。

    旧逻辑用固定比例（竖屏 H*5/9、横屏 W*5/18），竖屏 1080x1920 时 crop
    接近正方形，硬压到模型输入 432x240 形变/降质严重。改为 mask 驱动：
    把含 mask 像素的行按 margin 间隔聚成若干字幕带，取最高字幕带高度
    + 2*margin，并 clamp 到 [min_h, frame_h]。mask 为空时回退旧比例逻辑。

    Args:
        mask: (H, W) 或 (H, W, 1) 的 uint8 mask（非零表示待修复区域）
        frame_h / frame_w: 帧尺寸
        margin: 字幕带上下各扩的像素，同时作为相邻行带合并的最大间隙
        min_h: split_h 下限，避免 crop 太小丢失上下文

    Returns:
        int split_h（保证 1 <= split_h <= frame_h）
    """
    row_indices = np.flatnonzero(np.any(mask, axis=tuple(range(1, mask.ndim)))) if mask is not None else []
    if not len(row_indices):
        # 空 mask 回退到旧的比例逻辑
        if frame_h > frame_w:
            return int(frame_h * 5 / 9)
        return int(frame_w * 5 / 18)
    # 相邻非零行间隔 <= margin 的合并为同一字幕带
    max_band_h = 1
    band_start = row_indices[0]
    prev_row = row_indices[0]
    for row in row_indices[1:]:
        if row - prev_row > margin:
            max_band_h = max(max_band_h, prev_row - band_start + 1)
            band_start = row
        prev_row = row
    max_band_h = max(max_band_h, prev_row - band_start + 1)
    split_h = max_band_h + 2 * int(margin)
    return max(int(min_h), min(int(frame_h), split_h))


def resolve_sttn_det_input_size(environ=None):
    """解析 STTN_DET 模型输入尺寸（env VSR_STTN_INPUT_WIDTH / VSR_STTN_INPUT_HEIGHT）。

    STTN 的 MultiHeadedAttention 用固定 patchsize [(108, 60), (36, 20),
    (18, 10), (9, 5)] 对特征图（输入的 1/4）做 reshape，因此特征图宽必须
    被 108 整除、高必须被 60 整除，即输入宽必须是 432 的整数倍、高必须是
    240 的整数倍，否则 view() 会直接抛错。合法且封顶 864x480（2x）以内的
    组合：432x240 / 864x240 / 432x480 / 864x480。校验不过时打 warning 并
    回退默认 432x240。

    Returns:
        (width, height) 二元组
    """
    environ = os.environ if environ is None else environ
    default_w, default_h = 432, 240
    max_w, max_h = 864, 480
    try:
        width = int(environ.get("VSR_STTN_INPUT_WIDTH", default_w))
        height = int(environ.get("VSR_STTN_INPUT_HEIGHT", default_h))
    except (TypeError, ValueError):
        print(f"WARNING: invalid VSR_STTN_INPUT_WIDTH/HEIGHT, fallback to {default_w}x{default_h}")
        return default_w, default_h
    if (width, height) == (default_w, default_h):
        return width, height
    if width % 432 == 0 and height % 240 == 0 and 0 < width <= max_w and 0 < height <= max_h:
        print(f"INFO: STTN_DET model input size overridden by env: {width}x{height}")
        return width, height
    print(
        f"WARNING: VSR_STTN_INPUT_WIDTH/HEIGHT={width}x{height} rejected "
        f"(width must be a multiple of 432 and <= {max_w}, height a multiple "
        f"of 240 and <= {max_h}; the STTN attention patch grid requires it). "
        f"Fallback to {default_w}x{default_h}."
    )
    return default_w, default_h


def get_inpaint_area_by_mask(W, H, h, mask):
    """Return full-width bands, keeping every accepted component inside its crop."""
    if not np.any(mask):
        return []
    binary = mask if mask.dtype == np.uint8 else (mask > 0).astype(np.uint8)
    _, _, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    islands = sorted(
        (int(center[1]), int(y), int(y + height))
        for (_, y, _, height, area), center in zip(stats[1:], centroids[1:])
        if area >= 10
    )
    if not islands:
        return []

    # Keep nearby lines together if their combined height fits the target band.
    center_sum, top, bottom = islands[0]
    count = 1
    groups = []
    for center, y0, y1 in islands[1:]:
        gap = y0 - bottom
        connected = gap <= 0 or gap < config.subtitleAreaDeviationPixelY.value or np.any(binary[bottom:y0])
        if connected and max(bottom, y1) - min(top, y0) <= h:
            top, bottom = min(top, y0), max(bottom, y1)
            center_sum += center
            count += 1
        else:
            groups.append((center_sum // count, top, bottom))
            center_sum, top, bottom, count = center, y0, y1, 1
    groups.append((center_sum // count, top, bottom))

    areas = {}
    for center, top, bottom in groups:
        height = min(H, max(h, bottom - top))
        start = min(max(0, center - height // 2), H - height)
        if start > top or start + height < bottom:
            start = min(top, H - height)
        # Full-width crops with the same occupied rows would repaint the same pixels twice.
        rows = np.flatnonzero(np.any(binary[start:start+height], axis=1))
        areas[start + rows[0], start + rows[-1]] = (start, start + height, 0, W)
    return list(areas.values())


def expand_frame_ranges(frame_ranges, backward_frame_count, forward_frame_count):
    """
    扩展帧区间列表，向前和向后扩展指定的帧数，并确保区间连续性
    
    Args:
        frame_ranges: 帧区间列表，格式为[(start1, end1), (start2, end2), ...]
        backward_frame_count: 向前扩展的帧数
        forward_frame_count: 向后扩展的帧数
        
    Returns:
        扩展后的帧区间列表，保证连续性
    """
    if not frame_ranges:
        return []
    
    # 按起始帧排序
    sorted_ranges = sorted(frame_ranges)
    expanded_ranges = []
    
    for i, (start, end) in enumerate(sorted_ranges):
        # 向前扩展，但不能小于1
        new_start = max(1, start - backward_frame_count)
        
        # 向后扩展
        new_end = end + forward_frame_count
        
        # 检查是否与下一个区间重叠
        if i < len(sorted_ranges) - 1:
            next_start = sorted_ranges[i + 1][0]
            
            # 如果扩展后的结束帧超过了下一个区间的起始帧
            if new_end >= next_start:
                # 如果区间是连续的(相差1)，则对半平分
                if next_start - end == 1:
                    new_end = end  # 保持原结束帧
                else:
                    # 非连续区间，限制扩展到下一个区间起始帧减去backward_frame_count
                    max_expand = next_start - 1  # 确保不会与下一个区间重叠
                    new_end = min(new_end, max_expand)
        
        # 确保与前一个区间不重叠
        if expanded_ranges:
            prev_end = expanded_ranges[-1][1]
            if new_start <= prev_end:
                # 如果新区间的开始小于等于前一个区间的结束，调整开始位置
                new_start = prev_end + 1
        
        # 确保区间有效（开始不大于结束）
        if new_start <= new_end:
            expanded_ranges.append((new_start, new_end))
        else:
            # 如果调整后区间无效，保留原始区间
            expanded_ranges.append((start, end))
    
    return expanded_ranges

def is_frame_number_in_ab_sections(frame_no, ab_sections):
    """
    检查给定的帧号是否在指定的A/B区间内。

    Args:
        frame_no: 要检查的帧号
        ab_sections: 包含A/B区间的列表，格式为[range(start, end), ...]

    Returns:
        如果帧号在A/B区间内，返回True；否则返回False。
    """
    if ab_sections is None:
        return True
    if len(ab_sections) <= 0:
        return True
    for section in ab_sections:
        if frame_no in section:
            return True
    return False
