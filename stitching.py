import cv2
import numpy as np


WORK_MEGAPIX = 1.0
SIFT_NFEATURES = 6000
Q1_RATIO = 0.75
Q1_RANSAC_PX = 3.0
MIN_INLIERS = 10
PAIR_CLOSE_CONFIDENCE_LIMIT = 3.5
Q2_MATCH_CONF = 0.65
Q2_GRAPH_CONF = 1.0
Q2_WORK_MEGAPIX = 1.0
Q2_BLEND_BANDS = 5
Q2_FLOW_MAX_SIDE = 1400
Q2_FLOW_MAX_OFFSET = 48.0
Q2_FLOW_MIN_JACOBIAN = 0.2
Q3_WORK_MEGAPIX = 1.0
Q3_MATCH_CONF = 0.45
Q3_GRAPH_CONF = 1.0
MAX_CANVAS_PIXELS = 24000000
MAX_SIDE = 30000


class _PlanarProjectionError(ValueError):

    def __init__(self, message, images, intrinsics, rotations, scale):
        super().__init__(message)
        self.images = images
        self.intrinsics = intrinsics
        self.rotations = rotations
        self.scale = scale


def _root_descriptors(descriptors):
    values = descriptors.astype(np.float32)
    return np.sqrt(values / np.maximum(values.sum(axis=1, keepdims=True), 1e-12))

def _homography_method():
    return cv2.USAC_MAGSAC

class _MatchRecord:

    def __init__(self, native, matches, inliers):
        self.src_img_idx, self.dst_img_idx = native.src_img_idx, native.dst_img_idx
        self.H, self.confidence = native.H, float(native.confidence)
        self.num_inliers = int(np.count_nonzero(inliers))
        self.matches, self.inliers = matches, np.asarray(inliers, np.uint8).ravel()

    def getMatches(self):
        return self.matches

    def getInliers(self):
        return self.inliers

def _refine_pairwise_matches(features, native, *, label):

    records = []
    count = len(features)
    for match in native:
        (i, j) = (int(match.src_img_idx), int(match.dst_img_idx))
        if not 0 <= i < j < count:
            continue
        matches = match.getMatches()
        keep = np.asarray(match.getInliers(), np.uint8)
        if len(matches) >= 4:
            pi = np.float64([features[i].getKeypoints()[m.queryIdx].pt for m in matches])
            pj = np.float64([features[j].getKeypoints()[m.trainIdx].pt for m in matches])
            pi -= np.asarray(features[i].img_size) / 2
            pj -= np.asarray(features[j].img_size) / 2
            (h, mask) = cv2.findHomography(pi, pj, cv2.USAC_MAGSAC, 3.0, maxIters=5000, confidence=0.995)
            keep = np.zeros(len(matches), np.uint8) if mask is None else mask.ravel()
            match.num_inliers = int(keep.sum())
            match.confidence = match.num_inliers / (8 + 0.3 * len(matches))
            if h is None or not np.isfinite(h).all() or abs(np.linalg.det(h)) < 1e-12:
                match.confidence = 0.0
                keep[:] = 0
                match.num_inliers = 0
                native[j * count + i].confidence = 0.0
                native[j * count + i].num_inliers = 0
            else:
                match.H = h
                reverse = native[j * count + i]
                reverse.H = np.linalg.inv(h)
                (reverse.num_inliers, reverse.confidence) = (match.num_inliers, match.confidence)
        if len(keep) != len(matches):
            keep = np.zeros(len(matches), np.uint8)
        records.append(_MatchRecord(match, matches, keep))
    return records


def _ray_bundle_adjust(features, pairwise, cameras, graph_conf, *, label):

    n = len(cameras)
    edges = []
    for pair in pairwise:
        if pair.confidence <= graph_conf or pair.num_inliers < MIN_INLIERS:
            continue
        (i, j) = (pair.src_img_idx, pair.dst_img_idx)
        matches = [m for (m, keep) in zip(pair.matches, pair.inliers) if keep]
        p = np.float64([features[i].getKeypoints()[m.queryIdx].pt for m in matches])
        q = np.float64([features[j].getKeypoints()[m.trainIdx].pt for m in matches])
        p -= [cameras[i].ppx, cameras[i].ppy]
        q -= [cameras[j].ppx, cameras[j].ppy]
        edges.append((i, j, p, q))
    if not edges:
        raise ValueError(f'{label}: no edges for ray bundle adjustment')
    rotations0 = [cv2.Rodrigues(c.R.astype(np.float64))[0].ravel() for c in cameras]
    params = np.r_[np.log([c.focal for c in cameras]), np.concatenate(rotations0[1:])]

    def unpack(x):
        focal = np.exp(x[:n])
        rotations = [cv2.Rodrigues(rotations0[0])[0]]
        rotations += [cv2.Rodrigues(x[n + 3 * (k - 1):n + 3 * k])[0] for k in range(1, n)]
        return (focal, rotations)

    def residual(x):
        (focal, rotations) = unpack(x)
        chunks = []
        for (i, j, p, q) in edges:
            a = np.column_stack((p, np.full(len(p), focal[i]))) @ rotations[i].T
            b = np.column_stack((q, np.full(len(q), focal[j]))) @ rotations[j].T
            a /= np.linalg.norm(a, axis=1, keepdims=True)
            b /= np.linalg.norm(b, axis=1, keepdims=True)
            chunks.append((np.sqrt(focal[i] * focal[j]) * (a - b)).ravel())
        return np.concatenate(chunks)
    r = residual(params)
    initial_cost = cost = float(r @ r)
    damping = 0.001
    accepted = 0
    for iteration in range(70):
        jac = np.empty((r.size, params.size))
        for k in range(params.size):
            delta = 1e-06 * max(1.0, abs(params[k]))
            trial = params.copy()
            trial[k] += delta
            jac[:, k] = (residual(trial) - r) / delta
        (normal, grad) = (jac.T @ jac, jac.T @ r)
        diag = np.maximum(np.diag(normal), 1e-08)
        previous_cost = cost
        updated = False
        for _ in range(12):
            step = np.linalg.solve(normal + np.diag(damping * diag), -grad)
            trial = params + step
            if np.any(trial[:n] < np.log(10)) or np.any(trial[:n] > np.log(100000.0)):
                damping *= 10
                continue
            candidate = residual(trial)
            candidate_cost = float(candidate @ candidate)
            if np.isfinite(candidate_cost) and candidate_cost < cost:
                (params, r, cost) = (trial, candidate, candidate_cost)
                damping = max(damping / 3, 1e-10)
                accepted += 1
                updated = True
                break
            damping *= 10
        if not updated or previous_cost - cost < 1e-08 * max(previous_cost, 1.0):
            break
    (focal, rotations) = unpack(params)
    for (camera, f, rotation) in zip(cameras, focal, rotations):
        camera.focal = float(f)
        camera.R = rotation.astype(np.float32)
    (before, after) = (np.sqrt(initial_cost / (r.size / 3)), np.sqrt(cost / (r.size / 3)))
    return cameras


def _dis_field(reference, source, reference_mask, source_mask):

    h, w = source_mask.shape
    identity = np.zeros((h, w, 2), np.float32)
    diagnostic = dict(stage="q2_dense", algorithm="DIS", status="skipped")
    overlap = (reference_mask > 0) & (source_mask > 0)
    if min(h, w) < 64 or np.count_nonzero(overlap) < 4096:
        return identity, dict(diagnostic, reason="insufficient overlap")
    scale = min(1.0, Q2_FLOW_MAX_SIDE / max(h, w))
    ww, hh = max(1, round(w * scale)), max(1, round(h * scale))
    sx, sy = ww / w, hh / h
    if min(ww, hh) < 64:
        return identity, dict(diagnostic, reason="overlap canvas too thin")
    a = cv2.cvtColor(cv2.resize(reference, (ww, hh)), cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(cv2.resize(source, (ww, hh)), cv2.COLOR_BGR2GRAY)
    valid = cv2.resize(overlap.astype(np.uint8), (ww, hh), interpolation=cv2.INTER_NEAREST)
    support = cv2.erode(valid, np.ones((11, 11), np.uint8)) > 0
    if np.count_nonzero(support) < 512:
        return identity, dict(diagnostic, reason="insufficient interior overlap")
    values = valid > 0

    b = np.clip((b.astype(np.float32) - b[values].mean()) *
                a[values].std() / max(float(b[values].std()), 1.0) +
                a[values].mean(), 0, 255).astype(np.uint8)
    a[~values] = b[~values]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    forward = dis.calc(a, b, None)
    backward = dis.calc(b, a, None)
    if not (np.isfinite(forward).all() and np.isfinite(backward).all()):
        return identity, dict(diagnostic, reason="nonfinite optical flow")
    yy, xx = np.indices((hh, ww), dtype=np.float32)
    mx, my = xx + forward[:, :, 0], yy + forward[:, :, 1]
    reverse = cv2.remap(backward, mx, my, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT)
    mapped_valid = cv2.remap(valid, mx, my, cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT) > 0
    fb = np.linalg.norm(forward + reverse, axis=2)
    gx, gy = cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1)
    texture = cv2.GaussianBlur(gx * gx + gy * gy, (0, 0), 2.0)
    original_motion = forward / np.float32([sx, sy])
    accepted = (support & mapped_valid & (fb <= 2.0) &
                (np.linalg.norm(original_motion, axis=2) <= Q2_FLOW_MAX_OFFSET))
    confidence = (accepted.astype(np.float32) * np.exp(-fb * fb / 2.0) *
                  np.minimum(texture / 100.0, 1.0))
    weight = cv2.GaussianBlur(confidence, (0, 0), 3.0)
    smooth = (cv2.GaussianBlur(forward * confidence[:, :, None], (0, 0), 3.0) /
              np.maximum(weight[:, :, None], 1e-6))
    known = weight > 0.03
    if np.count_nonzero(known & support) < max(128, .02 * np.count_nonzero(support)):
        return identity, dict(diagnostic, reason="insufficient reliable flow")


    distance, labels = cv2.distanceTransformWithLabels(
        (~known).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lookup = np.zeros((int(labels.max()) + 1, 2), np.float32)
    lookup[labels[known]] = smooth[known]
    filled = lookup[labels] * np.clip(1.0 - distance / (100.0 * scale), 0, 1)[:, :, None]

    filled = cv2.GaussianBlur(filled, (0, 0), 6.0)
    field = cv2.resize(filled, (w, h)) / np.float32([sx, sy])
    padded = cv2.copyMakeBorder((source_mask > 0).astype(np.uint8), 1, 1, 1, 1,
                               cv2.BORDER_CONSTANT, value=0)
    boundary = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
    field *= np.clip((boundary - 1.0) / 64.0, 0, 1)[:, :, None]
    attenuation = 1.0
    for _ in range(10):
        dyx, dxx = np.gradient(field[:, :, 0])
        dyy, dxy = np.gradient(field[:, :, 1])
        minimum = float(((1 + dxx) * (1 + dyy) - dxy * dyx).min())
        if minimum >= Q2_FLOW_MIN_JACOBIAN:
            break
        field *= 0.5
        attenuation *= 0.5
    else:
        return identity, dict(diagnostic, reason="unsafe displacement field")
    diagnostic.update(status="applied", flow_size=[ww, hh],
        overlap_pixels=int(np.count_nonzero(overlap)),
        reliable_fraction=float(np.mean(known[support])),
        fb_median_px=float(np.median(fb[support])),
        max_applied_offset=float(np.linalg.norm(field, axis=2).max()),
        min_jacobian=minimum, fold_attenuation=attenuation)
    return field, diagnostic

def _dis_refine(warped, masks, corners, *, label, anchor_first=False):

    output = list(warped)
    output_masks = list(masks)
    order = list(range(len(output))) if anchor_first else list(range(len(output) - 1, -1, -1))
    for (position, i) in enumerate(order[1:], 1):
        (source, mask) = (output[i], output_masks[i])
        (h, w) = mask.shape
        reference = source.copy()
        coverage = np.zeros((h, w), np.uint8)
        for j in sorted(order[:position]):
            (dx, dy) = map(int, np.asarray(corners[j]) - np.asarray(corners[i]))
            (jh, jw) = output_masks[j].shape
            (x0, y0) = (max(0, dx), max(0, dy))
            (x1, y1) = (min(w, dx + jw), min(h, dy + jh))
            if x1 <= x0 or y1 <= y0:
                continue
            region = np.s_[y0:y1, x0:x1]
            other = np.s_[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
            valid = output_masks[j][other] > 0
            reference[region][valid] = output[j][other][valid]
            coverage[region][valid] = 255
        (field, diagnostic) = _dis_field(reference, source, coverage, mask)
        diagnostic['image'] = i + 1
        diagnostic['label'] = label
        diagnostic['stage'] = 'dis'
        if diagnostic['status'] != 'applied':
            continue
        (yy, xx) = np.indices((h, w), dtype=np.float32)
        (mx, my) = (xx + field[:, :, 0], yy + field[:, :, 1])
        output[i] = cv2.remap(source, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        output_masks[i] = cv2.remap(mask, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    return (output, output_masks)


def _read_images(img_paths, expected):
    if len(img_paths) != expected:
        raise ValueError(f"Expected {expected} image paths, got {len(img_paths)}.")
    images = []
    for path in img_paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise ValueError(f"Could not read image: {path}")
        h, w = image.shape[:2]
        if min(h, w) < 16 or max(h, w) > MAX_SIDE:
            raise ValueError(f"Unsupported image size {w}x{h}: {path}")
        images.append(image)
    return images

def _working_images(images, work_megapix=WORK_MEGAPIX):

    max_area = max(im.shape[0] * im.shape[1] for im in images)
    scale = min(1.0, np.sqrt(work_megapix * 1e6 / max_area))
    work, transforms = [], []
    for image in images:
        h, w = image.shape[:2]
        ww, hh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
        small = image if (ww, hh) == (w, h) else cv2.resize(
            image, (ww, hh), interpolation=cv2.INTER_AREA
        )
        work.append(small)
        transforms.append(np.diag([ww / w, hh / h, 1.0]))
    return work, transforms

def _check_canvas(width, height):
    width, height = int(width), int(height)
    if (width <= 0 or height <= 0 or max(width, height) > MAX_SIDE
            or width * height > MAX_CANVAS_PIXELS):
        raise ValueError(
            f"Unsafe panorama size: {width}x{height}. "
            "Check matches / camera estimates, or resize the input images."
        )

def _union_roi(corners, sizes):
    left = min(int(c[0]) for c in corners)
    top = min(int(c[1]) for c in corners)
    right = max(int(c[0]) + int(s[0]) for c, s in zip(corners, sizes))
    bottom = max(int(c[1]) + int(s[1]) for c, s in zip(corners, sizes))
    _check_canvas(right - left, bottom - top)
    return left, top, right - left, bottom - top

def _image_corners(image):
    h, w = image.shape[:2]
    return np.float64([[0, 0], [w, 0], [w, h], [0, h]])


def _multiband_blend(warped, masks, corners, *, label='Q2'):

    sizes = [(im.shape[1], im.shape[0]) for im in warped]
    (left, top, width, height) = _union_roi(corners, sizes)
    blender = cv2.detail_MultiBandBlender()
    bands = min(Q2_BLEND_BANDS, max(1, int(np.floor(np.log2(min(width, height))))))
    blender.setNumBands(bands)
    blender.prepare((left, top, width, height))
    for (image, mask, corner) in zip(warped, masks, corners):
        if not np.any(mask):
            raise ValueError(f'{label}: an input has no pixels after seam selection.')
        blender.feed(image.astype(np.int16), mask, tuple(map(int, corner)))
    (blended, result_mask) = blender.blend(None, None)
    valid = result_mask > 0
    rows = np.flatnonzero(np.any(valid, axis=1))
    cols = np.flatnonzero(np.any(valid, axis=0))
    if not len(rows) or not len(cols):
        raise ValueError(f'{label}: empty panorama after multi-band blending.')
    result = np.clip(blended, 0, 255).astype(np.uint8)
    result[~valid] = 0
    roi = np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    origin = (int(left + cols[0]), int(top + rows[0]))
    return (np.ascontiguousarray(result[roi]), valid[roi].astype(np.float32), origin)

def _hard_composite(warped, masks, corners, *, label):

    sizes = [(im.shape[1], im.shape[0]) for im in warped]
    (left, top, width, height) = _union_roi(corners, sizes)
    result = np.zeros((height, width, 3), dtype=np.uint8)
    coverage = np.zeros((height, width), dtype=bool)
    for (image, mask, corner) in zip(warped, masks, corners):
        valid = mask > 0
        if not np.any(valid):
            raise ValueError(f'{label}: an input has no valid pixels for composition.')
        (x, y) = (int(corner[0]) - left, int(corner[1]) - top)
        (h, w) = mask.shape
        region = result[y:y + h, x:x + w]
        region[valid] = image[valid]
        coverage[y:y + h, x:x + w] |= valid
    rows = np.flatnonzero(np.any(coverage, axis=1))
    cols = np.flatnonzero(np.any(coverage, axis=0))
    if not len(rows) or not len(cols):
        raise ValueError(f'{label}: empty panorama after hard composition.')
    roi = np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    origin = (int(left + cols[0]), int(top + rows[0]))
    return (np.ascontiguousarray(result[roi]), coverage[roi].astype(np.float32), origin)


def _seam_cost(A, B):

    a = A.astype(np.float32)
    b = B.astype(np.float32)
    ga = cv2.cvtColor(A, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(B, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grad = lambda g: np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    return np.abs(a - b).mean(2) + 0.5 * np.abs(grad(ga) - grad(gb))

def _minimum_cost_seam(cost, start=None, end=None):

    h, w = cost.shape
    big = 1e9
    acc = cost.astype(np.float64).copy()
    if start is not None:
        row = np.full(w, big)
        row[int(np.clip(start, 0, w - 1))] = acc[0, int(np.clip(start, 0, w - 1))]
        acc[0] = row
    back = np.zeros((h, w), np.int8)
    for y in range(1, h):
        prev = acc[y - 1]
        left = np.r_[big, prev[:-1]]
        right = np.r_[prev[1:], big]
        stack = np.stack([left, prev, right])
        k = stack.argmin(0)
        acc[y] += stack[k, np.arange(w)]
        back[y] = k - 1
    if end is not None:
        x = int(np.clip(end, 0, w - 1))
    else:
        x = int(acc[-1].argmin())
    path = np.zeros(h, np.int32)
    for y in range(h - 1, -1, -1):
        path[y] = x
        x = int(np.clip(x + int(back[y, x]), 0, w - 1))
    return path

def _seam_flow_magnitude(A, Bc, O):
    ga, gb = cv2.cvtColor(A, cv2.COLOR_BGR2GRAY), cv2.cvtColor(Bc, cv2.COLOR_BGR2GRAY)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    f, b = dis.calc(ga, gb, None), dis.calc(gb, ga, None)
    hh, ww = ga.shape
    gy, gx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    bx = cv2.remap(b[..., 0], gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR)
    by = cv2.remap(b[..., 1], gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR)
    mag = np.hypot(f[..., 0], f[..., 1])
    bad = np.hypot(f[..., 0] + bx, f[..., 1] + by) > 1.0
    mag = np.where(bad, np.maximum(mag, 3.0), mag)
    return np.minimum(mag, 10.0), ga.astype(np.float32), gb.astype(np.float32)

def _seam_cost_aware(A, Bc, O=None):
    flow, ga, gb = _seam_flow_magnitude(A, Bc, O)
    edge = 0.5 * (cv2.magnitude(cv2.Sobel(ga, cv2.CV_32F, 1, 0), cv2.Sobel(ga, cv2.CV_32F, 0, 1)) +
                  cv2.magnitude(cv2.Sobel(gb, cv2.CV_32F, 1, 0), cv2.Sobel(gb, cv2.CV_32F, 0, 1)))
    return _seam_cost(A, Bc) + 10.0 * cv2.GaussianBlur(flow, (0, 0), 2) + 0.25 * edge

def _seam_labels(tiles, size, wtiles, cost_fn=None):

    W, H = size
    n = len(tiles)
    wins = np.zeros((n, H, W), np.int8)
    rect = [(x0, y0, x0 + v.shape[1], y0 + v.shape[0]) for x0, y0, _, v in tiles]
    cen = []
    for x0, y0, _, v in tiles:
        ys, xs = np.where(v)
        cen.append((xs.mean() + x0, ys.mean() + y0))
    for a in range(n):
        for b in range(a + 1, n):
            X0, Y0 = max(rect[a][0], rect[b][0]), max(rect[a][1], rect[b][1])
            X1, Y1 = min(rect[a][2], rect[b][2]), min(rect[a][3], rect[b][3])
            if X1 - X0 < 10 or Y1 - Y0 < 10:
                continue

            def crop(t):
                x0, y0, wimg, v = tiles[t]
                return wimg[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0], v[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
            A, va = crop(a)
            Bc, vb = crop(b)
            O = va & vb
            if O.sum() < 500:
                continue
            ys, xs = np.where(O)
            r0, r1, c0, c1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            A, Bc, Oc = A[r0:r1, c0:c1], Bc[r0:r1, c0:c1], O[r0:r1, c0:c1]
            dx, dy = cen[b][0] - cen[a][0], cen[b][1] - cen[a][1]
            vertical = abs(dx) >= abs(dy)
            if not vertical:
                A, Bc, Oc = (np.ascontiguousarray(z.swapaxes(0, 1)) for z in (A, Bc, Oc))
            cost = (cost_fn or _seam_cost)(A, Bc)
            cost[~Oc] = 1e6
            seam = _minimum_cost_seam(cost)
            b_after = (dx if vertical else dy) > 0
            cols = np.arange(Oc.shape[1])[None, :]
            side_b = (cols > seam[:, None]) if b_after else (cols < seam[:, None])
            if not vertical:
                side_b, Oc = side_b.T, Oc.T
            Ya, Xa = Y0 + r0, X0 + c0
            wa = wins[a, Ya:Ya + Oc.shape[0], Xa:Xa + Oc.shape[1]]
            wb = wins[b, Ya:Ya + Oc.shape[0], Xa:Xa + Oc.shape[1]]
            wa += (Oc & ~side_b).astype(np.int8)
            wb += (Oc & side_b).astype(np.int8)
    best = np.full((H, W), -1, np.int32)
    label = np.full((H, W), -1, np.int32)
    for k, (x0, y0, _, v) in enumerate(tiles):
        h, w = v.shape
        sc = wins[k, y0:y0 + h, x0:x0 + w].astype(np.int32) * 1000 + wtiles[k][2][..., 0].astype(np.int32)
        sc[~v] = -1
        roi = best[y0:y0 + h, x0:x0 + w]
        better = sc > roi
        roi[better] = sc[better]
        label[y0:y0 + h, x0:x0 + w][better] = k
    return label

def _dp_seam_masks(warped, masks, corners):

    left, top, width, height = _union_roi(corners, [(m.shape[1], m.shape[0]) for m in masks])
    tiles, weights = [], []
    for image, mask, corner in zip(warped, masks, corners):
        x, y = int(corner[0])-left, int(corner[1])-top
        valid = mask > 0
        if not valid.any():
            raise ValueError('E2: empty input validity mask before DP seam')
        padded = cv2.copyMakeBorder(valid.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        distance = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
        weight = np.clip(distance, 0, 999).astype(np.int32)
        tiles.append((x, y, image, valid))
        weights.append((x, y, weight[..., None], valid))
    owner = _seam_labels(tiles, (width, height), weights, cost_fn=_seam_cost_aware)
    selected = []
    for i, (x, y, _, valid) in enumerate(tiles):
        h, w = valid.shape
        selected.append(((owner[y:y+h, x:x+w] == i) & valid).astype(np.uint8)*255)


    coverage = np.zeros((height, width), np.uint8)
    support = np.zeros_like(coverage, bool)
    for (x, y, _, valid), mask in zip(tiles, selected):
        h, w = valid.shape
        coverage[y:y+h, x:x+w] += (mask > 0).astype(np.uint8)
        support[y:y+h, x:x+w] |= valid
    if not np.array_equal(coverage, support.astype(np.uint8)):
        raise ValueError('E2: DP ownership lost coverage or created duplicate owners')
    return selected

def _compose_layers(warped, masks, corners, *, label):

    if label != 'E2':
        return _hard_composite(warped, masks, corners, label=label)
    compensator = cv2.detail_GainCompensator()
    compensator.feed(corners, warped, masks)
    corrected = [compensator.apply(i, corner, image.copy(), mask) for (i, (image, mask, corner)) in enumerate(zip(warped, masks, corners))]
    selected = _dp_seam_masks(corrected, masks, corners)
    return _multiband_blend(corrected, selected, corners, label=label)


def q1(img_paths):

    cv2.setRNGSeed(0)
    images = _read_images(img_paths, 2)
    (work, scales) = _working_images(images)
    sift = cv2.SIFT_create(nfeatures=SIFT_NFEATURES)
    (keypoints, descriptors) = ([], [])
    for image in work:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        (kp, desc) = sift.detectAndCompute(gray, None)
        if desc is None or len(kp) < MIN_INLIERS:
            raise ValueError('Q1: too few features; use overlapping textured images.')
        keypoints.append(kp)
        descriptors.append(_root_descriptors(desc))
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(descriptors[1], descriptors[0], k=2)
    good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < Q1_RATIO * pair[1].distance]
    if len(good) < MIN_INLIERS:
        raise ValueError(f'Q1: only {len(good)} matches passed the ratio test.')
    src = np.float32([keypoints[1][m.queryIdx].pt for m in good])
    dst = np.float32([keypoints[0][m.trainIdx].pt for m in good])
    (h_work, inliers) = cv2.findHomography(src, dst, _homography_method(), Q1_RANSAC_PX, maxIters=5000, confidence=0.995)
    if h_work is None or inliers is None or int(inliers.sum()) < MIN_INLIERS:
        raise ValueError('Q1: reliable homography could not be estimated.')
    h21 = np.linalg.inv(scales[0]) @ h_work @ scales[1]
    if not np.isfinite(h21).all() or np.linalg.matrix_rank(h21) < 3:
        raise ValueError('Q1: invalid homography.')
    corners2 = _image_corners(images[1])
    homogeneous = np.column_stack([corners2, np.ones(4)]) @ h21.T
    denom = homogeneous[:, 2]
    if np.min(np.abs(denom)) < 1e-08 or not (np.all(denom > 0) or np.all(denom < 0)):
        raise ValueError('Q1: homography crosses the projective horizon.')
    projected = homogeneous[:, :2] / denom[:, None]
    all_corners = np.vstack([_image_corners(images[0]), projected])
    low = np.floor(all_corners.min(axis=0))
    high = np.ceil(all_corners.max(axis=0))
    (width, height) = map(int, high - low)
    _check_canvas(width, height)
    translation = np.array([[1, 0, -low[0]], [0, 1, -low[1]], [0, 0, 1]], np.float64)
    (warped, masks) = ([], [])
    for (image, matrix) in zip(images, [translation, translation @ h21]):
        warped.append(cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
        mask = np.full(image.shape[:2], 255, dtype=np.uint8)
        masks.append(cv2.warpPerspective(mask, matrix, (width, height), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0))
    corners = [(0, 0), (0, 0)]
    (warped, masks) = _dis_refine(warped, masks, corners, label='Q1', anchor_first=True)
    (result, _, _) = _compose_layers(warped, masks, corners, label='Q1')
    return result

def _require_connected_graph(pairwise, count, *, label='Q2', confidence=Q2_GRAPH_CONF):

    adjacency = [set() for _ in range(count)]
    for match in pairwise:
        (i, j) = (int(match.src_img_idx), int(match.dst_img_idx))
        if not 0 <= i < j < count:
            continue
        if match.num_inliers >= MIN_INLIERS and match.confidence > confidence:
            adjacency[i].add(j)
            adjacency[j].add(i)
    (visited, pending) = ({0}, [0])
    while pending:
        for neighbor in adjacency[pending.pop()]:
            if neighbor not in visited:
                visited.add(neighbor)
                pending.append(neighbor)
    if len(visited) != count:
        raise ValueError(f'{label}: not all {count} images are connected by reliable matches. No images were dropped. Check overlap and pairwise match logs.')

def _cylindrical_panorama(planar, valid, origin, scale, *, label='Q2'):

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f'{label}: invalid cylindrical projection scale.')
    valid = np.asarray(valid, dtype=np.float32)
    if valid.shape != planar.shape[:2] or not np.any(valid > 0):
        raise ValueError(f'{label}: empty or mismatched planar validity mask.')
    (left, top) = origin
    (h, w) = valid.shape
    angles = np.arctan((left + np.arange(w, dtype=np.float64)) / scale)
    u = scale * angles
    cosines = np.cos(angles)
    support = valid > 0
    occupied = support.any(axis=0)
    upper = (top + support.argmax(axis=0)) * cosines
    lower = (top + h - 1 - support[::-1].argmax(axis=0)) * cosines
    (u0, u1) = (int(np.floor(u[occupied].min())), int(np.ceil(u[occupied].max())))
    (v0, v1) = (int(np.floor(upper[occupied].min())), int(np.ceil(lower[occupied].max())))
    _check_canvas(u1 - u0 + 1, v1 - v0 + 1)
    theta = np.arange(u0, u1 + 1, dtype=np.float64) / scale
    if np.any(np.abs(theta) >= np.pi / 2):
        raise ValueError(f'{label}: cylindrical reprojection exceeds the planar field of view.')
    src_x = (scale * np.tan(theta) - left).astype(np.float32)
    row_v = np.arange(v0, v1 + 1, dtype=np.float32)[:, None]
    map_y = (row_v / np.cos(theta).astype(np.float32) - top).astype(np.float32)
    map_x = np.ascontiguousarray(np.broadcast_to(src_x, map_y.shape))
    coverage = cv2.remap(valid, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    result = cv2.remap(planar, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    result[coverage <= 0] = 0
    return result

def _make_pairwise_matcher(match_conf):

    try:
        return (cv2.detail_BestOf2NearestMatcher(
            False, match_conf, 6, 6, PAIR_CLOSE_CONFIDENCE_LIMIT), False)
    except TypeError:

        return cv2.detail_BestOf2NearestMatcher(False, match_conf, 6, 6), True

def _restore_close_pair_confidence(pairwise, *, label):

    restored = []
    for match in pairwise:
        if match.src_img_idx < 0 or match.dst_img_idx < 0 or match.src_img_idx == match.dst_img_idx:
            continue
        matches = match.getMatches()
        if not matches or not MIN_INLIERS <= match.num_inliers <= len(matches):
            continue
        confidence = match.num_inliers / (8.0 + 0.3 * len(matches))
        matrix = match.H
        if match.confidence == 0 and 3.0 < confidence <= PAIR_CLOSE_CONFIDENCE_LIMIT and (matrix is not None) and (matrix.shape == (3, 3)) and np.isfinite(matrix).all() and (np.linalg.matrix_rank(matrix) == 3):
            match.confidence = confidence
            restored.append([int(match.src_img_idx), int(match.dst_img_idx)])
    if restored:
        pass
    return restored


def _camera_planar_mosaic(img_paths, *, expected, label, work_megapix, match_conf, graph_conf, grid_cols=None):

    cv2.setRNGSeed(0)
    images = _read_images(img_paths, expected)
    (work, scales) = _working_images(images, work_megapix)
    sift = cv2.SIFT_create(nfeatures=SIFT_NFEATURES)
    features = []
    for (index, image) in enumerate(work):
        feature = cv2.detail.computeImageFeatures2(sift, image)
        feature.img_idx = index
        if len(feature.getKeypoints()) < MIN_INLIERS:
            raise ValueError(f'{label}: image {index + 1} has too few features.')
        feature.descriptors = cv2.UMat(_root_descriptors(feature.descriptors.get()))
        if len(feature.getKeypoints()) < MIN_INLIERS:
            raise ValueError(f'{label}: image {index + 1} has too few SIFT features.')
        features.append(feature)
    (matcher, legacy_close_pair_rule) = _make_pairwise_matcher(match_conf)
    pairwise = matcher.apply2(features) if grid_cols is None else matcher.apply2(features, _grid_pair_mask(expected, grid_cols))
    matcher.collectGarbage()
    if legacy_close_pair_rule:
        _restore_close_pair_confidence(pairwise, label=label)
    native_pairwise = pairwise
    pairwise = _refine_pairwise_matches(features, native_pairwise, label=label)
    _require_connected_graph(pairwise, len(images), label=label, confidence=graph_conf)
    estimator = cv2.detail_HomographyBasedEstimator()
    (ok, cameras) = estimator.apply(features, native_pairwise, None)
    if not ok or len(cameras) != len(images):
        raise ValueError(f'{label}: initial camera estimation failed.')
    for camera in cameras:
        camera.R = camera.R.astype(np.float32)
        if not np.isfinite(camera.focal) or camera.focal <= 0:
            raise ValueError(f'{label}: initial focal estimate is invalid.')
    cameras = _ray_bundle_adjust(features, pairwise, cameras, graph_conf, label=label)
    for camera in cameras:
        if not np.isfinite(camera.K()).all() or not np.isfinite(camera.R).all() or camera.focal <= 0:
            raise ValueError(f'{label}: optimized camera parameters are invalid.')
    rotations = cv2.detail.waveCorrect([camera.R.astype(np.float32).copy() for camera in cameras], cv2.detail.WAVE_CORRECT_HORIZ)
    axis = rotations[1][:, 2] if expected == 3 else np.mean([rotation[:, 2] for rotation in rotations], axis=0)
    yaw = np.arctan2(axis[0], axis[2])
    (c, s) = (np.cos(yaw), np.sin(yaw))
    yaw_correction = np.float32([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    rotations = [(yaw_correction @ r).astype(np.float32) for r in rotations]
    intrinsics = [(np.linalg.inv(scale) @ camera.K()).astype(np.float32) for (scale, camera) in zip(scales, cameras)]
    warp_scale = float(np.median([k[0, 0] for k in intrinsics]))
    if not np.isfinite(warp_scale) or warp_scale <= 0:
        raise ValueError(f'{label}: invalid planar warp scale.')
    plane_warper = cv2.PyRotationWarper('plane', warp_scale)
    (corners, sizes) = ([], [])
    for (image, k, rotation) in zip(images, intrinsics, rotations):
        points = np.column_stack([_image_corners(image), np.ones(4)])
        rays = points @ (rotation @ np.linalg.inv(k)).T
        if not np.isfinite(rays).all() or np.any(rays[:, 2] <= 1e-06):
            raise _PlanarProjectionError(f'{label}: input crosses the planar projection horizon. A single planar panorama requires a field of view below 180 degrees.', images, intrinsics, rotations, warp_scale)
        roi = plane_warper.warpRoi((image.shape[1], image.shape[0]), k, rotation)
        _check_canvas(roi[2], roi[3])
        corners.append(roi[:2])
        sizes.append(roi[2:])
    _union_roi(corners, sizes)
    (warped, masks, actual_corners) = ([], [], [])
    for (image, k, rotation) in zip(images, intrinsics, rotations):
        (corner, warped_image) = plane_warper.warp(image, k, rotation, cv2.INTER_LINEAR, cv2.BORDER_REFLECT)
        mask = np.full(image.shape[:2], 255, dtype=np.uint8)
        (mask_corner, warped_mask) = plane_warper.warp(mask, k, rotation, cv2.INTER_NEAREST, cv2.BORDER_CONSTANT)
        if corner != mask_corner or warped_image.shape[:2] != warped_mask.shape:
            raise ValueError(f'{label}: warped image and mask coordinates differ.')
        actual_corners.append(corner)
        warped.append(warped_image)
        masks.append(warped_mask)
    (warped, masks) = _dis_refine(warped, masks, actual_corners, label=label)
    (planar, valid, origin) = _compose_layers(warped, masks, actual_corners, label=label)
    return (planar, valid, origin, warp_scale)

def _q2_planar_mosaic(img_paths):

    return _camera_planar_mosaic(
        img_paths, expected=3, label="Q2", work_megapix=Q2_WORK_MEGAPIX,
        match_conf=Q2_MATCH_CONF, graph_conf=Q2_GRAPH_CONF
    )


def q2(img_paths):

    (planar, valid, origin, warp_scale) = _q2_planar_mosaic(img_paths)
    result = _cylindrical_panorama(planar, valid, origin, warp_scale)
    return result

def _grid_pair_mask(count, columns):

    mask = np.zeros((count, count), dtype=np.uint8)
    for i in range(count):
        for j in range(i + 1, count):
            if max(abs(i // columns - j // columns),
                   abs(i % columns - j % columns)) <= 1:
                mask[i, j] = mask[j, i] = 1
    return mask

def _q3_planar_mosaic(img_paths, *, label='Q3'):

    cv2.setRNGSeed(0)
    images = _read_images(img_paths, 8)
    result = None
    if result is None:
        result = _camera_planar_mosaic(img_paths, expected=8, label=label, work_megapix=Q3_WORK_MEGAPIX, match_conf=Q3_MATCH_CONF, graph_conf=Q3_GRAPH_CONF, grid_cols=4)
    (planar, _, _, _) = result
    return result

def _wide_surface_mosaic(geometry, *, projection, label):

    if projection not in ('cylindrical', 'spherical'):
        raise ValueError(f'Unsupported wide projection: {projection}')
    warper = cv2.PyRotationWarper(projection, geometry.scale)
    (corners, sizes) = ([], [])
    for (image, k, rotation) in zip(geometry.images, geometry.intrinsics, geometry.rotations):
        roi = warper.warpRoi((image.shape[1], image.shape[0]), k, rotation)
        _check_canvas(roi[2], roi[3])
        corners.append(roi[:2])
        sizes.append(roi[2:])
    _union_roi(corners, sizes)
    (warped, masks, actual_corners) = ([], [], [])
    for (image, k, rotation) in zip(geometry.images, geometry.intrinsics, geometry.rotations):
        (corner, result) = warper.warp(image, k, rotation, cv2.INTER_LINEAR, cv2.BORDER_REFLECT)
        (mask_corner, mask) = warper.warp(np.full(image.shape[:2], 255, np.uint8), k, rotation, cv2.INTER_NEAREST, cv2.BORDER_CONSTANT)
        if corner != mask_corner or result.shape[:2] != mask.shape:
            raise ValueError(f'{label}: {projection} image and mask coordinates differ.')
        warped.append(result)
        masks.append(mask)
        actual_corners.append(corner)
    (warped, masks) = _dis_refine(warped, masks, actual_corners, label=label)
    (result, _, _) = _compose_layers(warped, masks, actual_corners, label=label)
    return result

def _wide_cylindrical_mosaic(geometry):

    return _wide_surface_mosaic(geometry, projection="cylindrical", label="Q3")


def q3(img_paths):

    try:
        (planar, valid, origin, scale) = _q3_planar_mosaic(img_paths)
    except _PlanarProjectionError as geometry:
        return _wide_cylindrical_mosaic(geometry)
    return _cylindrical_panorama(planar, valid, origin, scale, label='Q3')

def _spherical_panorama(planar, valid, origin, scale, *, label):

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f'{label}: invalid spherical projection scale.')
    valid = np.asarray(valid, dtype=np.float32)
    if valid.shape != planar.shape[:2] or not np.any(valid > 0):
        raise ValueError(f'{label}: empty or mismatched planar validity mask.')
    (left, top) = origin
    (h, w) = valid.shape
    angles = np.arctan((left + np.arange(w, dtype=np.float64)) / scale)
    u = scale * angles
    cosines = np.cos(angles)
    support = valid > 0
    occupied = support.any(axis=0)
    upper_y = top + support.argmax(axis=0)
    lower_y = top + h - 1 - support[::-1].argmax(axis=0)
    upper_v = scale * np.arctan(upper_y * cosines / scale)
    lower_v = scale * np.arctan(lower_y * cosines / scale)
    (u0, u1) = (int(np.floor(u[occupied].min())), int(np.ceil(u[occupied].max())))
    (v0, v1) = (int(np.floor(upper_v[occupied].min())), int(np.ceil(lower_v[occupied].max())))
    _check_canvas(u1 - u0 + 1, v1 - v0 + 1)
    theta = np.arange(u0, u1 + 1, dtype=np.float64) / scale
    phi = np.arange(v0, v1 + 1, dtype=np.float64) / scale
    if np.any(np.abs(theta) >= np.pi / 2) or np.any(np.abs(phi) >= np.pi / 2):
        raise ValueError(f'{label}: spherical reprojection exceeds the planar field of view.')
    src_x = (scale * np.tan(theta) - left).astype(np.float32)
    map_y = (scale * np.tan(phi[:, None]) / np.cos(theta)[None, :] - top).astype(np.float32)
    map_x = np.ascontiguousarray(np.broadcast_to(src_x, map_y.shape))
    coverage = cv2.remap(valid, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    result = cv2.remap(planar, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    result[coverage <= 0] = 0
    return result

def _spherical_stitch(img_paths, *, label):

    try:
        (planar, valid, origin, scale) = _q3_planar_mosaic(img_paths, label=label)
    except _PlanarProjectionError as geometry:
        return _wide_surface_mosaic(geometry, projection='spherical', label=label)
    return _spherical_panorama(planar, valid, origin, scale, label=label)

def e1(img_paths):

    return _spherical_stitch(img_paths, label="E1")

def e2(img_paths):

    return _spherical_stitch(img_paths, label="E2")
