import time
import numpy as np
import cv2

VIDEO = "OSUshortclip_2alllines.mp4"
OUTPUT = "field_mapping_out.mp4"

MAX_HORIZONTAL_ANGLE = 15      # degrees from horizontal; sidelines ~0-10, goal lines ~20+, halfway line ~80
MAX_MISSING = 15    # frames to keep showing a line after it stops being detected
L_GOALLINE_MIN_ANGLE = 15 # steeper than sidelines
L_GOALLINE_MAX_ANGLE = 45 # flatter than halfway line
R_GOALLINE_MIN_ANGLE = 135
R_GOALLINE_MAX_ANGLE = 165
HALFWAY_MIN_ANGLE = 80
HALFWAY_MAX_ANGLE = 100

cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(OUTPUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

# how close (px) a line must be to the grass edge to count as a sideline. The near side is
# closer to the camera, so the grass strip beyond the line looks wider there.
FAR_TOL = 0.035 * h
NEAR_TOL = 0.10 * h
TOUCH_TOL = 0.02 * h        # how close (20 px) goal line's top must be to the sidelines
GOALLINE_JUMP = 0.08 * w    # for smoothing, measured horizontally
SIDELINE_JUMP = 0.08 * h

MIN_GOALLINE_LENGTH = w // 6

# pitch size in meters (world coordinates). Origin = far-left corner,
# x runs along the sidelines (0 -> L), y runs toward the camera (0 -> W)
YARD = 0.9144
L = 115 * YARD   # length, goal line to goal line (105.16 m)
W = 75 * YARD    # width, sideline to sideline (68.58 m)

# standard markings (NCAA / FIFA), used to check the homography; these are NOT used to build it
BOX_DEPTH = 18 * YARD        # penalty area depth from goal line (16.46 m)
BOX_WIDTH = 44 * YARD        # penalty area width (40.23 m)
SIX_DEPTH = 6 * YARD         # goal area depth (5.49 m)
SIX_WIDTH = 20 * YARD        # goal area width (18.29 m)
CIRCLE_RADIUS = 10 * YARD    # center circle (9.14 m)
GRID_STEP = 5                # meters between grid lines

goal_line_drawn = 0
sideline_drawn = 0

# Returns solid white silhouette of pitch
def filter_grass(hsv):
    mask = cv2.inRange(hsv, (25, 40, 40), (90, 255, 255))  # filter by green (this grass is hue ~33)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))  # gaps smaller than 25px get filled
    # number of labels, image same size as mask where each pixel holds its blob number, one row per blob/pixel count
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return mask
    # keep biggest blob in stats, aka field
    biggest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    field = np.where(labels == biggest, 255, 0).astype(np.uint8)
    # trace outer outline of blob, compress straight runs of the outline to their endpoints
    contours, _ = cv2.findContours(field, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(field)
    # paints inside of outline solid onto blank image of all contours
    cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    return filled

# Returns black image with painted lines in white + noise
def white_on_grass(frame, hsv, field):
    # convert to brightness only
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # make 9 x 9 kernel
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    # compute image - open(image) to erase bright things narrower than kernel, so get the plain grass
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    # pixels at least 15 brighter than their surroundings become 255, everything else 0, to be compared to field
    bright = cv2.threshold(tophat, 15, 255, cv2.THRESH_BINARY)[1]
    low_sat = cv2.inRange(hsv, (0, 0, 0), (180, 90, 255))  # keep white/grey
    # keep a pixel only where both masks are 255
    lines = cv2.bitwise_and(bright, low_sat)
    return cv2.bitwise_and(lines, lines, mask=field)

# Return detected line segments in the video
def detect_segments(frame):
    # convert BGR to HSV to mask colors
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    field = filter_grass(hsv)
    white = white_on_grass(frame, hsv, field)
    # hough transform has every white pixel vote for all the lines that could pass thru it
    # return segments with endpoints
    # color, rho (distance resolution in pixel), theta (angle resolution), threshold (min votes), discard short segs, fill gaps up to 60 px
    segs = cv2.HoughLinesP(white, 1, np.pi / 180, threshold=50,
                           minLineLength=w // 12, maxLineGap=60)
    return field, segs

# Returns far and near sidelines
def find_sidelines(field, segs):
    if segs is None:
        return None, None

    # Begin filtering segments:
    # grass top/bottom across the middle of the frame (median is robust to a player standing on the edge)
    center_cols = field[:, int(w * 0.4):int(w * 0.6)] > 0 # take middle 20% of columns as true/false array
    has_grass = center_cols.any(axis=0)
    if not has_grass.any():
        return None, None
    center_top = np.median(center_cols.argmax(axis=0)[has_grass])
    center_bot = np.median((h - 1 - center_cols[::-1].argmax(axis=0))[has_grass])

    far_cands, near_cands = [], []
    for x1, y1, x2, y2 in segs.reshape(-1, 4):  # resize for OpenCV
        # keep near-horizontal segments only (drops halfway line / goal lines)
        angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if MAX_HORIZONTAL_ANGLE < angle < 180 - MAX_HORIZONTAL_ANGLE:
            continue
        # line equation y = mx + b, 1e-6 to avoid dividing by 0
        m = (y2 - y1) / (x2 - x1 + 1e-6)
        b = y1 - m * x1
        length = np.hypot(x2 - x1, y2 - y1)

        # a sideline sits right at the edge of the grass; interior lines (penalty box) don't
        x_mid = min(max((x1 + x2) // 2, 0), w - 1) # get midpoint of segment
        y_mid = m * x_mid + b
        grass_rows = np.where(field[:, x_mid] > 0)[0]
        if len(grass_rows) == 0:
            continue
        # ...and extended to the frame center it must still be at the edge. This rejects
        # penalty-box lines near the goal and lines on neighbouring fields.
        y_center = m * (w / 2) + b
        if abs(y_mid - grass_rows.min()) < FAR_TOL and abs(y_center - center_top) < FAR_TOL:
            far_cands.append((length, m, b))
        elif abs(y_mid - grass_rows.max()) < NEAR_TOL and abs(y_center - center_bot) < NEAR_TOL:
            near_cands.append((length, m, b))

    # longest segment wins
    far = max(far_cands)[1:] if far_cands else None
    near = max(near_cands)[1:] if near_cands else None
    return far, near

def find_vertlines(far_line, segs):
    # take segments, filter by vertical lines, create line equation x = my + b, see if line touches both sidelines, return that, handle if one goaline too
    # handle halfway line, too.
    if segs is None or far_line is None:
        return None, None, None

    right_cands, left_cands, half_cands = [], [], []
    for x1, y1, x2, y2 in segs.reshape(-1, 4):  # resize for OpenCV
        angle =  abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        is_goal = is_goaline(angle)
        is_half = is_halfline(angle)
        if not (is_goal or is_half):
            continue
        # x = my + b for vertical lines
        m = (x2 - x1) / (y2 - y1 + 1e-6)
        b = x1 -  m * y1

        # minimum segment length
        if np.hypot(x2 - x1, y2 - y1) < MIN_GOALLINE_LENGTH:
            continue

        # get the upper endpoint of the line
        x_top, y_top = (x1, y1) if y1 < y2 else (x2, y2)

        mf, bf = far_line
        y_sideline = mf * x_top + bf
        touches_sideline = y_top - y_sideline < TOUCH_TOL   # reaches OR crosses the sideline
        # if our endpoint touches the far sideline
        if not touches_sideline:
            continue

        if is_goal:
            # right or left goal line?
            if m > 0:
                right_cands.append((x_top, m, b)) 
            elif m < 0:
                left_cands.append((x_top, m, b))

        elif is_half:
            half_cands.append((np.hypot(x2 - x1, y2 - y1), m, b)) # store length

    right = max(right_cands)[1:] if right_cands else None
    left = min(left_cands)[1:] if left_cands else None
    half = max(half_cands)[1:] if half_cands else None
    return right, left, half

def is_goaline(angle):
    if L_GOALLINE_MIN_ANGLE <= angle <= L_GOALLINE_MAX_ANGLE:
        return True 

    elif R_GOALLINE_MIN_ANGLE <= angle <= R_GOALLINE_MAX_ANGLE:
        return True

    return False

def is_halfline(angle):
    if HALFWAY_MIN_ANGLE <= angle <= HALFWAY_MAX_ANGLE:
        return True
    
    return False

# Where line crosses the middle column, single number that summarizes the line's position
def y_at_center(line):
    m, b = line
    return m * (w / 2) + b

# goal line counterpart to y_at_center
def x_at_middle_row(line):        
    m, b = line
    return m * (h / 2) + b

# Return if there is a new or changed detection of line when comparing to past line
def smooth(prev, new, max_jump, pos_fn, alpha=0.3):
    if new is None:
        return prev
    if prev is None:
        return new
    if abs(pos_fn(new) - pos_fn(prev)) > max_jump:
        return prev  # sudden jump = probably a wrong line this frame; ignore it
    return tuple(alpha * n + (1 - alpha) * p for p, n in zip(prev, new))

# Draws the line on the output video
def draw_sideline(frame, line, color):
    if line is None:
        return
    m, b = line
    cv2.line(frame, (0, int(b)), (w, int(m * w + b)), color, 3)  # extend across the frame
    global sideline_drawn
    sideline_drawn += 1

# Where a sideline (y = ms*x + bs) meets a vertical line (x = mv*y + bv). Returns (x, y) in pixels,
# which may be off-screen, or None if either line is missing or they're parallel.
def intersect(side, vert):
    if side is None or vert is None:
        return None
    ms, bs = side
    mv, bv = vert
    # substitute x into the sideline equation: y = ms*(mv*y + bv) + bs  ->  solve for y
    denom = 1 - ms * mv
    if abs(denom) < 1e-6:  # 0 would mean the two lines are parallel (never meet)
        return None
    y = (ms * bv + bs) / denom
    x = mv * y + bv
    return (x, y)

def draw_vertline(frame, line, far_line, color):
    if line is None:
        return
    mv, bv = line  # vertical line: x = mv*y + bv

    # start where it meets the far sideline (corner flag for goal lines); top of frame if unknown
    start = intersect(far_line, line)
    if start is None:
        start = (bv, 0)

    # end at the bottom of the frame; cv2.line clips anything off-screen
    end = (mv * h + bv, h)

    cv2.line(frame, (int(start[0]), int(start[1])), (int(end[0]), int(end[1])), color, 3)
    global goal_line_drawn
    goal_line_drawn += 1

# Pairs every sideline/vertical-line intersection visible this frame with its world position (meters).
# Returns (img_pts, world_pts) as float32 arrays of shape (N, 2), same order; N can be 0-6.
def collect_points(far_line, near_line, left_line, half_line, right_line):
    pairs = [
        (far_line,  left_line,  (0,     0)),   # far-left corner
        (near_line, left_line,  (0,     W)),   # near-left corner
        (far_line,  half_line,  (L / 2, 0)),   # far end of halfway line
        (near_line, half_line,  (L / 2, W)),   # near end of halfway line
        (far_line,  right_line, (L,     0)),   # far-right corner
        (near_line, right_line, (L,     W)),   # near-right corner
    ]
    img_pts, world_pts = [], []
    for side, vert, world in pairs: # keep only pairs visible in frame
        p = intersect(side, vert)
        if p is not None:
            img_pts.append(p) # screen position
            world_pts.append(world) # matching field position
    return np.float32(img_pts).reshape(-1, 2), np.float32(world_pts).reshape(-1, 2)

# World (meters) -> image (pixels) homography, or None if there aren't enough points.
def compute_homography(img_pts, world_pts):
    if len(img_pts) < 4:
        return None
    H, _ = cv2.findHomography(world_pts, img_pts)  # "from" world, "to" image, solve for H (3x3 matrix)
    return H

# Projects world points (meters) into the image with H. pts: list of (x, y). Returns (N, 2) pixels.
def world_to_image(H, pts):
    return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), H).reshape(-1, 2)

# Draws a polyline given in world meters. A homography maps straight lines to straight lines,
# so straight edges only need their endpoints projected; curves need sampled points.
def draw_world_polyline(frame, H, pts, color, thickness=1, closed=False):
    img = world_to_image(H, pts).round().astype(np.int32)
    cv2.polylines(frame, [img], closed, color, thickness)

def draw_grid(frame, H, color=(200, 200, 200)):
    for x in np.arange(0, L + 0.01, GRID_STEP):
        draw_world_polyline(frame, H, [(x, 0), (x, W)], color)
    for y in np.arange(0, W + 0.01, GRID_STEP):
        draw_world_polyline(frame, H, [(0, y), (L, y)], color)

# Penalty areas, goal areas and center circle projected from their known sizes.
# If these land on the painted markings, the homography is right.
def draw_markings(frame, H, color=(0, 255, 0)):
    for goal_x, d in ((0, 1), (L, -1)):  # d points from each goal line into the field
        for depth, width in ((BOX_DEPTH, BOX_WIDTH), (SIX_DEPTH, SIX_WIDTH)):
            top, bot = (W - width) / 2, (W + width) / 2
            draw_world_polyline(frame, H, [(goal_x, top), (goal_x + d * depth, top),
                                           (goal_x + d * depth, bot), (goal_x, bot)], color, 2)
    angles = np.linspace(0, 2 * np.pi, 72)
    circle = [(L / 2 + CIRCLE_RADIUS * np.cos(a), W / 2 + CIRCLE_RADIUS * np.sin(a)) for a in angles]
    draw_world_polyline(frame, H, circle, color, 2, closed=True)

# Camera motion between two frames as an image -> image homography M (prev pixels -> current pixels),
# or None if tracking fails. Moving players and crowd are rejected as outliers by RANSAC.
def track_camera(prev_gray, gray):
    if prev_gray is None:
        return None
    # whole frame minus the black stabilization borders: the camera only rotates/zooms from a fixed
    # spot, so one homography fits everything static (stands, ad boards, buildings have strong corners)
    valid = cv2.erode((prev_gray > 15).astype(np.uint8) * 255, np.ones((15, 15), np.uint8))
    pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=500, qualityLevel=0.01,
                                  minDistance=10, mask=valid)
    if pts is None or len(pts) < 20:
        return None
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None)  # where each corner moved
    good = status.reshape(-1) == 1
    if good.sum() < 20:
        return None
    M, inliers = cv2.findHomography(pts[good], nxt[good], cv2.RANSAC, 3.0)
    if M is None or inliers.sum() < 20:
        return None
    return M

# Tracking drifts over long gaps. When the halfway line is detected, shift the tracked H so its
# halfway line lands on the detected one: each halfway end, plus a point 20 m away on the same
# sideline, moves by that end's error. Tracking keeps the scale; the detection fixes the position.
def anchor_to_halfway(H, far_half, near_half):
    if far_half is None or near_half is None:
        return H
    world, img = [], []
    for side_y, detected in ((0, far_half), (W, near_half)):
        tracked = world_to_image(H, [(L / 2, side_y)])[0]
        error = np.float32(detected) - tracked
        for x in (L / 2, L / 2 + 20):
            world.append((x, side_y))
            img.append(world_to_image(H, [(x, side_y)])[0] + error)
    return cv2.findHomography(np.float32(world), np.float32(img))[0]

# MAIN LOOP
far_line = near_line = right_line = left_line = half_line= None
far_missing = near_missing = right_missing = left_missing = half_missing = 0
H = None
H_frames = 0       # frames with a freshly computed (line-based) homography
H_tracked = 0      # frames where H was carried forward by camera tracking
prev_gray = None
start_time = time.perf_counter()
i = 0
while i < 1000:
    ok, frame = cap.read()
    if not ok:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # before any drawing, for camera tracking so its not a feature
    field, segs = detect_segments(frame)
    far, near = find_sidelines(field, segs)

    # count frames without a detection; drop the line if it's been gone too long
    far_missing = 0 if far is not None else far_missing + 1
    near_missing = 0 if near is not None else near_missing + 1
    far_line = None if far_missing > MAX_MISSING else smooth(far_line, far, SIDELINE_JUMP, y_at_center)
    near_line = None if near_missing > MAX_MISSING else smooth(near_line, near, SIDELINE_JUMP, y_at_center)

    right, left, half = find_vertlines(far_line, segs)

    right_missing = 0 if right is not None else right_missing + 1
    left_missing = 0 if left is not None else left_missing + 1
    half_missing = 0 if half is not None else half_missing + 1
    right_line = None if right_missing > MAX_MISSING else smooth(right_line, right, GOALLINE_JUMP, x_at_middle_row)
    left_line = None if left_missing > MAX_MISSING else smooth(left_line, left, GOALLINE_JUMP, x_at_middle_row)
    half_line = None if half_missing > MAX_MISSING else smooth(half_line, half, GOALLINE_JUMP, x_at_middle_row)

    draw_sideline(frame, far_line, (0, 0, 255))   # red = far sideline
    draw_sideline(frame, near_line, (255, 0, 0))  # blue = near sideline
    draw_vertline(frame, right_line, far_line, (0, 255, 255))  # yellow = left
    draw_vertline(frame, left_line, far_line, (255, 0, 255))    # pink = left
    draw_vertline(frame, half_line, far_line, (255, 255, 255))  # white = halfway

    # image <-> world point pairs for the homography; green dots to check them by eye
    img_pts, world_pts = collect_points(far_line, near_line, left_line, half_line, right_line)
    for x, y in img_pts:
        cv2.circle(frame, (int(x), int(y)), 10, (0, 255, 0), -1)  # off-screen ones are clipped

    # homography: recompute from the lines when there are 4+ points. Otherwise carry the last one
    # forward with the camera motion: world -> prev image (H), then prev image -> this image (M).
    new_H = compute_homography(img_pts, world_pts)
    status = "none"  # no homography yet
    if new_H is not None:
        H = new_H
        H_frames += 1
        status = "computed"
    elif H is not None:
        status = "held"  # tracking failed this frame; reusing the last H as-is
        M = track_camera(prev_gray, gray)
        if M is not None:
            H = M @ H # chain motion onto previous H. Prev H maps world -> last frame and M maps last frame
            H = anchor_to_halfway(H, intersect(far_line, half_line), intersect(near_line, half_line))
            H_tracked += 1
            status = "propagated"
    prev_gray = gray

    if H is not None:
        draw_grid(frame, H)
        draw_markings(frame, H)

    # frame number + homography status in the top-left corner, for verification
    label = f"Frame {i}  H: {status}"
    cv2.rectangle(frame, (10, 10), (520, 60), (0, 0, 0), -1)  # black box so the text is readable
    cv2.putText(frame, label, (20, 47), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)

    out.write(frame)
    i += 1

cap.release()
out.release()
print(f"Processing time: {time.perf_counter() - start_time:.4f} s")
print(f"Frames that vertical line was drawn: {goal_line_drawn}")
print(f"Frames that side line was drawn: {sideline_drawn}")
print(f"Frames with a fresh homography: {H_frames} of {i}, carried by camera tracking: {H_tracked}")
