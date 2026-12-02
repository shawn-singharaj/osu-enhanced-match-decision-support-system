# version: 5
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple
import math
import cv2
import numpy as np
import torch
from ultralytics import YOLO

# 0 = index of the gpu yolo runs on, "cpu" if torch can't find cuda
# wouldn't reccomend if you have to use "cpu" (laptop) since it's significantly slower
DEVICE = 0 if torch.cuda.is_available() else "cpu"

TEST_CANDS = True       # draw every candidate (gray) in debug video
TEST_DIR = Path("test_videos")
TEST_VIDEO = "test_2.mp4"

# pretrained seemed not so good for s model with 400 train / 200 val frames
# will train l model instead and with more frames
MODEL = "AI_training/runs/detect/runs/ball_s/weights/best.pt"
BALL_CLASS = 0
#MODEL = "yolo26l.pt"
#BALL_CLASS = 32         # predefined class id for sports ball in YOLO (COCO)
CONF = 0.1             # kept low on purpose, tracker rejects false candidates, not the detector
IMGSZ_CAP = 1920        # upper limit on imgsz, raise for 4K if speed allows
STRIDE = 32             # imgsz has to be a multiple of this

# ---- how the real ball moves ----
# speeds are in frame widths per second so they work for any resolution
MAX_SPEED_W = 0.8       # fastest ball possible, anything farther between 2 detections is impossible
FEASIBLE_SLACK_PX = 12  # extra distance allowed for detector noise
MOVE_REF_W = 0.04       # speed where the movement reward is full
JITTER_PX = 3           # step smaller than this is jitter, not movement
SMOOTH_REF_W = 0.25     # velocity change where the smoothness penalty is full

# ---- stationary candidates (spare balls, penalty spot, etc) ----
STATIC_RADIUS = 12      # px: staying within this of a spot's first position = not moving
STATIC_GRACE_SEC = 3.0  # how long it can be still before any penalty starts
STATIC_RAMP_SEC = 3.0   # time it takes for the penalty to grow to its max
SPOT_FORGET_SEC = 2.0   # spot not seen for this long gets forgotten (age resets)
EDGE_MARGIN = 40        # px from frame border that counts as edge
EDGE_GRACE_SEC = 1.0    # shorter grace if its still and at the edge

# ---- scoring weights (tracker picks the chain of candidates with the highest total) ----
# candidate value: (W_CONF * confidence − NODE_COST) ^ CONF_POWER
W_CONF = 1.0            # reward per unit of confidence
NODE_COST = 0.08        # every accepted candidate costs this, so weak unsupported ones lose
CONF_POWER = 1.0        # above 1 favors few sure detections over many weak ones
# links between candidates 
W_MOVE = 0.8            # up to +0.8 reward for moving (MOVE_REF_W), biggest sign of the real ball
W_SMOOTH = 0.5          # up to -0.5 penalty for a sudden velocity change (SMOOTH_REF_W)
W_GAP = 1.0             # up to -1 penalty per second with no accepted candidate
W_SIZE = 0.4            # up to -0.4 penalty when box size changes between linked candidates (ball to small nonball object)
JUMP_PENALTY = 0.5      # cost of starting over after ball was lost longer than MAX_LOST_SEC
# stationary candidates
W_STATIC = 1.0          # up to -1 penalty at full ramp, long still candidate ends up worth less than nothing (spare balls)
W_CLUSTER = 0.5         # up to -0.5 penalty for a still candidate with other still candidates close by (-0.25 per other still candidate)
CLUSTER_RADIUS_W = 0.06 # close by = within this fraction of frame width
CLUSTER_AGE_SEC = 1.0   # only candidates still for about this long count in a cluster
# tiny boxes
W_TINY = 0.3            # up to -0.3 penalty for a box much smaller than the ball should be at that spot (30% of expected size)
TINY_RATIO = 0.6        # smaller than this fraction of expected size = tiny
SIZE_WINDOW_SEC = 12.0  # window for the local ball size (to prevent camera zooms changing mean/median of ball size throughout entire footage)
SIZE_REF_CONF = 0.5     # candidates at least this confident decide expected size

REF_FPS = 30            # fps the per frame weights above were made for
MAX_FILL_SEC = 0.5      # longest gap to interpolate (s)
MAX_LOST_SEC = 1.5      # longest gap a chain can bridge, longer = ball is lost, start over


@dataclass
class BallRecord:
    frame: int
    t: float          # seconds, includes chunk start time
    x: float          # NaN when missing
    y: float
    conf: float
    status: str       # "detected" | "interpolated" | "missing"

class Candidate(NamedTuple):
    x: float
    y: float
    conf: float
    size: float = 0.0       # box size sqrt(w*h) in px, 0 = unknown

FrameCandidates = list[Candidate]          # all candidates in 1 frame
VideoCandidates = list[FrameCandidates]    # 1 entry per frame
Track = list[Candidate | None]             # picked candidate per frame, None if nothing picked
BallRecords = list[BallRecord]             # 1 record per frame, interpolated ones included


# Function: video_info
# Description: gets fps, width and height of a video.
# Parameters:
#   video_path: path to the video
# Return: (fps, width, height)
def video_info(video_path: Path | str) -> tuple[float, int, int]:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, w, h

# Function: pick_imgsz
# Description: picks imgsz for yolo: long side of the frame rounded up to a multiple of STRIDE, capped at IMGSZ_CAP.
# Parameters:
#   w: frame width
#   h: frame height
# Return: imgsz (int)
def pick_imgsz(w: int, h: int) -> int:
    imgsz = math.ceil(max(w, h) / STRIDE) * STRIDE
    imgsz = min(imgsz, IMGSZ_CAP)
    return imgsz

# Function: detect_candidates
# Description: runs yolo over the whole video and keeps every ball candidate in every frame.
#   the tracker decides later which one is the real ball.
# Parameters:
#   model: loaded YOLO model
#   video_path: path to the video
#   imgsz: inference size
#   verbose: print yolo progress to the terminal
# Return: list (frames) of lists of Candidate(x, y, conf, size)
# Side-Effects: prints yolo progress when verbose is true
def detect_candidates(model: YOLO, video_path: Path | str, imgsz: int, verbose: bool = False) -> VideoCandidates:
    cands: VideoCandidates = []
    for r in model.predict(
            source = str(video_path),
            classes = [BALL_CLASS],
            conf = CONF,
            imgsz = imgsz,
            stream = True,                # 1 result per frame, in order
            verbose = verbose,
            save=False,
            device=DEVICE):
        xywh = r.boxes.xywh.cpu().numpy()   # [center_x, center_y, width, height]
        conf = r.boxes.conf.cpu().numpy()

        frame_cands: FrameCandidates = []   # 1 list per frame, even when nothing was detected
        for b, c in zip(xywh, conf):
            frame_cands.append(Candidate(
                x = float(b[0]),
                y = float(b[1]),
                conf = float(c),
                size = float(np.sqrt(b[2] * b[3]))))
        cands.append(frame_cands)
    return cands

# Function: camera_motion
# Description: finds how the camera pans and zooms between frames.
#   the camera follows the play, so a ball lying still on the grass moves across the picture.
#   measured relative to the pitch it does not move, which is how the tracker tells a spare ball from the real one.
#   (1) find features in each frame, (2) track them to the next frame, (3) RANSAC keeps the background and ignores players
#   if the estimate fails for a frame it assumes the camera did not move.
# Parameters:
#   video_path: path to the video
#   scale: frames are shrunk by this before tracking (faster to wrok with)
# Return: (frames, 3, 3) array, matrix per frame that maps its pixels to first frame pixels
def camera_motion(video_path: Path | str, scale: float = 0.5) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    mats = [np.eye(3)]      # matrix for frame 0 = identity matrix
    prev = None             # previous frame in grayscale

    # maps frame t onto frame t-1. Errors might accumulate
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if prev is not None:
            step = np.eye(3)  # assume no shift
            pts = cv2.goodFeaturesToTrack(prev, 400, 0.01, 8)  # find reference points of prev
            if pts is not None and len(pts) >= 12:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None) # find points in t-1 but now in t
                good = st.ravel() == 1      # keep only found points 
                if good.sum() >= 12:
                    # find the shift from t-1 to t; RANSAC to ignore moving objects (players. ball, etc)
                    m, _ = cv2.estimateAffinePartial2D(nxt[good], pts[good], method = cv2.RANSAC, ransacReprojThreshold = 2.0)
                    if m is not None:
                        step[:2, :] = m                   # puts the 2x3 shift result into the top two rows of the 3x3 identity
                        step[:2, 2] /= scale              # back to full size pixels
            mats.append(mats[-1] @ step)                  # add matrix for frame t with shift applied on t-1 frame's matrix
        prev = gray
    cap.release()
    return np.array(mats)

# Function: frame_times
# Description: gets the time of every frame (in s, from the first frame) from the video itself.
#   if the video has no usable timestamps (not strictly increasing) it falls back to frame number / fps.
# Parameters:
#   video_path: path to the video
# Return: array with 1 time per frame
def frame_times(video_path: Path | str) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    ms = []
    while cap.grab():                                   # grab only, no need to decode the picture
        ms.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    cap.release()
    t = (np.array(ms) - ms[0]) / 1000 if ms else np.zeros(0)
    if len(t) > 1 and not np.all(np.diff(t) > 0):
        t = np.arange(len(t)) / fps if fps > 0 else t
    return t

# Function: to_world
# Description: moves candidate positions into first frame coordinates so camera motion is removed.
#   without a camera it just returns the image positions.
# Parameters:
#   cands: candidates of every frame
#   cam: camera_motion() result or None
# Return: array (N, 2), 1 row per candidate in frame order
def to_world(cands: VideoCandidates, cam: np.ndarray | None) -> np.ndarray:
    xy = np.array([[c.x, c.y] for fc in cands for c in fc], dtype=float).reshape(-1, 2) # reshape in case no candidates to force 2 columns
    if cam is None or len(xy) == 0:
        return xy
    fr = np.array([t for t, fc in enumerate(cands) for _ in fc])                  # which frame does each candidate belong to
    hom = np.concatenate([xy, np.ones((len(xy), 1))], axis = 1)                   # turn xy from 2X1 to 3X1 matrix
    matrices = cam[np.minimum(fr, len(cam) - 1)]                                  # for every candidate choose camera shift matrix
    return np.einsum("nij,nj->ni", matrices, hom)[:, :2]                          # apply matrices onto each candidate (multiplication) remove last column

# Function: stationary_age
# Description: for every candidate: how many seconds its spot has been occupied.
#   a spot is a position, candidates within STATIC_RADIUS of it belong to it.
#   spot not seen for SPOT_FORGET_SEC is forgotten, so detector flicker does not reset the age.
#   only depends on the candidates (not on the chain), so a spare ball sitting for minutes has a big age every time it shows up.
# Parameters:
#   cands: candidates of every frame
#   fps: frames per second
#   cam: camera_motion() result or None
# Return: array of seconds, 1 per candidate in frame order
def stationary_age(cands: VideoCandidates, fps: float, cam: np.ndarray | None = None) -> np.ndarray:
    forget = round(SPOT_FORGET_SEC * fps)
    world = to_world(cands, cam)                 # spare ball stays still in the world even when camera pans
    spots: list[list] = []                       # [x, y, first frame, last frame]
    ages = []
    k = 0                                        # candidate index for world
    for t, fc in enumerate(cands):
        spots = [s for s in spots if t - s[3] <= forget]    # forget not seen in a while spots 
        for c in fc:
            wx, wy = world[k]
            k += 1
            spot = next((s for s in spots if math.hypot(wx - s[0], wy - s[1]) <= STATIC_RADIUS), None)
            if spot is None:
                spot = [wx, wy, t, t]
                spots.append(spot)
            spot[3] = t
            ages.append((t - spot[2]) / fps)
    return np.array(ages)


# Function: expected_size
# Description: how big the ball box should be at each candidate's spot in the frame.
#   ball looks bigger lower in the picture (closer to camera): log(size) = level + slope * y/h
#   slope is fitted once per video from confident candidates, level is the local median of those within SIZE_WINDOW_SEC (camera zooms).
#   NaN where there is not enough data, so nothing gets penalized there.
# Parameters:
#   cands: candidates of every frame
#   fps: frames per second
#   h: frame height
# Return: array of expected sizes, 1 per candidate in frame order
def expected_size(cands: VideoCandidates, fps: float, h: int) -> np.ndarray:
    fr = np.array([t for t, fc in enumerate(cands) for _ in fc])
    if len(fr) == 0:
        return np.zeros(0)
    y = np.array([c.y for fc in cands for c in fc]) / h
    sz = np.array([c.size for fc in cands for c in fc])
    cf = np.array([c.conf for fc in cands for c in fc])
    ref = (cf >= SIZE_REF_CONF) & (sz > 0)
    if ref.sum() < 30:           # do not calculate expected size with not enough good reference candidates
        return np.full(len(fr), np.nan)
    slope = max(np.polyfit(y[ref], np.log(sz[ref]), 1)[0], 0.0)      # never bigger when farther away
    resid = np.log(sz[ref]) - slope * y[ref]                         # normalize sizes of confident candidates at the top of the world
    fref = fr[ref]
    half = round(SIZE_WINDOW_SEC * fps)
    out = np.full(len(fr), np.nan)
    for t in np.unique(fr):
        lo, hi = np.searchsorted(fref, [t - half, t + half + 1])
        if hi - lo >= 5:               # there are at least 5 confident candidates in the window
            # use median normalied confident size and slope to calculate expected sizes for candidates in this frame
            out[fr == t] = np.exp(np.median(resid[lo:hi]) + slope * y[fr == t])  
    return out

# Function: link_detections
# Description: picks the best chain of candidates through the whole video (dynamic programming).
#   every candidate is a node, a chain links nodes in time order and the chain with the highest total score wins.
#   node: confidence minus NODE_COST, minus penalties (long still, still cluster, tiny box).
#   link: reward for moving, penalties for sudden velocity change, size change and skipped frames.
#   links that need more than MAX_SPEED_W are impossible.
#   whole chain is scored at once so 1 wrong early pick can't take over the track. offline only, it uses future frames.
# Parameters:
#   cands: candidates of every frame
#   fps: frames per second
#   w: frame width
#   h: frame height
#   cam: camera_motion() result or None (motion is measured in world coordinates)
# Return: Track, picked candidate per frame (None where the ball is not found)
def link_detections(cands: VideoCandidates, fps: float, w: int, h: int, cam: np.ndarray | None = None) -> Track:
    n_frames = len(cands)
    track: Track = [None] * n_frames

    flat = [(t, c) for t, fc in enumerate(cands) for c in fc]
    if not flat:
        return track
    fr = np.array([t for t, _ in flat])
    P = np.array([[c.x, c.y] for _, c in flat], dtype=float)         # image coordinates
    PW = to_world(cands, cam)                                        # world coordinates, motion is measured here
    C = np.array([c.conf for _, c in flat], dtype=float)
    S = np.array([c.size for _, c in flat], dtype=float)
    N = len(flat)
    starts = np.searchsorted(fr, np.arange(n_frames + 1))   # nodes of frame t are starts[t]..starts[t+1]

    G = max(1, round(MAX_LOST_SEC * fps))   # longest gap a link can bridge (frames)
    max_speed = MAX_SPEED_W * w             # px/s
    move_ref = MOVE_REF_W * w
    smooth_ref = SMOOTH_REF_W * w
    noise_v = 2 * JITTER_PX * fps           # px/s
    fs = REF_FPS / fps                      # per frame terms are scaled so fps doesn't change the result

    # (1) node values
    near_edge = (P[:, 0] < EDGE_MARGIN) | (P[:, 1] < EDGE_MARGIN) | (P[:, 0] > w - EDGE_MARGIN) | (P[:, 1] > h - EDGE_MARGIN)
    grace = np.where(near_edge, EDGE_GRACE_SEC, STATIC_GRACE_SEC)
    age = stationary_age(cands, fps, cam)
    ramp = np.clip((age - grace) / STATIC_RAMP_SEC, 0.0, 1.0)
    still = np.clip(age / CLUSTER_AGE_SEC, 0.0, 1.0)
    # still candidates close to other still ones are probably spare balls, moving ball is never penalized
    crowd = np.zeros(N)
    for t in range(n_frames):
        a, b = starts[t], starts[t + 1]
        if b - a < 2:
            continue
        dd = np.hypot(P[a:b, None, 0] - P[None, a:b, 0], P[a:b, None, 1] - P[None, a:b, 1])
        near = (dd < CLUSTER_RADIUS_W * w) & ~np.eye(b - a, dtype=bool)
        crowd[a:b] = np.minimum((near * still[a:b][None, :]).sum(axis=1), 2) / 2
    ratio = S / expected_size(cands, fps, h)
    tiny = np.where(np.isnan(ratio) | (S <= 0), 0.0, np.clip(np.log(TINY_RATIO / np.maximum(ratio, 1e-6)) / math.log(2), 0.0, 1.0))
    node_value = fs * (W_CONF * C ** CONF_POWER - NODE_COST - W_STATIC * ramp - W_CLUSTER * crowd * still - W_TINY * tiny)

    # (2) best chain ending at each node
    total = np.zeros(N)                 # its score
    prev = np.full(N, -1)               # node before it (-1 = chain starts here)
    vel = np.zeros((N, 2))              # px/s on the link into it
    has_vel = np.zeros(N, dtype=bool)

    pref_ptr = 0                        # nodes before this are old enough to restart from
    pref_best, pref_node = -np.inf, -1  # best chain among those

    for t in range(n_frames):
        a, b = starts[t], starts[t + 1]
        if a == b:
            continue
        lo = starts[max(t - G, 0)]
        while pref_ptr < lo:
            if total[pref_ptr] > pref_best:
                pref_best, pref_node = total[pref_ptr], pref_ptr
            pref_ptr += 1

        K = b - a
        node_val = node_value[a:b]
        best_val = node_val.copy()                                   # (a) start a new chain
        best_prev = np.full(K, -1)
        best_vel = np.zeros((K, 2))
        best_hasvel = np.zeros(K, dtype=bool)

        if pref_node >= 0:                                           # (b) restart after a long loss
            jump_val = pref_best - JUMP_PENALTY + node_val
            better = jump_val > best_val
            best_val = np.where(better, jump_val, best_val)
            best_prev = np.where(better, pref_node, best_prev)

        if lo < a:                                                   # (c) extend a chain
            m = np.arange(lo, a)
            d = (t - fr[m])[None, :]                                 # frames apart
            dt = d / fps
            disp = PW[a:b][:, None, :] - PW[m][None, :, :]
            dist = np.hypot(disp[..., 0], disp[..., 1])
            feasible = dist <= max_speed * dt + FEASIBLE_SLACK_PX
            v_ab = disp / dt[..., None]                              # px/s

            speed = np.minimum(np.maximum(dist - JITTER_PX, 0.0) / dt / move_ref, 1.0)   # 0 to 1
            dv = np.hypot(*(v_ab - vel[m][None, :, :]).transpose(2, 0, 1))
            move = fs * W_MOVE * speed
            # jitter noise grows with fps so ignore velocity changes below noise_v, and jitter inside STATIC_RADIUS is not a direction change
            smooth = fs * W_SMOOTH * np.minimum(np.maximum(dv - noise_v, 0.0) / smooth_ref, 1.0) * has_vel[m][None, :] * (dist > STATIC_RADIUS)
            gap = W_GAP * (d - 1) / fps
            sa, sb = S[m][None, :], S[a:b][:, None]
            known = (sa > 0) & (sb > 0)
            size = W_SIZE * np.minimum(np.abs(np.log(np.maximum(sb, 1e-6) / np.maximum(sa, 1e-6))) / math.log(2), 1.0) * known

            chain = total[m][None, :] + move - smooth - gap - fs * size
            chain = np.where(feasible, chain, -np.inf)
            j = np.argmax(chain, axis=1)                             # best node before each one
            rows = np.arange(K)
            ext_val = chain[rows, j] + node_val
            better = ext_val > best_val
            best_val = np.where(better, ext_val, best_val)
            best_prev = np.where(better, m[j], best_prev)
            best_vel = np.where(better[:, None], v_ab[rows, j], best_vel)
            best_hasvel = np.where(better, True, best_hasvel)

        total[a:b], prev[a:b] = best_val, best_prev
        vel[a:b], has_vel[a:b] = best_vel, best_hasvel

    end = int(np.argmax(total))
    if total[end] <= 0:
        return track
    n = end
    while n != -1:                                                   # (3) walk the best chain backwards
        track[fr[n]] = flat[n][1]
        n = int(prev[n])
    return track


# Function: fill_gaps
# Description: turns the tracker's picks into 1 record per frame.
#   gaps of up to MAX_FILL_SEC between 2 detections are filled on a straight line (interpolated), longer gaps stay missing.
# Parameters:
#   track: link_detections() result
#   fps: frames per second
#   start_time: time of the first frame (chunk start), added to every t
#   times: time of every frame from frame_times(), falls back to frame number / fps if None
# Return: list of BallRecord, 1 per frame
def fill_gaps(track: Track, fps: float, start_time: float, times: np.ndarray | None = None) -> BallRecords:
    max_fill = round(MAX_FILL_SEC * fps)   # seconds to frames

    # Function: when
    # Description: time of frame i, from times if given, otherwise frame number / fps
    # Parameters:
    #   i: frame number
    # Return: time in seconds
    def when(i: int) -> float:
        return start_time + (float(times[i]) if times is not None and i < len(times) else i / fps)

    # default is missing
    records: BallRecords = [
        BallRecord(i, when(i), np.nan, np.nan, 0.0, "missing")
        for i in range(len(track))]

    # fill detected
    detected = []
    for i, d in enumerate(track):
        if d is not None:
            records[i] = BallRecord(i, records[i].t, d.x, d.y, d.conf, "detected")
            detected.append(i)

    # fill interpolated
    for a, b in zip(detected, detected[1:]):
        gap = b - a - 1
        if 0 < gap <= max_fill:
            for k in range(1, gap + 1):
                f = k / (gap + 1)
                records[a + k] = BallRecord(
                    a + k, records[a + k].t,
                    records[a].x + f * (records[b].x - records[a].x),
                    records[a].y + f * (records[b].y - records[a].y),
                    0.0, "interpolated")
    return records


# Function: run_pipeline
# Description: runs the whole thing on a video: detect, camera motion, link, fill gaps.
# Parameters:
#   video_path: path to the video
#   start_time: time of the first frame (chunk start)
#   model: loaded YOLO model, loads MODEL if None
#   verbose: print device, video info and yolo progress to the terminal
# Return: (records, candidates), candidates are for the debug video
# Side-Effects: prints device and video info when verbose is true
#   raises ValueError if the video can't be read
def run_pipeline(video_path, start_time=0.0, model=None, verbose=False) -> tuple[BallRecords, VideoCandidates]:
    if verbose:
        print(f"device: {DEVICE}")
    fps, w, h = video_info(video_path)
    if fps <= 0 or w == 0:
        raise ValueError(f"Cannot read video: {video_path}")
    imgsz = pick_imgsz(w, h)
    if verbose:
        print(f"video: {w}x{h} @ {fps:.2f} fps, imgsz: {imgsz}")
    model = model or YOLO(MODEL)

    candidates = detect_candidates(model, video_path, imgsz, verbose)
    cam = camera_motion(video_path)
    track = link_detections(candidates, fps, w, h, cam)
    records = fill_gaps(track, fps, start_time, frame_times(video_path))
    return records, candidates


# Function: track_ball
# Description: public interface of this block, gives the ball records only.
# Parameters:
#   video_path: path to the video
#   start_time: time of the first frame (chunk start)
#   model: loaded YOLO model, loads MODEL if None
#   verbose: print device, video info and yolo progress to the terminal
# Return: list of BallRecord, 1 per frame
def track_ball(video_path, start_time=0.0, model=None, verbose=False) -> BallRecords:
    records, _ = run_pipeline(video_path, start_time, model, verbose)
    return records


# Function: debug_out_path
# Description: makes the debug video name: test_1.mp4 becomes test_1_out.mp4, next to the input.
# Parameters:
#   video_path: path to the input video
# Return: output path
def debug_out_path(video_path: Path | str) -> Path:
    p = Path(video_path)
    return p.with_name(p.stem + "_out.mp4")


# Function: render_debug
# Description: draws tracking on the video: green = detected, yellow = interpolated, red = missing, gray = other candidates.
#   keeps the last few ball positions as a trail.
# Parameters:
#   video_path: path to the input video
#   records: tracker records, 1 per frame
#   out_path: where the debug video is written
#   trail: how many past frames of trail to draw
#   candidates: every candidate to draw in gray, None to skip
# Side-Effects: writes a video file to out_path
def render_debug(video_path, records, out_path, trail=30,
                 candidates: VideoCandidates | None = None):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    colors = {"detected": (0, 255, 0),       # green
              "interpolated": (0, 255, 255), # yellow
              "missing": (0, 0, 255)}        # red
    rejected = (160, 160, 160)               # gray

    for record in records:
        ok, frame = cap.read()
        if not ok:
            break

        # all candidates in gray
        if candidates is not None:
            for c in candidates[record.frame]:
                cv2.circle(frame, (int(c.x), int(c.y)), 6, rejected, 1)
                cv2.putText(frame, f"{c.conf:.2f}", (int(c.x) + 8, int(c.y) + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, rejected, 1)

        for p in records[max(0, record.frame - trail):record.frame]:
            if p.status != "missing":
                cv2.circle(frame, (int(p.x), int(p.y)), 2, colors[p.status], -1)

        if record.status == "missing":
            cv2.putText(frame, "ball: lost", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, colors["missing"], 2)
        else:
            cv2.circle(frame, (int(record.x), int(record.y)), 12, colors[record.status], 2)
            cv2.putText(frame, f"{record.status} {record.conf:.2f}",
                        (int(record.x) + 15, int(record.y) - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[record.status], 2)
        out.write(frame)
    cap.release()
    out.release()


if __name__ == "__main__":
    video = TEST_DIR / TEST_VIDEO
    video_out = debug_out_path(video)
    records, candidates = run_pipeline(video, verbose=True)
    render_debug(video, records, video_out, candidates=candidates if TEST_CANDS else None)
    found = sum(r.status != "missing" for r in records)
    print(f"{found}/{len(records)} frames with a ball position")
