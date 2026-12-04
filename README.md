# osu-enhanced-match-decision-support-system
OSU Men's Soccer backed project for automated timestamping of match footage utilizing AI tools.

Next: JSON output

Pitch size: L = 115 * YARD and W = 75 * YARD

**How field_mapping.py works:**
**Every frame goes through this pipeline:**
for frame x:
-> filter_grass, green mask "find the pitch, filter by greens" -> white_on_grass, white mask "find the painted sideline borders of the pitch, filter out smaller objects like players wearing white" -> HoughLinesP, segments "which painted pixels form straight lines" -> find_sidelines, "use whites found + straight lines to find which straight lines = sidelines" -> find_vertlines, "which steep lines = goal lines and halfway line" -> smooth, "steady every line across frames" -> collect_points, "where the lines cross = known spots on the pitch" -> compute_homography, "pixels <-> meters" (or track_camera + anchor_to_halfway if fewer than 4 points) -> draw_grid/draw_markings -> out.write = output video

filter_grass(hsv) - Returns solid white silhouette of pitch:
Takes HSV, called by find_sidelines, which converts the frame from BGR (blue green red). With this, we can more easily mask with the color green to filter only the pitch, which is the largest green object on video.
  Hue: which color from 0-179 in OpenCV, where green = 35-85, OSU home grass = 33
  Saturation: How colorful, 0 = white
  Value: How bright

white_on_grass(frame, hsv, field) - Returns a mostly black image with the painted lines in white, plus some noise from jerseys that are only on the pitch:
Takes BGR frame, HSV frame, field from filter_grass. 
The lines will always be brighter than the grass next to it. 

detect_segments(frame) - Returns field mask and segments:
Takes BGR frame. Runs filter_grass and white_on_grass, then the Hough transform on the white mask. Done once per frame so find_sidelines and find_vertlines can share the same segments.
  HoughLinesP: min 50 votes, segments shorter than w // 12 (160 px) thrown out, gaps up to 60 px filled
  segs can be None if nothing is found

find_sidelines(field, segs) - Returns far and near long sidelines
Hough transform call returns segments with endpoints, voted upon  by every white pixel. Returns an array of (x1, y1, x2, y2) rows.
Take said segments, filter by horizontal lines, create line equation y= mx + b, see longest + closest to edge of field mask, and choose the top and bottom.

find_vertlines(far_line, segs) - Returns right goal line, left goal line, and halfway line:
Takes the smoothed far sideline and the segments from detect_segments. Filter by steep lines, create line equation x = my + b (y = mx + b breaks for near-vertical lines), and keep the ones whose top end reaches or crosses the far sideline. Penalty box lines stop short of the sideline, so they get thrown out.
  Goal line angle: 15-45 or 135-165 degrees, halfway line angle: 80-100 degrees
  Minimum length: w // 6 (320 px), so rows of players in white don't count as a line
  Right or left: right goal line moves right going down the screen (m > 0), left goal line moves left (m < 0)
  Outermost goal line wins (largest x for right, smallest x for left), longest halfway line wins
  Any of the three can be None if not in frame

is_goaline(angle) / is_halfline(angle): True if the segment's angle is in the goal line or halfway line range.

smooth(prev, new, max_jump, pos_fn, alpha=0.3) - Returns the steadied line:
Takes the line from last frame, the line found this frame, the biggest allowed jump in pixels, and a function that gives the line's position (y_at_center for sidelines, x_at_middle_row for vertical lines). Blends 30% new + 70% old so the line follows camera pans without jittering.
  If new is None, keep prev
  If new jumped more than max_jump from prev, it's probably a wrong line, so keep prev
  The main loop drops a line after it's missing for MAX_MISSING (15) frames

intersect(side, vert) - Returns the (x, y) pixel position where a sideline and a vertical line meet:
Takes a sideline (y = mx + b) and a vertical line (x = my + b). Returns None if either line is missing or they're parallel. The point can be off-screen, which is fine since it's still a valid spot for the homography.

draw_vertline(frame, line, far_line, color) - Draws a goal line or halfway line on the output video:
Starts where the line meets the far sideline (the corner flag for goal lines) using intersect, ends at the bottom of the frame.

collect_points(far_line, near_line, left_line, half_line, right_line) - Returns img_pts and world_pts:
Takes all the smoothed lines. Checks all 6 sideline x vertical line crossings and pairs each pixel position with where it is on the real pitch in meters. Origin is the far-left corner, x goes along the sidelines (0 -> L), y goes toward the camera (0 -> W).
  far/near x left goal line = (0, 0) / (0, W)
  far/near x halfway line = (L/2, 0) / (L/2, W)
  far/near x right goal line = (L, 0) / (L, W)
  Usually 4 points: halfway line + one goal line

compute_homography(img_pts, world_pts) - Returns H, or None if fewer than 4 points:
calls cv2.findHomography(world_pts, img_pts) when there are 4 or more points.
  That direction maps world meters to image pixels, which is what drawing needs. Player positions later will use np.linalg.inv(H).
  When there are fewer than 4 points, the main loop uses track_camera instead.

world_to_image(H, pts) - Returns pixel positions:
Takes H and a list of (x, y) points in meters, projects them into the image with cv2.perspectiveTransform.

draw_grid(frame, H, color=(200, 200, 200)): a 5 m grid across the whole pitch, drawn in grey.

draw_markings(frame, H, color=(0, 255, 0)): penalty areas (18 × 44 yd), goal areas (6 × 20 yd) and the center circle (10 yd radius), drawn in green. They're projected from their standard sizes, and none of them is used to build H, so they're an independent check.

track_camera(prev_gray, gray) - Returns M, how the camera moved since last frame, or None if tracking fails:
Takes last frame and this frame in grayscale (before anything is drawn on them). Used when there are fewer than 4 points, like midfield where no goal line is visible. The camera only pans and zooms from one spot, so the movement between frames is also a homography. The main loop does H = M @ H to carry H forward.
  goodFeaturesToTrack: finds up to 500 strong corners (stands, ad boards, buildings), skipping the black borders from stabilization
  calcOpticalFlowPyrLK: finds where each corner moved to
  findHomography with RANSAC: throws out players and crowd that moved on their own
  Needs at least 20 good points

anchor_to_halfway(H, far_half, near_half) - Returns the corrected H:
Takes the tracked H and where the halfway line meets the far and near sidelines this frame. Tracking slowly drifts, so this shifts H until its halfway line lands on the detected halfway line. Tracking keeps the scale, the halfway line fixes the position.
  If the halfway line isn't found, H is returned unchanged
