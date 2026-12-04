"""Feature-velocity-based video foreground masking.

The pipeline:
  1. Video normalization and resizing (grayscale, 240p, target fps)
  2. FAST feature extraction
  3. Between-frame feature matching (two-way grid-based NCC)
  4. K-means on match speed (faster cluster = foreground) and outlier removal
  5. Masking (circles that go through)

Returns the original video with every pixel outside the foreground
mask made white.

Use like this:
    python foreground_masking.py Input/horse.mp4
    python foreground_masking.py Input/horse.mp4 -o Output/horse_masked.mp4 --frame-range 0 10
"""

import argparse
import os
import time
from itertools import islice

import imageio
import imageio.v3 as iio
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree
from skimage import draw, morphology
from skimage.color import rgb2gray
from skimage.transform import resize

# Constants (can also be set from the command line)
FRAME_RANGE = (0, None) # None = until the end of the video
TARGET_FPS = 5
TARGET_HEIGHT = 240 # 240p
FEATURE_THRESHOLD = 0.05
FAST_N = 9
CELL_SIZE = 32
SEARCH_RADIUS = 1 # in grid cells
PATCH_RADIUS = 5
NCC_THRESHOLD = 0.8
NEIGHBOR_RADIUS = 30
MASK_RADIUS = 12 # circle around each foreground point, in px at 240p
DARKEN_BACKGROUND = True # False = make the background white instead


# FAST corner detection

# Radius of 3, clockwise
circle = [(0, -3), (1, -3), (2, -2), (3, -1), (3, 0), (3, 1), (2, 2), (1, 3), (0, 3), (-1, 3), (-2, 2), (-3, 1), (-3, 0), (-3, -1), (-2, -2), (-1, -3)]

# Optimized vectorized FAST feature extraction (instead of a loop)
def FAST(img, T=FEATURE_THRESHOLD, n=FAST_N):
    h, w = img.shape
    center = img[3:h-3, 3:w-3]

    # Make the array of surrounding circle pixels
    values = np.array([img[3+dy:h-3+dy, 3+dx:w-3+dx] for dx, dy in circle])

    # Check if each circle pixel is above or below the threshold
    above = values > center + T
    below = values < center - T

    # Going twice to catch wrap arounds
    above = np.concatenate([above, above])
    below = np.concatenate([below, below])

    # A corner has n continuous circle pixels that are all above or all below
    corners = np.zeros(center.shape, bool)
    for start in range(16):
        corners |= above[start:start+n].all(axis=0) | below[start:start+n].all(axis=0)

    # +3 because the border was cut off
    ys, xs = np.nonzero(corners)
    return [(x + 3, y + 3) for x, y in zip(xs, ys)]


# Part 1: Video normalization and resizing

# Original frames sampled at the target fps (yield is a cool python feature)
def sampleFrames(path, target_fps=TARGET_FPS):
    fps_ratio = max(1.0, iio.immeta(path)["fps"] / target_fps)
    k = 0
    for i, frame in enumerate(iio.imiter(path)):
        if i == round(k*fps_ratio):
            yield frame
            k += 1

# Make a frame grayscale and resize it (scale to 240 pixel height)
def normalizeFrame(frame, target_height=TARGET_HEIGHT):
    vid_h, vid_w = frame.shape[:2]
    size = (target_height, round(target_height * vid_w / vid_h))
    # asarray so pylance knows it's a numpy array
    return np.asarray(resize(rgb2gray(frame), size))


# Part 3: Between-frame feature matching

# 3a. Grid building
def buildGrid(points, cell_size=CELL_SIZE):
    grid = {}
    # Group feature points by their spatial location.
    for x, y in points:
        cell_x = x // cell_size
        cell_y = y // cell_size
        cell = (cell_x, cell_y)

        grid.setdefault(cell, []).append((x, y))

    return grid

# Search for candidate features in neighboring grid cells
def getNeighbors(point, grid, cell_size=CELL_SIZE, radius=SEARCH_RADIUS):
    x, y = point

    # Find the grid cell of the source point
    cx, cy = x // cell_size, y // cell_size
    candidates = []

    # Search the current cell and surrounding cells
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            cell = (cx + dx, cy + dy)

            # Collect feature points from existing cells
            candidates.extend(grid.get(cell, []))

    return candidates

# Extract a square image patch around a feature point
def extractPatch(img, point, radius=PATCH_RADIUS):
    x, y = map(int, point)
    h, w = img.shape[:2]

    # Skip points too close to the edges
    if x-radius < 0 or x+radius >= w:
        return None
    if y-radius < 0 or y+radius >= h:
        return None

    # Extract the patch
    return img[y-radius:y+radius+1,
               x-radius:x+radius+1]

# Normalize each patch once per frame so NCC is faster
def normalizedPatches(img, points, radius=PATCH_RADIUS):
    patches = {}

    for point in points:

        # Extract the patch
        patch = extractPatch(img, point, radius)
        if patch is None:
            continue

        patch_vector = patch.astype(float).flatten()

        # Center the patch to reduce sensitivity to brightness changes.
        patch_vector -= patch_vector.mean()

        patch_norm = np.linalg.norm(patch_vector)
        if patch_norm < 1e-10:
            continue

        # Scale to unit length so the dot product gives the NCC score.
        patches[point] = patch_vector / patch_norm

    return patches

# Match features between two frames using grid-based NCC
# (takes the normalizedPatches of both frames)
def gridNCCMatching(patches1, patches2,
                    cell_size=CELL_SIZE, radius=SEARCH_RADIUS,
                    threshold=NCC_THRESHOLD):

    # Build the feature grids for both frames
    grid1 = buildGrid(patches1.keys(), cell_size)
    grid2 = buildGrid(patches2.keys(), cell_size)
    matches = []

    # Points in the same cell have the same candidates, so go cell by cell
    for points1 in grid1.values():

        # Find candidates in neighboring grid cells
        candidates = getNeighbors(points1[0], grid2, cell_size, radius)
        if not candidates:
            continue
        candidate_patches = np.array([patches2[point2] for point2 in candidates])

        for point1 in points1:

            # NCC with every candidate (just a dot product since the patches are normalized)
            scores = candidate_patches @ patches1[point1]

            # Keep the candidate with the highest NCC score
            best = scores.argmax()

            # Accept the match if it passes the threshold
            if scores[best] >= threshold:
                matches.append((point1, candidates[best], scores[best]))

    return matches

# Keep only the matches that map to each other both ways
def crossCheckMatches(forward, backward):

    # Which frame 1 point each frame 2 point matched back to
    matched_back = {}
    for point2, point1, score in backward:
        matched_back[point2] = point1

    matches = []
    # Both points must select each other as their best match.
    for point1, point2, score in forward:
        if matched_back.get(point2) == point1:
            matches.append((point1, point2, score))

    return matches


# Part 4: Grouping

# K-means on the match speeds, returns the fast (foreground) points in the second frame
def findForegroundPoints(matches, neighbor_radius=NEIGHBOR_RADIUS):
    if len(matches) < 2:
        return []

    source_points = np.array([m[0] for m in matches], float)
    target_points = np.array([m[1] for m in matches], float)

    # Measure movement in pixels per frame, regardless of direction.
    displacements = target_points - source_points
    speed = np.linalg.norm(displacements, axis=1)

    # K-means can't split if all speeds are the same
    if speed.min() == speed.max():
        return []

    # Trying to find the best k-means split
    centers1, labels1 = kmeans2(speed, 2, minit='++', rng=0)
    centers2, labels2 = kmeans2(speed, 2, minit='++', rng=1)
    centers3, labels3 = kmeans2(speed, 2, minit='++', rng=2)

    # SSE = how far the speeds are from their cluster centers (lower is better)
    sse1 = np.sum((speed - centers1[labels1]) ** 2)
    sse2 = np.sum((speed - centers2[labels2]) ** 2)
    sse3 = np.sum((speed - centers3[labels3]) ** 2)

    # Keep the split with the lowest SSE
    centers, labels, best_sse = centers1, labels1, sse1
    if sse2 < best_sse:
        centers, labels, best_sse = centers2, labels2, sse2
    if sse3 < best_sse:
        centers, labels = centers3, labels3

    # the faster cluster is the foreground
    foreground_mask = labels == centers.argmax()

    # REMOVE OUTLIERS

    # Connect every pair of fast points that are within the radius of each other
    fast_pts = target_points[foreground_mask]
    pairs = KDTree(fast_pts).query_pairs(r=neighbor_radius, output_type='ndarray')
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(fast_pts),) * 2)

    # Find the connected groups and keep only the biggest one
    _, group = connected_components(graph, directed=False)
    biggest = group == np.bincount(group).argmax()

    # Fast points outside the biggest group are outliers and remove them from the foreground
    outlier_mask = np.zeros_like(foreground_mask)
    outlier_mask[np.flatnonzero(foreground_mask)[~biggest]] = True
    foreground_mask &= ~outlier_mask

    return target_points[foreground_mask]


# Part 5: Masking

# Draw a filled circle around every foreground point, then scale the mask
# up to the original resolution
def pointsMask(foreground_points, frame_shape, original_shape, radius=MASK_RADIUS):
    mask = np.zeros(frame_shape, bool)

    for x, y in foreground_points:
        rr, cc = draw.disk((y, x), radius, shape=frame_shape)
        mask[rr, cc] = True

    # Fill in the small gaps between the circles
    mask = morphology.closing(mask, morphology.disk(radius))

    # asarray so pylance knows it's a numpy array
    return np.asarray(resize(mask, original_shape, order=0))


# Pipeline

def maskVideo(input_path, output_path, frame_range=FRAME_RANGE,
              target_fps=TARGET_FPS, target_height=TARGET_HEIGHT,
              feature_threshold=FEATURE_THRESHOLD, fast_n=FAST_N,
              cell_size=CELL_SIZE, search_radius=SEARCH_RADIUS,
              patch_radius=PATCH_RADIUS, ncc_threshold=NCC_THRESHOLD,
              neighbor_radius=NEIGHBOR_RADIUS, mask_radius=MASK_RADIUS,
              darken_background=DARKEN_BACKGROUND):

    frames = islice(sampleFrames(input_path, target_fps), *frame_range)

    # Make the output folder if needed
    folder = os.path.dirname(output_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    writer = imageio.get_writer(output_path, fps=target_fps, macro_block_size=2)

    prev_patches = None
    start = time.perf_counter()

    for k, original in enumerate(frames, frame_range[0]):
        frame = normalizeFrame(original, target_height)
        points = FAST(frame, T=feature_threshold, n=fast_n)
        patches = normalizedPatches(frame, points, patch_radius)

        # Mask this frame using the matches from the previous frame
        if prev_patches is not None:
            # Match both ways and keep the matches that agree
            forward = gridNCCMatching(prev_patches, patches, cell_size, search_radius, ncc_threshold)
            backward = gridNCCMatching(patches, prev_patches, cell_size, search_radius, ncc_threshold)
            matches = crossCheckMatches(forward, backward)

            foreground_points = findForegroundPoints(matches, neighbor_radius)
            mask = pointsMask(foreground_points, frame.shape, original.shape[:2], mask_radius)

            # Darken everything outside the mask (or make it white)
            if darken_background:
                background = (original * 0.3).astype(np.uint8)
            else:
                background = 255
            writer.append_data(np.where(mask[..., None], original, background))

            print(f"Frame {k}: {len(matches)} matches, {len(foreground_points)} foreground points, "
                  f"{time.perf_counter() - start:.0f}s elapsed")

        # Reuse this frame's patches for the next pair
        prev_patches = patches

    writer.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("-o", "--output", default="Output/masked.mp4")
    parser.add_argument("--frame-range", type=int, nargs=2, default=FRAME_RANGE)
    parser.add_argument("--target-fps", type=float, default=TARGET_FPS)
    parser.add_argument("--target-height", type=int, default=TARGET_HEIGHT)
    parser.add_argument("--feature-threshold", type=float, default=FEATURE_THRESHOLD)
    parser.add_argument("--fast-n", type=int, default=FAST_N)
    parser.add_argument("--cell-size", type=int, default=CELL_SIZE)
    parser.add_argument("--search-radius", type=int, default=SEARCH_RADIUS)
    parser.add_argument("--patch-radius", type=int, default=PATCH_RADIUS)
    parser.add_argument("--ncc-threshold", type=float, default=NCC_THRESHOLD)
    parser.add_argument("--neighbor-radius", type=float, default=NEIGHBOR_RADIUS)
    parser.add_argument("--mask-radius", type=int, default=MASK_RADIUS)
    parser.add_argument("--darken-background", action=argparse.BooleanOptionalAction, default=DARKEN_BACKGROUND)
    args = parser.parse_args()

    maskVideo(args.input, args.output, args.frame_range,
              args.target_fps, args.target_height,
              args.feature_threshold, args.fast_n,
              args.cell_size, args.search_radius,
              args.patch_radius, args.ncc_threshold,
              args.neighbor_radius, args.mask_radius,
              args.darken_background)


if __name__ == "__main__":
    main()
