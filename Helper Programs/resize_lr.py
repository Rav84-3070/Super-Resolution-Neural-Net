import pathlib
from time import perf_counter
import cv2
import numpy as np

SRC_DIR = pathlib.Path("./Data/ESPCN/lr/x4")
DST_DIR = pathlib.Path("./Data/SRCNN/lr/x4")


# Sort the low resolution paths to ensure consistent ordering
lr_paths = sorted(SRC_DIR.glob("*.jpg"))
print("Total low resolution images found:", len(lr_paths))


output_dir = DST_DIR
output_dir.mkdir(parents=True, exist_ok=True)

# Sort the source paths to ensure consistent ordering
src_paths = sorted(SRC_DIR.glob("*.jpg"))

# Save resized lr images

measured_latency = []
N_REPEATS = 5

# Warm-up so one-time OpenCV setup doesn't count
warm = cv2.imread(str(lr_paths[0]))
for _ in range(5):
    cv2.resize(warm, (1200, 800), interpolation=cv2.INTER_CUBIC)

saved = 0
for path in lr_paths:
    lr_img = cv2.imread(str(path))
    if lr_img is None:
        print(f"Warning: Could not read image {path}. Skipping.")
        continue

    times = []
    for _ in range(N_REPEATS):
        t0 = perf_counter()
        resized_lr = cv2.resize(lr_img, (1200, 800), interpolation=cv2.INTER_CUBIC)
        times.append(perf_counter() - t0)
    measured_latency.append(np.median(times))   # one robust value per image

    cv2.imwrite(str(output_dir / path.name), resized_lr)
    saved += 1

lat_ms = np.array(measured_latency) * 1000
print(f"Total resized lr images saved: {saved}")
print(f"Median resizing latency: {np.median(lat_ms):.3f} ms")
print(f"Mean resizing latency:   {np.mean(lat_ms):.3f} ms")
print(f"Max resizing latency:    {np.max(lat_ms):.3f} ms")