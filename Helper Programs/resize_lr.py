import pathlib
import cv2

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
saved = 0
for path in lr_paths:
    lr_img = cv2.imread(str(path))
    if lr_img is None:
        print(f"Warning: Could not read image {path}. Skipping.")
        continue

    resized_lr = cv2.resize(lr_img, (1200, 800), interpolation=cv2.INTER_CUBIC)

    # Use original filename for low resolution image
    cv2.imwrite(str(output_dir / path.name), resized_lr)
    saved += 1
print(f"Total resized lr images saved: {saved}")