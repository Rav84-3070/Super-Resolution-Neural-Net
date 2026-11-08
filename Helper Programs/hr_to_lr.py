import pathlib
import cv2
 
HR_DIR = pathlib.Path("./Data/ESPCN/hr")
LR_DIR = pathlib.Path("./Data/ESPCN/lr")


def make_lr_images(hr_images, scale_factor, sigmax):

    # Let openCV choose kernel size based on sigma
    blurred_images = cv2.GaussianBlur(hr_images, (0, 0), sigmax)

    # Downsample the images 
    new_size = (int(hr_images.shape[1] / scale_factor), int(hr_images.shape[0] / scale_factor))
    return cv2.resize(blurred_images, new_size, interpolation=cv2.INTER_CUBIC)

# Create low resolution images
r = 4
output_dir = LR_DIR / f"x{r}"
output_dir.mkdir(parents=True, exist_ok=True)

# Sort the high resolution paths to ensure consistent ordering
hr_paths = sorted(HR_DIR.glob("*.jpg"))
print("Total high resolution images found:", len(hr_paths))


# Save low resolution images
saved = 0
for path in hr_paths:
    hr_img = cv2.imread(str(path))
    if hr_img is None:
        print(f"Warning: Could not read image {path}. Skipping.")
        continue

    lr_img = make_lr_images(hr_img, r, 0.5*r)

    # Use original filename for low resolution image
    cv2.imwrite(str(output_dir / path.name), lr_img)
    saved += 1
print(f"Total low resolution images saved: {saved}")
