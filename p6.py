import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image
img = cv2.imread("flower1.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

rows, cols = img.shape[:2]

# a. Translation
M = np.float32([[1, 0, 30], [0, 1, 20]])
translated = cv2.warpAffine(img, M, (cols, rows))

# b. Scaling (enlarge)
scaled = cv2.resize(img, None, fx=1.3, fy=1.3, interpolation=cv2.INTER_CUBIC)

# c. Rotation
M_rotate = cv2.getRotationMatrix2D((cols / 2, rows / 2), 30, 1)
rotated = cv2.warpAffine(img, M_rotate, (cols, rows))

# d. Shrinking
shrunk = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)

# e. Zooming: crop the central half and enlarge it to the original size (2x zoom)
y1, y2 = rows // 4, 3 * rows // 4
x1, x2 = cols // 4, 3 * cols // 4
zoomed = cv2.resize(img[y1:y2, x1:x2], (cols, rows), interpolation=cv2.INTER_CUBIC)

# Display
results = [img, translated, scaled, rotated, shrunk, zoomed]
titles = ["Original", "Translation", "Scaling", "Rotation", "Shrinking", "Zooming"]

plt.figure(figsize=(11, 7))
for i in range(6):
    plt.subplot(2, 3, i + 1)
    plt.imshow(results[i])
    h, w = results[i].shape[:2]
    plt.title(f"{titles[i]} ({w} x {h})")
    plt.axis("off")
plt.tight_layout()
plt.show()