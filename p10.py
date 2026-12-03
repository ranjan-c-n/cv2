import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image in grayscale
image = cv2.imread("flower1.jpg", 0)

# Sobel
sx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
sy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
sobel = cv2.magnitude(sx.astype(np.float32), sy.astype(np.float32))
sobel = cv2.normalize(sobel, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

# Prewitt
px = np.array([[-1,0,1], [-1,0,1], [-1,0,1]])
py = np.array([[-1,-1,-1], [0,0,0], [1,1,1]])
prewitt_x = cv2.filter2D(image, -1, px)
prewitt_y = cv2.filter2D(image, -1, py)
prewitt = cv2.addWeighted(prewitt_x, 0.5, prewitt_y, 0.5, 0)

# Roberts
rx = np.array([[1,0], [0,-1]])
ry = np.array([[0,1], [-1,0]])
roberts_x = cv2.convertScaleAbs(cv2.filter2D(image, cv2.CV_16S, rx))
roberts_y = cv2.convertScaleAbs(cv2.filter2D(image, cv2.CV_16S, ry))
roberts = cv2.addWeighted(roberts_x, 0.5, roberts_y, 0.5, 0)

# Canny
canny = cv2.Canny(image, 100, 200)

# Display
results = [image, sobel, prewitt, roberts, canny]
titles = ['Original Image', 'Sobel', 'Prewitt', 'Roberts', 'Canny']
plt.figure(figsize=(12, 8))
for i in range(5):
    plt.subplot(2, 3, i+1)
    plt.imshow(results[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')
plt.tight_layout()
plt.show()



