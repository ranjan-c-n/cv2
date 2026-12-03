from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

#Read image
img = Image.open("flower1.jpg").convert("RGB")
arr = np.array(img)

#Resize
resized = img.resize((200,200))

#Convert to grayscale
gray = img.convert("L")
gray_arr = np.array(gray)

#Convert to black and white
bw = (gray_arr > 128).astype(np.uint8) * 255

#Image profile : middle row
row = gray_arr[gray_arr.shape[0] // 2, :]

#Separate R, G and B planes
R = arr[:, :, 0]
G = arr[:, :, 1]
B = arr[:, :, 2]

#Reconstruct the colour image
reconstructed = np.stack([R,G,B], axis = 2)

#Write 2-D data into an image
x = np.linspace(0, 255, 200)
data_2d = np.tile(x, (200, 1)).astype(np.uint8)
Image.fromarray(data_2d).save("data_2d.png")

#Display results
plt.figure(figsize=(12, 8))
plt.subplot(3, 3, 1); plt.imshow(arr); plt.title("Original Image"); plt.axis('off')
plt.subplot(3, 3, 2); plt.imshow(resized); plt.title("Resized Image"); plt.axis('off')
plt.subplot(3, 3, 3); plt.imshow(gray_arr, cmap='gray'); plt.title("Grayscale Image"); plt.axis('off')
plt.subplot(3, 3, 4); plt.imshow(bw, cmap='gray'); plt.title("Black & White Image"); plt.axis('off')
plt.subplot (3, 3, 5); plt.plot(row); plt.title("Image Profile")
plt.subplot(3, 3, 6); plt.imshow(R, cmap='gray'); plt.title("Red plane")
plt.subplot(3, 3, 7); plt.imshow(G, cmap='gray'); plt.title("Green plane")
plt.subplot(3, 3, 8); plt.imshow(B, cmap='gray'); plt.title("Blue plane")
plt.subplot (3, 3, 9); plt.imshow(reconstructed); plt.title("R+G+B"); plt.axis('off')
plt.tight_layout()
plt.show()