


import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import pywt

# ---------------------------------------------------------------
# 1. Read the image and convert it to grayscale
# ---------------------------------------------------------------
img = Image.open('image.png').convert('L')          # 'L' = 8-bit grayscale
img_array = np.array(img, dtype=np.float64)
print('Image shape:', img_array.shape)

# ---------------------------------------------------------------
# 2. Apply a 1-level 2D DWT (Haar)
# ---------------------------------------------------------------
LL, (LH, HL, HH) = pywt.dwt2(img_array, 'haar')
print('Haar sub-band shape:', LL.shape)


def show_subbands(LL, LH, HL, HH, suptitle, filename):

    titles = ['LL: approximation (low frequency)',
              'LH: horizontal details',
              'HL: vertical details',
              'HH: diagonal details']
    bands = [LL, LH, HL, HH]
    fig, axes = plt.subplots(2, 2, figsize=(9, 9))
    for ax, band, title in zip(axes.ravel(), bands, titles):
        ax.imshow(band, cmap='gray')
        ax.set_title(title)
        ax.axis('off')
    fig.suptitle(suptitle)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()


# ---------------------------------------------------------------
# 3. Display the 4 sub-bands (Haar)
# ---------------------------------------------------------------
show_subbands(LL, LH, HL, HH, 'Haar wavelet - 1-level 2D DWT','fig1_haar_subbands.png')

# ---------------------------------------------------------------
# 4. Full reconstruction (next to the original)
# ---------------------------------------------------------------
img_rec = pywt.idwt2((LL, (LH, HL, HH)), 'haar')

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(img_array, cmap='gray', vmin=0, vmax=255)
axes[0].set_title('Original image')
axes[0].axis('off')
axes[1].imshow(img_rec, cmap='gray', vmin=0, vmax=255)
axes[1].set_title('Full reconstruction (all coefficients)')
axes[1].axis('off')
plt.tight_layout()
plt.savefig('fig2_full_reconstruction.png', dpi=150)
plt.show()

# Reconstruction can be a pixel larger if the image has odd dimensions
h, w = img_array.shape
print('Max reconstruction error:', np.max(np.abs(img_array - img_rec[:h, :w])))

# ---------------------------------------------------------------
# 5. LL-only reconstruction (LH, HL, HH set to zero)
# ---------------------------------------------------------------
Z = np.zeros_like(LH)
img_LL = pywt.idwt2((LL, (Z, Z, Z)), 'haar')

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(img_array, cmap='gray', vmin=0, vmax=255)
axes[0].set_title('Original image')
axes[0].axis('off')
axes[1].imshow(img_LL, cmap='gray', vmin=0, vmax=255)
axes[1].set_title('LL-only reconstruction')
axes[1].axis('off')
plt.tight_layout()
plt.savefig('fig3_LL_only_reconstruction.png', dpi=150)
plt.show()

# ---------------------------------------------------------------
# 6. Try another wavelet: db2 (Daubechies)
# ---------------------------------------------------------------
LL2, (LH2, HL2, HH2) = pywt.dwt2(img_array, 'db2')
print('db2 sub-band shape:', LL2.shape)

show_subbands(LL2, LH2, HL2, HH2, 'db2 (Daubechies) wavelet - 1-level 2D DWT','fig4_db2_subbands.png')

# ---------------------------------------------------------------
# 7. Questions
# ---------------------------------------------------------------
# a. The LL sub-band. It keeps the low frequencies, so it looks like the same
#    image but smaller (half the width and height).
#
# b. It looks like a blurry version of the original, because the edges
#    (details) were removed. It is similar to the Gaussian Low Pass filter
#    from Section 6.
#
# c. The Fourier Transform shows which frequencies are in the image, but the
#    Wavelet Transform shows which frequencies and also where they are.