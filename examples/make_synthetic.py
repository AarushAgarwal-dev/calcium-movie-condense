import numpy as np, tifffile

rng = np.random.default_rng(0)
T, H, W = 120, 160, 200
dt = 0.5  # s/frame

# baseline + slow photobleach
base = 300.0
t = np.arange(T)
bleach = np.exp(-t / 180.0)

mov = np.ones((T, H, W), np.float32) * base * bleach[:, None, None]

yy, xx = np.mgrid[0:H, 0:W]

# 1) a calcium wave sweeping left->right, diagonally
wave_speed = 2.2  # px/frame in x
for ti in range(T):
    front = 10 + wave_speed * ti  # x position of the front
    d = xx - front - 0.3 * (yy - H/2)   # tilt the front
    pulse = np.exp(-(d**2) / (2 * 12.0**2))    # gaussian wavefront
    mov[ti] += 900 * pulse * bleach[ti]

# 2) a few oscillating cells (blobs) firing periodically
cells = [(40, 60, 0.10, 0), (110, 150, 0.07, 8), (70, 30, 0.13, 3),
         (130, 90, 0.09, 15), (30, 170, 0.11, 20)]
for (cy, cx, freq, phase) in cells:
    blob = np.exp(-((yy-cy)**2 + (xx-cx)**2) / (2*7.0**2))
    osc = np.clip(np.sin(2*np.pi*freq*(t) + phase), 0, None)**2
    mov += (700 * osc)[:, None, None] * blob[None] * bleach[:, None, None]

# noise
mov += rng.normal(0, 12, mov.shape).astype(np.float32)
mov = np.clip(mov, 0, None).astype(np.uint16)

tifffile.imwrite("synthetic_calcium.tif", mov,
                 imagej=True, metadata={"finterval": dt, "axes": "TYX"})
print("saved synthetic_calcium.tif", mov.shape, mov.dtype)
