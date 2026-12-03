import mlx.core as mx

mx.random.seed(0)
x = mx.random.uniform(0, 2000, (1, 64, 64, 128))
w = 0.01 * mx.random.normal((128, 3, 3, 128))
x16, w16 = x.astype(mx.float16), w.astype(mx.float16)
print("float32 GPU", mx.abs(mx.conv2d(x, w, padding=1)).max())
print("float16 CPU", mx.abs(mx.conv2d(x16, w16, padding=1, stream=mx.cpu)).max())
print("float16 GPU", mx.abs(mx.conv2d(x16, w16, padding=1)).max())
