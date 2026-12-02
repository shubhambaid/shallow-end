"""Minimal reproduction: mx.conv2d in float16 on the GPU returns inf for small, in-range inputs and outputs.

Needs only mlx and numpy. A 3x3, stride 1 convolution with 256 input and 256 output channels on a 56 x 128 input. The
output in float32 stays far below float16's maximum (65504), and float16 on the CPU agrees with it. Splitting the same
convolution into 64-channel input and output groups (mathematically identical) is finite on the GPU.
"""
import mlx.core as mx
import numpy as np


def peak(t):
    return float(mx.abs(t.astype(mx.float32)).max()) if bool(mx.isfinite(t).all()) else float("inf")


def split(x, w, s=64):
    """The same convolution from s-input-channel, s-output-channel pieces (below the Winograd channel threshold)."""
    outs = [sum((mx.conv2d(x[..., j:j + s], w[i:i + s, ..., j:j + s], padding=1) for j in range(s, x.shape[-1], s)),
                start=mx.conv2d(x[..., :s], w[i:i + s, ..., :s], padding=1)) for i in range(0, w.shape[0], s)]
    return mx.concatenate(outs, axis=-1)


def case(x, w):
    x16, w16 = x.astype(mx.float16), w.astype(mx.float16)
    return dict(x=peak(x), fp32=peak(mx.conv2d(x, w, padding=1)), fp16_cpu=peak(mx.conv2d(x16, w16, padding=1, stream=mx.cpu)),
                fp16_gpu=peak(mx.conv2d(x16, w16, padding=1)), fp16_gpu_split=peak(split(x16, w16)),
                bf16_gpu=peak(mx.conv2d(x.astype(mx.bfloat16), w.astype(mx.bfloat16), padding=1)))


if __name__ == "__main__":
    print("mlx", mx.__version__, mx.device_info().get("device_name") if hasattr(mx, "device_info") else "")
    rng = np.random.default_rng(0)
    w = mx.array(rng.normal(0, 0.01, (256, 3, 3, 256)).astype(np.float32))
    for scale in (250, 500, 1000, 2000, 2800, 4000):
        x = mx.array((scale * rng.uniform(0, 1, (1, 56, 128, 256))).astype(np.float32))
        print("uniform [0, %d]" % scale, {k: round(v, 1) for k, v in case(x, w).items()})
