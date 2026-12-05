"""Keep single-sample TurboVAE convolutions in the efficient CUDA indexing range."""


def chunked_conv3d(conv, x):
    """Split output time, preserving Conv3d's stride, dilation and full temporal halo."""
    if x.ndim != 5 or x.shape[0] != 1 or conv.padding[0] != 0:
        return conv(x)
    kt, kh, kw = conv.kernel_size
    st, sh, sw = conv.stride
    dt, dh, dw = conv.dilation
    _, ph, pw = conv.padding
    t, h, w = x.shape[2:]
    halo = (kt - 1) * dt + 1
    ot = (t - halo) // st + 1
    oh = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    input_plane = x.shape[1] * h * w
    output_plane = conv.out_channels * oh * ow
    if max(x.numel(), output_plane * ot) <= 2**31 - 1:
        return conv(x)
    # Reserve room for the temporal halo. A threshold below INT_MAX also
    # accommodates backend workspaces that pack adjacent time planes.
    limit = 2**30
    span = min((limit // input_plane - halo) // st + 1, limit // output_plane)
    if span < 1 or span >= ot:
        return conv(x)
    result = None
    for first in range(0, ot, span):
        stop = min(first + span, ot)
        lo = first * st
        hi = (stop - 1) * st + halo
        y = conv(x[:, :, lo:hi].contiguous())
        if result is None:
            result = y.new_empty((x.shape[0], conv.out_channels, ot, oh, ow))
        result[:, :, first:stop].copy_(y)
    return result
