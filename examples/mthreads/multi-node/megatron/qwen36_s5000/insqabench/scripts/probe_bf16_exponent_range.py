"""Evaluate exact BF16 exponent coding on a captured packed activation."""

import argparse
from pathlib import Path
import json

import numpy as np
import torch


def inspect(bits, block):
    values = bits.reshape(-1, block)
    e = (values >> 7) & 255
    rest = (values & 127) | ((values >> 8) & 128)
    low = np.where(e > 0, e, 255).min(axis=1)
    high = e.max(axis=1)
    encodable = (high == 0) | ((high < 255) & (high-low <= 14))
    selected = e[encodable]
    base = np.where(high == 0, 0, low)[encodable]
    # Code 15 is reserved for exponent zero, which preserves subnormal mantissas
    # and the sign bit through the separate sign-and-mantissa byte.
    delta = np.where(selected == 0, 15, selected-base[:, None]).astype(np.uint8)
    packed = delta[:, ::2] | (delta[:, 1::2] << 4)
    decoded = np.empty_like(delta)
    decoded[:, ::2], decoded[:, 1::2] = packed & 15, packed >> 4
    exp_back = np.where(decoded == 15, 0, decoded.astype(np.uint16)+base[:, None])
    frac_sign = rest[encodable]
    rebuilt = (exp_back << 7) | (frac_sign & 127) | ((frac_sign & 128) << 8)
    np.testing.assert_array_equal(rebuilt, values[encodable])
    compressed = int(encodable.sum())
    raw = len(values) - compressed
    data_bytes = compressed * (block*3//2+1) + raw*block*2
    header_bytes = (len(values)+7)//8
    return dict(block_elements=block,blocks=len(values),exact_compressed_blocks=compressed,
                compressed_block_fraction=compressed/len(values),
                byte_fraction=(data_bytes+header_bytes)/bits.nbytes,
                header_bytes=header_bytes, encoded_bytes=data_bytes+header_bytes)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    data=torch.load(args.capture, map_location="cpu", weights_only=True)
    x=data["hidden"]
    assert x.shape==(1,16384,2048) and x.dtype==torch.bfloat16
    bits=x.contiguous().view(torch.int16).numpy().view(np.uint16)
    print(json.dumps(dict(activation_shape=list(x.shape),raw_bytes=bits.nbytes,
                          coding=[inspect(bits,w) for w in (32,64,128,256)])),flush=True)
