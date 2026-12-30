# Mirage native module interfaces

The operator interfaces below define the reference semantics implemented by the crate.

Backend alias used by every module:

```rust
type B = Autodiff<NdArray<f32>>;
```

Modules are generic over `C: Backend` where the function is tensor-generic, and
`Autodiff<NdArray<f32>>` only in the verification entry point.

## Verified reference semantics

Derived from pinned Oasis `reference.py` revision `3d7967510c10fcdbca48a6ab325287ce3307d9fb`
(`Mirage.hconvglu:555`, `Mirage.encode:565`, `Mirage.body_block:599`) and confirmed
numerically against the pinned reference.

### Walsh matrices (`walsh_sequency(n)`, `hadamard(n)`)

`hadamard(n)` is the natural-order normalised Walsh-Hadamard matrix, `H[i][j] = (-1)^popcount(i & j) / sqrt(n)`.

`walsh_sequency(n)` is **exactly** `H[s, :]` where `s` is the bit-reversal of the Gray
code:  `g = j ^ (j >> 1)`, then reverse the `log2(n)` low bits of `g`. Measured
`max|W - H[s,:]| = 0.0` at n=512.

Consequences that matter:

- `x @ W` is `(x @ H)[:, s]`. Since column selection commutes with the butterfly, both the
  natural and the sequency transform are the same butterfly followed by an output
  permutation (`gather` along the last axis).
- The butterfly is the standard in-place radix-2 Hadamard: split the last axis in half,
  recurse, emit `(a+b, a-b)`; the unnormalised result equals `x @ H * sqrt(n)`.
  Measured `max|butterfly(x) - (x @ H) * sqrt(n)| = 6.4e-14` at n=512.

### `band(u, w)` — banded channel mixing, NOT a token-axis convolution

`u` is `[B, T, C]`, `w` is `[C, taps]` with `taps` odd, `r = (taps - 1) / 2`.

```
band(u, w)[b, t, c] = sum_{k=0..taps} w[c, k] * u_pad[b, t, c + k - r]
```

`u_pad` is `u` symmetric-zero-padded by `r` **along the channel axis** (the last axis).
Equivalently it is a dense `[C, C]` matrix `M[c', c] = w[c, c' - c + r]` applied on the
right: `u @ M`. Measured against a dense matmul: `1.07e-14`, and against the reference
`unfold` formulation `1.78e-14`.

Note the cost: `C * taps` = 512 * 65 = 33,280 multiply-adds per token versus `C * C` =
262,144 for dense. Implement it as `pad -> unfold -> mul -> sum`, i.e. O(C·taps), or as a
depthwise 1-D convolution over the channel axis — never as a dense matrix.

### tanh GELU

`F.gelu(x, approximate="tanh")` == `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`.
Measured max error `0.0` forward, `1.49e-08` on gradients. Burn 0.20.1 `activation::gelu` is
the **exact erf** variant, so it must NOT be used for this operator.

### `hconvglu(x, params, W)` — `x` is `[B, T, 512]`

```
u = x @ W
g = tanh_gelu(band(u, gate_conv) + gate_bias)
v = band(u, value_conv)
y = band(g * v, out_conv) @ W
```

`gate_conv`, `value_conv`, `out_conv` are `[512, 65]`; `gate_bias` is `[512]`.
`W` is `walsh_sequency(512)` under `OPTS["walsh"] == "sequency"` (the pinned default) and
`hadamard(512)` under `"natural"`. Both must be supported and tested.

### `conv3(x, hwio, stride)` — HWIO weights, symmetric pad

`w = hwio.permute(3,2,0,1)`, then `conv2d(pad(x, (1,1,1,1)), w, stride=stride)`.
`OPTS["pad_mode"] == "sym"` always pads one on both sides regardless of stride.

### `dwconv(x, hw1c, stride)`

`w = hw1c.permute(3,2,0,1)`. If the kernel is 3x3, `conv2d(pad(x,(1,1,1,1)), w,
stride, groups=C)`. Otherwise `conv2d(pad(x,(kw//2,kw//2,kh//2,kh//2)), ..., groups=C)`
— asymmetric kernel padding is `(left, right, top, bottom)` in PyTorch order.

### `pw(x, k)` — pointwise on the channel axis

`(x.permute(0,2,3,1) @ k).permute(0,3,1,2)`, `x: [B,C,H,W]`, `k: [C,Cout]`.

### `cnorm` / `zc_norm(x, scale, dim)`

`x * rsqrt(mean(x^2, dim, keepdim) + 1e-6) * (1 + scale.view(shape))`.
`cnorm` is `zc_norm` with `dim=1`. `rms_unit` is `zc_norm` without the scale factor.

### stem (`Mirage.encode:565`)

```
f = ms[2]   * cnorm(conv3(x, w0, 2), norm_0)
for j in 1..=4:
    y = dwconv(silu(f), dw_j, 2)
    f = ms[2^(j+1)] * cnorm(pw(y, pw_j), norm_j)
```

`ms[s]` is `valid_mask`: ones in the `ceil(h/s) x ceil(w/s)` top-left corner of the
`ceil(h/s) x ceil(w/s)` feature map. The reference hardcodes `CANVAS // s`; the native
port takes the mask as an input so a smaller canvas works, and the fixture supplies the
reference's own masks.

### body block (`Mirage.body_block:599`)

```
Z  = cnorm(X, mix_norm)
v  = dwconv(Z, dw_value) + b_value
g  = dwconv(Z, dw_gate)  + b_gate
Xt = X + m * dwconv(v * silu(g), dw_down)
xt = Xt.permute(0,2,3,1)                       # [B, H, W, C]
H  = hconvglu(cnorm(xt, hconv_norm), hconv)    # cnorm dim=1 over C, now the last axis
mm = m.permute(0,2,3,1)
r  = sqrt(sum((mm*H)^2, dims=(1,2), keepdim=True) + 1e-6)
G  = H + grn_gamma * H * r / (r.mean(-1, keepdim=True) + 1e-6) + grn_beta
X  = (xt + mm*G).permute(0,3,1,2)
```

`b_value` / `b_gate` are broadcast over `[1, C, 1, 1]`. `grn_gamma` / `grn_beta` are
`[C]` and broadcast over the last axis, i.e. channels in the permuted layout.

## Module boundaries and ownership

| Slice | New file only | Must expose |
|---|---|---|
| A | `crates/paramend/src/hconvglu.rs` | `walsh_sequency`, `hadamard`, `band`, `tanh_gelu`, `HconvParams`, `hconvglu`, `verify(fixture, checkpoint, output)` |
| B | `crates/paramend/src/stem.rs` | `conv3`, `dwconv`, `pw`, `zc_norm`, `cnorm`, `rms_unit`, `valid_mask`, `StemParams`, `stem`, `verify(fixture, checkpoint, output)` |
| C | `crates/paramend/src/body.rs` | `BodyParams`, `body_block`, `verify(fixture, checkpoint, output)` — depends on A and B |

Shared modules (`lib.rs`, `main.rs`, `Cargo.toml`, `data.rs`, `train.rs`, `model.rs`,
`native.rs`, `preprocess.rs`, `threshold.rs`, `lifecycle.rs`, `config.rs`, `bench.rs` and
`checkpoint.rs`) are owned separately from the operator slices above.
