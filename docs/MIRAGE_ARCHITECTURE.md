# Mirage implementation map

Source: public Oasis reference.py revision `3d7967510c10fcdbca48a6ab325287ce3307d9fb`. Reference behavior is not architectural ground truth or proof of training support.

| Component | Reference symbol | Computation |
|---|---|---|
| Preprocessing | Mirage.letterbox:538 | RGB, longest side 512, Python round, Pillow bilinear, top-left normalized-zero padding, pixel/127.5−1, NCHW |
| Stem | Mirage.encode:565 | Stride-2 convolution then four depthwise/pointwise stages; scales 2/4/8/16/32 |
| Body | body_block:602 | 16 blocks; gated depthwise mixing, RMS normalization, HConvGLU, global response normalization |
| HConvGLU | hconvglu:555 | Walsh-sequency transform; channel-band filters; tanh GELU gate; inverse transform |
| Attention | top_block:615 | 12 blocks; 256 spatial tokens plus 4 registers; q 4×32, k 1×32, v 1×64; 2D rotary positions |
| Encoder output | encode | E [1,256,512]; valid [256]; raw learned level gates mix prior levels |
| Neck | neck:646 | Nearest upsampling with skip projections; D [1,128,64,64] |
| Detection | detect:661 | Two heatmaps, local maxima, widths/heights/offsets, clipped boxes, optional NMS; maximum 64 objects/32 text regions |
| Masks | masks:705 | 32 prototypes [32,128,128], coefficients [32,64,64], selected cell dot product, sigmoid, box support |
| Reader | Reader:1033 | 48×320 crops, convolutions, four gated sequence blocks; logits [B,80,307]; CTC-compatible labels |
| Region memory | memory:778 | Position features, region pooling, dense cell and Fourier-box projection, reference embeddings |
| Semantic decoder | Decoder; decoder_forward | Eight layers, self/cross attention, engrams, mixing and structured tokens |
| Vocabulary | Vocab:142 | 8,203 pieces plus 64 object and 32 text reference tokens; .cact RAW metadata |
| Scene/relations | parse_decoded; assemble | Structured text parser and reference resolution; independent gold labels required |
| Decisions | decoder/form scoring | Declared candidate token likelihood; training and evaluation targets must match |
| Auxiliary heads | checkpoint inventory | 41 MTP/name-head tensors lack pinned-reference forward paths |

zc_norm at line 435 scales RMS-normalized values by (1 + scale). Convolution weights use HWIO; depthwise weights use HW1C. Preserve these mappings.

Encoder, detection, masks and memory entry points use inference_mode. Historical training bypassed decorators. Detection candidate selection and Python float conversion are not differentiable; native detection training must use raw logits with explicit assignment/loss. Frozen features only establish new-head training. Native encoder forward/backward parity and complete Mirage training remain separate milestones.
