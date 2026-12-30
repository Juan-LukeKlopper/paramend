#!/usr/bin/env python3
"""Pinned-reference Mirage.letterbox preprocessing fixture; run via OMP-RQ.

Attribution/modification notice: this recipe restates the pinned Oasis `Mirage.letterbox`
geometry (revision 3d7967510c10fcdbca48a6ab325287ce3307d9fb; reference.py SHA-256
ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62), Apache-2.0, and uses Pillow
12.3.0 (MIT-CMU; see LICENSES/Pillow-MIT-CMU.txt and THIRD_PARTY_NOTICES.md). Changes:
fixture/harness with explicit verified inputs and exclusive output; upstream geometry and Pillow
resampling are preserved.

Every input is explicit and verified by SHA-256 BEFORE parsing/import. The output path must be
fresh; no network access is performed. Samples with source="manifest" are real frozen-dataset
images whose sha256 is asserted against the supplied dataset manifest; synthetic samples exercise
Image.convert("RGB").
"""
import argparse
import hashlib
import json
import pathlib
import sys

sys.dont_write_bytecode = True

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "verify"))
from recipe_guard import (  # noqa: E402
    CHECKPOINT_SHA256,
    REFERENCE_SHA256,
    load_verified_reference,
    require_absent,
    sha256_file,
    verify_input_file,
    write_exclusive_text,
)

PINNED_PILLOW = "12.3.0"
PINNED_TORCH = "2.13.0+cu130"


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--evidence', required=True)
    parser.add_argument('--evidence-sha256', required=True)
    parser.add_argument('--out', required=True)
    a = parser.parse_args()
    out_path = require_absent(a.out, '--out')
    if not out_path.parent.is_dir():
        raise SystemExit(f"output directory does not exist: {out_path.parent}")
    verify_input_file('--evidence', a.evidence, a.evidence_sha256)
    license_ref = load_verified_reference(a.reference, 'paramend_preprocess_ref')
    import torch
    from PIL import Image
    torch.set_num_threads(2)
    e = json.loads(pathlib.Path(a.evidence).read_text())
    dataset = pathlib.Path(a.dataset)
    if sha(dataset) != e['dataset_sha256']:
        raise SystemExit('dataset hash mismatch')
    features = json.loads(dataset.read_text())
    model = pathlib.Path(e['model_path'])
    reference_path = pathlib.Path(e['reference_path'])
    source_manifest = pathlib.Path(e['source_manifest'])
    if sha(model) != features['model_sha256'] or features['model_sha256'] != CHECKPOINT_SHA256:
        raise SystemExit('checkpoint hash mismatch')
    if sha(reference_path) != features['reference_sha256'] or features['reference_sha256'] != REFERENCE_SHA256:
        raise SystemExit('reference hash mismatch')
    if sha(source_manifest) != features['source_manifest_sha256']:
        raise SystemExit('manifest hash mismatch')
    if Image.__version__ != PINNED_PILLOW or torch.__version__ != PINNED_TORCH:
        raise SystemExit('runtime version differs from the reviewed pin')
    images = source_manifest.parent / 'images'
    m = license_ref
    WANT = [(640, 480), (1024, 768), (1280, 720), (390, 844)]
chosen = {}
for s in features['samples']:
    with Image.open(images / f"{s['image_sha256']}.png") as im:
        size, mode = im.size, im.mode
    if size in WANT and size not in chosen:
        chosen[size] = (s, mode)
assert len(chosen) == len(WANT), f'missing shapes {set(WANT) - set(chosen)}'


def record(mode, data, tensor, meta, label, extra):
    """Snapshot one letterbox call: geometry, Pillow resample bytes, tensor digest."""
    w0, h0 = meta['W'], meta['H']
    t = tensor.detach().contiguous()
    with Image.frombytes(mode, (w0, h0), data) as im:
        resized = im.convert('RGB').resize((meta['w'], meta['h']), Image.BILINEAR)
        resized_bytes = resized.tobytes()
        assert resized.size == (meta['w'], meta['h'])
    flat = t.numpy().reshape(-1)
    o = dict(schema_version=1)
    o.update(extra)
    o.update(
        label=label,
        source_mode=mode,
        source_shape=[w0, h0],
        source_sha256=hashlib.sha256(data).hexdigest(),
        source_hex=data.hex(),
        ratio=meta['r'],
        resized_shape=[meta['w'], meta['h']],
        reference_resized_rgb_hex=resized_bytes.hex(),
        output_shape=list(t.shape),
        expected_nchw_sha256=hashlib.sha256(t.numpy().tobytes()).hexdigest(),
        expected_stats=dict(
            min=float(flat.min()), max=float(flat.max()), mean=float(flat.mean())
        ),
    )
    assert o['output_shape'] == [1, 3, 512, 512]
    assert len(resized_bytes) == 3 * meta['w'] * meta['h']
    return o


samples = []
for size, (s, mode) in chosen.items():
    path = images / f"{s['image_sha256']}.png"
    assert sha(path) == s['image_sha256'], f'image hash mismatch {path}'
    with Image.open(path) as im:
        im.load()
        data, w0, h0, mode = im.tobytes(), im.size[0], im.size[1], im.mode
    assert (w0, h0) == size
    with Image.frombytes(mode, (w0, h0), data) as back:
        x, meta = m.Mirage.letterbox(object(), back)
    samples.append(record(mode, data, x, meta, s['id'], dict(
        source='manifest', image_sha256=s['image_sha256'], split=s['split'],
        group=s['group'], class_index=s['label'])))


def pattern(mode, w, h, fn):
    im = Image.new(mode, (w, h))
    values = [fn(x, y) for y in range(h) for x in range(w)]
    im.putdata([v if isinstance(v, int) else tuple(v) for v in values])
    return im


for im, label in (
    (pattern('RGBA', 300, 180, lambda x, y: ((x * 2) % 256, (y * 3) % 256, (x + 7 * y) % 256, (x * 5 + 3 * y) % 256)), 'synthetic-rgba-300x180'),
    (pattern('L', 160, 90, lambda x, y: ((x * 13 + y * 7) % 256),), 'synthetic-l-160x90'),
    (pattern('LA', 140, 260, lambda x, y: (((x * 7 + y * 5) % 256), ((x * 3 + y * 11) % 256))), 'synthetic-la-140x260'),
):
    w0, h0 = im.size
    data, mode = im.tobytes(), im.mode
    with Image.frombytes(mode, (w0, h0), data) as back:
        x, meta = m.Mirage.letterbox(object(), back)
    samples.append(record(mode, data, x, meta, label, dict(
        source='synthetic', image_sha256=None, split=None, group=None,
        class_index=None)))

    o = dict(
        schema_version=1,
        component='Mirage.letterbox image preprocessing',
        reference_sha256=features['reference_sha256'],
        model_sha256=features['model_sha256'],
        dataset_sha256=e['dataset_sha256'],
        canvas=512,
        canvas_fill=float(m.OPTS['canvas_fill']),
        resample='Pillow BILINEAR (8bpc integer resampler, alpha-independent)',
        pillow=Image.__version__,
        torch=torch.__version__,
        rounding='python round (half to even)',
        normalization='canvas byte / 127.5 - 1 evaluated in float32',
        producer='scripts/reference_preprocess.py',
        producer_sha256=sha256_file(__file__),
        samples=samples,
    )
    write_exclusive_text(out_path, json.dumps(o, allow_nan=False))
    print(json.dumps(dict(path=str(out_path), sha256=sha(out_path), bytes=out_path.stat().st_size, samples=[
        (s['label'][:12], s['source_mode'], s['source_shape'], s['resized_shape'], s['expected_stats']['max'])
        for s in samples])))


if __name__ == '__main__':
    main()
