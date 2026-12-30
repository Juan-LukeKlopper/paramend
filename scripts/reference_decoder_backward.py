#!/usr/bin/env python3
"""Independent derivatives through pinned Oasis full-sequence Mirage.

Attribution/modification notice: this recipe executes or restates parts of the pinned Oasis
reference (revision 3d7967510c10fcdbca48a6ab325287ce3307d9fb; reference.py SHA-256
ce84a5da7016d141269ecce6bcb4eabcfcaada74a2ff189856a4e94c3913ff62, and/or oasis.cpp SHA-256
23c41188f4d24133a196c8b97dcae66d07365dd11f11b42bf0a76932e5318e6f), Apache-2.0 (see
LICENSES/Apache-2.0.txt). Changes: fixture/harness code with explicit bounds, verified inputs and
exclusive outputs; upstream arithmetic follows the pinned reference.

Outputs are numerical fixtures, not independent task annotations or learning. The original source
is loaded unchanged. Gradients include one tied embedding.
"""
import argparse
import hashlib
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "verify"))
from recipe_guard import (  # noqa: E402
    load_verified_reference,
    require_absent,
    sha256_file,
    verify_checkpoint,
    verify_input_file,
)

SEMANTIC_SHAPES_SHA256 = "e474998b3aac26d5f802a3a6a808b278a9e3a9eb1feb0ab2bea58f388ef91656"


def choice_prefix(manifest, vocab, tokenizer, reverse=False):
    """Serialize the maintained single-choice contract, independent of Rust."""
    fields = manifest['fields']
    assert len(fields) == 1 and fields[0]['type'] == 'choice'
    field = fields[0]
    name = field['name']
    assert name and len(name) <= 40 and all(c.isascii() and (c.isalnum() or c == '_') for c in name)
    choices = list(field['choices'])
    assert choices and len(set(choices)) == len(choices)
    assert all(c and c != '-' and not any(x in c for x in '|;\n<>') for c in choices)
    if reverse:
        choices.reverse()
    text = '? ' + name + '=' + '|'.join(choices) + '\n' + name + '='
    return [vocab.bos, vocab.lang_ids['en']] + tokenizer.encode(text)


def supplied_regions(meta):
    """Original independent supplied box and original stride-eight centre cell."""
    box = meta['box_canvas']
    assert box is not None and len(box) == 4
    assert 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1
    cell = [min(63, int((box[1] + box[3]) * 32)),
            min(63, int((box[0] + box[2]) * 32))]
    return [dict(box=box, cell=cell)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--capture')
    p.add_argument('--capture-sha256')
    p.add_argument('--output', required=True)
    p.add_argument('--semantic-shapes', required=True,
                   help='verified crates/paramend/src/semantic_shapes.json path')
    p.add_argument('--length', type=int, default=12)
    p.add_argument('--repeated', action='store_true')
    p.add_argument('--seed', type=int)
    p.add_argument('--unsaturated-gates', action='store_true')
    p.add_argument('--finite-difference', action='store_true')
    p.add_argument('--features')
    p.add_argument('--features-sha256')
    p.add_argument('--metadata')
    p.add_argument('--metadata-sha256')
    p.add_argument('--manifest')
    p.add_argument('--manifest-sha256')
    p.add_argument('--archive')
    p.add_argument('--archive-sha256')
    p.add_argument('--supplied-region', action='store_true')
    p.add_argument('--reverse-candidates', action='store_true')
    p.add_argument('--selected', action='append', help='Exact trainable tensor name; repeat for multiple names')
    a = p.parse_args()
    assert a.capture or a.features, 'capture or independently labelled connected features required'
    assert not pathlib.Path(a.output + '.json').exists(), 'refusing to replace fixture'
    assert not pathlib.Path(a.output + '.safetensors').exists(), 'refusing to replace gradients'
    assert not (a.features and a.finite_difference), 'connected-memory finite differences require its full objective'
    assert not a.features or (a.metadata and a.manifest and a.archive)
    assert not a.features or a.seed is None, 'do not perturb independently annotated targets'
    verify_checkpoint(a.checkpoint)
    verify_input_file('--semantic-shapes', a.semantic_shapes, SEMANTIC_SHAPES_SHA256)
    if a.capture:
        if not a.capture_sha256:
            raise SystemExit('--capture requires --capture-sha256')
        verify_input_file('--capture', a.capture, a.capture_sha256)
    for label, value, sha in (
        ('--features', a.features, a.features_sha256),
        ('--metadata', a.metadata, a.metadata_sha256),
        ('--manifest', a.manifest, a.manifest_sha256),
        ('--archive', a.archive, a.archive_sha256),
    ):
        if value:
            if not sha:
                raise SystemExit(f'{label} requires an explicit reviewed SHA-256 option')
            verify_input_file(label, value, sha)
    r = load_verified_reference(a.reference, 'mirage_reference')
    import torch
    from safetensors.torch import save_file, load_file
    torch.set_num_threads(1)
    sha = lambda path: sha256_file(pathlib.Path(path))
    c = (json.loads(pathlib.Path(a.capture).read_text()) if a.capture else
         dict(checkpoint_sha256='6ba97c5c1bef661c9b0c80782135682b38b4312fb33e0b645c93c10604bb16cd',
              prefix=[], generated=[]))
    assert sha(a.checkpoint) == c['checkpoint_sha256']
    m = r.Mirage(a.checkpoint)
    shapes = json.loads(pathlib.Path(a.semantic_shapes).read_text())
    for name in shapes:
        m.p[name] = m.p[name].detach().requires_grad_(a.selected is None or name in a.selected)
    overrides = {}
    if a.unsaturated_gates:
        for name, vals in [('stack/layers/block/attn_gate', [-2.,-1.,-.5,0.,.25,.5,1.,2.]), ('stack/layers/block/cross_gate', [2.,1.,.5,.25,0.,-.5,-1.,-2.])]:
            overrides[name] = vals
            m.p[name] = torch.tensor(vals).requires_grad_(True)
    m.T = m.p['embedding/embedding']
    tokens = (c['prefix'] + c['generated'])[:a.length]
    if a.repeated:
        tokens = [2, 8192] + [17] * (a.length - 2)
    targets = tokens[1:] + [1]
    # Imperfect, non-saturated targets. This is a derivative fixture, not a quality task.
    for i in range(2, len(targets), 3):
        targets[i] = 42 + i
    if a.seed is not None:
        import numpy as np
        rng = np.random.default_rng(a.seed)
        targets = rng.integers(4, 8192, len(tokens)).tolist()
        targets[-1] = 1
    extra = {}
    supervised = [True] * len(tokens)
    allowed = [True] * 8299
    if a.features:
        f = load_file(a.features)
        meta = json.loads(pathlib.Path(a.metadata).read_text())
        manifest = json.loads(pathlib.Path(a.manifest).read_text())
        sample = next(x for x in manifest['records'] if pathlib.Path(a.features).stem == x['id'])
        for name in ['pe_gate', 'slot_norm/scale', 'slot_pool/kernel', 'slot_proj/kernel']:
            m.p[name] = m.p[name].detach().requires_grad_(a.selected is None or name in a.selected)
            shapes[name] = list(m.p[name].shape)
        e = f['E'].reshape(1,256,512).requires_grad_(True)
        d = f['D'].requires_grad_(True)
        enc = dict(E=e, D=d, valid=torch.tensor([(i//16 < (meta['h']+31)//32 and i%16 < (meta['w']+31)//32) for i in range(256)]))
        proposals = lambda rows: [dict(box=x['bbox'], cell=x['cell']) for x in rows]
        vocab = r.vocab_of(r.Archive(a.archive))
        objects = supplied_regions(meta) if a.supplied_region else proposals(meta['objects'])
        texts = [] if a.supplied_region else proposals(meta['texts'])
        memory, valid, refs = r.Mirage.memory.__wrapped__(m, enc, objects, texts, vocab)
        memory.retain_grad()
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        from reference_compact_probe import semantic_tokenizer
        tokenizer = semantic_tokenizer(vocab)
        prefix = choice_prefix(manifest, vocab, tokenizer, a.reverse_candidates)
        answer = tokenizer.encode(sample['answer']) + [vocab.eos]
        seq = prefix + answer
        tokens, targets = seq[:-1], seq[1:]
        supervised = [i+1 >= len(prefix) for i in range(len(tokens))]
        for i in vocab.lang_ids.values(): allowed[i] = False
        allowed[8203:] = [False] * 96
        for i in refs: allowed[i] = True
        extra = dict(features_name=pathlib.Path(a.features).name, features_sha256=sha(a.features),
                     metadata=meta, encoded_gradient=True, manifest_sha256=sha(a.manifest),
                     archive_sha256=sha(a.archive), sample_id=sample['id'],
                     supplied_region=a.supplied_region, reversed_candidates=a.reverse_candidates)
    else:
        memory = torch.tensor(c['memory'])
        if a.seed is not None:
            memory = memory + torch.tensor(rng.normal(0, .001, memory.shape), dtype=torch.float32)
        memory = memory.requires_grad_(True)
        valid = torch.tensor(c['valid'])
    start = time.perf_counter()
    logits = r.decoder_forward(m, memory, valid, torch.tensor(tokens))
    loss = torch.nn.functional.cross_entropy(logits[torch.tensor(supervised)].masked_fill(~torch.tensor(allowed)[None], -float('inf')), torch.tensor(targets)[torch.tensor(supervised)])
    forward_s = time.perf_counter() - start
    start = time.perf_counter()
    loss.backward()
    backward_s = time.perf_counter() - start
    if a.selected is not None:
        assert set(a.selected).issubset(shapes), 'unknown selected parameter'
    tensors = {name: (m.p[name].grad.detach().contiguous() if m.p[name].grad is not None
                      else torch.zeros_like(m.p[name])) for name in shapes}
    tensors['memory'] = memory.grad.detach().contiguous()
    tensors['logits'] = logits.detach().contiguous()
    if a.features:
        tensors['E'] = e.grad.detach().contiguous() if e.grad is not None else torch.zeros_like(e)
        tensors['D'] = d.grad.detach().contiguous() if d.grad is not None else torch.zeros_like(d)
    assert all(torch.isfinite(t).all() for t in tensors.values())
    save_file(tensors, a.output + '.safetensors')
    differences = []
    if a.finite_difference:
        # FP64 end-to-end central differences, using the original equations.
        # Fixed RoPE angles remain the reference's original FP32 constants.
        m.p = {name: value.detach().double() for name, value in m.p.items()}
        m.T = m.p['embedding/embedding']
        mem64 = memory.detach().double()
        labels = torch.tensor(targets)
        for name in list(shapes) + ['memory']:
            grad = tensors[name]
            index = int(grad.abs().reshape(-1).argmax())
            parameter = mem64 if name == 'memory' else m.p[name]
            old = float(parameter.reshape(-1)[index])
            step = 1e-5 * (1 + abs(old))
            losses = []
            for sign in (-1, 1):
                parameter.reshape(-1)[index] = old + sign * step
                lg = r.decoder_forward(m, mem64, valid, torch.tensor(tokens))
                losses.append(float(torch.nn.functional.cross_entropy(lg, labels)))
            parameter.reshape(-1)[index] = old
            numerical = (losses[1] - losses[0]) / (2 * step)
            analytic = float(grad.reshape(-1)[index])
            absolute = abs(analytic - numerical)
            relative = absolute / max(abs(analytic), abs(numerical), 1e-12)
            differences.append(dict(name=name, index=index, epsilon=step, analytic=analytic,
                                    numerical=numerical, absolute=absolute, relative=relative,
                                    verified=relative < .003 or absolute < 1e-6))
        assert all(d['verified'] for d in differences), differences
    out = dict(**extra, selected_parameters=a.selected, parameter_overrides=overrides, supervised=supervised, allowed=allowed, finite_differences=differences, checkpoint_sha256=sha(a.checkpoint), reference_sha256=sha(a.reference),
               capture_sha256=sha(a.capture) if a.capture else None, gradient_sha256=sha(a.output + '.safetensors'),
               tokens=tokens, targets=targets, memory=memory.detach().tolist(), valid=valid.tolist(),
               loss=float(loss.detach()), forward_seconds=forward_s, backward_seconds=backward_s,
               torch_version=torch.__version__, repeated=a.repeated, seed=a.seed,
               scope='explicit unsaturated residual-gate derivative control; original equations, changed gate values; no pretrained forward/quality claim' if overrides else 'controlled derivative fixture; no real-data quality or learning claim')
    with pathlib.Path(a.output + '.json').open('x', encoding='utf-8') as handle:
        handle.write(json.dumps(out, indent=2) + '\n')
    print(json.dumps({k:v for k,v in out.items() if k not in ('memory','valid')}, indent=2))


if __name__ == '__main__':
    main()
