#!/usr/bin/env python3
"""Compare native/browser outputs using a frozen conformance plan.

This checks runtime agreement, not model quality. Inputs may be a perception
result or a worker reply containing ``result``. Invalid data fails closed.
"""
import argparse
import hashlib
import json
import math
import struct
from pathlib import Path


def _finite(value, path='result'):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f'{path}: nonfinite number')
    if isinstance(value, dict):
        for key, item in value.items():
            _finite(item, f'{path}.{key}')
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _finite(item, f'{path}[{i}]')


def _integers(values, length, label, positive=False):
    if not isinstance(values, list) or len(values) != length:
        raise ValueError(f'{label}: expected {length} integers')
    if any(type(v) is not int or (v <= 0 if positive else v < 0) for v in values):
        raise ValueError(f'{label}: invalid integer extent')


def _box(values, label):
    if not isinstance(values, list) or len(values) != 4:
        raise ValueError(f'{label}: expected four coordinates')
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
        raise ValueError(f'{label}: expected finite coordinates')


def _mask_intervals(mask, size):
    """Validate column-major RLE; return occupied flat intervals and area."""
    _integers(mask['size'], 2, 'mask.size', positive=True)
    if mask['size'] != [size[1], size[0]]:
        raise ValueError('mask.size differs from image dimensions')
    counts = mask['counts']
    if not isinstance(counts, list) or any(type(v) is not int or v < 0 for v in counts):
        raise ValueError('mask.counts must be nonnegative integers')
    total = size[0] * size[1]
    if sum(counts) != total:
        raise ValueError('mask RLE extent differs from image dimensions')
    intervals, pos, area = [], 0, 0
    for i, count in enumerate(counts):
        if i % 2 and count:
            intervals.append((pos, pos + count))
            area += count
        pos += count
    return intervals, area


def _mask_iou(a, b, size):
    left, area_left = _mask_intervals(a, size)
    right, area_right = _mask_intervals(b, size)
    i = j = intersection = 0
    while i < len(left) and j < len(right):
        intersection += max(0, min(left[i][1], right[j][1]) - max(left[i][0], right[j][0]))
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    union = area_left + area_right - intersection
    return intersection / union if union else 1.0


def _validate(result):
    _finite(result)
    _integers(result['size'], 2, 'size', positive=True)
    if max(result['size']) > 16384 or math.prod(result['size']) > 64_000_000:
        raise ValueError('image exceeds maintained runtime pixel budget')
    for key in ('model_sha256', 'archive_sha256', 'rgb_sha256'):
        value = result[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError(f'{key}: expected SHA-256')
    if not isinstance(result['regions'], list):
        raise ValueError('regions must be an array')
    for i, region in enumerate(result['regions']):
        for key in ('box_pixels', 'box_canvas'):
            _box(region[key], f'regions[{i}].{key}')
        if type(region['score']) not in (int, float) or not math.isfinite(region['score']):
            raise ValueError(f'regions[{i}].score must be finite')
        if region['mask'] is not None:
            _mask_intervals(region['mask'], result['size'])
        if region['ocr'] is not None and not isinstance(region['ocr'].get('text'), str):
            raise ValueError(f'regions[{i}].ocr.text must be a string')


def _options(value):
    # Rust stores these fields as f32. Direct serialization emits shortest f32
    # decimals; a serde_json::Value bridge can emit the exact promoted f64.
    # Compare their f32 bits, with no new numerical tolerance.
    result = dict(value)
    for key in ('confidence', 'text_confidence'):
        if key in result:
            if type(result[key]) not in (int, float):
                raise ValueError(f'options.{key} must be numeric')
            result[key] = struct.pack('<f', result[key]).hex()
    return result


def _form_fields(left, right, tolerance):
    """Compare new form scores only under a prospectively frozen contract.

    Names, values, references and candidate token sequences stay exact. The
    frozen conformance contract has no form-score tolerance and stays exact.
    """
    score_keys = {'probability', 'conditional_probability', 'log_probability'}
    def equal(a, b, key=None):
        if key in score_keys and type(a) in (int, float) and type(b) in (int, float):
            return abs(a-b) <= tolerance
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(equal(a[k], b[k], k) for k in a)
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
        return type(a) is type(b) and a == b
    return equal(left, right)


def compare(plan, native, foreign):
    """Return explicit checks. Malformed results produce a failed report."""
    checks = []
    def check(name, passed, detail=''):
        checks.append({'check': name, 'pass': bool(passed), 'detail': detail})
    try:
        native = native.get('result', native)
        foreign = foreign.get('result', foreign)
        tol = plan['precomputed_tolerances']
        for name in ('region_scores_abs', 'box_pixels_abs', 'mask_iou'):
            value = tol[name]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f'invalid frozen tolerance: {name}')
        if tol['mask_iou'] > 1:
            raise ValueError('invalid frozen mask IoU tolerance')
        _validate(native)
        _validate(foreign)
        check('valid_result_contract', True)
        for key in ('schema_version', 'model_sha256', 'archive_sha256', 'rgb_sha256',
                    'size', 'architecture', 'tokens', 'decoded', 'terminated'):
            check(key, native[key] == foreign[key])
        if 'form_scores_abs' in tol:
            value = tol['form_scores_abs']
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError('invalid frozen form-score tolerance')
            check('fields', _form_fields(native['fields'], foreign['fields'], value))
        else:
            check('fields', native['fields'] == foreign['fields'])
        check('options', _options(native['options']) == _options(foreign['options']))
        a, b = native['regions'], foreign['regions']
        check('region_count', len(a) == len(b), f'{len(a)} vs {len(b)}')
        if len(a) == len(b):
            check('region_references', [r['reference'] for r in a] == [r['reference'] for r in b])
            check('region_kinds', [r['kind'] for r in a] == [r['kind'] for r in b])
            score = max((abs(x['score'] - y['score']) for x, y in zip(a, b)), default=0.0)
            check('region_scores_abs', score <= tol['region_scores_abs'], f'max {score:.8g} <= {tol["region_scores_abs"]}')
            box = max((abs(x['box_pixels'][k] - y['box_pixels'][k]) for x, y in zip(a, b) for k in range(4)), default=0.0)
            check('box_pixels_abs', box <= tol['box_pixels_abs'], f'max {box:.8g} <= {tol["box_pixels_abs"]}')
            mask_ious = []
            for x, y in zip(a, b):
                if (x['mask'] is None) != (y['mask'] is None):
                    mask_ious.append(0.0)
                elif x['mask'] is not None:
                    # Shapes must match before any flat-pixel comparison.
                    if x['mask']['size'] != y['mask']['size']:
                        raise ValueError('native/browser mask dimensions differ')
                    mask_ious.append(_mask_iou(x['mask'], y['mask'], native['size']))
            worst = min(mask_ious, default=1.0)
            check('mask_iou', worst >= tol['mask_iou'], f'worst {worst:.12f} >= {tol["mask_iou"]}')
            check('ocr_text', all((x['ocr'] or {}).get('text') == (y['ocr'] or {}).get('text') for x, y in zip(a, b)))
        for key in ('scene', 'entities', 'text_refs', 'relations', 'events', 'unparsed', 'integrity_errors'):
            check('scene_' + key, native['record'][key] == foreign['record'][key])
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as error:
        check('valid_result_contract', False, str(error))
    return {'schema_version': 1, 'plan': plan.get('plan_id') if isinstance(plan, dict) else None, 'checks': checks,
            'passed': bool(checks) and all(c['pass'] for c in checks)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('native', type=Path)
    parser.add_argument('foreign', type=Path)
    args = parser.parse_args(argv)
    try:
        paths = (args.plan, args.native, args.foreign)
        raw = [p.read_bytes() for p in paths]
        report = compare(*(json.loads(data) for data in raw))
        report['inputs'] = {str(p): hashlib.sha256(data).hexdigest() for p, data in zip(paths, raw)}
    except (OSError, ValueError, TypeError) as error:
        report = {'schema_version': 1, 'passed': False, 'checks': [
            {'check': 'read_inputs', 'pass': False, 'detail': str(error)}]}
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
