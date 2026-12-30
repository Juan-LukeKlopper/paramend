"""Negative controls for the maintained conformance comparator."""
import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

SPEC = importlib.util.spec_from_file_location('preview_compare', Path(__file__).with_name('compare.py'))
compare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare)


def fixture():
    plan = {'plan_id': 'preview-conformance-test', 'precomputed_tolerances': {
        'region_scores_abs': 1e-4, 'box_pixels_abs': 0.05, 'mask_iou': 0.999}}
    result = {
        'schema_version': 1, 'model_sha256': 'a' * 64, 'archive_sha256': 'b' * 64,
        'rgb_sha256': 'c' * 64, 'size': [3, 2], 'architecture': 'test', 'options': {},
        'tokens': [1], 'decoded': 'ok', 'terminated': True, 'fields': [],
        'regions': [{'reference': 8203, 'kind': 'object', 'score': 0.6,
                     'box_pixels': [0., 0., 3., 2.], 'box_canvas': [0., 0., 1., 1.],
                     'mask': {'size': [2, 3], 'counts': [1, 2, 3]}, 'ocr': None}],
        'record': {key: [] for key in ('scene', 'entities', 'text_refs', 'relations',
                                       'events', 'unparsed', 'integrity_errors')}}
    return plan, result


class ComparisonTests(unittest.TestCase):
    def assert_failure(self, mutate):
        plan, native = fixture()
        foreign = copy.deepcopy(native)
        mutate(foreign)
        self.assertFalse(compare.compare(plan, native, foreign)['passed'])

    def test_identical_and_worker_wrapper(self):
        plan, native = fixture()
        self.assertTrue(compare.compare(plan, native, {'result': native})['passed'])

    def test_plan_identifier_is_reported_and_optional(self):
        plan, native = fixture()
        report = compare.compare(plan, native, native)
        self.assertEqual(report['plan'], 'preview-conformance-test')
        no_plan_id = {key: value for key, value in plan.items() if key != 'plan_id'}
        self.assertIsNone(compare.compare(no_plan_id, native, native)['plan'])

    def test_exact_f32_option_identity(self):
        plan, native = fixture()
        native['options'] = {'text_confidence': 0.35}
        foreign = copy.deepcopy(native)
        foreign['options']['text_confidence'] = 0.3499999940395355
        self.assertTrue(compare.compare(plan, native, foreign)['passed'])
        foreign['options']['text_confidence'] = 0.35001
        self.assertFalse(compare.compare(plan, native, foreign)['passed'])

    def test_zero_regions(self):
        plan, native = fixture()
        native['regions'] = []
        self.assertTrue(compare.compare(plan, native, native)['passed'])

    def test_frozen_numeric_tolerances(self):
        plan, native = fixture()
        foreign = copy.deepcopy(native)
        foreign['regions'][0]['score'] += 0.00009
        foreign['regions'][0]['box_pixels'][0] += 0.049
        self.assertTrue(compare.compare(plan, native, foreign)['passed'])
        foreign['regions'][0]['score'] += 0.00002
        self.assertFalse(compare.compare(plan, native, foreign)['passed'])
        self.assert_failure(lambda d: d['regions'][0]['box_pixels'].__setitem__(0, 0.051))

    def test_input_identity_and_dimensions(self):
        self.assert_failure(lambda d: d.__setitem__('rgb_sha256', 'd' * 64))
        self.assert_failure(lambda d: d.__setitem__('size', [2, 3]))
        self.assert_failure(lambda d: d.__setitem__('size', [0, 2]))
        self.assert_failure(lambda d: d.__setitem__('size', [16384, 16384]))
        self.assert_failure(lambda d: d.__setitem__('options', {'masks': False}))

    def test_all_box_extents_and_nonfinite_values(self):
        for key in ('box_pixels', 'box_canvas'):
            for value in ([1, 2, 3], [1, 2, 3, 4, 5], [1, 2, 3, float('nan')]):
                self.assert_failure(lambda d, k=key, v=value: d['regions'][0].__setitem__(k, v))
        self.assert_failure(lambda d: d['regions'][0].__setitem__('score', float('inf')))

    def test_mask_extent_and_integer_controls(self):
        for counts in ([1, 2, 2], [1, 2, 4], [-1, 2, 5], [True, 2, 3], [1.0, 2, 3]):
            self.assert_failure(lambda d, v=counts: d['regions'][0]['mask'].__setitem__('counts', v))
        self.assert_failure(lambda d: d['regions'][0]['mask'].__setitem__('size', [3, 2]))
        self.assert_failure(lambda d: d['regions'][0].__setitem__('mask', None))

    def test_mask_intersection_and_zero_area(self):
        self.assertEqual(compare._mask_iou({'size': [2, 3], 'counts': [1, 2, 3]},
                                         {'size': [2, 3], 'counts': [2, 2, 2]}, [3, 2]), 1 / 3)
        self.assertEqual(compare._mask_iou({'size': [2, 3], 'counts': [6]},
                                         {'size': [2, 3], 'counts': [6]}, [3, 2]), 1.)
        self.assert_failure(lambda d: d['regions'][0]['mask'].__setitem__('counts', [2, 2, 2]))

    def test_malformed_result(self):
        plan, native = fixture()
        for value in ({}, [], {'result': None}):
            self.assertFalse(compare.compare(plan, native, value)['passed'])

    def test_cli_failure_exit_and_hash_receipts(self):
        plan, native = fixture()
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ('plan.json', 'native.json', 'foreign.json')]
            for path, value in zip(paths, (plan, native, native)):
                path.write_text(json.dumps(value))
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(compare.main(list(map(str, paths))), 0)
            self.assertEqual(len(json.loads(out.getvalue())['inputs']), 3)
            native['terminated'] = False
            paths[2].write_text(json.dumps(native))
            with redirect_stdout(io.StringIO()):
                self.assertEqual(compare.main(list(map(str, paths))), 1)
            paths[2].write_text('{')
            with redirect_stdout(io.StringIO()):
                self.assertEqual(compare.main(list(map(str, paths))), 1)


if __name__ == '__main__':
    unittest.main()
