import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import annotation_paths as storage
import annotate_vessels as app
from ir_bscan_proposals import (filename_pixel_scale, load_model_ilm, vessel_ovals,
                                limit_oval_to_onl, clip_label_mask_to_onl)
from ir_vessel_label_gui import save_ir_label_outputs
from train_unet import collect_training_pairs, VesselDataset


class AnnotationWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name, value in (
            ('ANNOTATIONS_DIR', self.root / 'Annotations'),
            ('LEGACY_TRAINING_DIR', self.root / 'Training'),
            ('LEGACY_IR_DIR', self.root / 'IR_Annotations'),
        ):
            guard = patch.object(storage, name, value)
            guard.start()
            self.addCleanup(guard.stop)

    def legacy_file(self, folder, name, data=b'old'):
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        path.write_bytes(data)
        return path

    def test_migration_separates_volumes_and_preserves_newer_edits(self):
        original = self.legacy_file(storage.LEGACY_TRAINING_DIR / 'masks', 'one_bscan_0000_label_mask.png')
        self.legacy_file(storage.LEGACY_TRAINING_DIR / 'masks', 'two_bscan_0000_label_mask.png')
        one = storage.prepare_volume_outputs('one.E2E')
        target = one / 'masks' / original.name
        self.assertEqual(target.read_bytes(), b'old')
        self.assertTrue(original.exists())
        self.assertFalse((one / 'masks' / 'two_bscan_0000_label_mask.png').exists())
        target.write_bytes(b'edited')
        os.utime(target, ns=(original.stat().st_atime_ns, original.stat().st_mtime_ns + 1000000))
        storage.prepare_volume_outputs('one.E2E')
        self.assertEqual(target.read_bytes(), b'edited')
        original.write_bytes(b'saved by older running app')
        os.utime(original, ns=(target.stat().st_atime_ns, target.stat().st_mtime_ns + 1000000))
        storage.prepare_volume_outputs('one.E2E')
        self.assertEqual(target.read_bytes(), original.read_bytes())

    def test_ir_save_and_prior_annotation_count_use_volume_folder(self):
        scan = 'volume[1].E2E'
        folder = storage.prepare_volume_outputs(scan)
        Image.new('L', (8, 8), 1).save(folder / 'masks' / 'volume[1]_bscan_0000_label_mask.png')
        Image.new('L', (8, 8), 1).save(folder / 'masks' / 'volume[1]_bscan_0000_only_ir_label_mask.png')
        saved = save_ir_label_outputs(scan, np.zeros((8, 8)), np.ones((8, 8)), {})
        self.assertEqual(saved['label_mask'].parent, folder / 'IR_Annotations')
        self.assertEqual(app._e2e_prior_annotation_counts(scan), (True, 1))

    def test_training_prefers_volume_copy_without_duplicates(self):
        scan = 'one.E2E'
        folder = storage.prepare_volume_outputs(scan)
        name = 'one_bscan_0000'
        for images, masks in (
            (folder / 'Annotated_Bscan', folder / 'masks'),
            (storage.LEGACY_TRAINING_DIR / 'Annotated_Bscan', storage.LEGACY_TRAINING_DIR / 'masks'),
        ):
            images.mkdir(parents=True, exist_ok=True)
            masks.mkdir(parents=True, exist_ok=True)
            Image.new('L', (16, 16), 80).save(images / f'{name}.png')
            Image.new('L', (16, 16), 2).save(masks / f'{name}_label_mask.png')
        images = str(storage.LEGACY_TRAINING_DIR / 'Annotated_Bscan')
        masks = str(storage.LEGACY_TRAINING_DIR / 'masks')
        pairs = collect_training_pairs(images, masks, storage.ANNOTATIONS_DIR)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(Path(pairs[0][0]).parent, folder / 'Annotated_Bscan')
        dataset = VesselDataset(images, masks, size=16, augment=False, volume_root=storage.ANNOTATIONS_DIR)
        image, mask = dataset[0]
        self.assertEqual(tuple(image.shape), (1, 16, 16))
        self.assertEqual(set(mask.numpy().ravel()), {2})

    def test_back_to_ir_saves_then_returns_to_same_scan(self):
        for confirmed in (True, False):
            with self.subTest(confirmed=confirmed):
                annotator = app.VesselAnnotator.__new__(app.VesselAnnotator)
                annotator.root = Mock()
                annotator._e2e_geo = {'path': 'one.E2E'}
                annotator.idx = 3
                annotator.ellipses = [{'bbox': (1, 2, 5, 8), 'label': 'a', 'only_ir': False}]
                for method in ('_leave_current', '_load_ir_label_mask', '_update_thumbnails', '_redraw', '_update_status'):
                    setattr(annotator, method, Mock())
                annotator.info_var = Mock()
                with patch('ir_vessel_label_gui.run_ir_vessel_label_gui', return_value=confirmed) as ir:
                    annotator.back_to_ir()
                ir.assert_called_once_with('one.E2E')
                annotator._leave_current.assert_called_once()
                annotator.root.deiconify.assert_called_once()
                annotator._load_ir_label_mask.assert_called_once()
                self.assertEqual(annotator.idx, 3)
                self.assertEqual(annotator.ellipses[0]['bbox'], (1, 2, 5, 8))

    def test_saved_empty_annotations_are_not_reproposed(self):
        annotator = app.VesselAnnotator.__new__(app.VesselAnnotator)
        annotator.mask_dir = str(storage.prepare_volume_outputs('one.E2E') / 'masks')
        annotator._restart_all = False
        path = Path(annotator._annotation_path_for_fname('one_bscan_0000.png'))
        path.write_text(json.dumps({'ellipses': []}))
        annotator._ir_proposals_for_fname = Mock()
        self.assertEqual(annotator._ellipses_for_first_load('one_bscan_0000.png'), [])
        annotator._ir_proposals_for_fname.assert_not_called()

    def test_filename_scale_uses_width_and_not_between_scan_spacing(self):
        lateral, axial = filename_pixel_scale('scan_HS_fast_6mm_20deg_25_251um_horizontal_9.E2E', 512)
        self.assertAlmostEqual(lateral, 6000 / 512)
        self.assertEqual(axial, 3.87)
        self.assertEqual(filename_pixel_scale('scan_11.5_126um.E2E', 768), (11.5, 3.87))
        with self.assertRaises(ValueError):
            filename_pixel_scale('no_scale.E2E', 512)

    def test_proposals_fit_independent_axes_with_ilm_top_and_onl_limit(self):
        mask = np.zeros((80, 200), dtype=np.uint8)
        mask[:, 40:50] = 1
        mask[:, 110:116] = 2
        mask[:, 160:164] = 3
        ilm = np.full(200, 25.0)
        lower = np.full(200, 100.0)
        probability = np.zeros((160, 200))
        probability[26:40, 40:50] = 0.9
        probability[26:70, 110:116] = 0.9
        probability[26:35, 160:164] = 0.9
        ovals = vessel_ovals(mask, (0, 30, 199, 30), ilm, (200, 160), (11.61, 3.87),
                             onl_lower=lower, vessel_probability=probability)
        self.assertEqual([ann['label'] for ann in ovals], ['a', 'v', 'u'])
        for ann, diameter in zip(ovals, (10, 6, 4)):
            left, top, right, bottom = ann['bbox']
            self.assertAlmostEqual(right - left, diameter, delta=0.5)
            self.assertEqual(top, 25)
            self.assertLessEqual(bottom, 100)
        self.assertGreater(ovals[1]['bbox'][3]-25, ovals[0]['bbox'][3]-25)
        reverse = vessel_ovals(mask, (199, 30, 0, 30), ilm, (200, 160), (11.61, 3.87),
                               onl_lower=lower, vessel_probability=probability[:, ::-1])
        self.assertEqual([ann['label'] for ann in reverse], ['u', 'v', 'a'])
        ilm[35:55] = np.nan
        self.assertEqual(len(vessel_ovals(mask, (0, 30, 199, 30), ilm, (200, 160), (11.61, 3.87),
                                          onl_lower=lower, vessel_probability=probability)), 2)

    def test_ilm_cache_uses_model_and_invalidates_on_source_change(self):
        scan = self.root / 'one.E2E'
        scan.write_bytes(b'scan')
        checkpoint = self.root / 'weights.pt'
        checkpoint.write_bytes(b'weights')
        data = np.zeros((2, 10, 20))
        inference = Mock(return_value={'ilm': np.full((2, 20), 4.0), 'elm': np.full((2,20),8.0)})
        module = Mock(find_checkpoint=Mock(return_value=checkpoint), infer_layer_surfaces=inference)
        with patch('ir_bscan_proposals._add_morphoct_paths'), patch.dict('sys.modules', {'layer_model_inference': module}):
            output = storage.volume_output_dir(scan)
            first = load_model_ilm(scan, data, output, (10, 3.87))
            second = load_model_ilm(scan, data, output, (10, 3.87))
            np.testing.assert_equal(first, second)
            self.assertEqual(inference.call_count, 1)
            scan.write_bytes(b'updated source')
            load_model_ilm(scan, data, output, (10, 3.87))
            self.assertEqual(inference.call_count, 2)

    def test_oblique_crossing_uses_transverse_diameter(self):
        yy, xx = np.mgrid[:200, :300]
        mask = (np.abs(yy - (0.15 * xx + 60)) <= 4).astype(np.uint8)
        probability = np.zeros((200,300))
        probability[26:40,130:139] = 0.9
        ovals = vessel_ovals(mask, (0, 80, 299, 80), np.full(300, 25.0), (300, 200), (11.61, 3.87),
                             onl_lower=np.full(300,100.0), vessel_probability=probability)
        self.assertEqual(len(ovals), 1)
        left, top, right, bottom = ovals[0]['bbox']
        self.assertGreaterEqual(right - left, 7)
        self.assertLessEqual(right - left, 11)
        self.assertLess(bottom-top, 20)
        self.assertEqual(top, 25)

    def test_ir_edit_does_not_rewrite_done_bscans_and_future_gets_proposals(self):
        folder = storage.prepare_volume_outputs('one.E2E')
        done = folder / 'masks' / 'one_bscan_0000_annotations.json'
        saved = [{'bbox': [1, 2, 5, 8], 'label': 'a', 'only_ir': False}]
        done.write_text(json.dumps({'ellipses': saved}))
        before = done.read_bytes(), done.stat().st_mtime_ns
        legacy = self.legacy_file(storage.LEGACY_TRAINING_DIR / 'masks', done.name, b'would overwrite saved edits')
        os.utime(legacy, ns=(done.stat().st_atime_ns, done.stat().st_mtime_ns + 1000000))
        save_ir_label_outputs('one.E2E', np.zeros((8, 8)), np.full((8, 8), 2), {})
        self.assertEqual((done.read_bytes(), done.stat().st_mtime_ns), before)

        annotator = app.VesselAnnotator.__new__(app.VesselAnnotator)
        annotator.mask_dir = str(folder / 'masks')
        annotator._restart_all = False
        annotator.modify_mode = Mock()
        annotator.info_var = Mock()
        new = [{'bbox': (10, 25, 18, 49), 'label': 'v', 'only_ir': False}]
        annotator._ir_proposals_for_fname = Mock(return_value=new)
        self.assertEqual(annotator._ellipses_for_first_load('one_bscan_0000.png')[0]['label'], 'a')
        annotator._ir_proposals_for_fname.assert_not_called()
        self.assertEqual(annotator._ellipses_for_first_load('one_bscan_0001.png'), new)
        self.assertEqual((done.read_bytes(), done.stat().st_mtime_ns), before)


    def test_free_axes_and_curved_onl_constraint(self):
        lower = 70 + 0.04 * (np.arange(200)-100)
        for bbox in ((80,20,100,30), (80,20,100,60), (80,20,100,150)):
            x1,y1,x2,y2 = limit_oval_to_onl(bbox,lower,(200,160))
            self.assertEqual((x1,y1,x2), bbox[:3])
            xs=np.arange(int(np.ceil(x1)),int(np.floor(x2))+1)
            bottoms=(y1+y2)/2 + (y2-y1)/2*np.sqrt(np.clip(1-((xs-(x1+x2)/2)/((x2-x1)/2))**2,0,1))
            self.assertTrue(np.all(bottoms <= lower[xs]+1e-10))
        short=limit_oval_to_onl((80,20,100,30),lower,(200,160))
        tall=limit_oval_to_onl((80,20,100,60),lower,(200,160))
        self.assertNotEqual(short[3]-short[1], tall[3]-tall[1])
        moved=limit_oval_to_onl((80,100,100,130),lower,(200,160),translate=True)
        self.assertAlmostEqual(moved[3]-moved[1],30)
        lower[90]=np.nan
        self.assertIsNone(limit_oval_to_onl((80,20,100,30),lower,(200,160)))

    def test_saved_mask_has_no_pixels_below_onl(self):
        mask=Image.new('L',(20,30),6)
        lower=np.linspace(10.2,20.7,20)
        result=np.array(clip_label_mask_to_onl(mask,lower))
        allowed=np.arange(30)[:,None] <= lower
        self.assertTrue(np.all(result[~allowed]==0))
        self.assertTrue(np.all(result[allowed]==6))

    def test_fit_current_keeps_labels_and_other_scans(self):
        annotator = app.VesselAnnotator.__new__(app.VesselAnnotator)
        annotator.orig_img = Image.new('L', (512, 496))
        annotator.ellipses = [
            {'bbox': (10, 20, 20, 30), 'label': 'a', 'only_ir': False},
            {'bbox': (40, 50, 45, 90), 'label': 'v', 'only_ir': True},
        ]
        annotator._unsaved = False
        annotator._redraw = Mock()
        annotator._update_status = Mock()
        annotator.info_var = Mock()
        annotator.images=['one_bscan_0000.png']
        annotator.idx=0
        proposed=[{'bbox':(11,20,19,29)},{'bbox':(41,50,44,80)}]
        annotator._ir_proposals_for_fname=Mock(return_value=proposed)
        annotator._limit_edit_bbox=Mock(side_effect=lambda bbox: bbox)
        annotator._ellipse_history = {0: [{'bbox': (1, 2, 3, 4)}]}
        previous = json.dumps(annotator._ellipse_history)
        annotator.fit_current_vessels()
        for ann, expected_width, expected_top in zip(annotator.ellipses, (8, 3), (20, 50)):
            x1, y1, x2, y2 = ann['bbox']
            self.assertEqual(x2 - x1, expected_width)
            self.assertEqual(y1, expected_top)
        self.assertEqual([a['label'] for a in annotator.ellipses],['a','v'])
        self.assertTrue(annotator.ellipses[1]['only_ir'])
        self.assertEqual(json.dumps(annotator._ellipse_history), previous)
        self.assertTrue(annotator._unsaved)

    def test_not_on_ir_flag_keeps_class_value_and_marks_ir(self):
        annotator = app.VesselAnnotator.__new__(app.VesselAnnotator)
        both = annotator._normalize_ellipse({'bbox': (0, 0, 4, 4), 'label': 'a',
                                             'only_ir': True, 'not_on_ir': True})
        self.assertTrue(both['only_ir'])
        self.assertFalse(both['not_on_ir'])
        self.assertFalse(annotator._normalize_ellipse({'bbox': (0, 0, 4, 4)})['not_on_ir'])
        anns = [{'bbox': (2, 2, 8, 8), 'label': 'v', 'only_ir': False, 'not_on_ir': True}]
        mask = np.array(annotator._build_label_mask_for_annotations((12, 12), anns))
        self.assertEqual(set(np.unique(mask)), {0, 2})
        annotator._ir_img = Image.new('L', (100, 100))
        annotator.orig_img = Image.new('L', (20, 10))
        annotator.images = ['one_bscan_0000.png']
        annotator.idx = 0
        annotator._e2e_geo = None
        annotator.ellipses = anns + [{'bbox': (12, 2, 16, 8), 'label': 'a'}]
        annotator._bscan_x_to_ir_xy = Mock(side_effect=lambda x: (x * 5.0, 50.0))
        self.assertEqual(annotator._not_on_ir_ir_points(), [(25.0, 50.0, 'v', True)])

    def test_ir_continuity_bridges_gap_but_not_isolated_speck(self):
        from ir_vessel_label_gui import continuity_boost
        prob = np.zeros((60, 80), np.float32)
        prob[30, 5:35] = 0.8       # vessel ...
        prob[30, 41:75] = 0.8      # ... with a 6 px gap
        prob[10, 40] = 0.9         # isolated speck
        out = continuity_boost(prob)
        self.assertGreater(out[30, 38], 0.3)
        self.assertLess(out[10, 30:39].max(), 0.05)
        self.assertLess(out[5:8, 38].max(), 0.05)
        self.assertTrue(np.all(out >= prob))

    def test_navigation_history_uses_saved_onl_constrained_coordinates(self):
        annotator=app.VesselAnnotator.__new__(app.VesselAnnotator)
        annotator.idx=0
        annotator._ellipse_history={}
        annotator.ellipses=[{'bbox':(10,20,20,100),'label':'a'}]
        def save_with_cap():
            annotator.ellipses=[{'bbox':(10,20,20,70),'label':'a'}]
            return True
        annotator._autosave_if_needed=Mock(side_effect=save_with_cap)
        self.assertTrue(annotator._leave_current())
        self.assertEqual(annotator._ellipse_history[0][0]['bbox'][3],70)
        previous=dict(annotator._ellipse_history)
        annotator.idx=1
        annotator._autosave_if_needed=Mock(return_value=False)
        self.assertFalse(annotator._leave_current())
        self.assertEqual(annotator._ellipse_history,previous)


if __name__ == '__main__':
    unittest.main()
