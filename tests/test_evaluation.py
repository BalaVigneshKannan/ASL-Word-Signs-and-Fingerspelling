import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from asl.evaluation import audit_records, edit_counts, read_recording, replay_recording, wilson
from collect_test import make_plan, save_recording
from decoder_study import decode, probability_stream, sentence_stream
from asl.evaluation import DEFAULT_MODEL


class EvaluationTests(unittest.TestCase):
    def test_edit_alignment_and_empty_cases(self):
        self.assertEqual(edit_counts(["A", "B"], ["A", "C"])["substitutions"], 1)
        self.assertEqual(edit_counts(["A"], [])["deletions"], 1)
        self.assertEqual(edit_counts(["A"], ["A", "B"])["insertions"], 1)
        self.assertEqual(edit_counts([], ["A"])["insertions"], 1)
        self.assertIsNone(edit_counts([], [])["wer"])

    def test_wilson_known_example(self):
        low, high = wilson(35, 52)
        self.assertAlmostEqual(low, .538, places=3)
        self.assertAlmostEqual(high, .785, places=3)
        self.assertLess(wilson(50, 50)[0], 1)

    def test_casefolded_training_ids_and_duplicates(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            audit_records([{"sha256": "x", "signer": "wl115"}], {"signers": ["WL115"]})
        with self.assertRaisesRegex(ValueError, "Identical"):
            audit_records([{"sha256": "x", "signer": "new"}]*2, {"signers": []})
        audit = audit_records([{"sha256": "x", "signer": "new"}], {"signers": ["old"]})
        self.assertIn("not independently verifiable", audit["historical_training_clip_overlap"])

    def test_save_read_and_tracking_failure_retained(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "HELLO" / "trial.npz"
            frames = [{"hands": {}, "pose": None} for _ in range(60)]
            self.assertEqual(save_recording(path, frames, np.arange(60)*33, "HELLO", "new", 640, 480, False), 0)
            record = read_recording(path, ["HELLO"])
            self.assertEqual(len(record["right"]), 60)
            self.assertFalse(record["right_ok"].any())
            with self.assertRaises(FileExistsError):
                save_recording(path, frames, np.arange(60)*33, "HELLO", "new", 640, 480, False)
            with self.assertRaisesRegex(ValueError, "unsupported"):
                read_recording(path, ["OTHER"])

    def test_replay_scores_entire_output_and_end_boundary(self):
        class Stub:
            classes = ["HELLO", "REST"]
            def reset(self):
                self.count = 0
            def push(self, result):
                self.count += 1
                return np.array([.9, .1]), 0, 0
            def hands_recent(self):
                return True
        record = {"right": np.zeros((30,21,3)), "left": np.zeros((30,21,3)),
                  "pose": np.zeros((30,33,4)), "right_ok": np.zeros(30,bool),
                  "left_ok": np.zeros(30,bool), "pose_ok": np.zeros(30,bool),
                  "left_handed": False, "width": 640, "height": 480}
        self.assertEqual(replay_recording(record, Stub()), ["HELLO"])

    def test_plan_is_balanced_reproducible_and_not_recorded(self):
        a = make_plan(DEFAULT_MODEL, "new_test_participant", 3, 2026)
        b = make_plan(DEFAULT_MODEL, "new_test_participant", 3, 2026)
        self.assertEqual(len(a["trials"]), 63)
        self.assertEqual(a["trials"], b["trials"])
        self.assertTrue(all(t["status"] == "pending" for t in a["trials"]))
        for label in a["word_classes"]:
            self.assertEqual(sum(t["label"] == label for t in a["trials"]), 3)

    def test_invalid_coordinates_and_synthetic_inputs_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "HELLO" / "fixture.npz"
            save_recording(path, [{"hands": {}, "pose": None}], [0], "HELLO", "new", 640, 480, False)
            with np.load(path, allow_pickle=False) as z:
                payload = {key: z[key].copy() for key in z.files}
            payload["synthetic"] = True
            np.savez_compressed(path, **payload)
            with self.assertRaisesRegex(ValueError, "synthetic"):
                read_recording(path, ["HELLO"])
            self.assertTrue(read_recording(path, ["HELLO"], allow_synthetic=True)["synthetic"])
            payload["right"][0, 0, 0] = np.nan
            np.savez_compressed(path, **payload)
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                read_recording(path, ["HELLO"], allow_synthetic=True)

    def test_decoder_sanity_no_false_word_at_rest(self):
        p = np.tile([.005, .005, .99], (60,1))
        outputs = decode(p, np.ones(60, bool), ["A", "B", "REST"])
        self.assertTrue(all(output == [] for output in outputs.values()))
        p = np.tile([.99, .005, .005], (60,1))
        outputs = decode(p, np.ones(60, bool), ["A", "B", "REST"])
        self.assertTrue(all(output == ["A"] for output in outputs.values()))

    def test_simulation_reproducibility_and_temperature_invariance(self):
        config = {"systematic_confusion_probability": 1/7, "label_smoothing": .1, "ar1_rho": .9}
        a = sentence_stream(["A", "B", "C", "REST"], 2, 4, "pauses", config)
        b = sentence_stream(["A", "B", "C", "REST"], 2, 4, "pauses", config)
        np.testing.assert_array_equal(a["noise"], b["noise"])
        self.assertEqual(a["reference"], b["reference"])
        logits = a["logits"] + 2*a["noise"]
        probabilities = probability_stream(logits)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        np.testing.assert_array_equal(probabilities.argmax(axis=1), probability_stream(logits, .69).argmax(axis=1))


if __name__ == "__main__":
    unittest.main()
