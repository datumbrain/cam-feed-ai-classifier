import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


class PoseConfidenceTests(unittest.TestCase):
    def setUp(self):
        # Exercise the classifier without camera hardware or model downloads.
        with patch.dict(sys.modules, cv2=Mock(), numpy=Mock(), ultralytics=Mock()):
            module = runpy.run_path(str(Path(__file__).with_name("main.py")))
        cls = module["iPhoneDeskClassifier"]
        self.classifier = cls.__new__(cls)
        self.classifier.yolo_model = Mock()
        self.classifier.pose_model = Mock()
        self.classifier.pose_model.predict.return_value = []
        self.classifier.analyze_working_pose = Mock(return_value=(True, 0.85))

    def classify(self, *positions):
        boxes = []
        for x in positions:
            coords = Mock()
            coords.cpu.return_value.numpy.return_value = [x, 100, x + 100, 600]
            score = Mock()
            score.cpu.return_value.numpy.return_value = 0.95
            boxes.append(SimpleNamespace(cls=[0], xyxy=[coords], conf=[score]))
        self.classifier.yolo_model.predict.return_value = [Mock(boxes=boxes)]
        people, *_ = self.classifier.classify_desk_activity(None)
        return [(person["status"], person["confidence"]) for person in people]

    def test_away_only_keeps_detection(self):
        self.assertEqual(self.classify(0), [("Away from desk", 0.0)])
        self.classifier.analyze_working_pose.assert_not_called()

    def test_away_after_working_does_not_inherit_confidence(self):
        self.assertEqual(
            self.classify(750, 0),
            [("Working (conf: 0.85)", 0.85), ("Away from desk", 0.0)],
        )

    def test_away_first_keeps_later_detections(self):
        self.assertEqual(
            self.classify(0, 750),
            [("Away from desk", 0.0), ("Working (conf: 0.85)", 0.85)],
        )
