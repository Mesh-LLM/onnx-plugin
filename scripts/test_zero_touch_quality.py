"""Regression checks for quality-verdict integrity; no models or device work."""
import copy
import unittest

from check_zero_touch_quality import compare_records


def record(task, content, device="cpu"):
    return {"task": task, "device": device, "content": content, "finite_outputs": True,
            "repeat_content_exact": True, "changed_outputs": [],
            "warmup_ms": [1.0], "samples_ms": [1.0]}


def clip():
    return {"scores": [{"label": "document", "score": .9}, {"label": "dog", "score": .1}]}


def ocr():
    page = {"page_index": 0, "rotation": 0, "vertical": False, "source": "onnx",
            "text": "alpha beta", "markdown": "alpha\n\nbeta",
            "lines": [{"text": text, "bbox": [0., i, 1., i+1], "confidence": .9}
                      for i, text in enumerate(("alpha", "beta"))],
            "blocks": [{"text": text, "label": "Text", "bbox": [0., i, 1., i+1]}
                       for i, text in enumerate(("alpha", "beta"))]}
    return {**{key: page[key] for key in ("text", "markdown", "rotation", "vertical")},
            "page": page, "lines": [line["text"] for line in page["lines"]],
            "block_kinds": [block["label"] for block in page["blocks"]]}


class QualityIntegrity(unittest.TestCase):
    def test_every_cpu_snapshot_participates_in_aa(self):
        cpu = record("clip", clip())
        ane = record("clip", clip(), "ane")
        self.assertEqual(compare_records("clip", cpu, cpu, ane)["verdict"], "PASS")
        for index in (0, 1):
            controls = [copy.deepcopy(cpu), copy.deepcopy(cpu)]
            controls[index]["repeat_content_exact"] = False
            changed = clip()
            changed["scores"].reverse()
            controls[index]["changed_outputs"] = [{"iteration": 1, "content": changed}]
            self.assertEqual(compare_records("clip", *controls, ane)["verdict"], "UNPROVEN")

    def test_candidate_history_and_missing_changes_cannot_pass(self):
        cpu = record("clip", clip())
        ane = record("clip", clip(), "ane")
        ane["repeat_content_exact"] = False
        self.assertEqual(compare_records("clip", cpu, cpu, ane)["verdict"], "FAIL")
        changed = clip()
        changed["scores"].reverse()
        ane["changed_outputs"] = [{"iteration": 1, "content": changed}]
        self.assertEqual(compare_records("clip", cpu, cpu, ane)["verdict"], "FAIL")

    def test_full_ordered_blocks_are_mandatory(self):
        cpu = record("indra", ocr())
        ane = record("indra", ocr(), "ane")
        self.assertEqual(compare_records("indra", cpu, cpu, ane)["verdict"], "PASS")
        ane["content"]["page"]["blocks"].reverse()
        self.assertEqual(compare_records("indra", cpu, cpu, ane)["verdict"], "FAIL")

    def test_geometry_and_complete_page_cannot_be_omitted(self):
        cpu = record("indra", ocr())
        ane = record("indra", ocr(), "ane")
        ane["content"]["page"]["blocks"][0]["bbox"][0] = float("nan")
        self.assertEqual(compare_records("indra", cpu, cpu, ane)["verdict"], "FAIL")
        ane = record("indra", ocr(), "ane")
        del ane["content"]["page"]
        self.assertEqual(compare_records("indra", cpu, cpu, ane)["verdict"], "FAIL")


if __name__ == "__main__":
    unittest.main()
