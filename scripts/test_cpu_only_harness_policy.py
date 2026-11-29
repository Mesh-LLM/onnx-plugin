"""Synthetic CPUOnly qualification guards; never run a model or native process."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import benchmark_zero_touch as core
import benchmark_models as models
import collect_models_evidence as collector
import report_models as reporter
import collect_default_ane_evidence as default_evidence


def native():
    return {"task":"clip","device":"ane","cpu_threads":4,"diagnostic":False,
            "load_ms":1.,"warmup_ms":[1.,1.],"samples_ms":[2.,2.,2.],
            "finite_outputs":True,"repeat_content_exact":True,"peak_rss_bytes":100,
            "content":{"scores":[{"label":"a","score":0.5}]},"status":"measured"}


class CpuOnlyPolicy(unittest.TestCase):
    def setUp(self):
        self.forbid = patch.object(core.subprocess,"Popen",side_effect=AssertionError("native forbidden"))
        self.forbid.start()
        self.addCleanup(self.forbid.stop)

    def test_native_markers_and_policy_units_override_frontend_ane(self):
        markers=[{"coreml_cpu_only_control":True},{"cpu_only_control":True},
                 {"coreml_cpu_only":True},{"coreml_policy":{"compute_units":"CPUOnly"}},
                 {"execution_info":{"coreml_compute_units":"CPUOnly"}},
                 {"native_policy":{"coreml_cpu_only_control":True}}]
        for marker in markers:
            with self.subTest(marker=marker):
                row=dict(native(),**marker);before=copy.deepcopy(row)
                self.assertTrue(core.validate_native(row,"clip",{},"ane",4,2,3))
                self.assertEqual(row,before)  # Quality fields and all timings stay intact.
                compact=core.native_fields(row)
                self.assertTrue(core.cpu_only_control(compact))
                record={"status":"measured","configuration_valid":True,
                        "requested":{"device":"ane"},"native":compact,
                        "integrity":{"before":{"valid":True},"after":{"valid":True}}}
                self.assertFalse(core.usable(record))

    def test_absent_false_and_cpu_baseline_metadata_keep_previous_behavior(self):
        for marker in [{},{"coreml_cpu_only_control":False},
                       {"coreml_policy":{"compute_units":"CPUAndNeuralEngine"}},
                       {"cpu_only":True}]:
            row=dict(native(),**marker)
            self.assertEqual(core.validate_native(row,"clip",{},"ane",4,2,3),[])
        row=native()
        self.assertEqual(core.native_fields(row),{key:row.get(key) for key in core.NATIVE_FIELDS})
        self.assertFalse(core.ane_policy_errors({},"ane",{"ONNX_COREML_CPU_ONLY_CONTROL":"0"}))
        self.assertTrue(core.ane_policy_errors({},"ane",{"ONNX_COREML_CPU_ONLY_CONTROL":"1"}))
        self.assertFalse(core.ane_policy_errors({},"cpu",{"ONNX_COREML_CPU_ONLY_CONTROL":"1"}))

    def test_default_evidence_delegates_to_the_same_native_guard(self):
        collection=object.__new__(default_evidence.Collection)
        collection.bench=core;collection.repo=Path("/synthetic")
        collection.plan={"assets":{"clip":{"directory":"/synthetic/models"}}}
        collection.threads=lambda task,device:4
        row=native();row.update(inputs={"model_dir":"/synthetic/models"},coreml_policy={"compute_units":"CPUOnly"})
        with self.assertRaisesRegex(RuntimeError,"CPUOnly"):
            collection.validate_native(row,"clip",{},"ane",2,3,False)
        self.assertEqual(row["samples_ms"],[2.,2.,2.])

    def test_legacy_summary_retains_every_timing_and_quality_failure(self):
        cpu=native();cpu.update(device="cpu",samples_ms=[4.,4.,4.])
        ane=native();ane["coreml_policy"]={"compute_units":"CPUOnly"}
        ane["content"]={"scores":[{"label":"a","score":0.75}]}
        rows={"cpu":[copy.deepcopy(cpu),copy.deepcopy(cpu)],"ane":[copy.deepcopy(ane),copy.deepcopy(ane)]}
        result=models.summarize_task(SimpleNamespace(rounds=2),"clip",rows,{})
        self.assertFalse(result["quality_exact"])
        self.assertFalse(result["ane_policy_valid"])
        self.assertEqual(result["status"],"measured")
        self.assertEqual(result["configurations"]["ane"]["round_medians_ms"],[2.,2.])
        self.assertEqual(result["configurations"]["ane"]["completed_rounds"],2)
        self.assertIsNone(result["cpu_over_ane_ratio"])
        self.assertEqual(result["diagnostic_cpu_over_candidate_ratio"],2.)
        self.assertIn("UNQUALIFIED",reporter.verdict(result,{"classification":"observed"}))
        self.assertEqual(len(result["quality_comparisons"]),4)

    def test_positive_hardware_requires_readable_valid_native_policy(self):
        plan={"binary_sha256":"bound-binary"}
        configurations={device:{"cpu_threads":4} for device in ("cpu","ane")}
        quality_row={"status":"measured","quality_exact":True,"paired_round_bootstrap_ci95":[1.5,2.]}
        placement={"task":"clip","binary_sha256":"bound-binary","cpu_only":True,
                   "executed_coreml_partitions":[["graph","0"]],
                   "executed_preferred_device_counts":{"ane":1},"gpu_ops":0,
                   "unexpected_providers":[],"unmatched_executed_partitions":[],"join_pass":True}
        for failure in [None,"malformed","missing","nonobject","explicit-invalid","explicit-errors","native-invalid","changed-binding","cpu-missing","control-with-valid-summary"]:
            with self.subTest(failure=failure),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);task=root/"clip";task.mkdir()
                (task/"placement-summary.json").write_text(json.dumps(placement))
                for device,count in [("cpu",0),("ane",7)]:
                    hardware=task/f"hardware-{device}";hardware.mkdir()
                    payload=native();payload["device"]=device
                    if device=="ane" and failure=="native-invalid":
                        payload["ane_policy_valid"]=False
                        payload["ane_policy_errors"]=["unreadable compiler policy"]
                    if device=="ane" and failure=="control-with-valid-summary":
                        payload["coreml_policy"]={"compute_units":"CPUOnly"}
                    raw=json.dumps(payload).encode()
                    engine=hardware/"engine.json";engine.write_bytes(raw)
                    report={"task":"clip","device":device,"cpu_threads":4,"binary_sha256":"bound-binary",
                            "schemas":{"ane-hw-intervals":{"prediction_intervals":count}},
                            "engine_output":{"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}}
                    if device=="cpu" and failure=="cpu-missing":engine.unlink()
                    if device=="ane":
                        if failure=="control-with-valid-summary":report["ane_policy_valid"]=True
                        elif failure=="malformed":engine.write_bytes(b"{unfinished")
                        elif failure=="missing":engine.unlink()
                        elif failure=="nonobject":engine.write_bytes(b"[]")
                        elif failure=="explicit-invalid":report["ane_policy_valid"]=False
                        elif failure=="explicit-errors":
                            report["ane_policy_valid"]=True
                            report["ane_policy_errors"]=["native policy unreadable: JSONDecodeError"]
                        elif failure=="changed-binding":engine.write_bytes(raw+b" ")
                    (hardware/"hardware-summary.json").write_text(json.dumps(report))
                proof=reporter.evidence("clip",root,plan,configurations)
                self.assertEqual(proof["counts"],{"cpu":0,"ane":7})
                if failure is None:
                    self.assertEqual(proof["classification"],"observed")
                    self.assertTrue(reporter.verdict(quality_row,proof).startswith("PASS:"))
                elif failure=="control-with-valid-summary":
                    self.assertEqual(proof["classification"],"INELIGIBLE CPUOnly control")
                    self.assertFalse(reporter.verdict(quality_row,proof).startswith("PASS:"))
                else:
                    self.assertEqual(proof["classification"],"UNPROVEN native policy")
                    self.assertTrue(proof["notes"])
                    self.assertFalse(reporter.verdict(quality_row,proof).startswith("PASS:"))

    def test_legacy_evidence_rejects_cpuonly_before_positive_hardware_can_qualify(self):
        actual={"device":"ane","coreml_policy":{"compute_units":"CPUOnly"}}
        with self.assertRaises(core.IneligibleAneControl):
            collector.validate_fields(actual,{"device":"ane"},"retained diagnostic")
        with tempfile.TemporaryDirectory() as directory:
            proof=reporter.evidence("clip",Path(directory),{},
                                    {"ane":{"cpu_only_control":True,"median_ms":2.}})
        self.assertEqual(proof["classification"],"INELIGIBLE CPUOnly control")
        self.assertTrue(proof["notes"])


if __name__ == "__main__":
    unittest.main()
