import subprocess
import unittest
from unittest.mock import Mock

from .sandbox_execution import execute_python_submission, run_python_io_cases


IMAGE = "python@sha256:" + "a" * 64


class SandboxExecutionTests(unittest.TestCase):
    def test_requires_immutable_image_digest(self):
        with self.assertRaisesRegex(ValueError, "immutable"):
            execute_python_submission("print(1)", image_digest="python:3.12")

    def test_command_is_locked_down(self):
        fake = Mock(return_value=subprocess.CompletedProcess(
            args=[], returncode=0,
            stdout='{"status":"ok","stdout":"42\\\\n","stderr":"","output_truncated":false}',
            stderr=""))
        result = execute_python_submission("print(42)", image_digest=IMAGE, runner=fake)
        self.assertEqual(result["status"], "ok")
        command = fake.call_args.args[0]
        for flag in ("--network=none", "--read-only", "--cap-drop=ALL",
                     "--pids-limit=16", "--pull=never"):
            self.assertIn(flag, command)
        self.assertFalse(any(item == "-v" or item == "--volume" for item in command))

    def test_timeout_is_reported(self):
        fake = Mock(side_effect=subprocess.TimeoutExpired("docker", 1))
        result = execute_python_submission("while True: pass", image_digest=IMAGE, runner=fake)
        self.assertEqual(result["status"], "timeout")
        self.assertTrue(result["timed_out"])

    def test_io_cases_use_separate_executor_calls(self):
        calls = []
        def executor(source, **kwargs):
            calls.append(kwargs["stdin_text"])
            return {"status": "ok", "stdout": "2\n", "stderr": "", "timed_out": False}
        result = run_python_io_cases(
            "print(2)", [{"input": "1 1", "expected_output": "2"},
                         {"input": "anything", "expected_output": "2"}],
            image_digest=IMAGE, executor=executor)
        self.assertTrue(result["passed"])
        self.assertEqual(len(calls), 2)
        self.assertTrue(result["execution_performed"])


if __name__ == "__main__":
    unittest.main()
