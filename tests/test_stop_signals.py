"""Stopping cw or cw-mcp also stops the tools it started.

    .venv/bin/python -m unittest tests.test_stop_signals -v
"""
import contextlib
import importlib.util
import json
import os
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUSY, LINGERS, LINGERS_TOO = "image.filter.blur", "image.adjust.invert", "image.adjust.grayscale"
# A tool that starts a program of its own. Both hold the pipe `alive` open while they run.
# A busy tool never answers. A lingering one answers, but goes on working when cw closes it.
# The tool writes to `alive` once it is busy or closing.
TOOL = """
import json, os, shutil, subprocess, sys, time
alive = os.open(os.path.join(WORK, "alive"), os.O_WRONLY)
with open(os.path.join(WORK, "tools"), "a") as f:
    f.write(f"{os.getpid()}\\n")
subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], pass_fds=[alive])
for line in sys.stdin:
    if BUSY:
        break
    request = json.loads(line)
    made = os.path.join(request["params"]["output_dir"], "made.png")
    shutil.copy(request["params"]["inputs"]["image"]["path"], made)
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": {"outputs": {"image": {"path": made}}}}), flush=True)
os.write(alive, b"!")
time.sleep(60)
"""


@unittest.skipIf(os.name == "nt", "Windows ends a process without telling it")
class StopSignals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.work = folder.name
        cls.photo = os.path.join(cls.work, "photo.png")
        shutil.copy(os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png"), cls.photo)
        for utility in (BUSY, LINGERS, LINGERS_TOO):
            name = utility.rsplit(".", 1)[1]
            tool = os.path.join(cls.work, "providers", name)
            os.makedirs(tool)
            with open(os.path.join(tool, "adapter.py"), "w", encoding="utf-8") as f:
                f.write(f"WORK, BUSY = {cls.work!r}, {utility == BUSY}\n{TOOL}")
            with open(os.path.join(tool, "machine.yaml"), "w", encoding="utf-8") as f:
                yaml.safe_dump({"machine": name, "kind": "provider", "implements": "provider-protocol@1",
                                "version": "1.0.0", "upstream": {"version": "1"}, "entry": "adapter.py",
                                "bindings": [f"{utility}@1"],
                                "runtime": {"type": "venv", "python": "3.12"}}, f)
        cls.alive = os.path.join(cls.work, "alive")
        os.mkfifo(cls.alive)

    @contextlib.contextmanager
    def running(self, *utilities, interface="default", ignored=()):
        """Run the utilities until one is busy or closing. Yield cw, a check that every tool stopped, and cw's errors."""
        with open(os.path.join(ROOT, "assembly", f"{interface}.yaml"), encoding="utf-8") as f:
            assembly = yaml.safe_load(f)
        assembly["paths"] = {"spec_dir": os.path.join(ROOT, "spec"),
                             "recipes_dir": os.path.join(self.work, "recipes"),
                             "providers_dir": os.path.join(self.work, "providers"),
                             "state_dir": os.path.join(self.work, "state")}
        path = os.path.join(self.work, "assembly.yaml")
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(assembly, f)
        recipe = os.path.join(self.work, "recipe.yaml")
        with open(recipe, "w", encoding="utf-8") as f:
            yaml.safe_dump({"recipe": "my.recipe", "version": "1.0.0", "summary": "x", "input": "Image",
                            "output": "Image", "steps": [{utility: {}} for utility in utilities]}, f)
        target = recipe if len(utilities) > 1 else utilities[0]
        request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                   "params": {"name": "run", "arguments": {"target": target, "files": [self.photo]}}}
        arguments = ["run", target, self.photo] if interface == "default" else []
        shutil.rmtree(os.path.join(self.work, "state", "store"), ignore_errors=True)      # a kept result starts no tool
        tools = os.path.join(self.work, "tools")
        open(tools, "w").close()

        def signals():      # a test runner in the background can pass on an ignored Ctrl+C
            for each in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                signal.signal(each, signal.SIG_IGN if each in ignored else signal.SIG_DFL)

        def stopped(seconds):
            end = time.monotonic() + seconds
            while select.select([alive], [], [], max(0, end - time.monotonic()))[0]:
                if not os.read(alive, 20):      # nobody holds the pipe any more
                    return True
            return False

        alive = os.open(self.alive, os.O_RDONLY | os.O_NONBLOCK)
        with tempfile.TemporaryFile() as errors:
            cw = subprocess.Popen([sys.executable, os.path.join(ROOT, "assembly", "compose.py"), *arguments],
                                  stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors, preexec_fn=signals,
                                  env={**os.environ, "CW_ASSEMBLY": path, "CW_WORKSPACE": self.work})
            try:
                cw.stdin.write(json.dumps(request).encode() + b"\n")
                cw.stdin.flush()
                if not select.select([alive], [], [], 60)[0]:
                    errors.seek(0)
                    self.fail(f"the tool did not start: {errors.read().decode()}")
                os.read(alive, 20)
                yield cw, stopped, errors
            finally:
                cw.kill()
                cw.wait()
                cw.stdin.close()
                with open(tools, encoding="utf-8") as f:
                    for tool in f:
                        with contextlib.suppress(ProcessLookupError):
                            os.killpg(int(tool), signal.SIGKILL)
                os.close(alive)

    def test_the_tool_stops_with_cw(self):
        for utility in (BUSY, LINGERS):
            for interface in ("default", "mcp"):
                for sent in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                    with self.subTest(utility=utility, interface=interface, signal=sent.name), \
                            self.running(utility, interface=interface) as (cw, stopped, _):
                        cw.send_signal(sent)
                        self.assertTrue(stopped(3), "the tool still runs")      # closing a busy tool politely takes 5
                        self.assertEqual(cw.wait(10), -sent)     # whoever started cw sees which signal ended it

    def test_every_tool_stops_when_several_are_closing(self):
        with self.running(LINGERS, LINGERS_TOO) as (cw, stopped, _):
            cw.send_signal(signal.SIGTERM)
            self.assertTrue(stopped(8), "a tool still runs")
            self.assertEqual(cw.wait(10), -signal.SIGTERM)

    def test_a_second_signal_does_not_cut_the_stop_short(self):
        for first, second in ((signal.SIGTERM, signal.SIGINT), (signal.SIGINT, signal.SIGTERM)):
            with self.subTest(first=first.name, second=second.name), \
                    self.running(LINGERS, BUSY) as (cw, stopped, _):
                cw.send_signal(first)
                time.sleep(0.5)         # by now cw waits for the lingering tool
                cw.send_signal(second)
                self.assertTrue(stopped(8), "a tool still runs")
                self.assertEqual(cw.wait(10), -first)

    def test_asking_again_later_still_stops_cw(self):
        """Python drops an exception raised while it frees an object, so the first signal can get lost."""
        spec = importlib.util.spec_from_file_location("cw_compose_test", os.path.join(ROOT, "assembly", "compose.py"))
        compose = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(compose)
        with mock.patch("time.monotonic", return_value=100) as now:
            with self.assertRaises(SystemExit):
                compose._on_stop_signal(signal.SIGTERM, None)
            now.return_value = 105
            compose._on_stop_signal(signal.SIGTERM, None)       # the tools are still being stopped
            now.return_value = 111
            with self.assertRaises(SystemExit):
                compose._on_stop_signal(signal.SIGTERM, None)

    def test_two_signals_at_once_stop_cw_without_an_error(self):
        with self.running(BUSY) as (cw, stopped, errors):
            cw.send_signal(signal.SIGTERM)
            cw.send_signal(signal.SIGHUP)
            self.assertTrue(stopped(3), "the tool still runs")
            self.assertIn(cw.wait(10), (-signal.SIGTERM, -signal.SIGHUP))
            errors.seek(0)
            self.assertEqual(errors.read().decode(), "")

    def test_nohup_keeps_cw_and_the_tool_running(self):
        with self.running(BUSY, ignored=[signal.SIGHUP]) as (cw, stopped, _):
            cw.send_signal(signal.SIGHUP)
            self.assertFalse(stopped(1), "the tool stopped")
            self.assertIsNone(cw.poll())


if __name__ == "__main__":
    unittest.main()
