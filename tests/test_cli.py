"""Exercise the packaged workflow without network, GPU or model weights."""
import io
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import Mock, patch

from acestep_mlx import cli


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="trainer test ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "work space"
        self.root.mkdir()
        self.enterContext(patch.object(cli, "check_platform"))
        self.enterContext(patch.object(cli, "require_program", side_effect=lambda name: f"/mock bin/{name}"))
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w:gz") as tar:
            for name in ("uv.lock", "pyproject.toml", "acestep/models/mlx/dit_model.py"):
                entry = tarfile.TarInfo(f"{cli.UPSTREAM_DIR}/{name}")
                entry.size = 1
                tar.addfile(entry, io.BytesIO(b"x"))
        self.source = self.enterContext(patch.object(
            cli, "urlopen", side_effect=lambda *_a, **_kw: io.BytesIO(archive.getvalue())))
        self.run = self.enterContext(patch.object(cli, "run", side_effect=self.fake_run))
        self.failed = None

    def fake_run(self, cmd, **kwargs):
        if cmd[1] == "sync":
            self.assertEqual(cmd[2:], ["--locked", "--python", "3.12"])
            self.assertEqual(kwargs["cwd"], cli.upstream_path(self.root))
            for name in ("python", "hf"):
                path = Path(kwargs["env"]["UV_PROJECT_ENVIRONMENT"]) / "bin" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
                path.chmod(0o700)
        if cmd[1] == "download":
            self.assertEqual(kwargs["env"]["HF_HUB_OFFLINE"], "0")
            target = cmd[cmd.index("--local-dir") + 1]
            for name in cmd[cmd.index("--include") + 1:]:
                path = target / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fake")
                if self.failed == cmd[2]:
                    raise subprocess.CalledProcessError(1, [str(x) for x in cmd])

    def downloads(self):
        return [call.args[0] for call in self.run.call_args_list if call.args[0][1] == "download"]

    def test_setup_no_weights_until_explicitly_selected(self):
        cli.setup(self.root, [])
        self.assertEqual(self.downloads(), [])
        self.assertFalse((self.root / "models").exists())
        self.source.assert_called_once_with(cli.UPSTREAM_URL, timeout=60)
        cli.setup(self.root, ["base", "base"])
        cli.setup(self.root, ["base"])
        shared, base = self.downloads()
        self.assertEqual(shared[2:5], ["ACE-Step/Ace-Step1.5", "--revision", cli.SHARED_REV])
        self.assertEqual(base[2:5], ["ACE-Step/acestep-v15-base", "--revision", cli.MODELS["base"][1]])
        cli.setup(self.root, ["xl_base"])
        self.assertEqual(self.downloads()[-1][2], "ACE-Step/acestep-v15-xl-base")
        self.assertEqual(len(self.downloads()), 3)
        self.assertEqual(sum(call.args[0][1] == "sync" for call in self.run.call_args_list), 1)

    def test_failed_download_retries_only_incomplete_snapshot(self):
        self.failed = self.failed_name
        with self.assertRaises(subprocess.CalledProcessError):
            cli.setup(self.root, ["base"])
        self.failed = None
        cli.setup(self.root, ["base"])
        self.assertEqual([x[2] for x in self.downloads()],
                         ["ACE-Step/Ace-Step1.5", self.failed_name, self.failed_name])
        (self.root / "models/acestep-v15-base/config.json").unlink()
        cli.setup(self.root, ["base"])
        self.assertEqual(len(self.downloads()), 4)

    failed_name = "ACE-Step/acestep-v15-base"

    def test_failed_source_leaves_no_install_and_can_retry(self):
        saved = self.source.side_effect
        self.source.side_effect = None
        self.source.return_value = io.BytesIO(b"invalid tar")
        with self.assertRaises(tarfile.TarError):
            cli.setup(self.root, [])
        self.assertFalse(cli.upstream_path(self.root).exists())
        self.source.side_effect = saved
        cli.setup(self.root, [])

    def test_failed_env_sync_does_not_mark_ready_or_download(self):
        def interrupt_sync(cmd, **kwargs):
            self.fake_run(cmd, **kwargs)
            if cmd[1] == "sync":
                raise subprocess.CalledProcessError(1, [str(x) for x in cmd])

        self.run.side_effect = interrupt_sync
        with self.assertRaises(subprocess.CalledProcessError):
            cli.setup(self.root, ["base"])
        self.assertFalse((cli.upstream_env(self.root) / ".acestep-ready").exists())
        self.assertEqual(self.downloads(), [])
        self.run.side_effect = self.fake_run
        cli.setup(self.root, ["base"])
        self.source.assert_called_once()
        self.assertTrue((cli.upstream_env(self.root) / ".acestep-ready").is_file())
        self.assertEqual(len(self.downloads()), 2)

    def test_setup_validates_before_side_effects(self):
        cli.require_program.side_effect = ValueError("ffmpeg missing")
        with self.assertRaisesRegex(ValueError, "ffmpeg missing"):
            cli.setup(self.root / "untouched", ["base"])
        self.assertFalse((self.root / "untouched").exists())
        self.source.assert_not_called()
        self.run.assert_not_called()

    def test_preprocess_handles_spaces_and_can_retry_export_failure(self):
        cli.setup(self.root, ["xl_base"])
        dataset = self.root / "dataset input.json"
        dataset.touch()
        output = self.root.parent / "other space" / "tensors output"
        failed = True

        def stages(cmd, **kwargs):
            self.assertEqual(cmd[0], cli.upstream_env(self.root) / "bin/python")
            self.assertEqual(kwargs["cwd"], self.root)
            self.assertEqual(kwargs["env"]["HF_HUB_OFFLINE"], "1")
            if cmd[1] == "-m":
                self.assertEqual(cmd[cmd.index("--dataset-json") + 1], dataset)
                self.assertEqual(cmd[cmd.index("--model-variant") + 1], "xl_base")
                tensor_dir = cmd[cmd.index("--tensor-output") + 1]
                self.assertTrue(tensor_dir.is_relative_to(self.root))
                tensor_dir.mkdir()
                (tensor_dir / "sample.pt").touch()
            else:
                self.assertEqual(cmd[1].name, "export_tensors.py")
                self.assertTrue((cmd[2] / "sample.pt").is_file())
                cmd[3].mkdir()
                (cmd[3] / "sample.safetensors").touch()
                if failed:
                    raise subprocess.CalledProcessError(1, [str(x) for x in cmd])

        self.run.side_effect = stages
        with self.assertRaises(subprocess.CalledProcessError):
            cli.preprocess(self.root, "xl_base", dataset, output, 60)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob(".preprocess-*")), [])
        failed = False
        cli.preprocess(self.root, "xl_base", dataset, output, 60)
        self.assertTrue((output / "sample.safetensors").is_file())
        with self.assertRaisesRegex(ValueError, "fresh output"):
            cli.preprocess(self.root, "xl_base", dataset, output, 60)

    def test_validation_rejects_unknown_models_and_bad_duration(self):
        with self.assertRaises(SystemExit) as error:
            cli.main(["setup", "--work-dir", str(self.root), "--model", "turbo"])
        self.assertEqual(error.exception.code, 2)
        with self.assertRaisesRegex(ValueError, "positive"):
            dataset = self.root / "dataset.json"
            dataset.touch()
            cli.preprocess(self.root, "base", dataset, self.root / "output", 0)
        self.run.assert_not_called()

    def test_train_passes_arguments_and_pinned_source(self):
        cli.setup(self.root, [])
        upstream = str(cli.upstream_path(self.root))

        def add_arguments(parser):
            parser.add_argument("data", type=Path)

        def run_from_args(_parser, args):
            self.assertEqual(sys.path[0], upstream)
            self.assertEqual(args.data, self.root / "training data")

        train = Mock(add_arguments=add_arguments, run_from_args=Mock(side_effect=run_from_args))
        with patch("acestep_mlx.train", train, create=True):
            cli.main(["train", "--work-dir", str(self.root), str(self.root / "training data")])
        train.run_from_args.assert_called_once()
        self.assertNotIn(upstream, sys.path)
