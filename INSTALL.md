# Install the staged Potsdam runtime update

This update is based on the previous runtime update ZIP, the working demo and CPU pilot configs, and the user's Windows diagnostic logs. The current adapted GitHub checkout and full locally edited README were not accessible, so no remote commit or complete README replacement is attempted. Review the local Git diff before committing.

Copy the following files from the extracted `geoseg_staged_runtime_update/` directory into the corresponding locations in your existing `geoseg/` repository, replacing the existing files where applicable:

```text
geoseg/
├── config/potsdam/unetformer.py          # full stage (replace)
├── config/potsdam/unetformer_demo.py     # demo (replace)
├── config/potsdam/unetformer_pilot.py    # platform-independent 3-epoch pilot (new)
├── tools/potsdam_runtime.py              # shared policy and builder (new)
├── probe_potsdam_training.py             # diagnostic runner (replace)
├── tests/test_potsdam_runtime.py         # standard-library regression tests (new)
└── RUNTIME.md                            # runtime documentation (replace)
```

For example, from `analysis/airs/` after extracting the archive alongside `geoseg/`, in PowerShell:

```powershell
$update = '.\geoseg_staged_runtime_update'
Copy-Item "$update\config\potsdam\unetformer*.py" '.\geoseg\config\potsdam\' -Force
Copy-Item "$update\tools\potsdam_runtime.py" '.\geoseg\tools\' -Force
Copy-Item "$update\probe_potsdam_training.py" '.\geoseg\' -Force
Copy-Item "$update\tests\test_potsdam_runtime.py" '.\geoseg\tests\' -Force
Copy-Item "$update\RUNTIME.md" '.\geoseg\RUNTIME.md' -Force
```

On Linux/Bash, from the same directory:

```bash
cp geoseg_staged_runtime_update/config/potsdam/unetformer*.py geoseg/config/potsdam/
cp geoseg_staged_runtime_update/tools/potsdam_runtime.py geoseg/tools/
cp geoseg_staged_runtime_update/probe_potsdam_training.py geoseg/
cp geoseg_staged_runtime_update/tests/test_potsdam_runtime.py geoseg/tests/
cp geoseg_staged_runtime_update/RUNTIME.md geoseg/RUNTIME.md
```

These commands assume your existing `config/potsdam`, `tools` and `tests` directories are present (the previous benchmark update created the tests directory). Create them if necessary. Review uncommitted changes or back up your files before replacing them. The old `unetformer_cpu_pilot.py` is deliberately not overwritten or removed; the new `unetformer_pilot.py` supersedes it for future runs. Remove the old config if you no longer want to retain it as a historical experiment, without deleting its checkpoints or logs.

## Training entry point

The previous runtime update required this one-line edit inside the existing `pl.Trainer(...)` call in `train_supervision.py`:

```python
accelerator=getattr(config, 'accelerator', 'auto'),
```

Check that it is already present. If not, replace `accelerator='auto'` with the above; leave the other arguments and code unchanged. This ensures an explicit CPU override is honored even on a CUDA-equipped host. Do not replace the entire training script.

## README integration

The included `README_training.md` is the complete replacement for the Potsdam training/evaluation/overlay part of your existing README. Replace the old section beginning `### 5. Train UNetFormer on Potsdam` through the end of the Potsdam-specific regression-test instructions (before `## Other supported datasets and models`, if present) with its contents. Remove the former CPU smoke-test/pilot subsection if you previously appended `README_cpu_workflow.md`. Preserve the dataset preparation, color correction and unrelated dataset/model sections. Do not replace the full README with this fragment. The fragment is in English, consistent with the earlier documentation. `RUNTIME.md` provides more detailed troubleshooting and should remain a separate file.

## Verify and run

From `analysis/airs/`:

```bash
python -m unittest discover -s geoseg/tests -p test_potsdam_runtime.py
python -X faulthandler -u geoseg/train_supervision.py -c geoseg/config/potsdam/unetformer_demo.py
```

Check that the startup log reports the intended automatic runtime profile (or any active overrides). If the demo succeeds, follow the README's pilot and full commands, in the same shell with the same settings. No existing dataset, patch, evaluation code, overlay code, or installed dependencies need to be changed. Do not reuse the previous random-split or small-stage checkpoints for the final benchmark.
