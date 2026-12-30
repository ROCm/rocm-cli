<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# ComfyUI

`rocm comfyui` is a preview command: it works but is outside the Tech Preview's
supported scope, so treat it as unfinished and do not depend on its behavior
yet.

<!-- The sentence and synopsis block below are a deliberate copy of the README
     "ComfyUI (preview)" section; edit it and the README together. -->
Install and manage ComfyUI for image generation (alias: `rocm comfy`):

```
rocm comfyui install    [--runtime-id KEY] [--reinstall] [--dry-run] [--yes]
rocm comfyui start      [--host HOST] [--port PORT] [--no-open-browser] [--yes]
rocm comfyui stop       [--yes]
rocm comfyui status
rocm comfyui logs       [--lines N]
rocm comfyui models-path
```

None of `install`, `start`, or `stop` ever prompt for confirmation; `--yes` is
accepted on each for consistency with other mutating commands but currently
has no effect.

`install` and `start` check that the AMD GPU is usable before they go on, and never
fall back to the CPU. The check waits up to five minutes. If it has not
finished by then, the command stops it and ends with an error that says so and
names `rocm examine`, which shows whether the AMD GPU is detected. `start`
launches nothing in that case.

`install --reinstall` replaces ComfyUI's code in its `source/` folder (the
folder that contains the `models path:` it prints):

- **Deleted and replaced:** the top-level files and folders the installed
  ComfyUI release shipped, which ROCm CLI records when it installs one, plus
  `__pycache__/`.
- **Kept:** `models/` (the folder `models-path` prints), `user/` (saved
  workflows and settings), `output/`, `input/`, `custom_nodes/`, `datasets/`
  and `extra_model_paths.yaml`. They are never moved, copied or deleted. Files
  a new release adds inside them are added alongside yours. Where both have a
  file of the same name, yours is kept, and a folder you replaced with a
  symlink is not written into.
- **Set aside:** an entry of yours whose name the new release starts shipping
  (an `app/` of yours when a release adds `app/`, say) is renamed to
  `<name>.rocm-cli-kept-<time>` instead of being deleted. The reinstall lists it
  under `set aside:` with its new name.
- **Left in place:** anything else, such as `.git/`, a `venv/`, `styles.csv`,
  logs or `temp/`. The reinstall lists these.

An install made before ROCm CLI recorded what its release shipped has nothing
to tell release code from your entries. There, the entries with the names the
new release ships are deleted and replaced instead, including one of yours of
the same name, and the reinstall lists them under `replaced:`. Everything else
is left in place. On Windows, names that differ only in case (`readme.md`,
`README.md`) count as the same entry, as they do on its file systems.

A reinstall also behaves as follows:

- **Unpacked first.** The new copy is unpacked before the existing one is
  touched, so a failed download, or a download that is not a ComfyUI release (no
  `main.py` at its top), leaves the install as it was. Such a download is not
  kept, so the next attempt downloads again.
- **Dry run.** `--reinstall --dry-run` names the folder whose code would be
  replaced, which of the kept folders it holds, and whether an entry of yours
  named like the new release's code would be set aside or replaced. Which
  entries those are is only known once the new release is downloaded.
- **Refused while running.** A reinstall is refused while the ComfyUI that
  `rocm comfyui start` launched is running or still starting, and its dry run
  says so; stop it with `rocm comfyui stop` first. This is checked before the
  download and again just before the code is replaced, so a ComfyUI started
  during the download is caught too. If ROCm CLI's saved record of that ComfyUI
  cannot be parsed (a `running.json` that is truncated, empty or otherwise not a
  record ROCm CLI wrote), the reinstall says so and is not refused, because the
  record names no process that `stop` could stop either.
- **A record that cannot be parsed.** `status` and the answer to
  `rocm "what is the comfyui status"` then report the running state as unknown,
  naming the file, and `logs` still shows the saved logs. To tell whether
  anything else might be the ComfyUI it started, `status`, that answer and
  `rocm comfyui stop` check only ComfyUI's default address,
  `http://127.0.0.1:8188`. If nothing answers there, `rocm comfyui stop` moves
  the record aside to `running.json.unreadable` in the same `state` folder
  (replacing one moved there before) without stopping any process.
  If something does answer, ROCm CLI cannot tell whether that is the ComfyUI it
  started, so `stop` leaves the record in place and exits non-zero. It says to
  stop what answers there yourself and run `rocm comfyui stop` again, or, if
  what answers is not that ComfyUI, to move the record aside yourself. A
  reinstall over such a record does not wait for any of this: it goes ahead even
  if a ComfyUI is still running from the folder, and may replace its code under
  it.
- **A record that cannot be read at all.** A `running.json` that cannot be read
  (permission denied, say), or something other than a file at its path, is
  reported as an error instead of as no record.
- **Interrupted or stopped part-way.** If a reinstall is interrupted, or stops
  (because a file it must delete or move is in use, say), `start` refuses to
  launch the half-replaced folder. `start`, `status`, the answer to
  `rocm "what is the comfyui status"` and the failed reinstall name the
  `rocm comfyui install --runtime-id <key>` command that finishes it.
- **Failure after the new code is in place.** If the install fails at that point
  (in the GPU check, say), the error names that command too, and what was
  replaced or set aside.

## Uninstalling the ROCm runtime that holds ComfyUI

ComfyUI is installed into the folder of the ROCm runtime it was installed with.
`rocm runtimes uninstall` therefore removes the ComfyUI code and everything in
its `source/` folder, including every entry listed under **Kept** above, along
with the runtime.
This holds for a runtime ROCm CLI installed itself; the folder of an external or
imported runtime is never removed, and neither is the ComfyUI in it.

- **Named in the plan.** The plan the uninstall prints before it asks for
  confirmation names the ComfyUI folder and which of your folders in it would be
  removed, and the result says they were. `--dry-run` shows the same plan.
- **Refused while running.** The uninstall, a dry run included, is refused while
  the ComfyUI that `rocm comfyui start` launched is running or still starting
  from that runtime; stop it with `rocm comfyui stop` first. It is refused the
  same way when the saved record of the ComfyUI that was started cannot be
  parsed, because whether it runs is then unknown; `rocm comfyui stop` moves that
  record aside, unless something answers on ComfyUI's default address, where it
  keeps the record, and the refusal then says to stop what answers there first.
  This is checked again, whatever it found before, right before the
  folder is removed. `rocm storage remove-old-installs` leaves such a runtime in
  place and says why. If a runtime still cannot be removed once the plan is
  confirmed (a ComfyUI started in it since, say), `remove-old-installs` names the
  runtime and the reason, goes on with the remaining runtimes of the plan, and
  exits with code 1 when it is done.
- **Records.** Once the folder is gone, ROCm CLI removes its records of that
  ComfyUI (the install record and the saved record of the ComfyUI it started),
  so `rocm comfyui status` says nothing is installed. A record that cannot be
  parsed is left in place and reported when the runtime held ComfyUI, and a
  record that cannot be deleted is reported too.
