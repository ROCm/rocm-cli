# ROCm Doctor — reference

The CLI fields the skill reads. This file holds no copy of the failure-mode
catalog: the `rocm` CLI owns it, so read it from the CLI at run time.
`rocm fix --json` lists every entry (its `id`, `title`, the `platforms` it
applies to with the class on each, and whether it needs sudo, a reboot or a new
login), and `rocm diagnose` says which entries apply to this host. Where this
file and what the CLI prints disagree, the CLI is right. What to do with a
diagnosis is in [SKILL.md](SKILL.md); this file carries the shapes, and the few
directives that belong to one field.

## Contents

- CLI commands — `rocm examine`, `rocm diagnose` (its fields and the `model`
  object), `rocm fix`
- A fix the CLI already named — entries no checker scores, because the engine
  that met the failure prints the id itself
- Framework routing — what `route_when_no_match` returns

## CLI commands

### `rocm examine [--verbose | --json]`

Inspect the host. Plain `rocm examine` prints a short result: whether a GPU and a
ROCm install were found, the driver state, and whether ROCm supports the GPU.
`--verbose` prints the full text report instead. `--json` emits the
**Examination** document, which is what this skill reads: it carries the GPU +
gfx target, driver, ROCm install, render/video groups, `/dev/kfd` + render
devices, kernel modules, framework introspection and recent amdgpu kernel-log
evidence, and the groups and the framework are in it only. `--verbose` and
`--json` cannot be combined.

- It reports the host and does not judge it, so a finding such as no GPU still
  exits 0. The verdict is the `status` field: `ok` · `no-amd-gpu` · `wsl` · `unsupported-os` · `degraded`.
  A non-zero exit means the command could not examine the host at all.

### `rocm diagnose [--symptom TEXT] [--top N] [--json] [--distro [NAME] | --report [--send]]`

Match the host + symptom against the closed catalog. It exits 0 whether it
matched, found nothing or is out of scope, so read the result from `--json`. A
non-zero exit is an error from the command itself, such as a usage error, or
`--model` together with `--distro`, which is refused because the model verdict is
about the machine running the command and not the one `--distro` names.

`rocm diagnose --model REF [--context-size N] [--kv-cache-type f16|q8_0|q4_0] [--json]`
adds the `model` object below.

`--top N` limits the text report to N matches; the JSON is not limited by it.
`--python PATH` (an interpreter, or the environment folder holding one) points
the framework checks at a Python environment an app brings with it rather than
the managed runtime's or the one on `PATH`. An activated environment
(`VIRTUAL_ENV`) is never read that way: a note on stderr names the `--python`
command for it. `--python` cannot be combined with `--distro` or `--report`.
`--distro [NAME]` diagnoses a WSL distribution from the Windows host: its result
describes the distribution, and its fixes are not run from the host
([SKILL.md](SKILL.md), step 3). It examines the distribution's WSL facts only:
checks that read its own framework, ROCm version, environment, `/dev/shm` or
library selection do not run, so `has_match` false there is weaker than it reads;
for a full diagnosis run `rocm diagnose` inside the distribution. `--report`
prints the report this machine would contribute and sends nothing, and `--send`
(which needs `--report` and cannot be combined with `--json`) adds a prefilled
mail the user sends from their own account. With `--report` the model is not
assessed at all and nothing is fetched; a note on stderr names the model flags
that were ignored.

- `matched[]` — ranked `{ id, title, score, evidence[], symptom_matched, fix }`; scores run 0 to 100.
  The `fix` fields SKILL.md acts on are named in its step 1. `class`
  is what `rocm fix <id>` does on the machine the diagnosis describes
  ([SKILL.md](SKILL.md), step 3, explains each class; a class can differ by
  platform, which `rocm fix --json` gives per platform, and the listing spells
  `needs-argument` as `needs-arg`). `needs` is present only when the entry has one: the argument a
  `needs-argument` entry waits for. A `diagnose-only` entry carries an `info-` id
  rather than a `fix-N` / `fix-wsl-N` one because it has no fix to offer;
  `rocm fix` still takes that id and answers for it.
- `has_match` — whether any entry cleared `min_score_for_match`; the gate for acting
  on `matched` ([SKILL.md](SKILL.md), step 1).
- `min_score_for_match` (50), `high_confidence_threshold` (75).
- `out_of_scope` — set when the host's platform family has no catalog entries at all,
  and then `matched` is empty. Linux, Windows and WSL2 each have entries, so it does
  not fire on them.
- `python_environment` — JSON null unless the framework checks read a project
  environment (`--python`): `{ interpreter, source, torch_version,
  torch_build, directml, hip_library }`. `torch_build` is `hip=<version>`,
  `cuda=<version>`, or empty for a CPU-only torch, and `torch_version` and
  `torch_build` are both empty when no torch could be read there; `hip_library`
  is the HIP runtime library that torch loaded, empty when none was found. Run any `pip`
  step a fix prints as that `interpreter`.
- `route_when_no_match` — `{ target, url }`, the upstream tracker for when
  `has_match` is false. [Framework routing](#framework-routing) lists what it returns.
- `model` — set only when `--model <ref>` was passed; otherwise not set. Answers
  "will this model run here", without downloading the weights: for a curated
  model from the recipe catalog and this host's GPU/RAM, for one GGUF file
  outside the catalog with an `estimate` from that file's header, and for a
  whole GGUF repository with a `quantizations` object carrying a row per
  quantization it publishes (both below). Its fields include
  `verdict`, `evidence[]`, `alternatives[]`, `undetermined_reason`, `warnings[]`,
  `fix` and `route`; `warnings[]` carries the caveat that the figures are
  estimates wherever any were worked out, the standing note on which options
  `rocm serve` does not take, and — on a repository answer — the note that a
  device-visibility mask leaves unverified which card the rows were compared
  with (for one file that last note sits in `estimate.notes` instead).
  `verdict` is one of `ready`, `degraded`, `blocked`,
  `undetermined` — treat `undetermined` as "the CLI could not find out", never as
  evidence the model is incompatible. `alternatives[]` are curated models, each with the `model_ref` to pass to `rocm serve`. `model.fix` has
  the shape of a diagnosis `fix` with an empty `fix_id`: no catalog entry stands
  behind it, so `rocm fix` would reject one, and its steps are relayed rather than
  applied.
  `route` says where to report a model the CLI cannot answer for.
  For one GGUF file outside the catalog (a local `.gguf` path, or
  `owner/repo:QUANT`) the verdict stays `undetermined` and an `estimate` object
  is added, sized from the file's header (the weights are never downloaded).
  Its fields, by group:
  where it came from (`source`, `architecture`, `layers`); the outcome
  (`outcome` is `fits`, `does_not_fit` or `cannot_estimate`, and with
  `cannot_estimate` the `cannot_estimate_reason` and `detail` say why; the
  figures are still given when the reason is about the host (`no_gpu`,
  `accelerator_memory_unknown`, `unified_memory_unreadable`: what the model would
  need, with nothing to compare it to) and are null when it is about the file
  (`header_unreadable`, `not_a_model` for a multimodal projector named in place
  of a model, `split_file`, `latent_attention`, `no_attention_layers`,
  `missing_metadata`), and are given with no verdict for `unmeasured_layout` (a
  state-space, hybrid or mixture-of-experts model, part of whose memory is not
  counted or not measured, so the total can be too low) and for a
  `missing_metadata` header that lacks only the feed-forward or embedding width
  (the compute buffer is then understated)); what was asked for (`context_size`, `context_size_defaulted`,
  `kv_cache_type`); the memory figures (`weights_gib`, `kv_cache_gib`,
  `compute_buffer_gib`, `runtime_reserve_gib`, `total_gib`, the same in bytes as
  `weights_bytes`, `kv_cache_bytes`, `compute_buffer_bytes`,
  `runtime_reserve_bytes` and `total_bytes`, and `kv_cache_bytes_per_token`, the
  cache's cost of one token); the comparison (`available_gib` is the memory the
  estimate was compared against, not what is free: the total dedicated VRAM of
  the GPU with the most of it that ROCm can see, or -- on an integrated GPU --
  the ceiling on the pool it shares with the operating system.
  `available_is_shared_pool` says which of the two it is, and is the only way
  to tell them apart from the number alone; `max_context` is the largest context that fits, capped at
  `training_context`, and is null when GPU memory was not measured, when no
  verdict is given (`unmeasured_layout`, or `missing_metadata` with figures),
  and when not even one 256-token step fits; it can sit below `context_size` for an
  outcome of `fits`); and what the figures leave out
  (`conservative_ceiling` says the ceiling is known to be conservative,
  `suggestions[]` what would make it fit, `notes[]` the caveats).
  It is an estimate, not a tested minimum: report it as one.
  The CPU-fallback rule and what to do with a suggestion are in
  [SKILL.md](SKILL.md), Rules.
  A bare `owner/repo` names a repository rather than one file: the verdict
  stays `undetermined`, no `estimate` is set, and the figures arrive in
  `quantizations` instead — `repository` (as the user wrote it),
  `quantizations[]` (a row per quantization the repository publishes, smallest
  first), `projectors` (how many of its GGUF files are multimodal projectors,
  which are not language models and are not sized) and `context_size` (what
  every row was sized for). A row is flat, and `answer` says which kind of row
  it is: `estimated` carries the `estimate` fields above, and `not_estimated`
  carries `reason` — `budget_spent` (the budget the whole repository read
  shares ran out first), `too_many_quantizations` (the repository publishes
  more than one command reads) or `header_unreadable` — with a `detail` saying
  which in words. Every row carries `file` (the name in the repository),
  `quantization` (the label read off that name, null when the name carries
  none) and `size_bytes`. A row the command did not reach says so and is never
  filled in from another quantization's header, so treat a `not_estimated` row
  as unknown rather than as one that does not fit. An `estimated` row carries
  the whole breakdown in `--json`, the same `estimate` fields a single named
  file gets, so do not re-run the command for parts this answer already holds.
  It is the *text* report that prints only each row's total; `model.fix` points
  at `owner/repo:QUANT` for a reader of that table, not because the JSON is
  missing anything.

### `rocm fix [<id>] [--yes] [--dry-run] [--device-index N] [--json]`

Apply a fix by id (run with no id to list). `rocm fix --json` with no id prints
the catalog manifest instead: `contract_version`, one entry per fix, and the
`exit_codes` map from each exit's name to its number, and, when present,
`exit_code_descriptions`, what each exit means. It applies no fix and exits 0.
The skill reads `contract_version` before it diagnoses (Phase 0 in
[SKILL.md](SKILL.md)). `--json` with an id is refused. What to do with an outcome
is in SKILL.md, step 3.

Which entries are `auto` depends on the **host**, because `rocm fix`'s listing
marks each entry for the machine you run it on, never for every machine the id
applies to. "Auto-applicable" is the `auto` class on that host, the same as the
`fix.auto_applicable` flag in a diagnosis. An entry whose class is `print-only`
prints its plan for the user to run.

## A fix the CLI already named

Not every catalog entry is reached through `rocm diagnose`. Some are raised by
the engine that met the failure, which ends its message with the entry to apply:

No release note gates this section on a version, unlike most text tied to a
brand-new fix id: the mechanism below only ever activates on a paste that
already carries an `apply with: rocm fix <fix-id>` line the CLI itself
produced, which can only exist if the user's own installed CLI already has
that id in its catalog. The self-gating closes the risk a version note exists
to prevent -- a user on an older CLI cannot paste a line it never printed.

```
apply with: rocm fix fix-27-llamacpp-backend-crash
```

`fix-27-llamacpp-backend-crash` is the one that works this way today. The
Lemonade backend test run raises it when `rocm serve` or
`rocm engines install lemonade` finds that the installed llama.cpp server exits
as soon as it is run. **No `rocm diagnose` checker scores it**, so it never
appears in `matched[]`, however exactly the refusal is pasted. Usually that
leaves `has_match` false; where some other entry scores from the host's state,
`has_match` is true and the match is about something else, which is
[SKILL.md](SKILL.md) step 2's "no match that plausibly explains it" case. Either
way the diagnosis is not where this cause comes from: it is already in the text
the user is holding.

When a paste carries an `apply with: rocm fix <fix-id>` line the CLI printed:

- **Do not route it upstream, and do not ask for an issue.** In particular it is
  not "a failure of `rocm serve` itself" for this project's tracker: `rocm serve`
  is reporting a broken backend, which is the job it was given. Filing it sends
  the user away from a remedy they already have.
- **Take the `fix_id` from that line** and relay the entry as step 3 relays any
  other: `rocm fix <fix-id> --dry-run` prints the plan and changes nothing.
  Consent still gates applying, and `rocm fix --json` still says which
  platforms the id applies to and what its class is.
- **Still run `rocm diagnose`** with the pasted text, and relay anything it did
  establish about the host as step 2's last case does — worth doing anyway, never
  as the remedy. It is also what tells you the host's platform, which decides
  whether the Windows-only follow-on below applies.
- For `fix-27` the plan is print-only on every platform: say so at the start of
  the reply, as the vLLM section asks for its entries. On Windows an access
  violation (`0xC0000005`) in the exit code points on to
  `fix-21-msvc-redist-outdated`, which the entry names and which is print-only
  too. Do not offer that second step on Linux or WSL, where there is no MSVC
  runtime to update.
- A backend that *started* and listed no GPU device is a different refusal, with
  no fix id in it and nothing here to apply: it points at `rocm examine` and
  `rocm diagnose`, which is step 1 as written.

## Framework routing

`rocm diagnose` diagnoses frameworks built against the **system** ROCm/HIP:
PyTorch and llama.cpp. Apps that ship their own runtime are routed upstream **by
the skill** ([SKILL.md](SKILL.md), Framework routing): the route the CLI returns
has no arm for them.

`route_when_no_match` itself returns one of:

- **pytorch** → https://github.com/pytorch/pytorch/issues (tag with the rocm label)
- **llama-cpp** → https://github.com/ggml-org/llama.cpp/issues
- otherwise **rocm-core** → https://github.com/ROCm/ROCm/issues
