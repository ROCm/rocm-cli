Feature: Model serving

  # Interactive `rocm serve` (a terminal, not --verbose or --foreground) follows
  # download, load, and health on the status line until the server is ready or
  # the startup wait fails. Scenario serve-64 drives it under a real PTY; it
  # needs a live engine, so it is `@requires-gpu` and runs on the GPU lanes
  # only. serve-65 covers an engine that exits during startup on the no-GPU
  # mock lane with a stand-in engine. The stall, deadline and engine-failed
  # branches need a controllable engine, so no lane reaches them; `decide_serve_startup` and
  # `wait_for_serve_startup` in apps/rocm/src/serve_progress.rs are their
  # state matrix.

  # Per-platform expectations (pass / xfail / skip) are resolved at runtime from
  # the host capability probe + expectations.toml, keyed by the @id tag — not by
  # @expected-failure tags. Engine requirements are declared via @requires-engine
  # so the harness can skip a scenario whose engine can't start on this host.

  @id:serve-short-name-expansion
  Scenario: serve-01 - Short model names are expanded to their full name
    When the user serves a model using its short name
    Then the output shows the full model name

  # A short name is a catalog entry, and an entry can publish a different build
  # of the same model per engine, so the names need not be identical -- what must
  # hold is that each engine names the build it will serve.
  #
  # This discriminates nothing yet: the scenario is an expected failure on every
  # host while its xfail row stands, and the vLLM run stops before printing a
  # plan, so the step panics there whatever the lemonade half did. It becomes
  # regression coverage when that row is narrowed. serve-60 and the unit tests in
  # serve_cmd.rs are what hold the per-engine refs in the meantime.
  @id:serve-short-name-consistent-across-engines
  Scenario: serve-02 - Every engine expands a short name rather than serving it
    When the user serves the same short name with different engines
    Then every engine expands it to the full name of the model it will serve

  @id:serve-discoverable-by-name
  Scenario: serve-03 - A running model server is discoverable by name
    Given a model is being served on the default port
    And the model is registered with the CLI
    When the user lists running services
    Then the service appears with the correct model name and connection details

  @id:serve-connection-details
  Scenario: serve-04 - Running services show the correct connection details
    Given a model is being served on a non-default port
    And the model is registered with the CLI
    When the user lists running services
    Then the connection details match the actual server port

  # vLLM serve + inference (safetensors model). Engine coverage: vLLM. This is the
  # deliberate vLLM half of a per-engine pair with `serve-lemonade-inference`
  # below, so it stays pinned to vLLM (the slug names the engine). It is also the
  # vLLM per-PR canary: one real vLLM serve runs on every PR so a broken serve is
  # caught before merge, while the heavier `@merge-queue` serves
  # (`serve-default-engine-working-endpoint`, `serve-default-engine-inference`,
  # and `serve-readiness-contract`) run only in the merge queue (not on gfx942).
  @id:serve-vllm-inference @requires-gpu @requires-engine:vllm
  Scenario: serve-05 - A served model responds to inference requests on vLLM
    Given a managed runtime is active
    And a model is being served on GPU
    When the user sends a chat completion request
    Then the response contains a model reply
    And the response identifies the correct model
    And the services list reports the engine's actual backend device

  # Large-model coverage (dogfooding W9): serve a representative large model for
  # each GPU platform end-to-end at least once. The model follows the lane's serve
  # engine: the vLLM lanes (MI300X, MI350P) use Qwen/Qwen3.6-27B; the Lemonade lanes
  # (Strix Halo, R9700, W7900) use the unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL
  # checkpoint, hardware-verified on Strix Halo. These slow loads stay off the
  # ordinary per-PR path, and the longer readiness timeout also gives the first
  # inference request enough time to complete.
  @id:serve-large-model-inference @requires-gpu @serve-timeout:2400 @nightly
  Scenario: serve-06 - A large platform-specific model serves and responds to inference
    Given a managed runtime is active
    And a large model is being served on GPU
    When the user sends a chat completion request
    Then the response contains a model reply
    And the response identifies the correct model

  # Lemonade serve + inference (GGUF model). Engine coverage: Lemonade. The
  # lemonade per-PR canary: one real lemonade serve runs on every PR (the
  # counterpart to the vLLM canary above).
  #
  # ROCMAI-550's device-reporting Then is a live assertion on every lane that
  # runs this scenario, lemonade+linux included: the ROCMAI-898 row that
  # expected the whole scenario to fail there was deleted (#1185), so it is
  # expected to pass, and expectations.toml's header gives the evidence. The
  # device it checks is the one `reported_device` in
  # engines/lemonade/src/device_policy.rs puts in the service's health report.
  @id:serve-lemonade-inference @requires-gpu @requires-engine:lemonade
  Scenario: serve-07 - A model served on lemonade responds to inference requests
    Given a managed runtime is active
    And a GGUF model is being served on lemonade
    When the user sends a chat completion request
    Then the response contains a model reply
    And the response identifies the correct model
    And the services list reports the engine's actual backend device

  # Explicit HF-checkpoint canary: `owner/repo:variant` runs the selected GPU
  # llama-server directly and fails if that backend binary is missing. Named
  # catalog entries can also serve directly on Linux when their metadata is
  # simple enough; other registered entries use Lemonade's router. Both canaries
  # use the same small checkpoint, sharing the cache without another download.
  @id:serve-hf-checkpoint-inference @requires-gpu @requires-engine:lemonade
  Scenario: serve-08 - A canonical Hugging Face checkpoint serves and responds to inference
    Given a managed runtime is active
    And a canonical Hugging Face GGUF checkpoint is being served on lemonade
    When the user sends a chat completion request
    Then the response contains a model reply
    And the response identifies the correct model

  # Default-engine serve (no --engine): the effective engine is the platform
  # default from the capability probe, so this covers whichever engine the host
  # would actually pick.
  @id:serve-default-engine-working-endpoint @requires-gpu @merge-queue
  Scenario: serve-09 - Serving a model without specifying an engine produces a working endpoint
    Given a managed runtime is active
    When the user serves a model without specifying an engine
    Then an engine is selected automatically
    And the model is reachable

  # The inference half of serve-09.
  @id:serve-default-engine-inference @requires-gpu @merge-queue
  Scenario: serve-10 - A default-engine served model responds to inference requests
    Given a managed runtime is active
    When the user serves a model without specifying an engine
    Then the model responds to inference requests

  # Default engine on Instinct: a vLLM-capable model served without --engine on
  # an Instinct data-center GPU (gfx*-dcgpu) defaults to vLLM. Checks only the
  # selection PLAN, not endpoint readiness. The assertion is vLLM-specific, so it
  # only applies where vLLM is the effective engine — `@requires-engine:vllm`
  # skips it on lemonade-default hosts (Strix Halo), where asserting a vLLM
  # default would be a guaranteed false failure.
  @id:serve-vllm-default-on-instinct @requires-gpu @requires-engine:vllm
  Scenario: serve-11 - vLLM is the default serving engine on Instinct
    Given a managed runtime is active
    When the user serves a vLLM-capable model without specifying an engine
    Then vLLM is selected as the default engine

  # Readiness contract: when the CLI reports a service ready, inference must work.
  # Engine-agnostic — the served model+engine follow the host (see
  # `a model is being served on GPU`), so this holds the contract on every GPU
  # platform that runs it (the merge queue skips gfx942). Readiness is gated on a real inference probe, which is what makes
  # this contract hold rather than race the model load.
  @id:serve-readiness-contract @requires-gpu @merge-queue
  Scenario: serve-12 - A service reported ready can immediately serve inference
    Given a managed runtime is active
    And a model is being served on GPU
    When the CLI reports the service as ready
    Then an inference request succeeds immediately

  # GPU-required enforcement (EAI-7400). Under the GPU-required default, a host
  # with no usable AMD GPU must refuse to serve — before any engine is prepared or
  # launched — with an actionable message, never a CPU or device-0 fallback. Runs
  # on the no-GPU mock host, so it gates every PR (@requires-no-gpu, no GPU needed).
  @id:serve-no-gpu-fails-fast @requires-no-gpu
  Scenario: serve-13 - Serving is refused on a host with no AMD GPU
    When the user serves a model under the GPU-required default
    Then serving is refused before any engine starts
    And the user is told no AMD GPU was detected

  # Parse-time refusal: `--temperature -1` (space form) must reach the value
  # parser and report the range error, not clap's "unexpected argument". The
  # check runs inside argument parsing, before engine selection or any GPU
  # pre-flight, so it needs no GPU and no engine and gates every PR (ungated).
  @id:serve-negative-temperature-rejected
  Scenario: serve-14 - Serving with a temperature below zero is refused with a clear reason
    When the user serves a model with a negative sampling temperature
    Then serving is refused before any engine starts
    And the CLI explains that temperature cannot be negative

  # The masked-device path: on a real GPU host where every device is hidden, the
  # GPU-required serve must treat it as "no GPU" and refuse, not fall back. Runs on
  # GPU hardware (Strix Halo / Instinct).
  @id:serve-masked-devices-fail @requires-gpu @requires-os:linux
  Scenario: serve-15 - Serving is refused when every GPU is masked from view
    When the user serves a model with every GPU masked from view
    Then serving is refused before any engine starts
    And the user is told no AMD GPU was detected

  # Honest device selection: a `--gpu` index that does not exist on the host is
  # rejected outright, never silently remapped to another device (no device-0
  # fallback), and no server is started for it. Runs on GPU hardware: on a no-GPU
  # host the GPU-required pre-flight refuses ("no usable AMD GPU") before the
  # index is ever validated, so the index-specific rejection can only be observed
  # where a real device is present.
  #
  # Runs on Windows too (ROCMAI-824). Native Windows has no KFD probe and amd-smi
  # is usually unusable there, so `--gpu` used to be accepted unchecked and a
  # managed service launched for it. The index is now checked against the AMD
  # adapters Windows lists.
  #
  # This is the live coverage for an index the host does not have. The *masked*
  # sub-case — an index that exists but is hidden by an active visibility mask —
  # is a different refusal and owns its own scenarios, serve-19 and serve-20.
  # The step here accepts several refusal wordings only because which authority
  # answers depends on the lane: the visible set when it could be enumerated,
  # the raw amd-smi count when it could not.
  @id:serve-absent-gpu-index-rejected @requires-gpu
  Scenario: serve-16 - Serving pinned to a GPU that does not exist is refused
    When the user serves a model pinned to a GPU index that does not exist
    Then serving is refused before any engine starts
    And the user is told that GPU index is unavailable
    And no local server was recorded

  # A runtime and an environment are two ways to pick what a serve runs against,
  # and choosing both at once is ambiguous, so the CLI rejects the combination
  # during argument parsing — before any engine or GPU work. No device needed, so
  # this runs on the mock lane every PR.
  @id:serve-runtime-and-env-selectors-conflict
  Scenario: serve-17 - Selecting both a runtime and an environment at once is refused
    When the user serves a model selecting both a runtime and an environment
    Then serving is refused before any engine starts
    And the user is told the two selectors cannot be combined

  # The failure is injected at Lemonade's backend-install boundary in debug/test
  # builds, after the CLI has selected Lemonade but before any runtime download or
  # machine mutation. That makes the user-visible retry and final recovery command
  # deterministic on the blocking no-GPU lane rather than relying on a real 3 GiB
  # transfer to fail at just the right moment.
  @id:serve-lemonade-preparation-recovery @requires-no-gpu
  Scenario: serve-18 - Repeated Lemonade preparation failure gives the user a recovery path
    Given Lemonade preparation cannot complete
    When the user serves a model with Lemonade
    Then serving stops after one automatic retry
    And the user is told how to reinstall Lemonade and retry serving

  # Visible-ordinal correctness (EAI-7194): a `--gpu` index that physically EXISTS
  # on the host but is hidden by an active visibility mask
  # (HIP_VISIBLE_DEVICES/ROCR_VISIBLE_DEVICES) must be validated against the
  # VISIBLE set and refused — never silently remapped onto a visible device. This
  # is distinct from serve-16 (an index beyond the device count): here the index
  # is in range yet masked out. On a multi-GPU host (e.g. MI300X) `--gpu 1` under
  # `HIP_VISIBLE_DEVICES=0` is in range but masked, exercising the visible-set
  # rejection directly. It holds on a single-GPU host too, so this stays ungated:
  # the mask names device 0, which exists there, so the visible set still resolves
  # to [0] and ordinal 1 is refused against it. (Contrast serve-20, whose mask
  # names a device a single-GPU host does not have — see the note there.) Either
  # way an honest refusal rather than a remap, which is what this asserts. Runs on
  # GPU hardware.
  @id:serve-masked-gpu-index-rejected @requires-gpu @requires-os:linux
  Scenario: serve-19 - Serving pinned to a GPU hidden by the visibility mask is refused
    When the user serves a model pinned to a GPU hidden by the visibility mask
    Then serving is refused before any engine starts
    And the user is told the pinned GPU is unavailable

  # ROCR-vs-HIP ordinal space (EAI-7194): `ROCR_VISIBLE_DEVICES` masks at the ROCr
  # level and HIP re-indexes the surviving devices as 0..N, whereas rocm-cli pins
  # and exports its choice through `HIP_VISIBLE_DEVICES`. So a `--gpu` index must
  # be validated in that re-indexed HIP space, not against the physical ROCR
  # tokens. On a multi-GPU host `ROCR_VISIBLE_DEVICES=1` leaves one device that HIP
  # sees as ordinal 0; `--gpu 1` is therefore out of the visible set and must be
  # refused — before the fix it was read as the physical token 1, wrongly accepted,
  # then exported as HIP ordinal 1 that no longer binds. The complementary
  # accept-path (`--gpu 0` binding the surviving physical device) needs live
  # multi-GPU hardware and is covered by the `usable_amd_gpu_indices_from` unit
  # tests.
  #
  # KNOWN GAP — why this needs `@requires-multi-gpu` rather than just a GPU:
  # a mask token `>= present` is not a device the host has, so
  # `usable_amd_gpu_indices_from` cannot resolve the visible set and reports
  # "unknown" (`None`) rather than an authoritative answer. On a SINGLE-GPU host
  # `ROCR_VISIBLE_DEVICES=1` is exactly that shape, and `--gpu` validation then
  # falls back to `detect_gpu_count()`'s best-effort `amd-smi list` count. That
  # count does NOT honour the mask (amd-smi reads sysfs/KFD, not ROCr), so where
  # amd-smi is installed it answers 1 and the ordinal is refused as "out of
  # range"; where amd-smi is absent or unparseable it answers `None` and the serve
  # is ALLOWED, not refused — which is what the single-GPU lane observed. So the
  # outcome on one GPU turns on whether amd-smi happens to be present, and only a
  # second device makes the refusal follow from the mask itself. The permissive
  # unknown-mask fallback is deliberate (an unprobeable host must not be blocked
  # from serving) and EAI-7194 does not change it. Sibling scenario serve-19 uses
  # a `HIP_VISIBLE_DEVICES` mask naming a device that DOES exist, so its visible
  # set resolves on one GPU too and it stays ungated.
  #
  # KNOWN GAP — lanes whose job reaches one GPU: `@requires-multi-gpu` (the
  # gate in `resolve`, tests/e2e-cucumber/src/expectation.rs) counts with
  # `probe_amd_gpu_count` (tests/e2e-cucumber/src/capability.rs) the GPUs the
  # kernel exposes to the job (its KFD GPU nodes) rather than the cards on the
  # bus, so this skips on a lane whose job reaches a single GPU even when the
  # host has several. Where KFD lists no GPU node or cannot be read, the count
  # falls back to the amdgpu DRM cards, which can describe the whole host.
  # Whether a lane runs it follows the count each job's probe reads, which can
  # differ between runs of one lane (the comment on the `w7900` arm of `cap` in
  # expectation.rs's tests records 1 and 4 on two days); a run's
  # `platform.json` lists the scenario, with the reason, where it was skipped.
  @id:serve-rocr-reindexed-gpu-index-rejected @requires-gpu @requires-multi-gpu @requires-os:linux
  Scenario: serve-20 - Serving pinned past the ROCR-reindexed visible set is refused
    When the user serves a model pinned past the ROCR-reindexed visible set
    Then serving is refused before any engine starts
    And the user is told the pinned GPU is unavailable

  # Both visibility variables at once (EAI-7194): they compose, they are not
  # alternatives. ROCr applies first and HIP only re-indexes and selects among the
  # survivors, so `ROCR_VISIBLE_DEVICES=` (hide everything) leaves HIP nothing to
  # see and `HIP_VISIBLE_DEVICES=0` cannot bring a device back. The GPU-required
  # serve must therefore refuse, exactly as serve-15 does for a HIP-only empty
  # mask. Before the fix the probe preferred the HIP mask and discarded the ROCR
  # one entirely, resolved the visible set to [0], and let the serve proceed onto a
  # device the runtime had already hidden. Runs on GPU hardware: on a no-GPU host
  # the same refusal fires for having no device at all and would prove nothing.
  @id:serve-rocr-empty-mask-beats-hip-mask @requires-gpu @requires-os:linux
  Scenario: serve-21 - Serving is refused when ROCR hides every GPU a HIP mask names
    When the user serves a model with ROCR hiding every GPU a HIP mask names
    Then serving is refused before any engine starts
    And the user is told no AMD GPU was detected

  # A managed serve that fails leaves its record on disk, and the default
  # `rocm services list` hides it because it is not live. The header then read
  # "none ready", the list was empty, and nothing on screen said a record
  # existed or how to read its log - so a user whose serve failed saw the same
  # screen as a user who had never served at all. The default view now counts
  # what it hides and names the two commands that reach it. No GPU and no real
  # serve: the record is planted, so this runs on every lane.
  @id:serve-past-attempts-surfaced
  Scenario: serve-22 - A failed local server is counted in the default list
    Given a local server attempt has failed
    When the user lists running services
    Then the list reports the attempt and how to look at it

  # Pre-launch OOM guidance (EAI-8058). When the GPU a serve is pinned to is
  # nearly out of VRAM, the plan must warn before launch and — for vLLM — name the
  # `--gpu-memory-utilization` knob that avoids the OOM, closing the loop with the
  # `diagnose`/`fix` catalog. The GPU lane's real cards are comfortably free, so the
  # near-full reading is injected via `ROCM_E2E_FORCE_LOW_VRAM` in debug/test builds:
  # a single synthetic device on this non-APU host keeps the warning honest, while
  # the engine still launches against the real, free device. Runs on the vLLM GPU
  # lane; the mock lane has no GPU to pin, and an APU's shared-memory carveout would
  # legitimately withhold the warning. `--managed` serves under the GPU-required
  # device policy, which refuses before it ever builds a plan unless a ROCm
  # runtime is active — hence the same `a managed runtime is active` precondition
  # every other real-serve scenario on this lane opens with.
  @id:serve-vllm-low-vram-oom-guidance @requires-gpu @requires-engine:vllm @requires-os:linux
  Scenario: serve-23 - A vLLM serve plan on a nearly-full GPU points at the memory knob
    Given a managed runtime is active
    And the selected GPU is reported nearly out of VRAM
    When the user previews a vLLM serve plan pinned to that GPU
    Then the serve plan warns the GPU is low on VRAM
    And the serve plan explains how to lower vLLM's memory reservation

  # `--require-api-key` reuse refusal (#604). A running server's key is read once
  # at launch; reuse cannot retroactively satisfy a demand for auth the server
  # never got, so the idempotency guard refuses instead of upgrading the record
  # in place (see `spawn_managed_engine_child` in `service_launch/spawn.rs`). This is the
  # local-side proof that the printed stop hint is not just present but correct
  # and directly runnable: the scenario stops the service with it and checks the
  # record is left `stopped`, the same proof `@id:service-stop-yes-stops-a-
  # running-service` gives the summary's own hint. The idempotency match is keyed
  # on (engine, canonical model id) only — not a real listening port or process —
  # so a planted record is enough; no actual Lemonade load is needed. Runs on the
  # Lemonade GPU lane because `--managed` serve still refuses before reaching
  # this guard without a live GPU, same as every other `@requires-gpu` scenario
  # on this lane. Linux-only: `--require-api-key` forces auth even on a loopback
  # bind, and the serve path's `ensure_public_bind_engine_supported` guard
  # (defined in `service_launch/endpoint_auth.rs`, called from `serve_cmd.rs`)
  # refuses that combination for Lemonade on Windows (its server can't receive the
  # key through the Windows detached-spawn primitive), so this scenario cannot
  # reach the refusal it exercises there.
  @id:serve-require-api-key-refuses-unauthenticated-reuse @requires-gpu @requires-engine:lemonade @requires-os:linux
  Scenario: serve-24 - Reusing a running server without a key refuses a --require-api-key request
    Given a managed runtime is active
    And an unauthenticated Lemonade service is already running for that model
    When the user serves that same model again with --require-api-key
    Then the CLI refuses and names the exact command to stop the existing service
    And running that command actually stops the service

  # ROCMAI-543: a Windows console on the OEM code page (437) renders a UTF-8 em
  # dash, and other non-ASCII punctuation, as mojibake (e.g. "ΓÇö") instead of
  # transliterating it. `rocm model` is the flagship instance of that bug class;
  # this pins the fix at the CLI-output level (not just the internal renderer
  # unit tests in apps/rocm/src/main.rs) so a future catalog label or hint line
  # cannot reintroduce it unnoticed. No GPU needed: the command only reads the
  # built-in catalog.
  #
  # The step says ASCII-only rather than punctuation-only because that is what
  # it enforces: the rule is about the *bytes* on a redirected stream, so a
  # non-ASCII letter or CJK label would be exactly as unreadable on code page
  # 437 as an em dash is. Narrowing the assertion to a punctuation class to
  # match a narrower wording would make this scenario weaker than the
  # whole-tree contract in xtask/src/ascii_output_contract.rs that it mirrors.
  @id:serve-model-list-output-is-ascii
  Scenario: serve-25 - The recommended model list prints ASCII-only text
    When the user lists recommended models
    Then the model list output contains only ASCII characters

  # AIM serve + inference canary (ROCMAI-554). This scenario deliberately still
  # serves via the raw AIM Docker image reference rather than the catalog
  # recipe added in ROCMAI-555 — it's a hardware-verified canary pinned to one
  # exact image/profile, not a catalog-discovery test. Because it names the raw
  # image, the catalog's GPU-family refusal (no profile for Strix Halo) does not
  # apply to it. `@requires-engine:aim`
  # skips here when Docker is unreachable OR the gfx family isn't one aim is
  # verified on (see `HostCapability::engine_available`'s "aim" arm — Radeon
  # gfx110X/120X and Strix Halo gfx1151, not Instinct); a Strix Halo
  # self-hosted runner with Docker is where this actually runs.
  # `@nightly` keeps the AIM scenarios (these two and serve-63) off the
  # pull-request lanes: each one pulls the image and a 9B checkpoint on a cold
  # runner and may wait out the full 1200s readiness cap, so these two on the
  # Strix Ubuntu job (~25 min without them, 45 min cap) ended every run at
  # the cap. That job now runs
  # only on push, dispatch and nightly, never on pull_request. They run only when
  # E2E_INCLUDE_NIGHTLY is set (nightly.yml, or an include_nightly dispatch of
  # e2e-selfhosted.yml) on a host that has Docker and a supported GPU.
  # On a host without Docker they skip (the nightly job logs whether Docker is
  # reachable). serve-27's stop failure on Strix Halo Ubuntu (rocm-cli#1058)
  # passed on the 2026-11-15 and 2026-11-16 nightlies, so its xfail row is gone.
  # `@serve-timeout:1200`
  # widens both the harness's readiness poll and the CLI's own
  # ROCM_CLI_AIM_READY_TIMEOUT_SECS (see isolate_cmd) — a cold-start HF weight
  # download for this 9B model legitimately exceeds the engine's default
  # 5-minute readiness cap.
  @id:serve-aim-inference @requires-gpu @requires-engine:aim @serve-timeout:1200 @nightly
  Scenario: serve-26 - A model served on AIM responds to inference requests
    Given a managed runtime is active
    And a model is being served on aim
    When the user sends a chat completion request
    Then the response contains a model reply
    And the response identifies the correct model

  # Lifecycle parity for AIM (ROCMAI-554). AIM's engine integration is new
  # enough that nothing had yet proven a container-backed service can be
  # stopped and relaunched like any other managed engine's — this reuses the
  # same stop path the serve-retry logic and scenario teardown already rely
  # on (`stop_managed_services`, via the `stop_aim_service` step), and the
  # same serve+inference fixture `serve-26` uses, rather than adding a new
  # stop/restart mechanism just for AIM.
  #
  # It stays expect-pass (no xfail row), but the stop it checks can race: after
  # a deliberate stop, `stop_service` and the supervisor's `finish_after_exit`
  # (both in engines/aim/src/process.rs) each remove the container, and Docker
  # refuses the second `docker rm -f` with `removal of container ... is already
  # in progress`. `remove` in engines/aim/src/docker.rs retries on that reply
  # until `REMOVAL_IN_PROGRESS_WAIT`; the unit tests
  # `remove_waits_out_a_removal_that_is_already_in_progress`,
  # `remove_fails_when_a_removal_in_progress_never_finishes` (docker.rs) and
  # `a_forced_stop_survives_a_removal_already_in_progress` (process.rs, the stop
  # `rocm services stop` sends) hold the retry and its bound. A stop that still
  # fails with it carries `still in progress after` and how long it kept trying
  # in the `not confirmed: the engine's own stop failed:` evidence line (the
  # line is built in apps/rocm/src/services_text.rs): the removal outlasted the
  # wait.
  @id:serve-aim-lifecycle-parity @requires-gpu @requires-engine:aim @serve-timeout:1200 @nightly
  Scenario: serve-27 - A stopped AIM service can be restarted and serves inference again
    Given a managed runtime is active
    And a model is being served on aim
    When the user stops the AIM service
    And the user serves that same model on aim again
    And the user sends a chat completion request
    Then the response contains a model reply
    And the response identifies the correct model
  # The `/dev/kfd` pre-flight (EAI-8457) is covered by `examine-31` in
  # `examine.feature`, not here, and this note records why the scenario lives
  # there rather than alongside the serve probes it also guards.
  # The behaviour: on a Linux host where the KFD device cannot be opened,
  # `rocm_core::amd_smi_json` declines the launch outright, so `serve`'s
  # `gpu_vram_usage` and `detect_gpu_count` degrade to service state alone where
  # they previously attempted the spawn. The same chokepoint serves `rocmd`'s
  # bridge snapshot, and that surface is the one a scenario can observe
  # directly: the snapshot reports `amd_smi_available` and a note that says why,
  # as JSON, in one command. `serve`'s probes discard their error with `.ok()?`
  # by design, so the declined branch is visible there only as the absence of a
  # GPU-aware placement -- which a GPU-less lane cannot tell apart from having
  # no GPU. One scenario on the observable surface beats a weaker one here.
  # Reaching either branch needs the `e2e-test-hooks` seam
  # `ROCM_E2E_KFD_DEVICE` (`rocm_core::preflight_kfd_device`), which moves the
  # device the gate opens. `ROCM_CLI_TEST_HOST_ROOT` cannot substitute: the gate
  # keeps the real node's veto on purpose, so a simulated root can make it
  # decline but never allow -- see
  # `the_kfd_gate_honours_a_simulated_root_but_keeps_the_real_device_veto`.
  # Also covered at unit level in `rocm-core`, each confirmed non-vacuous by
  # mutation: `the_kfd_gate_stops_amd_smi_before_it_is_spawned` asserts the gate
  # stops the *spawn* (a fake `amd-smi` leaves a marker file that must not
  # appear), with the same fixture re-run against a readable device to prove the
  # fake would otherwise have executed;
  # `the_public_amd_smi_entry_point_gates_on_the_real_kfd_device` pins that the
  # production wrapper gates on the real device; and
  # `the_e2e_kfd_path_seam_moves_the_gate_without_disabling_it` pins that the
  # seam above relocates the probe instead of skipping it.
  # Regression test for the reuse exemption (ROCMAI-419 review). Under the
  # default `gpu_required` policy a host with no usable AMD GPU refuses `rocm
  # serve` outright, before any engine work. Re-issuing `serve` against a managed
  # service that is *already running* for the same engine and model launches
  # nothing and pins no GPU, so it is exempt: the pre-gate opens and the run
  # reaches the reuse short-circuit even on a GPU-less host.
  #
  # This is the only scenario that proves the exemption's happy path end to end,
  # and the only one of the five that can: serve-29 plants a record for a
  # different model, serve-30 and serve-32 each plant one this invocation cannot
  # actually reuse, and serve-31 runs on a host that *has* a GPU. It runs on the
  # no-GPU mock host, so it gates every PR and allocates no GPU memory.
  @id:serve-reuse-exempt-from-no-gpu-refusal @requires-no-gpu @requires-os:linux
  Scenario: serve-28 - Reuse succeeds on a GPU-less host
    Given a live managed vLLM serve is already running
    When the user opens its interactive serve summary
    Then the summary reflects the reused already-running service

  # Regression test for the GPU fail-fast contract (EAI-8059 review). The reuse
  # pre-gate that lets an already-running service skip the no-usable-GPU bail used
  # to key on the ENGINE alone, so any live managed service was enough to pull the
  # reuse probe's engine work — for a self-managing engine, an
  # `ensure_self_managed_engine_ready` that prints "Preparing <engine> for GPU
  # serving..." and downloads an install — in front of the bail. On a GPU-less
  # host that is exactly backwards: the invocation can never reuse a service for a
  # DIFFERENT model, so it must refuse first and prepare nothing.
  #
  # Lemonade specifically, because it is the engine that manages its own runtime
  # and therefore the one whose preparation is user-visible; the planted record
  # names lemonade too, so the engine matches and the MODEL is the only thing
  # keeping the pre-gate shut. Scenario 13 already covers the plain refusal with
  # no service planted at all, and serve-28 plants the SAME model, so neither
  # discriminates the model keying — this one does.
  #
  # The second premise makes the refusal's ORDERING observable. `rocm serve`
  # resolves its runtime selection below the bail on purpose: that resolution
  # reaches `recover_setup_runtime_registration`, which writes a runtime registry
  # manifest and can fail with a manifest error in place of the no-GPU message.
  # Nothing enforced the ordering, because recovery returns early when no setup
  # venv is configured and the e2e roots carry none — so moving the call above
  # the bail left all three refusal scenarios green. Planting a configured setup
  # venv that the registry has not yet recorded is what makes the write reachable,
  # and the last Then is what refuses it.
  @id:serve-unrelated-live-service-still-fails-fast @requires-no-gpu
  Scenario: serve-29 - A live service for another model does not soften the no-GPU refusal
    Given a live managed Lemonade serve for an unrelated model
    And setup names an unregistered runtime folder
    When the user serves a different model with Lemonade under the GPU-required default
    Then serving is refused before any engine starts
    And the user is told no AMD GPU was detected
    And no engine was prepared for GPU serving
    And no runtime registry manifest was written

  # Regression test for the reuse pre-gate's *acceptance* term (EAI-8059
  # review). serve-28 plants a record this invocation really can reuse, and
  # serve-29 plants one for a different model, so the gate's outer condition is
  # false there. Neither reaches the case this one does: a live service that
  # matches on liveness, engine and canonical model id — so the outer condition
  # holds — but that `spawn_managed_engine_child` would still refuse. Deciding
  # the no-GPU bypass on the weaker test sent the user to a dead end: the bail
  # was skipped, the spawn told them to stop the running server and re-run, and
  # the re-run — with nothing left to reuse — hit the no-GPU refusal the first
  # run had bypassed. The advice named a command that could not clear the
  # condition.
  #
  # `--require-api-key` against a service that has no key is the cheapest way to
  # make `managed_service_reuse_refusal` answer Some on a record that is
  # otherwise a perfect match. The discriminating assertion is the absence of
  # the stop advice: with the gate back on
  # `existing_live_managed_service(..).is_some()` the run reaches the spawn and
  # prints it. `--env-id` satisfies model resolution without installing a
  # runtime, exactly as serve-28 does. The recipe term is a separate argument of
  # the same predicate and is not covered here — serve-32 covers it.
  @id:serve-unreusable-live-service-still-fails-fast @requires-no-gpu @requires-os:linux
  Scenario: serve-30 - A live service this invocation cannot reuse does not soften the no-GPU refusal
    Given a live managed vLLM serve is already running
    When the user serves that same model with --require-api-key under the GPU-required default
    Then serving is refused before any engine starts
    And the user is told no AMD GPU was detected
    And the user is not told to stop the running server

  # The reuse pre-gate's OTHER half, and the only lane that can see it. serve-28,
  # 29, 30 and 32 all run on GPU-less hosts, where `host_has_no_usable_gpu` is
  # true and the gate's outcome is decided entirely by the live-service term — so
  # none of them can tell the current gate from the one it replaced. Neither can the
  # unit test (`the_reuse_pregate_stays_shut_on_a_host_that_has_a_usable_gpu`):
  # it calls `reuse_pregate_opens` directly, so it pins the helper but not
  # `serve()`'s decision to pass the host predicate into it. Drop that argument
  # at the call site and the whole suite stays green.
  #
  # This scenario is the discriminator, and it needs a real GPU: on a host that
  # HAS one the gate must stay shut, so `--gpu` validation keeps the position
  # #267 (`945d81b`) gave it and an out-of-range ordinal is refused before any
  # engine or registry work. The planted record matches on liveness, engine and
  # model, so the live-service term is TRUE here — the host predicate is the only
  # thing holding the gate shut, which is exactly what makes the mutation visible.
  #
  # `setup names an unregistered runtime folder` is what makes the ordering
  # observable, the same way it does in serve-29: it plants the one state that
  # makes `recover_setup_runtime_registration`'s write reachable. No `--env-id`
  # here, deliberately — `validate_engine_selection_runtime` only reaches that
  # recovery when neither `--runtime-id` nor `--env-id` is given, so passing one
  # would make the last Then vacuous. With the gate wrongly open the manifest is
  # re-filed before the refusal and that Then goes red; with it shut the registry
  # is still empty.
  @id:serve-live-reuse-candidate-does-not-preempt-gpu-validation @requires-gpu @requires-os:linux
  Scenario: serve-31 - A reusable live service does not pull engine work ahead of --gpu validation
    Given a live managed vLLM serve is already running
    And setup names an unregistered runtime folder
    When the user serves that same model pinned to a GPU index that does not exist
    Then serving is refused before any engine starts
    And the user is told that GPU index is unavailable
    And no runtime registry manifest was written

  # The recipe argument of the reuse decision, and the only check in the repo
  # that fails when `serve()` stops passing it. serve-30 is the same shape for
  # `--require-api-key`, but it cannot stand in for this one: the two arguments
  # are independent, and the record every other scenario plants carries no
  # recipe at all (`engine_recipe_json: null`), which is exactly what a serve
  # with no recipe-bearing flags asks for — so the recipe argument matches
  # whether `serve()` passes it or passes nothing, and dropping it changed no
  # outcome anywhere.
  #
  # `--tool-call-parser hermes` is the cheapest way to make the requested recipe
  # non-null without a catalog entry: on vLLM it synthesizes a recipe hint even
  # for a model that has none, so `managed_service_reuse_refusal` sees a
  # mismatch against the planted record's null and refuses reuse. This
  # invocation therefore earns no bypass and must still get the no-GPU refusal.
  # Pass `None` for that argument at the call site and the mismatch disappears,
  # the bypass is granted, and the run reaches the spawn — which refuses with
  # the recipe-mismatch message instead, so the no-GPU assertion goes red.
  # `--env-id` satisfies model resolution without installing a runtime, exactly
  # as serve-28 and serve-30 do.
  @id:serve-recipe-mismatched-live-service-still-fails-fast @requires-no-gpu @requires-os:linux
  Scenario: serve-32 - A live service with a different recipe does not soften the no-GPU refusal
    Given a live managed vLLM serve is already running
    When the user serves that same model with a tool-call parser under the GPU-required default
    Then serving is refused before any engine starts
    And the user is told no AMD GPU was detected
    And the user is not told to relaunch the server with different options

  # Native-Windows platform gate (ROCMAI-823). `rocm engines list` already
  # reports vLLM as `runtime: unsupported_native_windows`; `serve` takes the
  # same decision (`engine_ruled_out_by_platform`) and refuses before runtime
  # resolution or any launch. Before the gate, an active runtime let this print
  # "managed service launched" and exit 0 while the engine died with no output.
  # Hermetic (a planted read-only runtime, no GPU, no network, no engine, no
  # `e2e-test-hooks`), so the required `windows-build-and-test` lane selects it
  # via `E2E_ALSO_RUN_IDS`.
  @id:serve-vllm-refused-on-native-windows @requires-os:windows
  Scenario: serve-33 - Serving with vLLM on native Windows is refused before anything launches
    Given a registered read-only runtime
    And the first runtime is active
    When the user serves a model with the vLLM engine
    Then serving is refused before any engine starts
    And the user is told vLLM needs WSL or Linux, or the Lemonade engine to serve
    And no local server was recorded

  # The install half of the same gate. Without it `rocm engines install vllm`
  # either failed on an unrelated "no active ROCm runtime" error (as here, with
  # no runtime) or went on to run the install. Hermetic, and selected into the
  # required Windows lane for the same reason as serve-33.
  @id:serve-vllm-install-refused-on-native-windows @requires-os:windows
  Scenario: serve-34 - Installing vLLM on native Windows is refused with the platform reason
    When the user installs the vLLM engine
    Then the install is refused
    And the user is told vLLM needs WSL or Linux, or the Lemonade engine to install

  # The same refusal with a runtime present, which is the case that used to go
  # on to install. The runtime resolves as a managed Python environment and a
  # recording stand-in replaces `uv`, so an install that was NOT refused would
  # run `uv pip install vllm`; nothing fetched is shown by that never happening,
  # not only by the exit message.
  @id:serve-vllm-install-with-runtime-refused-on-native-windows @requires-os:windows
  Scenario: serve-35 - Installing vLLM on native Windows with an active runtime never starts the install
    Given a registered read-only runtime
    And the first runtime is active
    And the runtime has a Python interpreter and uv is a recording stand-in
    When the user installs the vLLM engine
    Then the install is refused
    And no vLLM install was started
    And the user is told vLLM needs WSL or Linux, or the Lemonade engine to install

  # ROCMAI-556: a gated AIM image is refused before anything is pulled when no
  # Hugging Face token was passed. The check runs ahead of GPU detection and
  # Docker, so it needs neither and gates every PR (ungated). The refusal names
  # the remedy and leaves no service record behind; serve-37 proves the named
  # remedy clears the condition. A Docker that logs its calls shows that nothing
  # was pulled. serve-38 and serve-39 cover the GPU-dependent refusals.
  @id:serve-gated-aim-refused-without-hf-token
  Scenario: serve-36 - A gated AIM image is refused without a Hugging Face token
    Given Docker is watched for any call
    When the user serves a gated AIM model without passing a Hugging Face token
    Then serving is refused before any engine starts
    And the CLI explains that the model needs a Hugging Face token
    And no service was started
    And Docker was never called

  # The remedy printed by serve-36 (`export HF_TOKEN`, then `--engine-env
  # HF_TOKEN`) must actually clear that refusal. The host's one GPU is one the
  # image supports and every GPU is masked, so the serve passes the token and
  # GPU-family gates and stops at the GPU pre-flight, still before anything is
  # pulled. The GPU is planted, so the outcome does not depend on the runner.
  # Linux only: the empty `HIP_VISIBLE_DEVICES` mask and the planted kernel
  # topology are Linux mechanisms.
  @id:serve-gated-aim-token-remedy-clears-refusal @requires-os:linux
  Scenario: serve-37 - Passing the exported Hugging Face token clears the gated AIM refusal
    Given Docker is watched for any call
    And a host whose only GPU is an AMD Radeon PRO W7900
    When the user serves a gated AIM model with an exported Hugging Face token while every GPU is masked
    Then serving is refused before any engine starts
    And the refusal is that no usable GPU is visible
    And Docker was never called

  # An AIM image only carries profiles for some GPUs. On a GPU it has none for,
  # `rocm serve --engine aim` is refused up front and names what the image does
  # support, rather than pulling a container that fails inside. The detected GPU
  # is planted (an Instinct card against a Radeon-only image), so this needs no
  # AMD hardware and runs on every Linux lane.
  @id:serve-aim-refused-on-unsupported-gpu @requires-os:linux
  Scenario: serve-38 - An AIM image is refused on a GPU it has no profile for
    Given Docker is watched for any call
    And a host whose only GPU is an AMD Instinct MI300X
    When the user serves a Radeon-only AIM image
    Then serving is refused before any engine starts
    And the CLI says the image has no profile for this GPU and names the GPUs it supports
    And Docker was never called

  # `rocm serve` gives an engine one GPU, so an AIM image whose smallest profile
  # needs several is refused before launch instead of starting with too few.
  @id:serve-aim-refused-when-it-needs-several-gpus @requires-os:linux
  Scenario: serve-39 - An AIM image that needs several GPUs is refused
    Given Docker is watched for any call
    And a host whose only GPU is an AMD Instinct MI300X
    When the user serves an AIM image that needs eight GPUs
    Then serving is refused before any engine starts
    And the CLI says the image needs eight GPUs and multi-GPU serving is not supported
    And Docker was never called

  # ROCMAI-827: `rocm serve` started the background automation helper
  # (`rocm daemon`) on every launch, even with every automation watcher off —
  # when it has nothing to do — and that helper outlived the service. With no
  # watcher enabled, serve now starts no helper; the scenario's fresh config
  # has none enabled. The helper's own lifecycle once a watcher is on is
  # `automations-helper-stops-when-no-watcher-is-enabled` on the mock lane.
  @id:serve-stop-leaves-no-background-helper @requires-gpu @requires-engine:lemonade
  Scenario: serve-40 - Serving a model with no automation enabled starts no background helper
    Given a managed runtime is active
    When the user serves a GGUF model on lemonade with no automation enabled
    Then serving started no background helper
  # The positive case for the OOM note (EAI-8059 review asked for it
  # explicitly, alongside the withholding the unit tests pin): when
  # THIS invocation launches a managed vLLM serve that OOMs and never becomes
  # ready, the summary MUST name the memory knobs. A real launch cannot run on a
  # GPU-less host, so the mock lane build compiles in a test-only fault-injection
  # hook (feature `e2e-oom-fault-injection`, armed by `ROCM_E2E_SIMULATE_OOM_LAUNCH`)
  # that fabricates exactly that failed-launch state — an owned log carrying a real
  # allocator OOM signature, status "starting", nothing reused. The hook is absent
  # from shipped binaries, so @requires-oom-fault-injection skips this on the
  # self-hosted lanes (prebuilt release binary) and it runs on the mock lane,
  # where xtask builds the binary with the feature. @requires-no-gpu because the
  # fabricated launch stands in for the GPU the mock lane does not have.
  # The planted discrete card keeps the result off the real host's class: on an
  # APU the summary also carries the default-reservation note (serve-76), which
  # pushes the heading off the 24-row screen this scenario reads it from.
  @id:serve-oom-launch-memory-guidance @requires-no-gpu @requires-os:linux @requires-oom-fault-injection
  Scenario: serve-41 - A launch that runs out of GPU memory names the memory knobs
    Given a machine whose only GPU is a discrete card that also reports a system-memory aperture
    And a managed vLLM launch will run out of GPU memory
    When the user opens the interactive serve summary for that launch
    Then the deployment summary blames this launch for GPU memory
    And the deployment summary names the GPU memory knobs
    And the out-of-memory advice describes vLLM's own default reservation
    And the deployment summary quotes the engine's own failing line
    And the deployment summary reports the launch as failed to start
    # The fabricated launch has no process behind it, so `rocm serve` must not
    # start the background automation daemon to supervise one. This step records
    # that none was started but does not catch the guard's removal: the helper
    # starts only when a watcher is enabled, and the isolated config enables
    # none (the comment above the `e2e_simulate_oom_launch` branch in
    # apps/rocm/src/serve_cmd.rs).
    And no background automation daemon was left behind

  # ROCMAI-873: on WSL the GPU is reached through /dev/dxg and ROCDXG, and there
  # is no /dev/kfd. The no-usable-GPU refusal used to tell every user to "confirm
  # /dev/kfd is present", which a WSL user cannot do. It now names the status
  # `rocm examine` reports for the path the probe actually asked about, and the
  # last step runs that command on the same machine to show it exists and reports
  # the condition (`wsl_rocdxg_missing`).
  #
  # The planted root holds /dev/dxg, DXCore and the library, but a stand-in
  # `ldconfig` whose cache lacks it and an empty LD_LIBRARY_PATH leave the loader
  # no way to find it, so the pre-flight refuses on every Linux lane, WSL or not.
  # The case where LD_LIBRARY_PATH does reach the library is examine-32 (the
  # verdict) and the unit tests on the serve gate; there is no scenario for the
  # launch that follows, because it would start preparing a real engine.
  @id:serve-wsl-refusal-names-the-wsl-driver-status @requires-os:linux
  Scenario: serve-42 - Serving on a WSL host whose ROCDXG library the loader cannot find is refused with WSL advice
    Given a WSL machine whose ROCDXG library is in neither the linker cache nor LD_LIBRARY_PATH
    When the user serves a model under the GPU-required default on that machine
    Then serving is refused before any engine starts
    And the user is told no AMD GPU was detected
    And the refusal points the user at the WSL driver status instead of /dev/kfd
    And inspecting that machine reports the driver status as missing, which is what the refusal sends the user to check

  # `--wait` makes a managed serve wait for readiness past the usual 45 seconds,
  # so it cannot be combined with the attached modes, which already stay on the
  # terminal. The waiting itself (a live server that becomes ready, one that
  # exits first) is covered by `wait_past_readiness_budget_*` in
  # `apps/rocm/src/service_launch/readiness.rs`, since a scenario would need a slow engine.
  @id:serve-wait-conflicts-with-attached-modes
  Scenario: serve-43 - Waiting for readiness cannot be combined with attached mode
    When the user serves a model with both --wait and --verbose
    Then the CLI refuses and names the conflicting flags

  # Parse-time refusal (serve-port rewrite): an out-of-range `--port` (0 here;
  # 65536 and non-numeric values share the same parser and message) is rejected
  # before any engine or GPU work, so it needs no GPU and gates every PR
  # (ungated), like its sibling serve-14.
  @id:serve-invalid-port-rejected
  Scenario: serve-44 - Serving with an out-of-range port is refused with a clear reason
    When the user serves a model with an out-of-range port
    Then serving is refused before any engine starts
    And the user is told the port must be between 1 and 65535

  # Collision-safe explicit ports (serve-port rewrite). An explicit `--port`
  # equal to one a live managed service already holds must be refused before any
  # bind is attempted, naming the service so the user can stop it or pick
  # another port. Reaching this check needs a real GPU: `resolve_serve_port`
  # only runs once `spawn_managed_engine_child` has a completed model/engine
  # resolution in hand, and `serve` has no CPU fallback that gets there. The
  # "stop the service holding that port" advice is checked here by its wording
  # only; the advice is actually proven by
  # `stopping_the_reserving_record_frees_its_explicit_port_for_reuse` in
  # apps/rocm/src/service_launch/launch_transaction.rs, per AGENTS.md section 3.
  # Runs in the merge queue, like its automatic-port sibling serve-auto-port-skips-occupied.
  @id:serve-explicit-port-reserved @requires-gpu @merge-queue
  Scenario: serve-45 - Serving on a port another managed service already holds is refused
    Given a managed runtime is active
    And another managed service already reserves the default serve port
    When the user serves a model explicitly on the reserved port
    Then serving is refused before any engine starts
    And the user is told to stop the service holding that port

  # Collision-safe explicit ports, untracked-process case (serve-port rewrite,
  # sibling of serve-45). No managed-service record exists here, so
  # `resolve_serve_port` never reaches the "reserved by managed service" branch
  # and instead gets a plain OS-level `AddrInUse` back from the bind probe,
  # routing to `explicit_bind_error`'s "already in use by another process"
  # message. Needs the same `@requires-gpu` as serve-45 for the same reason:
  # `resolve_serve_port` only runs once `spawn_managed_engine_child` has a
  # completed model/GPU resolution in hand (GPU indices are selected earlier in
  # `serve_cmd.rs`, under the launch lock, before any port is ever probed), and
  # `serve` has no CPU fallback that gets there.
  @id:serve-explicit-port-in-use-by-untracked-process @requires-gpu @merge-queue
  Scenario: serve-46 - Serving on a port an untracked process already holds is refused
    Given a managed runtime is active
    And the default serve port is occupied
    When the user serves a model explicitly on the occupied port
    Then serving is refused before any engine starts
    And the user is told the port is already in use by another process

  # Real CLI coverage for automatic port allocation. A loopback listener holds
  # the legacy default while one real managed GPU serve starts; the reported
  # endpoint must advance to the next candidate rather than failing late in the
  # engine. Runs in the merge queue because it launches a real model server.
  @id:serve-auto-port-skips-occupied @requires-gpu @merge-queue
  Scenario: serve-47 - Automatic serving skips an occupied default port
    Given a managed runtime is active
    And the default serve port is occupied
    When the user serves a model with automatic port selection
    Then the service uses the next automatic port

  # An explicit --port is a demand: when an equivalent service (same engine and
  # model) is already live on a different port, serve refuses instead of
  # reporting success on the old port. Same planted record and lane as serve-24.
  @id:serve-explicit-port-refused-for-live-equivalent @requires-gpu @requires-engine:lemonade @requires-os:linux
  Scenario: serve-48 - An explicit port that differs from a running equivalent service is refused
    Given a managed runtime is active
    And an unauthenticated Lemonade service is already running for that model
    When the user serves that same model again on an explicit port other than the running one
    Then the CLI refuses and names the port the running service uses
    And the CLI names the exact command to stop the existing service

  # `rocm services restart` takes the launch lock and refuses a port another
  # live managed service now holds, before it spawns anything. No GPU: the
  # refusal comes from the on-disk records.
  @id:serve-restart-refused-when-port-claimed @requires-os:linux
  Scenario: serve-49 - Restarting a service whose port another service holds is refused
    Given a managed runtime is active
    And another managed service already reserves the default serve port
    And a stopped managed service is recorded on the default serve port
    When the user restarts the stopped service
    Then the restart is refused naming the service that holds the port

  # ROCMAI-597: a served model is also reachable from Anthropic-format clients.
  # The serving process publishes an Anthropic-compatible `/v1/messages` endpoint
  # beside the OpenAI one — the engine's own when it serves one, else a
  # translation front on its own port — and `services list` shows it. Engine-
  # agnostic like `serve-readiness-contract`: the served engine follows the host.
  # Tool use is translated for non-streaming requests (serve-53); a streaming
  # request that offers tools is refused, which only the unit tests cover.
  @id:serve-anthropic-endpoint-advertised @requires-gpu
  Scenario: serve-50 - A served model advertises an Anthropic-compatible endpoint
    Given a managed runtime is active
    And a model is being served on GPU
    When the user lists running services
    Then the service details include an Anthropic-compatible messages endpoint
    And the service details still include the existing OpenAI-compatible endpoint

  @id:serve-anthropic-messages-inference @requires-gpu
  Scenario: serve-51 - A served model responds to an Anthropic Messages API request
    Given a managed runtime is active
    And a model is being served on GPU
    When the user sends a request to the Anthropic messages endpoint
    Then the response is a valid Anthropic Messages API response
    And the Anthropic response identifies the correct model

  @id:serve-anthropic-endpoint-readiness @requires-gpu
  Scenario: serve-52 - Readiness covers the Anthropic-compatible endpoint
    Given a managed runtime is active
    And a model is being served on GPU
    When the CLI reports the service as ready
    Then both the OpenAI-compatible and Anthropic-compatible endpoints are reported healthy

  # ROCMAI-920: tool use is translated in both directions. A request offering
  # one tool and requiring it gets a `tool_use` block back. The model is served
  # with tool calling enabled because vLLM answers HTTP 400 to a request that
  # names a tool unless it was launched with a tool-call parser, and the host's
  # model has no catalog recipe to supply one (docs/vllm.md, "Tool calling").
  @id:serve-anthropic-messages-tool-use @requires-gpu
  Scenario: serve-53 - A served model handles tool use via the Anthropic Messages API
    Given a managed runtime is active
    And a model with tool calling enabled is being served on GPU
    When the user sends a tool-use request to the Anthropic messages endpoint
    Then the response contains a tool_use content block
    And the tool_use block names a tool and arguments from the request

  # The stream's failure cases (a stream that ends early, an engine refusal
  # before the first byte, and the refusal of a streaming request that offers
  # `tools`) have no scenario; `apps/rocmd/src/anthropic_proxy.rs`'s unit tests
  # cover them against a stand-in engine.
  @id:serve-anthropic-messages-streaming @requires-gpu
  Scenario: serve-54 - A served model streams responses via the Anthropic Messages API
    Given a managed runtime is active
    And a model is being served on GPU
    When the user sends a streaming request to the Anthropic messages endpoint
    Then the response is delivered as Anthropic-style server-sent events
    And the streamed content reassembles into a complete reply

  # The catalog's recommended small assistant for a low-VRAM machine, asked for
  # by its short name with no engine named. Whatever engine is chosen for the
  # user has to be handed a build of that model it can actually load, so the
  # short name alone must be enough. (The dash serve wizard fills the field with
  # the recipe's canonical id rather than a short name; the unit tests cover that
  # spelling, and it resolves through the same recipe.)
  #
  # Deliberately NOT tagged @requires-engine: the engine is the CLI's to pick
  # here, and pinning one would make the harness attribute the run to an engine
  # the scenario never asked for. The host's own default engine is what gates it.
  @id:serve-small-assistant-short-name @requires-gpu
  Scenario: serve-55 - The recommended small assistant serves from its short name alone
    Given a managed runtime is active
    And the recommended small assistant is being served by its short name
    When the user sends a chat completion request
    Then the response contains a model reply
    And the response identifies the correct model

  # ROCMAI-863: a Hugging Face repo named without a quantization variant has no
  # GGUF file to serve, but serving started an engine for it anyway and left the
  # objection to the background process — where, on Windows, nothing the user can
  # see ever reports it: an empty log, a success exit, and a server recorded as
  # stopped. The refusal now comes before anything starts. It also names no
  # quantization of its own: nothing on this path reads the repository's files, so
  # a suggested label is a guess, and following a guess fails a second time on a
  # repo that ships no GGUF at all. @requires-gpu because a host with no usable
  # GPU is turned away earlier, for that reason instead, and never reaches this
  # one. No @requires-os deliberately — Windows is the lane the failure was silent
  # on, so it is the one most worth watching. The step also turns the llama.cpp
  # backend test run off (ROCM_CLI_DISABLE_LEMONADE_BACKEND_TEST_RUN) for that
  # same reason: on the Strix Halo Windows runner the ROCm backend `lemond`
  # picks lists no GPU device, and that refusal pre-empts this one. See the
  # step's comment in `serving_steps.rs`.
  @id:serve-missing-gguf-variant-refused @requires-gpu @requires-engine:lemonade
  Scenario: serve-56 - Serving a Hugging Face repo with no quantization variant is refused
    When the user serves a Hugging Face repo with no quantization variant on Lemonade
    Then serving is refused before any engine starts
    And the user is told the model needs an explicit GGUF variant
    And no quantization is suggested for a repo the CLI has not inspected
    And no local server was recorded

  # The pinned Lemonade catalog's smallest vision GGUF needs its mmproj file.
  # Serving its registered name must retain the router, not flatten the entry
  # into a single-checkpoint direct serve. Use a scenario-owned port and service;
  # the additional model download stays off the ordinary per-PR path.
  # Linux only: registered names take the router on Windows both with and
  # without the direct llama-server route, so a Windows run cannot tell the
  # two behaviours apart.
  # No expectations row is added for this scenario. Its 11.5.1 catalog entry
  # carries an mmproj file (as `COMPLEX_REGISTERED_MODEL` in serving_steps.rs
  # records; not checked against the pinned catalog), and #1150, which sent
  # simple `chat`-labelled registered GGUFs down the direct route, still sends
  # such an entry to the router. So the lane evidence for deleting the
  # ROCMAI-898 rows (see expectations.toml) does not cover it. It has failed in
  # Strix Halo Ubuntu jobs of the Nightly workflow both before and after #1150;
  # those failures were not diagnosed when the ROCMAI-898 rows were deleted, so
  # whether it needs a row is not settled. It is nightly-only.
  @id:serve-lemonade-complex-registered-inference @requires-gpu @requires-os:linux @requires-engine:lemonade @nightly
  Scenario: serve-57 - A registered vision GGUF retains the Lemonade router and managed lifecycle
    Given a managed runtime is active
    And a registered vision GGUF is being served on lemonade on its own port
    Then the managed engine state confirms the Lemonade router loaded the registered model
    When the user sends a chat completion request
    Then the response contains a model reply
    And the response identifies the correct model
    When the user stops the scenario's managed Lemonade service
    Then the managed service is stopped and its endpoint is closed

  # Which runtime a registered name takes is user-observable: a simple catalog
  # entry (one checkpoint with a variant, no extra files) is served directly by
  # the selected GPU llama-server on Linux, while
  # `serve-lemonade-complex-registered-inference` covers the router route for an
  # entry that needs more. The endpoint answering would not tell the
  # two apart, so this reads the engine state's method and backend.
  @id:serve-lemonade-simple-registered-direct-route @requires-gpu @requires-os:linux @requires-engine:lemonade
  Scenario: serve-58 - A simple registered GGUF name is served directly by the selected GPU backend
    Given a managed runtime is active
    And a simple registered GGUF is being served on lemonade on its own port
    Then the managed engine state records direct serving by the selected GPU backend
    When the user sends a chat completion request
    Then the response contains a model reply
    And the response identifies the correct model
    When the user stops the scenario's managed Lemonade service
    Then the managed service is stopped and its endpoint is closed

  # A served endpoint's API key sits in `<data>/services/<id>.endpoint-key`, and
  # nobody but the user who started the server may read it. Here: a loopback
  # serve with `--require-api-key` (so no public port is opened on the GPU box),
  # then the key file's mode is checked to be exactly 0600. The file is replaced
  # by a freshly created owner-only one on every store, so a mode loosened in
  # place is tightened again; that re-store case is covered by the unit tests in
  # `endpoint_keys.rs` and `rocm-core`'s `atomic_write.rs`, since a stop deletes
  # the key before a restart writes it back. The check does not depend on
  # readiness: the serve waits a fixed 45 seconds for the engine
  # (`READINESS_WAIT` in `service_launch/readiness.rs`) and then exits 0,
  # reporting a server still loading as `starting`; the key is written before
  # the engine starts, and the scenario's teardown stops the service.
  # Linux-only: on Windows the key is protected by an owner-only DACL
  # instead, but the Windows GPU lane serves with Lemonade, which refuses a
  # key-protected bind there (`ensure_public_bind_engine_supported` in
  # `service_launch/endpoint_auth.rs`), so the Windows half is covered by the
  # `rocm-core` unit tests that read the DACL back on the Windows build job.
  @id:serve-endpoint-key-readable-by-owner-only @requires-gpu @requires-os:linux
  Scenario: serve-59 - Only the user who started a key-protected server can read its key
    Given a managed runtime is active
    When the user serves a model that requires an API key
    Then the server's API key is kept where only that user can read it

  # A launch that became ready but whose first chat request fails must not be
  # shown as a healthy deployment (#523). Same test-only hook as
  # @id:serve-oom-launch-memory-guidance, in its
  # `ready` mode, pointed at a mock engine that fails every chat request. The
  # unit and provider tests prove the rendering and the failure classes; this
  # proves `serve()` carries the smoke test's failure into the summary.
  # What the other steps prove: the exit code 0 is asserted in the `When` step;
  # "exactly one chat request" and "the record is left as ready" pass with the
  # fix reverted (they show no retry, and back the README's "ROCm CLI does not
  # stop the server"); "the engine's own reason" also pins rocm's wording around
  # the HTTP status.
  #
  # Since ROCMAI-1407 the note carries the engine's refusal body after the
  # status line, so this screen is longer than it was. It is still read on the
  # default PTY, unlike serve-65/serve-74: the mock's 500 body is one short
  # JSON object (`mock chat script exhausted: ...`), about two wrapped rows at
  # 80 columns, where those two must hold a failure plus an `anyhow` backtrace.
  @id:serve-smoke-failure-summary @requires-no-gpu @requires-os:linux @requires-oom-fault-injection
  Scenario: serve-60 - A launch whose first chat request fails is not presented as ready
    Given a managed vLLM launch that becomes ready but whose engine fails its first chat request
    When the user opens the interactive serve summary against that engine
    Then the deployment summary says the smoke test failed and does not call the service ready
    And the deployment summary gives the engine's own reason
    And the engine received exactly one chat request
    And the deployment summary names the logs command for that service
    And the launch's service record is left as ready
    And no background automation daemon was left behind

  # An API key on a vLLM endpoint (`--require-api-key`, a public bind, or
  # `rocm remote serve`) has to cover the whole server, not only the OpenAI `/v1`
  # API: vLLM's own key check guards a fixed set of path prefixes, while the
  # server also answers inference and tokenizer routes outside them. rocm-cli
  # starts vLLM with a middleware that demands the key on every route except
  # `GET`/`HEAD /health` and CORS preflights. The middleware itself is
  # unit-tested on every PR (`endpoint_auth` in the engine-protocol crate,
  # where both engines take it from); this proves it is actually wired into a
  # real vLLM server. A full extra vLLM
  # serve, so `@nightly` rather than per-PR: it runs after merge in the nightly
  # runs on Instinct GPUs, which serve with vLLM: the shared GPU queue's Instinct
  # lanes (MI300X and MI350P among them).
  # Not `@merge-queue`: the merge queue runs no lane where vLLM is the engine
  # (the Instinct queue lane does not run on `merge_group`), so under that tag it
  # skipped everywhere. To run it on a branch before merge, run
  # `cargo xtask e2e -- --name '^serve-61 '` on a gfx942 host: a name filter
  # bypasses the tag gates, `@nightly` included. `e2e-selfhosted.yml` cannot do
  # it, since its `instinct-queue` platform runs the queue's release-channel suite
  # and its `name_filter` input does not reach the queue.
  # Only vLLM (here) and AIM (serve-63) have a scenario showing the running
  # server refuse a keyless request; no test does that for Lemonade or a direct
  # llama-server. The one call no unit test reaches is `spawn_vllm_server`
  # handing the key to `vllm_server_command`: it probes the host first.
  @id:serve-vllm-key-guards-every-route @requires-gpu @requires-engine:vllm @nightly
  Scenario: serve-61 - A key-protected vLLM endpoint refuses keyless requests outside the OpenAI API
    Given a managed runtime is active
    And a model is being served on GPU behind an API key
    When a client calls the server's routes without the key
    Then every route outside the OpenAI API refuses the call as unauthorized
    And the health check answers without the key
    When the client repeats those calls with the key
    Then every one of those calls succeeds

  # A vLLM wheel built against a different torch installs and reports a version,
  # so the inventory called it `runtime: ready` and `serve` then died deep in
  # engine start-up. The inventory now says it is installed but not usable and
  # names the extension (read-only, so a host whose torch needs a compat shim
  # nobody has written yet can still read `ready`). Hermetic: a stand-in interpreter answers the probe, so
  # no GPU, network or real vLLM is needed. The matching refusal in `serve` is
  # covered at unit level (`serve_refuses_a_vllm_whose_extensions_do_not_import`)
  # because reaching it end to end needs a GPU lane.
  @id:serve-vllm-broken-extensions-reported-not-usable @requires-os:linux
  Scenario: serve-62 - A vLLM install whose compiled extensions do not import is not reported as ready
    Given a vLLM install whose compiled extensions do not import
    When the user lists the engines of that install
    Then vLLM is reported as installed but not usable
    And the report names the extension that failed to import

  # The AIM engine's container bundles vLLM, so the same gap applies: its
  # `VLLM_API_KEY` check guards only vLLM's own path prefixes. rocm-cli mounts
  # the same middleware into the container and adds it through the AIM
  # runtime's `AIM_ENGINE_ARGS`, then refuses to serve unless a keyless call to
  # `/tokenize` is refused. The env, mount and refusal are unit-tested on every
  # PR (`endpoint_auth` and the keyed `run_container`/`serve_http` tests in the
  # AIM engine crate); this proves a real AIM image actually loads the
  # middleware. `@nightly` for the same reason as serve-26: it pulls the image
  # and a 9B checkpoint on a cold runner.
  @id:serve-aim-key-guards-every-route @requires-gpu @requires-engine:aim @serve-timeout:1200 @nightly
  Scenario: serve-63 - A key-protected AIM endpoint refuses keyless requests outside the OpenAI API
    Given a managed runtime is active
    And a model is being served on aim behind an API key
    When a client calls the server's routes without the key
    Then every route outside the OpenAI API refuses the call as unauthorized
    And the health check answers without the key
    When the client repeats those calls with the key
    Then every one of those calls succeeds

  # Interactive `rocm serve` under a real terminal: while it waits it names the
  # command that follows the engine's log, then it exits 0 once the endpoint
  # lists the model. The named command is run, not just read: a hint that
  # points at a command that does not work would still pass a string check.
  # Linux-only, like every other scenario that drives `rocm` under a PTY
  # (dash.feature's header): portable-pty's Windows (ConPTY) path is not a
  # validated contract of this harness. On the native-Windows GPU lane the
  # emulated screen stayed blank for the whole 300s wait while the same serve
  # run piped (serve-07) came up. On native Windows, whether the wait is
  # announced (`a_wait_that_can_fail_without_a_summary_is_announced` in
  # service_launch/start.rs) and how it decides (the `wait_for_serve_startup`
  # tests in serve_progress.rs) run on the Windows build-and-test job; the
  # printed wait line itself is not exercised there.
  @id:serve-interactive-startup-progress @requires-gpu @requires-os:linux
  Scenario: serve-64 - Interactive serve shows how to follow startup and exits when the model is served
    Given a managed runtime is active
    When the user serves a model on GPU under a real terminal
    Then the terminal names the command that follows the server's log
    And the named log command runs successfully
    And the serve exits cleanly and the endpoint lists the model

  # The failure side of serve-64, on the mock lane. A real engine cannot start on
  # a host with no GPU, so the `e2e-oom-fault-injection` build swaps the managed
  # child for a stand-in that writes one log line and exits during startup
  # (`ROCM_E2E_SIMULATE_STARTUP_EXIT`); the record, the log, the startup wait and
  # the settling are the production path. The hook is absent from shipped
  # binaries, so @requires-oom-fault-injection keeps this off the self-hosted
  # lanes. The log command the failure names is run, and the record is checked,
  # so the message cannot claim a log or a settled launch that is not there.
  # The stall, deadline and engine-failed branches of the wait need an engine
  # the test controls, so the `decide_serve_startup` and
  # `wait_for_serve_startup` tests in serve_progress.rs are their state matrix.
  #
  # This and serve-74 share one step (`serve_with_startup_exit_stand_in` in
  # `serving_steps.rs`), so this scenario gets that step's 60-row PTY too.
  # serve-74's block says why the margin is there; the reason is the step's,
  # not that scenario's, and a reader of this one would otherwise not know the
  # default 24 rows are too few for the failure plus a backtrace.
  @id:serve-startup-exit-names-log @requires-no-gpu @requires-os:linux @requires-oom-fault-injection
  Scenario: serve-65 - An engine that exits during interactive startup fails the serve and names its log
    Given a managed engine will exit while it starts
    When the user serves a model with that engine under a real terminal
    Then the serve fails saying the server process exited
    And the failure names the command that shows the server's log
    And that log command shows the engine's last line
    And the failed launch is recorded as stopped
    And no background automation daemon was left behind

  # ROCMAI-1058: when one of vLLM's compiled extensions fails to load (typically
  # built against a newer glibc than the host has), vLLM logs a warning, carries
  # on, and dies later on the first op that extension registers. `rocm serve`
  # then prints the startup-failure message, which names what it detected and
  # points at a `rocm diagnose --symptom` command. That message is built by
  # `startup_log_context`/`extension_load_failure_hint` in the vLLM engine, which
  # @id:diagnose-recognises-a-vllm-extension-load-failure cannot reach: that one
  # drives `rocm diagnose` directly and never `rocm serve`.
  #
  # Same test-only hook as @id:serve-oom-launch-memory-guidance, in its
  # `extension-load` mode, so @requires-oom-fault-injection skips this on the
  # self-hosted lanes (prebuilt release binary) and it runs on the mock lane.
  # @requires-no-gpu because the fabricated launch stands in for the GPU the mock
  # lane does not have. The hook plants only the raw startup log and the fact
  # that the process died; every sentence asserted below is computed from that
  # log by the engine, so breaking the hint fails this scenario.
  @id:serve-vllm-extension-load-hint @requires-no-gpu @requires-os:linux @requires-oom-fault-injection
  Scenario: serve-66 - A launch that died on a vLLM compiled extension that did not load says so and points at diagnose
    Given a managed vLLM launch whose compiled extension will fail to load
    When the user serves a model on that launch
    Then the startup failure names the vLLM compiled extension that did not load
    And the startup failure points at a diagnose command that reports a cause

  # ROCMAI-541 regression coverage. `--verbose` streams the real detached child's
  # log in this terminal (`run_attached_service`), and a managed engine that dies
  # well after its early-startup window must fail that attach loudly — never the
  # pre-fix "server process exited" / exit 0, which left a crash indistinguishable
  # from a clean stop. Needs a real spawned `__engine-serve-http` child that
  # survives both platforms' early-startup liveness checks before dying, which the
  # scripted-engine E2E hook (`ROCM_E2E_SCRIPTED_ENGINE`, gated by the
  # `e2e-test-hooks` feature — see `run_scripted_e2e_engine_serve_http` in
  # `apps/rocm/src/engine_ipc.rs`) provides without any GPU: it stands in for the
  # real Lemonade/vLLM dispatch entirely, and `serve_cmd.rs`'s
  # `scripted_engine_death` bypasses the no-GPU pre-flight and the
  # self-managed-engine install that would otherwise refuse this on the no-GPU
  # lane. Piped (non-TTY) stdio, so this exercises `stream_attached_logs_no_tty`
  # specifically — the only possible outcome of a scripted/CI `--verbose`
  # session, per that function's own doc comment.
  @id:serve-scripted-death-after-startup @requires-no-gpu
  Scenario: serve-67 - A managed engine that dies after startup fails loudly
    Given the scripted engine is armed to die shortly after startup
    When the user serves a model expecting the engine to crash after startup
    Then serving fails with a non-zero exit and names the crash
    And the service record and its engine state both read failed

  # The companion regression, proving the other half of the same fix: an
  # externally triggered stop in the same post-startup window must NOT be
  # treated as the crash above. `rocm services stop` run from a second
  # invocation kills the pid the attached `--verbose` session is watching,
  # landing in the identical `AttachOutcome::ServerExited` arm serve-67
  # exercises — never `AttachOutcome::Stop`, which only ever fires from this
  # attached session's own keystroke reader (and piped stdio has none at all).
  # Before ROCMAI-541 this made a clean, intentional, externally-triggered
  # stop fail exactly like serve-67's crash.
  @id:serve-scripted-external-stop-while-attached @requires-no-gpu
  Scenario: serve-68 - An externally stopped attached serve exits cleanly, not as a crash
    Given the scripted engine is armed to run until stopped
    When the user attaches to the scripted serve in the background
    And another shell stops that service while it is attached
    Then the attached serve exits zero and reports a stop, not a crash
    And the service record does not read failed

  # A managed engine is spawned detached, so if it dies on the way up there is no
  # terminal for it to report to: the child's own service log is the only account
  # of why. The launch fails naming that log, and leaves its record `stopped`
  # (not `failed`, which `rocmd`'s recovery would respawn) without naming the
  # dead child: its pid is free, and a later stop or cleanup must not signal
  # whatever process reuses it (on Windows no start-time token was captured for
  # the dead engine that could tell the two apart). Serving the same model
  # again then reaches the engine launch again. The engine is scripted to
  # die at startup in test builds (`rocm/e2e-test-hooks`), which also waives the
  # no-GPU pre-flight and engine preparation so this reaches a real spawn without
  # GPU hardware or a runtime download — the death itself is real, only its
  # trigger is scripted.
  #
  # Carries no host tag on purpose, so it runs on every lane built with the
  # hooks, the self-hosted Windows lane among them: `@requires-no-gpu` would skip
  # it on any host that HAS a GPU, and the premise is a dead engine, not an
  # absent GPU. The required `windows-build-and-test` lane does not build the
  # hooks, so it cannot run this; the Windows watch itself is covered there by
  # `rocm-core`'s `watched_detached_spawn_*` unit tests.
  @id:serve-managed-engine-dies-at-startup
  Scenario: serve-69 - An engine that dies at startup fails the serve and names its log
    Given the managed engine dies during startup
    When the user serves a model with Lemonade
    Then serving fails and names the engine's own log
    When the user serves the same model again
    Then that serve reaches the engine launch again and fails the same way

  # ROCMAI-550, and the evidence that the Vulkan remediation is not a dead end.
  # `rocm install sdk` on a gfx90c APU refuses and tells the user to run `rocm
  # serve <model> --engine lemonade`; AGENTS.md section 3 only allows that if
  # serve's no-usable-GPU pre-flight accepts the very host the refusal was
  # printed on. That host is a Renoir/Cezanne laptop: the iGPU is on the bus and
  # bound to amdgpu, but the kernel's KFD topology lists no compute node for it,
  # so the target can only have come from the DRM ip-discovery read.
  #
  # The assertion is positive rather than "the GPU refusal is absent": an
  # out-of-range `--gpu` is validated AFTER the pre-flight and prints the usable
  # ordinals it found, so the refusal text here can only be produced by a
  # pre-flight that resolved exactly one usable GPU on this host. Take away
  # `combine_amd_gpu_counts`'s zero-KFD fallback to DRM and this turns into "no
  # usable AMD GPU detected", which is what the step rejects by name.
  #
  # Linux only, and needs no AMD hardware: the host is planted under
  # ROCM_CLI_TEST_HOST_ROOT (an `e2e-test-hooks` build), so the GPU-less mock
  # lane is where this runs.
  @id:serve-accepts-an-apu-the-kernel-gives-no-compute-node @requires-os:linux
  Scenario: serve-70 - Serving is not refused on a Vulkan-only APU the kernel gives no compute node
    Given a host whose only GPU is a gfx90c Vega iGPU the kernel reports no compute node for
    When the user is told to serve on Lemonade because this GPU has no ROCm build
    Then serving got past the no-GPU pre-flight and reported this host's usable GPU

  # `serve` advertises a set of device policies, and the list the user is offered
  # has to be the list the command accepts. Runs on the no-GPU lane, where a
  # refusal that names the policy itself is cleanly distinguishable from the
  # ordinary "this machine has no GPU" refusal every policy gets there.
  #
  # `--device` used to be a free-form string whose advertised list was written by
  # hand; #304 made it a clap `ValueEnum` (`DevicePolicyArg` in
  # `apps/rocm/src/cli_args.rs`), so the advertised and the accepted list now come
  # from one enum. This guards that.
  @id:serve-rejects-no-advertised-device-policy @requires-no-gpu
  Scenario: serve-71 - Every device policy the serve command offers is one it accepts
    When the user serves a model under each device policy the command offers
    Then no policy is refused for being that policy

  # vllm-fatal-startup (issue 1134): when the engine core dies during startup the
  # API server stays up and silent, so the failure used to surface only after the
  # readiness timeout and say nothing of the cause. The readiness wait now stops
  # on the fatal line in the engine log, and the failed launch's summary names it.
  # The timing half (the wait ends within seconds of the line, not at the timeout)
  # is `a_fatal_engine_error_ends_the_readiness_wait_at_once` in
  # `engines/vllm/src/process.rs`: a scenario would need a real engine and a GPU
  # that faults. This scenario covers what the user reads afterwards.
  #
  # Same test-only hook as @id:serve-oom-launch-memory-guidance, in its
  # `gpu-fault` mode, so @requires-oom-fault-injection skips this on the
  # self-hosted lanes (prebuilt release binary) and it runs on the mock lane.
  #
  # serve-72 to serve-74 and serve-41 plant a discrete card: "does not blame GPU
  # memory" looks for the out-of-memory guidance, which names the memory knob, and
  # on an APU host the default-reservation note (serve-76) names it too, so their
  # result would otherwise depend on the machine running them.
  @id:serve-vllm-fatal-startup-error-named @requires-no-gpu @requires-os:linux @requires-oom-fault-injection
  Scenario: serve-72 - A launch whose engine hit a GPU fault during startup names the fault instead of blaming memory
    Given a machine whose only GPU is a discrete card that also reports a system-memory aperture
    And a managed vLLM launch whose engine will hit a GPU fault during startup
    When the user opens the interactive serve summary for that launch
    Then the deployment summary names the engine's fatal startup error
    And the deployment summary does not blame GPU memory
    And the deployment summary does not say the server may still be loading
    And the deployment summary reports the launch as failed to start

  # The `--wait` half of serve-72. A `--wait` ends in the failure `died_during_wait`
  # builds (`apps/rocm/src/service_launch/readiness.rs`), not in the summary, and
  # the wording it drops for a fatal death (the readiness-timeout advice) is the
  # content a user reads. Unlike serve-72 this runs the production launch with a
  # real child: the build with `e2e-oom-fault-injection` swaps the managed engine
  # for a stand-in that logs a GPU fault and the engine core giving up, then
  # exits (`ROCM_E2E_SIMULATE_STARTUP_EXIT=gpu-fault`, the mode of the stand-in
  # serve-65 arms with `1`). Only the log is planted; the wait, the settling and
  # the sentence are the shipped code. The hook is absent from shipped binaries,
  # so @requires-oom-fault-injection keeps this off the self-hosted lanes.
  @id:serve-wait-fatal-startup-error-named @requires-no-gpu @requires-os:linux @requires-oom-fault-injection
  Scenario: serve-73 - A --wait whose engine died of a GPU fault during startup names the fault and does not advise a longer timeout
    Given a machine whose only GPU is a discrete card that also reports a system-memory aperture
    And a managed vLLM engine will die of a GPU fault while it starts
    When the user serves a model with --wait on that engine
    Then the --wait failure names the engine's fatal startup error
    And the --wait failure does not advise a longer readiness timeout

  # The interactive half of serve-73: a launch without --wait that ends because
  # the server process exited is settled by `settle_ended_launch`
  # (`apps/rocm/src/service_launch/readiness.rs`), which reads the cause from the
  # service's own log and appends the note to the failure. Neither serve-72 (a
  # fabricated launch that skips the startup wait) nor serve-73 (--wait) reaches
  # it. Same stand-in engine as serve-65 and serve-73
  # (`ROCM_E2E_SIMULATE_STARTUP_EXIT=gpu-fault`), so the process death, the
  # settling and the sentence are the shipped code; @requires-oom-fault-injection
  # keeps it off the self-hosted lanes. The record is checked too, so the note
  # cannot name a fault for a launch that was not settled.
  #
  # Its PTY is grown to 60 rows right after spawn, because the assertion reads
  # the *last screen* and `vt100::Parser` keeps no scrollback: the failure plus
  # `anyhow`'s `Stack backtrace:` lands within one row of the default 24, so a
  # backtrace one frame longer -- whether `rocm::run` is inlined into
  # `rocm::main` is a codegen decision, and it flipped on an unrelated
  # chat-provider change -- scrolled `failed: the server process exited` off the
  # top and failed the scenario on a message the CLI had printed correctly.
  @id:serve-startup-exit-names-fatal-error @requires-no-gpu @requires-os:linux @requires-oom-fault-injection
  Scenario: serve-74 - An interactive serve whose engine died of a GPU fault during startup names the fault
    Given a machine whose only GPU is a discrete card that also reports a system-memory aperture
    And a managed vLLM engine will die of a GPU fault while it starts
    When the user serves a model with that engine under a real terminal
    Then the serve fails saying the server process exited
    And the serve failure names the engine's fatal startup error
    And the serve failure does not blame GPU memory
    And the failed launch is recorded as stopped
    And no background automation daemon was left behind

  # The reused-server half of serve-73. A `--wait` that attaches to a server an
  # earlier `rocm serve` launched (the service is reused, nothing is spawned)
  # reaches the same `died_during_wait` (`apps/rocm/src/service_launch/readiness.rs`)
  # when that server dies, but the log it would read belongs to a launch this
  # invocation did not make, so the failure must name no cause from it: it keeps
  # the readiness-timeout wording and carries no fatal-error note. serve-73 cannot
  # see this, because there the invocation launched the engine itself. The
  # attribution rule is `already_running` in `launch_ended_cause`
  # (`apps/rocm/src/serve_summary.rs`), which `finish_wait_on_existing_service`
  # reaches with `reused: true`; without it this serve would read like serve-73.
  #
  # Unlike serve-73 this needs no `e2e-oom-fault-injection` stand-in: nothing is
  # spawned, so what is planted is the record of the earlier launch (live process,
  # still `starting`) and the log that launch left. The planted process is a real
  # `sleep` that ends while the wait is still probing, so the death, the settling
  # and the failure text are the shipped code. A `--wait` notices the end within
  # about one poll interval of it happening (ROCMAI-482's liveness check, sampled
  # every 250 ms against the 45 s readiness budget, `READINESS_WAIT` in
  # `service_launch/readiness.rs`) rather than only once that budget runs out.
  @id:serve-wait-on-reused-server-names-no-cause @requires-no-gpu @requires-os:linux
  Scenario: serve-75 - A --wait on an already-running server that dies of a GPU fault names no cause and keeps the timeout advice
    Given a live managed vLLM serve is already running and its engine will die of a GPU fault
    When the user serves that same model with --wait on the running server
    Then the --wait failure says the server exited and offers the longer readiness timeout
    And the --wait failure names no fatal startup error from the earlier launch's log

  # ROCm/rocm-cli#1135 (mitigation for #1132): vLLM reserves most of the device's
  # memory by default, which on an APU is most of the machine's, and on a Strix Halo
  # under WSL2 that crashed the engine at startup while 0.3 served. So `rocm serve`
  # hands vLLM 0.3 when the host's GPU shares system memory and nothing else chose a
  # value, and says it did. The first three scenarios pin the decision from each side: it
  # is made on an APU, it never replaces a value the user passed, and a discrete GPU
  # keeps vLLM's own default. Each reads the engine recipe recorded for the launch,
  # which is what the engine is started with, and not only the line on screen: the
  # note and the flag are produced in different places. Same test-only hook as
  # @id:serve-smoke-failure-summary, which also carries the planted machine's
  # GPU-free launch; @requires-no-gpu because the planted host root stands in for
  # the GPU the mock lane does not have.
  @id:serve-apu-vllm-reserves-a-smaller-share @requires-no-gpu @requires-os:linux @requires-oom-fault-injection
  Scenario: serve-76 - A vLLM launch on an APU reserves a smaller share of memory and says so
    Given a machine whose only GPU shares system memory, with the pool it may use readable
    And a managed vLLM launch that becomes ready and whose engine answers
    When the user opens the interactive serve summary against that engine
    Then the deployment summary says vLLM was given a smaller memory reservation
    And the launched vLLM server was started with a 0.3 memory reservation

  @id:serve-apu-vllm-keeps-the-users-reservation @requires-no-gpu @requires-os:linux @requires-oom-fault-injection
  Scenario: serve-77 - A memory reservation the user asked for is not replaced on an APU
    Given a machine whose only GPU shares system memory, with the pool it may use readable
    And a managed vLLM launch that becomes ready and whose engine answers
    When the user opens the interactive serve summary against that engine asking for a 0.8 memory reservation
    Then the launched vLLM server was started with a 0.8 memory reservation
    And the deployment summary does not mention a default memory reservation

  @id:serve-discrete-gpu-vllm-keeps-its-own-default @requires-no-gpu @requires-os:linux @requires-oom-fault-injection
  Scenario: serve-78 - A discrete GPU is left on vLLM's own memory reservation
    Given a machine whose only GPU is a discrete card that also reports a system-memory aperture
    And a managed vLLM launch that becomes ready and whose engine answers
    When the user opens the interactive serve summary against that engine
    Then the launched vLLM server was left on vLLM's own memory reservation
    And the deployment summary does not mention a default memory reservation

  # The APU default must not make a server that is already running unreusable.
  # Reuse requires the running service's recorded recipe to equal the requested
  # one, so a default added to the request alone read as "different serve options"
  # and refused a server started by a build that predates the default, telling the
  # user to stop a working server for a request that asked for nothing different.
  # Same planted server as @id:serve-reuse-exempt-from-no-gpu-refusal, which
  # fails the same way on a lane whose real GPU is an APU.
  @id:serve-apu-reuses-a-server-started-without-the-default @requires-no-gpu @requires-os:linux
  Scenario: serve-79 - A vLLM server started without the APU memory default is still reused
    Given a machine whose only GPU shares system memory, with the pool it may use readable
    And a live managed vLLM serve is already running
    When the user opens its interactive serve summary
    Then the summary reflects the reused already-running service

  # The usable-GPU set and the visibility mask decide the default as well, which
  # serve-76 to serve-79 do not reach: their planted host has exactly one GPU and no
  # mask. The host's gfx target is read from the KFD topology without the mask and
  # names the lowest-numbered node, so it names a part, not the GPU the server will
  # use. A second usable GPU leaves the two apart, and so does any
  # `HIP_VISIBLE_DEVICES`/`ROCR_VISIBLE_DEVICES` mask (production declines on either,
  # `rocm_core::gpu_visibility_mask_in_effect`; these scenarios plant
  # `HIP_VISIBLE_DEVICES`): one GPU after the mask is not
  # the one the target names (on an APU beside a discrete card, a mask that keeps
  # only the discrete card also leaves one), and honouring the mask would mean
  # re-applying it to the KFD nodes in HIP order. So each of these is left on
  # vLLM's own reservation, with no note: two usable GPUs (serve-81), a mask that
  # keeps only the APU (serve-82), a mask that keeps only the discrete card
  # (serve-87, the case a one-GPU count would get wrong: it would cap a discrete
  # card at the APU's share), and a mask that names a GPU by UUID, which the usable-
  # GPU probe cannot read by ordinal (serve-80). Each reads the engine recipe
  # recorded for the launch (what the engine is started with) beside the summary, so
  # the scenario fails on the decision itself and not on a probe having run. No
  # `amd-smi` is involved in any of them.
  #
  # serve-82 and serve-87 plant the same two KFD nodes as serve-81, so the host's
  # gfx target still reads as the APU in all three, and only the mask differs. The
  # APU-only host that sets a mask pays for this (serve-80 is that host): it keeps
  # vLLM's own default, and `--gpu-memory-utilization` is how it chooses a value.
  @id:serve-apu-vllm-keeps-its-own-default-under-a-gpu-mask-it-cannot-read @requires-no-gpu @requires-os:linux @requires-oom-fault-injection
  Scenario: serve-80 - An APU launched under a GPU visibility mask naming a UUID is left on vLLM's own memory reservation
    Given a machine whose only GPU shares system memory, and whose GPU visibility mask names a GPU by UUID
    And a managed vLLM launch that becomes ready and whose engine answers
    When the user opens the interactive serve summary against that engine
    Then the launched vLLM server was left on vLLM's own memory reservation
    And the deployment summary does not mention a default memory reservation

  @id:serve-apu-vllm-keeps-its-own-default-beside-a-second-gpu @requires-no-gpu @requires-os:linux @requires-oom-fault-injection
  Scenario: serve-81 - An APU beside a second GPU is left on vLLM's own memory reservation
    Given a machine whose integrated GPU shares system memory, beside a second GPU it can use
    And a managed vLLM launch that becomes ready and whose engine answers
    When the user opens the interactive serve summary against that engine
    Then the launched vLLM server was left on vLLM's own memory reservation
    And the deployment summary does not mention a default memory reservation

  @id:serve-apu-vllm-keeps-its-own-default-when-a-mask-leaves-only-the-apu @requires-no-gpu @requires-os:linux @requires-oom-fault-injection
  Scenario: serve-82 - An APU beside a second GPU, with a visibility mask keeping only the APU, is left on vLLM's own memory reservation
    Given a machine whose integrated GPU shares system memory, beside a second GPU, with a visibility mask keeping only the integrated one
    And a managed vLLM launch that becomes ready and whose engine answers
    When the user opens the interactive serve summary against that engine
    Then the launched vLLM server was left on vLLM's own memory reservation
    And the deployment summary does not mention a default memory reservation

  # The out-of-memory advice follows what the launch ran with. "vLLM reserves ~90%
  # by default ... lower the reservation (e.g. 0.5)" is true of a launch on vLLM's
  # own default, which serve-41 asserts, and false of one that rocm-cli had already
  # limited to 0.3 on a GPU that shares system memory: it would point the user at a
  # value above the one the launch had. Same fabricated launch as serve-41, planted
  # on the APU of serve-76; the recorded recipe is read beside the screen so the
  # advice cannot name a reservation the launch did not have. The summary announces
  # that default once, before the launch, and the out-of-memory note does not say
  # it again (`launch_ended_cause` counts that announcement as the advice already
  # given); the wording for a launch with no such announcement is the unit tests'
  # (`oom_note_for_a_launch_that_carried_a_reservation_states_it_and_points_below_it`
  # and `a_default_that_was_announced_before_the_launch_is_not_advised_again_after_it_runs_out`
  # in serve_summary.rs).
  @id:serve-oom-on-the-apu-default-says-it-was-already-limited @requires-no-gpu @requires-os:linux @requires-oom-fault-injection
  Scenario: serve-83 - A launch that ran out of memory under the APU default says it was already limited
    Given a machine whose only GPU shares system memory, with the pool it may use readable
    And a managed vLLM launch will run out of GPU memory
    When the user opens the interactive serve summary for that launch
    Then the deployment summary blames this launch for GPU memory
    And the deployment summary says vLLM was given a smaller memory reservation
    And the out-of-memory advice does not repeat the reservation the summary announced
    And the out-of-memory advice does not describe vLLM's own default reservation
    And the launched vLLM server was started with a 0.3 memory reservation

  # `note:` on the outputs the interactive summary does not carry: serve-76 reads it
  # off the summary, but a scripted or assistant-driven `rocm serve` prints the plain
  # form and `--verbose`/`--foreground` the attached one, and both print it from the
  # launch's own report (`print_shared_memory_default_note`). Piped stdout here, so
  # no summary. The recorded recipe is read beside the output, so the note cannot
  # name a reservation the launch was not given.
  @id:serve-apu-default-note-on-the-plain-output @requires-no-gpu @requires-os:linux @requires-oom-fault-injection
  Scenario: serve-84 - A piped serve on an APU prints the note about the smaller memory reservation
    Given a machine whose only GPU shares system memory, with the pool it may use readable
    And a managed vLLM launch that becomes ready and whose engine answers
    When the user serves the model with piped output against that engine
    Then the serve output says vLLM was given a smaller memory reservation

  # The attached half: `--verbose` spawns the managed child and streams its log, and
  # the note is printed before the stream starts. The scripted engine
  # (`ROCM_E2E_SCRIPTED_ENGINE`, see serve-67) stands in for vLLM, so the spawn is
  # real and needs no GPU; it dies after startup, which ends the attach.
  @id:serve-apu-default-note-on-the-attached-output @requires-no-gpu @requires-os:linux
  Scenario: serve-85 - An attached serve on an APU prints the note about the smaller memory reservation
    Given a machine whose only GPU shares system memory, with the pool it may use readable
    And the scripted engine is armed to die shortly after startup
    When the user serves the model on vLLM attached and the scripted engine crashes after startup
    Then the serve output says vLLM was given a smaller memory reservation

  # The attached output's other branch: `--verbose` on a model that already has a
  # live server finds it under the launch lock and reuses it. The server was started
  # by a current build with the default, so the output says so; serve-79 is the
  # server started without it, for which no note is due.
  @id:serve-apu-default-note-when-attaching-to-a-running-server @requires-no-gpu @requires-os:linux
  Scenario: serve-86 - Attaching to a running server that was started with the APU default says so
    Given a machine whose only GPU shares system memory, with the pool it may use readable
    And a live managed vLLM serve that was started with the APU memory default is already running
    When the user attaches to that running serve with --verbose
    Then the serve reports the model is already being served and notes the reservation it runs with

  # The case that made the mask a reason to decline: an APU beside a discrete card,
  # with a mask that keeps only the discrete card. One GPU is usable, so a count of
  # one would call it attributable, and the host-wide gfx target still names the
  # APU, so the discrete card would be capped at the APU's share of memory.
  @id:serve-discrete-gpu-isolated-by-a-mask-keeps-its-own-default @requires-no-gpu @requires-os:linux @requires-oom-fault-injection
  Scenario: serve-87 - A discrete GPU isolated by a visibility mask beside an APU is left on vLLM's own memory reservation
    Given a machine whose integrated GPU shares system memory, beside a second GPU, with a visibility mask keeping only the second one
    And a managed vLLM launch that becomes ready and whose engine answers
    When the user opens the interactive serve summary against that engine
    Then the launched vLLM server was left on vLLM's own memory reservation
    And the deployment summary does not mention a default memory reservation

  # A GPU backend that dies the instant it is started used to reach the user
  # only as a readiness wait running out two minutes later, with the exit code
  # nowhere in the failure (ROCMAI-545: on Windows 11 the packaged Vulkan server
  # crashed with 0xC0000005 against a Visual C++ runtime older than the build
  # needed). Serving now runs the backend briefly first, so the refusal arrives
  # at once and carries the code and a fix.
  #
  # The stand-in backend is a small script that exits with a chosen code, so no
  # GPU, no download and no Lemonade server are involved and this runs on the
  # mock lane every PR -- which is also the only lane where a crash can be
  # staged on demand. The hook that points the test run at the planted binary
  # (`ROCM_E2E_LEMONADE_BACKEND_TEST_RUN_BINARY`) needs the `rocm/e2e-test-hooks`
  # build `cargo xtask e2e` makes; everything the user sees -- the two runs, the
  # wording, the exit code and the fix id -- is the shipped code.
  #
  # Which of the two test runs this reaches: the INSTALL-time one. `rocm serve
  # --managed` on this scenario's fresh root installs the Lemonade engine first,
  # and the install's own run of the backend is where the planted binary is
  # read. The serve-time run needs a real `llama-server` under the runtime tree,
  # which only a real Lemonade download puts there, so no mock lane can reach
  # it; it is covered by the unit tests in engines/lemonade/src/lib.rs
  # (`a_serve_stops_at_once_when_the_backend_will_not_run` and its siblings).
  # What this scenario holds is the user-visible half that is the same either
  # way: a `rocm serve` that is refused in seconds, naming the exit code and a
  # fix, instead of a readiness wait running out.
  #
  # Linux only, because the stand-in is a shell script. The failure being
  # reported is a Windows one, and the machinery that reports it is the same on
  # both: the hex exit code, the fast refusal and the fix id are unit-tested
  # against a Windows access-violation status in engines/lemonade/src/backend_probe.rs.
  @id:serve-lemonade-backend-crash-refused @requires-no-gpu @requires-os:linux
  Scenario: serve-88 - Serving with a GPU backend that crashes when it is run fails at once and names the exit code
    Given the GPU backend Lemonade would serve with crashes as soon as it is run
    When the user serves a model with Lemonade
    Then serving is refused in seconds rather than after a readiness timeout
    And the refusal reports the exit code the backend crashed with, in hexadecimal
    And the refusal names a fix, and the CLI explains that fix when it is asked for

  # The other half of the same test run. A llama.cpp server that starts
  # perfectly well and sees no GPU serves the model on the CPU without
  # complaint, however many layers it was told to put on the GPU: that is the
  # silent downgrade this CLI does not do (AGENTS.md section 6). Same stand-in
  # backend and same lane as serve-88, with the script answering as a build whose
  # device list is empty.
  @id:serve-lemonade-backend-without-gpu-refused @requires-no-gpu @requires-os:linux
  Scenario: serve-89 - Serving with a GPU backend that reports no GPU device is refused rather than run on the CPU
    Given the GPU backend Lemonade would serve with starts but reports no GPU device
    When the user serves a model with Lemonade
    Then serving is refused rather than run on the CPU
    And the user is told to look at the GPU rather than at the backend

  # The manual vLLM GPU acceptance check also looked at the server process
  # itself: that the environment the CLI starts it with is the managed runtime's,
  # and that the ROCm libraries it mapped came from that runtime's own SDK wheel
  # folders, not from a system ROCm that happens to be installed. serve-05 shows
  # the server answers; this shows what it answers from. The server comes from
  # `rocm services list --json` and its engine state file, and the process is read
  # through /proc, so it is Linux and WSL only. It starts a server of its own, so
  # it runs at night rather than on every pull request.
  @id:serve-vllm-server-runs-in-the-managed-runtime @requires-gpu @requires-engine:vllm @requires-os:linux @nightly
  Scenario: serve-90 - A vLLM server runs inside the managed runtime it was started for
    Given a managed runtime is active
    And a model is being served on GPU
    Then the vLLM server process runs in the managed runtime's SDK environment
    And the ROCm libraries the vLLM server loaded come from the managed SDK

  # ROCMAI-790: Lemonade can fall back to a backend built for another ROCm version
  # than the active runtime's (ROCMAI-789 made that fallback a stated outcome), and
  # nothing on screen said which version inference then ran on. The engine publishes
  # the version of the backend it started when it reports the server ready, the
  # service's record adopts it, and the services list shows it. The record is
  # planted, as in serve-22, so this runs on every lane; what is not covered here is
  # the engine writing it, which `the_ready_state_publishes_the_rocm_version_of_a_rocm_backend_and_null_for_another`
  # (engines/lemonade/src/router_serve.rs) and `the_backend_rocm_version_follows_what_the_engine_publishes`
  # (crates/rocm-core/src/service_record.rs) cover, and `rocm serve`'s own summary
  # row, which is printed on an interactive terminal only.
  @id:serve-services-list-names-the-backend-rocm-version
  Scenario: serve-91 - The services list names the ROCm version a server's backend was built for
    Given a served model whose backend was built for ROCm 7.13.0
    When the user lists running services
    Then the list names ROCm 7.13.0 as the version of that server's backend

  # The other half of serve-91: an engine with no ROCm-version-pinned backend, or a
  # server that is not ready yet, has nothing to name, and the list says nothing
  # rather than printing a placeholder a user could mistake for a version.
  @id:serve-services-list-omits-an-unknown-backend-rocm-version
  Scenario: serve-92 - The services list names no ROCm version for a server that has not reported one
    Given a served model that has not reported a backend ROCm version
    When the user lists running services
    Then the list names no ROCm version for that server's backend

  # After a backend fallback the version a server's backend was built for can differ
  # from the active runtime's, and the user is told where to compare the two: the help
  # of `rocm serve` and of `rocm services list` both say so and name `rocm runtimes
  # list`. A help line that points at a command is only advice if that command exists
  # and answers, so the scenario runs it and reads the active runtime off its output.
  # That the listing marks the active runtime itself is runtime-lifecycle-27's.
  @id:serve-backend-rocm-help-points-at-the-runtime-list
  Scenario: serve-93 - The help for a server's backend ROCm version says where to compare it with the active runtime
    When the user reads the help of the serve and services list commands
    Then both helps say the backend ROCm version can differ from the active runtime's
    And both helps name the runtime list as where the active runtime is shown
    And the runtime list the helps name runs and says which runtime is active

  # `ROCM_CLI_SERVE_PORT_RANGE=FIRST-LAST` moves the window an automatic serve
  # scans. A value that is not a window is refused in `validate_port_request`,
  # before any model is resolved or engine prepared, so it needs no GPU and runs
  # on the mock lane every PR.
  @id:serve-malformed-port-window-refused
  Scenario: serve-94 - A malformed automatic port window is refused before any engine starts
    When the user serves a model with automatic port selection and a malformed port window
    Then serving is refused before any engine starts
    And the user is told the port window must be a first and a last port
    And no local server was recorded

  # The window is the whole scan: with it narrowed to the one port a listener
  # holds, an automatic serve has nowhere else to go and must say so instead of
  # taking a port outside it (serve-47 shows the scan advancing inside a wider
  # window). Reaching the scan needs a completed model/GPU resolution, like
  # serve-46, so it needs a real GPU and runs in the merge queue.
  @id:serve-auto-port-stays-inside-window @requires-gpu @merge-queue
  Scenario: serve-95 - Automatic serving does not leave a window whose only port is occupied
    Given a managed runtime is active
    And the default serve port is occupied
    When the user serves a model with automatic port selection in a window of only that port
    Then serving is refused before any engine starts
    And the user is told no port in that window is free
    And no local server was recorded

  # A supervisor killed from outside (SIGKILL, the OOM killer) runs none of its own
  # cleanup, so the engine it supervises used to keep running with nothing
  # watching it (#1280). The supervisor hands its engine host its identity, and the
  # host ends its engine tree and itself when it sees the supervisor gone
  # (`rocm_core::supervisor_watch`, started in `run_builtin_engine_serve_http`). The
  # scripted engine (`ROCM_E2E_SCRIPTED_ENGINE`) stands in for the real engine and
  # starts a process of its own, which is what a real engine's workers are, so the
  # scenario shows the whole tree ending and not just its top. The host reads that
  # identity only when `rocmd supervise` is what started it, which `rocm serve`
  # does not: an engine it launches is meant to outlive the command that launched
  # it, and `supervise_service_on` in `apps/rocmd/src/supervise.rs` is the only
  # place that passes it, as the `--supervisor` argument of the host. The service
  # is listed, as a user would, before its record is read: the listing is what
  # could turn the death into a clean stop if the host had not recorded it as a
  # failure, and a failed record is what the daemon's recovery restarts. `rocmd`
  # runs the engine through the `rocm` beside it, so the step places both builds
  # in one directory. Carries no host tag, like serve-69: it needs a build with
  # the `e2e-test-hooks` feature and reaches no GPU.
  @id:serve-supervised-engine-ends-with-its-supervisor @requires-os:linux
  Scenario: serve-96 - A supervised engine ends when its supervisor is killed
    Given a supervised service running a scripted engine that has started a process of its own
    When the supervising process is killed without warning
    Then the engine and the process it started both end
    And the service is no longer listed as running
    And the service is recorded as failed so that it is restarted, not as a clean stop
