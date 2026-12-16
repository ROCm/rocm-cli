Feature: vLLM installs keep the wheels selected for the runtime's ROCm line through installation

  # Shell stand-ins model an index with both plain and cross-line local builds
  # of the companions, and, in vllm-companion-04, a vLLM series whose highest
  # build is for another ROCm line.
  # The real install writes its selected versions to files: checking those files
  # together with the recovery warning detects weakening === back to ==.
  #
  # The two SDK lines are spelled out as separate scenarios rather than as one
  # outline over an Examples table: the harness keys its report grid and its
  # lane expectations on `@id`, and every row an outline expands to would carry
  # the same one.
  @id:vllm-companion-strict-recovery-rocm-10-1 @requires-os:linux
  Scenario: vllm-companion-01 - Plain companions stay selected and the SDK 10.1 torch stack is retained
    Given a ROCm 10.1.0 runtime whose companion index also serves plain wheels
    When the user reinstalls vLLM against the mixed companion index
    Then the plain companion wheels are installed and the recovery is reported
    And the SDK torch stack is realigned from its recorded index

  @id:vllm-companion-strict-recovery-rocm-10-2 @requires-os:linux
  Scenario: vllm-companion-02 - Plain companions stay selected and the SDK 10.2 torch stack is retained
    Given a ROCm 10.2.0 runtime whose companion index also serves plain wheels
    When the user reinstalls vLLM against the mixed companion index
    Then the plain companion wheels are installed and the recovery is reported
    And the SDK torch stack is realigned from its recorded index

  @id:vllm-companion-missing-plain-refused @requires-os:linux
  Scenario: vllm-companion-03 - A cross-line companion without a plain wheel is refused before installation
    Given a ROCm 10.2.0 runtime whose companion index has no plain wheels
    When the user reinstalls vLLM against the mixed companion index
    Then the cross-line companion is refused and no packages are installed

  @id:vllm-companion-steps-past-another-lines-vllm @requires-os:linux
  Scenario: vllm-companion-04 - vLLM installs the runtime's own ROCm line when a newer build targets another line
    Given a ROCm 10.2.0 runtime whose vLLM index also publishes a newer vLLM build for ROCm 10.3
    When the user reinstalls vLLM against the mixed companion index
    Then the ROCm 10.2 vLLM build is installed and the skipped ROCm 10.3 build is reported

  # The flash-attn wheel on the staging index has been replaced under an unchanged
  # name by a build from another toolchain. These scenarios run through the
  # recovered plain wheel (the cross-line fallback of vllm-companion-02), whose
  # name carries no ROCm tag. The real script that imports the wheel and runs a
  # forward is covered by the unit tests in `flash_attn_smoke.rs`, so the
  # stand-in interpreter here answers with the report that script would print.
  @id:vllm-companion-names-the-flash-attn-wheel @requires-os:linux
  Scenario: vllm-companion-05 - The install report names the flash-attn wheel it installed
    Given a ROCm 10.2.0 runtime whose companion index also serves plain wheels
    When the user reinstalls vLLM against the mixed companion index
    Then the report names the installed flash-attn wheel, that it has no ROCm tag, and that the smoke test passed

  @id:vllm-companion-flash-attn-import-failure-fails-install @requires-os:linux
  Scenario: vllm-companion-06 - An installed flash-attn wheel that does not import fails the install
    Given a ROCm 10.2.0 runtime whose flash-attn wheel does not import
    When the user reinstalls vLLM against the mixed companion index
    Then the install fails naming the flash-attn wheel and the import error

  @id:vllm-companion-flash-attn-failure-survives-a-second-install @requires-os:linux
  Scenario: vllm-companion-07 - A second install does not report a flash-attn wheel that failed the check as installed
    Given a ROCm 10.2.0 runtime whose flash-attn wheel does not import
    When the user reinstalls vLLM against the mixed companion index
    And the user installs vLLM again without reinstalling
    Then the second install fails naming the flash-attn wheel without installing anything

  @id:vllm-companion-flash-attn-without-a-gpu-warns @requires-os:linux
  Scenario: vllm-companion-08 - A host with no visible GPU installs flash-attn and warns it was not exercised
    Given a ROCm 10.2.0 runtime with no GPU visible
    When the user reinstalls vLLM against the mixed companion index
    Then the install succeeds and warns that the flash-attn wheel was not exercised on a GPU
