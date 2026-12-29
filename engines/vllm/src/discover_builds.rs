// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

use anyhow::{Context, Result};
use rocm_core::rocm_install::rocm_sdk_series_matches;
use rocm_core::torch_stack::{self, VerifiedTorchStack};

/// Where a [`VllmRocmDiscoverBuild`] row gets its torch, torchvision and
/// torchaudio from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TorchStack {
    /// Resolved from the row's `torch_index_url` by series, newest first.
    Discover,
    /// The versions the SDK install already put in the runtime, checked
    /// against the row's series and ROCm line. For an index that serves
    /// several ROCm lines at once, where the newest build of a series belongs
    /// to the newest line: the nightly index lists about two dozen
    /// `+rocm10.3.0aDATE` torch builds after the last `+rocm10.2.0a20261022`
    /// one, and PEP 440 has no local-version wildcard to ask for the line.
    FromInstalledSdk,
}

/// A ROCm SDK version whose vLLM/flash-attn/amd-aiter wheels aren't published
/// under a fixed filename (AMD rotates the dev-tag suffix constantly), so the
/// exact wheel must be discovered from the index at install time instead of
/// pinned in `wheel_builds::VLLM_ROCM_BUILD_TABLE`.
#[derive(Clone, Copy)]
pub(crate) struct VllmRocmDiscoverBuild {
    pub(crate) rocm_sdk_version: &'static str,
    /// PEP 425 interpreter tag this row's wheels are published for. AMD builds
    /// ROCm 10.x `vllm`, `flash-attn` and `amd-aiter` for exactly one CPython
    /// version, so a venv on any other interpreter resolves nothing at all.
    pub(crate) python_tag: &'static str,
    /// Index publishing this row's rotating-dev-tag vLLM/flash-attn/amd-aiter
    /// wheels. Per-row because ROCm 10.1 frameworks are staged on a different
    /// host than 10.0's.
    pub(crate) vllm_index_url: &'static str,
    /// Index publishing this row's torch build.
    pub(crate) torch_index_url: &'static str,
    pub(crate) vllm_version_prefix: &'static str,
    pub(crate) flash_attn_version_prefix: &'static str,
    pub(crate) amd_aiter_version_prefix: &'static str,
    pub(crate) torch_stack: TorchStack,
}

impl VllmRocmDiscoverBuild {
    /// The row's torch, torchvision and torchaudio pins, read from
    /// `rocm_core::torch_stack::TORCH_STACK_TABLE` so that `rocm install sdk`
    /// resolves the same stack for the line. A [`TorchStack::Discover`] row
    /// resolves them from its index, a [`TorchStack::FromInstalledSdk`] row
    /// checks the SDK's installed trio against them.
    /// `every_discover_row_has_torch_pins_and_no_others_exist` holds that table to
    /// this one's lines, so the error is not reachable for a row of this table.
    pub(crate) fn torch_pins(&self) -> Result<&'static VerifiedTorchStack> {
        torch_stack::torch_stack_for(self.rocm_sdk_version).with_context(|| {
            format!(
                "no torch stack is recorded for ROCm {}",
                self.rocm_sdk_version
            )
        })
    }
}

/// Every ROCm SDK `major.minor` line the engine installs by live wheel
/// discovery, one row each, and the only list of those versions.
///
/// Three readers follow it with nothing else to keep in step: install routing
/// ([`vllm_rocm_discover_build`], through `wheel_builds::vllm_install_route`),
/// the static-pin fallback that fails closed for a 10.x line with no row
/// (`wheel_builds::vllm_install_target`), and launch-time environment setup
/// (`runtime::runtime_has_discover_build`). Adding, removing or reordering a
/// row therefore changes all three together;
/// `discover_build_table_pins_the_versions_it_serves_in_order` makes that a
/// reviewed edit.
pub(crate) const VLLM_ROCM_DISCOVER_BUILD_TABLE: &[VllmRocmDiscoverBuild] = &[
    VllmRocmDiscoverBuild {
        rocm_sdk_version: "10.0.0",
        python_tag: "cp314",
        vllm_index_url: "https://rocm.frameworks.amd.com/whl-multi-arch/vllm/",
        torch_index_url: "https://stable.repo.amd.com/rocm/whl-next/",
        vllm_version_prefix: "0.27",
        flash_attn_version_prefix: "2.8",
        amd_aiter_version_prefix: "0.1",
        torch_stack: TorchStack::Discover,
    },
    VllmRocmDiscoverBuild {
        rocm_sdk_version: "10.1.0",
        python_tag: "cp314",
        vllm_index_url: "https://rocm.frameworks-prereleases.amd.com/whl-multi-arch-staging/vllm/",
        // The torch stack is the SDK's own and is read back from `uv pip
        // freeze`, then realigned from the index the runtime manifest
        // recorded (see `TorchStack::FromInstalledSdk`); this URL is only the
        // fallback when none was recorded. Not staging's `rc` torch: that is
        // not what the 10.1 release SDK installs.
        torch_index_url: "https://stable.repo.amd.com/rocm/whl-next/",
        vllm_version_prefix: "0.29",
        flash_attn_version_prefix: "2.8",
        amd_aiter_version_prefix: "0.1",
        // A series pin (`torch==2.13.*`) can resolve to another ROCm line on
        // mixed indexes. Reuse the SDK's own stack for this row too.
        torch_stack: TorchStack::FromInstalledSdk,
    },
    VllmRocmDiscoverBuild {
        rocm_sdk_version: "10.2.0",
        python_tag: "cp314",
        // Same staging host as 10.1: it publishes the `.rocm102` vLLM builds
        // (`0.32.1.dev0+g<sha>.d<date>.rocm102`) next to the 10.1 ones, and
        // `.rocm103` builds in the same `0.32` series, which discovery steps
        // past (`discover_vllm_pin_for_line` in `install.rs`).
        vllm_index_url: "https://rocm.frameworks-prereleases.amd.com/whl-multi-arch-staging/vllm/",
        // The torch stack is the SDK's own, fetched again from the index its
        // runtime manifest records (see `TorchStack::FromInstalledSdk`); the
        // nightly index below is only the fallback for a manifest that
        // recorded none. Not the staging
        // host's `+rocm10.2.0rcN` torch: that build requires
        // `amd-torch-device-gfx*==2.14.0+rocm10.2.0rcN` and
        // `rocm==10.2.0rc2`, which staging answers 403 for, so a GPU payload
        // for it cannot be installed, and it is a different release than the
        // `10.2.0aDATE` SDK that `rocm install sdk` installs. The 10.2 vLLM
        // wheel imports (`import vllm._C`) against the SDK's own torch
        // `2.14.0+rocm10.2.0a20261022`.
        torch_index_url: "https://nightly.repo.amd.com/rocm/whl-next/",
        vllm_version_prefix: "0.32",
        flash_attn_version_prefix: "2.8",
        amd_aiter_version_prefix: "0.1",
        torch_stack: TorchStack::FromInstalledSdk,
    },
];

/// Looks up the discovery build recipe for a ROCm SDK version, if any.
///
/// Matched on `major.minor`, ignoring patch and any dev/pre-release suffix. A
/// discover row is a live resolver recipe rather than one pinned filename, so
/// it does span a release line, but only a `major.minor` one: 10.0 and 10.1
/// publish genuinely different wheels (vLLM `0.27` from
/// `rocm.frameworks.amd.com` versus `0.29` from the staging host), so a
/// major-only row would serve one SDK's wheels to the other. Patch is still
/// ignored, because AMD does rotate the patch and dev tag within a line
/// (`whl-multi-arch/torch/` carries `+rocm7.13.0`, `+rocm7.14.0` and
/// `+rocm7.14.1` as coexisting builds) and a row keyed to an exact string
/// would silently stop matching. An unknown line matches nothing and fails
/// closed in [`crate::wheel_builds::vllm_install_target`] rather than falling back to a
/// stale static pin.
pub(crate) fn vllm_rocm_discover_build(
    rocm_sdk_version: &str,
) -> Option<&'static VllmRocmDiscoverBuild> {
    VLLM_ROCM_DISCOVER_BUILD_TABLE
        .iter()
        .find(|build| rocm_sdk_series_matches(rocm_sdk_version, build.rocm_sdk_version))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ROCm SDK versions the discover-build table serves, in table order.
    ///
    /// Pinned on purpose: adding, removing or reordering a row changes which
    /// runtimes are installed by discovery and which get the discovery launch
    /// environment, so it has to show up as a reviewed edit of this list
    /// rather than slip through a test that only compares the data with itself.
    #[test]
    fn discover_build_table_pins_the_versions_it_serves_in_order() {
        let versions: Vec<&str> = VLLM_ROCM_DISCOVER_BUILD_TABLE
            .iter()
            .map(|build| build.rocm_sdk_version)
            .collect();
        assert_eq!(
            versions,
            ["10.0.0", "10.1.0", "10.2.0"],
            "the discover-build table's versions or order changed: install routing, the \
             launch environment and the fail-closed static fallback all follow it"
        );
    }
    #[test]
    fn vllm_rocm_discover_build_looks_up_known_and_unknown_versions() {
        assert!(vllm_rocm_discover_build("10.0.0").is_some());
        // AMD tags preview wheels with the real target release (verified via
        // whl-multi-arch/torch/'s coexisting +rocm7.13.0/7.14.0/7.14.1
        // builds), so a pre-release suffix on a known major.minor must still
        // match its row (here the dedicated 10.1.0 one), not just an exact
        // version string.
        assert!(vllm_rocm_discover_build("10.1.0a20260822").is_some());
        assert!(vllm_rocm_discover_build("999.0.0").is_none());
    }
    /// The discover table and the torch stack table in `rocm-core` serve the same
    /// ROCm lines: a discover row without pins would fail its install, and pins
    /// without a discover row would be a line `rocm install sdk` pins that the
    /// engine does not install for.
    #[test]
    fn every_discover_row_has_torch_pins_and_no_others_exist() {
        for build in VLLM_ROCM_DISCOVER_BUILD_TABLE {
            let pins = build.torch_pins().unwrap_or_else(|err| panic!("{err:#}"));
            assert!(
                rocm_sdk_series_matches(build.rocm_sdk_version, pins.rocm_line),
                "{} got the pins of {}",
                build.rocm_sdk_version,
                pins.rocm_line
            );
        }
        for pins in torch_stack::TORCH_STACK_TABLE {
            assert!(
                vllm_rocm_discover_build(pins.rocm_line).is_some(),
                "the torch stack table pins {}, which has no discover row",
                pins.rocm_line
            );
        }
    }
    /// The 10.1 row must reach the staging host for vLLM, which is only
    /// published there, and keeps its torch stack from the SDK runtime the
    /// install is targeting, then realigns from the index that runtime's
    /// manifest recorded. 10.0 keeps the production frameworks index for
    /// vLLM. The live half of this is therock-next-09.
    #[test]
    fn discover_rows_select_their_own_indexes() {
        let ten_zero = vllm_rocm_discover_build("10.0.0").expect("10.0.0 has a discover row");
        assert_eq!(
            ten_zero.vllm_index_url,
            "https://rocm.frameworks.amd.com/whl-multi-arch/vllm/"
        );
        assert_eq!(
            ten_zero.torch_index_url,
            "https://stable.repo.amd.com/rocm/whl-next/"
        );
        assert_eq!(ten_zero.vllm_version_prefix, "0.27");

        // A real probe carries a patch and dev suffix the table key never does.
        let ten_one = vllm_rocm_discover_build("10.1.0a20260928").expect("10.1 has a discover row");
        assert_eq!(
            ten_one.vllm_index_url,
            "https://rocm.frameworks-prereleases.amd.com/whl-multi-arch-staging/vllm/"
        );
        assert_eq!(
            ten_one.torch_index_url,
            "https://stable.repo.amd.com/rocm/whl-next/"
        );
        assert_eq!(ten_one.vllm_version_prefix, "0.29");

        let ten_two = vllm_rocm_discover_build("10.2.0a20261022").expect("10.2 has a discover row");
        assert_eq!(
            ten_two.vllm_index_url,
            "https://rocm.frameworks-prereleases.amd.com/whl-multi-arch-staging/vllm/"
        );
        // Still read by the torch install and the realign for the 10.2 row, as the
        // fallback when the runtime manifest records no index of its own.
        assert_eq!(
            ten_two.torch_index_url,
            "https://nightly.repo.amd.com/rocm/whl-next/"
        );
        assert_eq!(ten_two.vllm_version_prefix, "0.32");
        // The row keeps the SDK's own stack rather than rediscovering series
        // pins on an index that can publish several ROCm lines at once.
        assert_eq!(ten_two.torch_stack, TorchStack::FromInstalledSdk);
        assert_eq!(ten_one.torch_stack, TorchStack::FromInstalledSdk);

        // An unpublished line must not borrow another line's wheels.
        assert!(vllm_rocm_discover_build("10.3.0").is_none());
        assert!(vllm_rocm_discover_build("7.2.3").is_none());
    }
}
