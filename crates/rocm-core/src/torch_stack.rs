// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The torch, torchvision and torchaudio pins for each ROCm 10.x line, and the
//! only list of them.
//!
//! Two installs resolve a torch stack for a ROCm line and must agree on it:
//! `rocm install sdk` and the vLLM engine's install, which realigns or checks
//! the torch stack against the same line. Engines cannot depend on the CLI, so
//! the table lives here, where both read it, and neither keeps a copy.

use crate::rocm_install::rocm_sdk_series_matches;

/// Which release of one package an install may resolve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VersionPin {
    /// `{pkg}=={series}.*`: the newest release in the series.
    Series(&'static str),
    /// `{pkg}=={release}`: exactly this release. Under PEP 440 a specifier
    /// without a local version still matches any `+rocm…` local version of
    /// it, but not a longer release such as `{release}.2`. Needed where AMD
    /// publishes rebuilds as extra release segments (torchaudio
    /// `2.11.0`/`2.11.0.2`/`2.11.0.3`, each paired with a different torch), so
    /// a series match would pick the rebuild for the wrong torch.
    Exact(&'static str),
}

impl VersionPin {
    /// The requirement handed to `uv` for `pkg`.
    pub fn requirement(self, pkg: &str) -> String {
        match self {
            Self::Series(series) => format!("{pkg}=={series}.*"),
            Self::Exact(release) => format!("{pkg}=={release}"),
        }
    }
}

/// The torch stack pinned for one ROCm `major.minor` line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifiedTorchStack {
    /// The ROCm line these pins are for, as `major.minor`. A recorded SDK version
    /// matches it by line, ignoring patch and any dev suffix
    /// ([`rocm_sdk_series_matches`]).
    pub rocm_line: &'static str,
    /// The torch series (`major.minor`), as [`VersionPin::Series`].
    pub torch_series: &'static str,
    /// The torchvision series. It is always the torch minor plus 15 (torch 2.12
    /// pairs with torchvision 0.27); torchaudio has no such rule and is chosen
    /// per line.
    pub torchvision_series: &'static str,
    /// [`VersionPin::Exact`] wherever the line's index publishes more than one
    /// rebuild of a torchaudio series, which `whl-next` does (`2.11.0`,
    /// `2.11.0.2`, `2.11.0.3`, each paired with a different torch): a series
    /// match takes the newest, i.e. the rebuild for some *other* line's torch.
    /// [`VersionPin::Series`] is only safe on an index that serves one build per
    /// series.
    ///
    /// An [`VersionPin::Exact`] torchaudio is also the hardware-verified build
    /// for the line (see [`verified_torchaudio_release`]): set one only for a
    /// build confirmed to load against the line's torch on real hardware, never
    /// as a guess.
    pub torchaudio: VersionPin,
}

impl VerifiedTorchStack {
    /// The torch, torchvision and torchaudio releases this line allows, in that
    /// order, each as the package name and its [`VersionPin`].
    pub const fn packages(&self) -> [(&'static str, VersionPin); 3] {
        [
            ("torch", VersionPin::Series(self.torch_series)),
            ("torchvision", VersionPin::Series(self.torchvision_series)),
            ("torchaudio", self.torchaudio),
        ]
    }
}

/// Every ROCm 10.x line with a recorded torch stack, one row each. A line with
/// no row is left to the resolver, which takes the newest build on the index.
///
/// The vLLM engine installs by live wheel discovery for exactly these lines
/// (`VLLM_ROCM_DISCOVER_BUILD_TABLE`, which keeps the vLLM-specific rest of each
/// row): `every_discover_row_has_torch_pins_and_no_others_exist` in that crate's
/// `discover_builds.rs` holds the two lists to the same lines.
pub const TORCH_STACK_TABLE: &[VerifiedTorchStack] = &[
    VerifiedTorchStack {
        rocm_line: "10.0",
        torch_series: "2.12",
        torchvision_series: "0.27",
        // Still a series match, unlike the 10.1 row below, and unverified
        // against `whl-next` now that both rows read from it: that index is
        // flat across ROCm lines, so a series match here can resolve a
        // `+rocm10.1.0` wheel, which the vLLM engine's
        // `ensure_rocm_local_version_matches` rejects. Left as-is rather than
        // pinned blind -- which torchaudio rebuild pairs with 10.0's torch 2.12
        // needs a live 10.0 box to establish, and this row has no coverage on
        // the self-hosted lanes.
        torchaudio: VersionPin::Series("2.11"),
    },
    VerifiedTorchStack {
        rocm_line: "10.1",
        // 2.13, not 2.12: AMD's own `rocm/vllm:rocm10.1.0_..._vllm-0.29.0`
        // image (whose Dockerfile build args pin `TORCH_VERSION=2.13.0`,
        // `TORCHVISION_VERSION=0.28.0`) builds this exact vllm release
        // against torch 2.13, not 2.12. `vllm` 0.29's own `_rocm_C.abi3.so`
        // needs a `c10::NotImplementedError` constructor symbol torch
        // 2.12.0+rocm10.1.0 does not export.
        torch_series: "2.13",
        torchvision_series: "0.28",
        // Exact, not `2.11.*`: `whl-next` publishes three `+rocm10.1.0`
        // torchaudio builds, `2.11.0`, `2.11.0.2` and `2.11.0.3`. `2.11.0` is
        // a CPU-only rebuild (no `libamdhip64`/`libc10_hip`/`libtorch_hip`
        // in its `.so`s) that predates torch's stable-ABI split and does not
        // reference the `torch_exception_get_what` / `torch_new_stable_ivalue`
        // symbols torch 2.13 exports. `2.11.0.2` and `2.11.0.3` are both HIP
        // builds against that same stable ABI (confirmed on a live Strix Halo
        // box: torch 2.13.0+rocm10.1.0 exports both symbols as `T`, and
        // torchaudio 2.11.0.2 imports them as `U`); a series match would
        // resolve the newest, `2.11.0.3`, so keep the known-good build exact.
        torchaudio: VersionPin::Exact("2.11.0.2"),
    },
    VerifiedTorchStack {
        rocm_line: "10.2",
        // 2.14 or newer, not 2.13: with `torch 2.13.0+rocm10.1.0`,
        // `import vllm._C` fails on the undefined symbol
        // `_ZN3c104cuda19CUDAErrorLogCaptureC1Ev`; 2.14 imports cleanly.
        torch_series: "2.14",
        torchvision_series: "0.29",
        // A series match, not Exact: an Exact pin would make `rocm install
        // sdk` treat it as verified for a 10.2 SDK, which nobody has run on a
        // GPU.
        torchaudio: VersionPin::Series("2.11"),
    },
];

/// The torch stack pinned for `rocm_sdk_version`'s ROCm `major.minor` line, if
/// the table has a row for it.
///
/// `None` means no stack has been recorded for that line, not that none works.
pub fn torch_stack_for(rocm_sdk_version: &str) -> Option<&'static VerifiedTorchStack> {
    TORCH_STACK_TABLE
        .iter()
        .find(|pins| rocm_sdk_series_matches(rocm_sdk_version, pins.rocm_line))
}

/// The torchaudio release (no `+rocm…` local label) confirmed on hardware for
/// `rocm_sdk_version`'s ROCm `major.minor` line, if one is recorded.
///
/// That is the row's [`VersionPin::Exact`] torchaudio. `None` for a line with no
/// row, or whose row still matches a series, because nothing has verified which
/// build of that series works.
pub fn verified_torchaudio_release(rocm_sdk_version: &str) -> Option<&'static str> {
    match torch_stack_for(rocm_sdk_version)?.torchaudio {
        VersionPin::Exact(release) => Some(release),
        VersionPin::Series(_) => None,
    }
}

/// The `(torch, torchvision)` series (e.g. `("2.13", "0.28")`) the table pairs for
/// `rocm_sdk_version`'s ROCm `major.minor` line. `None` for a line with no row.
///
/// Left to `uv`, torch resolves to the newest build on the index while
/// torchvision's metadata names no exact torch, so the two can land on a pair
/// whose torchvision cannot register its operators.
pub fn verified_torch_stack_series(rocm_sdk_version: &str) -> Option<(&'static str, &'static str)> {
    let pins = torch_stack_for(rocm_sdk_version)?;
    Some((pins.torch_series, pins.torchvision_series))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ROCm lines the table pins, in table order. Pinned on purpose: a
    /// line added or dropped changes what both installs resolve for it, so it
    /// has to show up as a reviewed edit of this list.
    #[test]
    fn the_table_pins_the_lines_it_serves_in_order() {
        let lines: Vec<&str> = TORCH_STACK_TABLE
            .iter()
            .map(|pins| pins.rocm_line)
            .collect();
        assert_eq!(lines, ["10.0", "10.1", "10.2"]);
    }

    /// Every pin of every line the table serves, for the spellings a recorded SDK
    /// version takes (a patch, a dev suffix). The values are the ones the vLLM
    /// engine's discover-build rows held before the table moved here, so a drift
    /// in the table or in the lookup is a reviewed edit of this list.
    #[test]
    fn every_line_resolves_its_pins_whatever_the_spelling_of_the_version() {
        let golden = [
            (
                ["10.0.0", "10.0.0a20260822", "10.0.3"],
                ("2.12", "0.27", VersionPin::Series("2.11")),
            ),
            (
                ["10.1.0", "10.1.0a20260928", "10.1.7"],
                ("2.13", "0.28", VersionPin::Exact("2.11.0.2")),
            ),
            (
                ["10.2.0", "10.2.0a20261022", "10.2.5"],
                ("2.14", "0.29", VersionPin::Series("2.11")),
            ),
        ];
        for (versions, (torch, torchvision, torchaudio)) in golden {
            for version in versions {
                let pins = torch_stack_for(version)
                    .unwrap_or_else(|| panic!("{version} has a torch stack row"));
                assert_eq!(pins.torch_series, torch, "torch for {version}");
                assert_eq!(
                    pins.torchvision_series, torchvision,
                    "torchvision for {version}"
                );
                assert_eq!(pins.torchaudio, torchaudio, "torchaudio for {version}");
                assert_eq!(
                    pins.packages(),
                    [
                        ("torch", VersionPin::Series(torch)),
                        ("torchvision", VersionPin::Series(torchvision)),
                        ("torchaudio", torchaudio),
                    ],
                    "{version}"
                );
                assert_eq!(
                    verified_torch_stack_series(version),
                    Some((torch, torchvision)),
                    "{version}"
                );
            }
        }
    }

    /// Only an exact torchaudio pin counts as verified: the 10.1 row's
    /// `2.11.0.2` is, the 10.0 and 10.2 rows' `2.11` series are not, and a line
    /// with no row has nothing to offer. `rocm install sdk` reads this same answer.
    #[test]
    fn verified_torchaudio_release_is_only_an_exact_row_pin() {
        assert_eq!(verified_torchaudio_release("10.1.0"), Some("2.11.0.2"));
        assert_eq!(
            verified_torchaudio_release("10.1.0a20260928"),
            Some("2.11.0.2")
        );
        assert_eq!(verified_torchaudio_release("10.0.0"), None);
        // The 10.2 row's torchaudio is a series match, hardware-unverified.
        assert_eq!(verified_torchaudio_release("10.2.0"), None);
        assert_eq!(verified_torchaudio_release("7.2.3"), None);
    }

    /// A line with no row is left to `uv`: an unpublished line must not borrow
    /// another line's stack.
    #[test]
    fn a_line_with_no_row_has_no_pins() {
        for version in ["10.3.0", "7.2.3", "999.0.0", "not-a-version", ""] {
            assert_eq!(torch_stack_for(version), None, "{version:?}");
            assert_eq!(verified_torch_stack_series(version), None, "{version:?}");
        }
    }

    /// A series renders with the `.*` that lets `uv` take the newest release
    /// in it; an exact release renders bare, so it cannot.
    #[test]
    fn version_pin_renders_series_and_exact_requirements() {
        assert_eq!(
            VersionPin::Series("2.11").requirement("torchaudio"),
            "torchaudio==2.11.*"
        );
        // No trailing `.*`: that would also admit the `2.11.0.2`/`2.11.0.3`
        // rebuilds an exact pin exists to exclude.
        assert_eq!(
            VersionPin::Exact("2.11.0").requirement("torchaudio"),
            "torchaudio==2.11.0"
        );
    }
}
