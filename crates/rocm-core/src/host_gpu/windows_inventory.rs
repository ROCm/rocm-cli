// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The Windows display-adapter inventory: the PowerShell queries, the parsers for
//! their output, and the assembly of one inventory from several sources.
//!
//! `WindowsVideoRead` is the one video-controller answer (every AMD and NVIDIA adapter it
//! lists) that an inspection shares between the examination's GPU list and this inventory.
//! The system query's CPU row is the one the CPU reader in `os_facts.rs` takes.

#[cfg(windows)]
use super::capture::{capture_optional_command, capture_optional_command_with_timeout};
use super::os_facts::{bytes_text_to_gib, normalize_cpu_model};
use crate::gfx_target::{
    WindowsDisplayRank, gfx_target_from_amd_marketing_name, windows_display_candidate,
};
use crate::runtime_is_windows;
use std::time::Duration;

pub(super) const WINDOWS_INVENTORY_QUERY_TIMEOUT: Duration = Duration::from_secs(5);

/// What the system query (CPU model and RAM) is allowed: the same 5 s every
/// other inventory query gets, for the summary's inventory and the
/// examination's CPU read alike. It was the 1.5 s of an optional command in
/// the summary and 8 s in the examination's own CPU query. One limit sits
/// between the two: a CIM query on a PowerShell that has not started yet can
/// outlast 1.5 s, so the summary's read waits longer than it did, and the
/// examination's gives up 3 s sooner.
const WINDOWS_SYSTEM_INVENTORY_TIMEOUT: Duration = WINDOWS_INVENTORY_QUERY_TIMEOUT;

/// The video controller's adapters, one `GPU` line each: name, driver version,
/// PNP id, driver date and the vendor the script itself decided (`AMD` or
/// `NVIDIA`). An adapter of any other vendor prints no line. The vendor is
/// decided here, once, so a row says what it is and no reader re-derives it from
/// the name; the AMD test is the one the script has always applied, and an
/// NVIDIA row exists so the examination's `gpus[]` can list the card. No test
/// on a host without Windows runs it: the parts of its text every reader
/// depends on are held by
/// `the_video_controller_script_names_the_vendor_of_every_adapter_it_prints`,
/// and the scenario `examine-windows-listed-gpu-matches-the-reported-target`
/// runs it on the Windows GPU lane.
pub(super) const WINDOWS_VIDEO_CONTROLLER_INVENTORY_SCRIPT: &str = r#"$gpus = Get-CimInstance -ClassName Win32_VideoController -Property Name,DriverVersion,DriverDate,PNPDeviceID,AdapterCompatibility; foreach ($gpu in $gpus) { $vendor = ''; if ($gpu.PNPDeviceID -match 'VEN_1002' -or $gpu.AdapterCompatibility -match 'AMD|Advanced Micro Devices' -or $gpu.Name -match 'AMD|Radeon|Instinct') { $vendor = 'AMD' } elseif ($gpu.PNPDeviceID -match 'VEN_10DE' -or $gpu.Name -match 'NVIDIA') { $vendor = 'NVIDIA' } else { continue }; $date = ''; if ($gpu.DriverDate) { $date = $gpu.DriverDate.ToUniversalTime().ToString('yyyy-MM-dd', [System.Globalization.CultureInfo]::InvariantCulture) }; "GPU`t$($gpu.Name)`t$($gpu.DriverVersion)`t$($gpu.PNPDeviceID)`t$date`t$vendor" }"#;

#[cfg(windows)]
pub(super) const WINDOWS_PNP_ENTITY_INVENTORY_SCRIPT: &str = r#"$displayGuid = '{4d36e968-e325-11ce-bfc1-08002be10318}'; $gpus = Get-CimInstance -ClassName Win32_PnPEntity -Property Name,DeviceID,PNPClass,ClassGuid,Manufacturer | Where-Object { (($_.PNPClass -eq 'Display' -or $_.ClassGuid -eq $displayGuid) -and ($_.DeviceID -match 'VEN_1002' -or $_.Name -match 'AMD|Radeon|Instinct|Graphics' -or $_.Manufacturer -match 'AMD|Advanced Micro Devices')) -or ($_.DeviceID -match 'PCI\\VEN_1002' -and $_.Name -match 'Radeon|Instinct|Graphics') }; foreach ($gpu in $gpus) { "GPU`t$($gpu.Name)`t`t$($gpu.DeviceID)" }"#;

const WINDOWS_SYSTEM_INVENTORY_SCRIPT: &str = r#"$cpu = Get-CimInstance -ClassName Win32_Processor -Property Name | Select-Object -First 1 -ExpandProperty Name; if ($cpu) { "CPU`t$cpu" }; $ram = Get-CimInstance -ClassName Win32_ComputerSystem -Property TotalPhysicalMemory | Select-Object -First 1 -ExpandProperty TotalPhysicalMemory; if ($ram) { "RAM`t$ram" }"#;

#[cfg(windows)]
fn detect_windows_display_gfx_target() -> Option<String> {
    if !runtime_is_windows() {
        return None;
    }
    capture_optional_command_with_timeout(
        "powershell",
        &[
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            WINDOWS_VIDEO_CONTROLLER_INVENTORY_SCRIPT,
        ],
        WINDOWS_INVENTORY_QUERY_TIMEOUT,
    )
    .and_then(|output| parse_windows_examine_inventory(&output).display_gfx_target())
}

#[cfg(not(windows))]
const fn detect_windows_display_gfx_target() -> Option<String> {
    None
}

pub(super) fn detect_windows_display_gfx_target_with_inventory(
    windows_inventory: Option<&WindowsExamineInventory>,
) -> Option<String> {
    if runtime_is_windows() {
        return windows_inventory
            .and_then(WindowsExamineInventory::display_gfx_target)
            .or_else(|| {
                if windows_inventory.is_none() {
                    detect_windows_display_gfx_target()
                } else {
                    None
                }
            });
    }

    detect_windows_display_gfx_target()
}

#[derive(Debug, Clone, Default)]
pub(super) struct WindowsExamineInventory {
    pub(super) cpu_model: Option<String>,
    pub(super) system_ram_gib: Option<f64>,
    /// The display adapters the sources list as AMD. The video controller's
    /// NVIDIA adapters are never in it, so `preferred_amd_display`'s last
    /// fallback (any named adapter) cannot pick one. The PnP-entity fallback
    /// prints no vendor and can still list an adapter of another vendor, as it
    /// always could, which is what the stricter test in `amd_display_count` is
    /// for.
    pub(super) displays: Vec<WindowsDisplayAdapter>,
    /// What the video controller itself listed, adapters of every vendor it
    /// reports, with its own name and PNP id for each: `Some` when this is the
    /// video controller's own answer (an empty list is an answer), `None` for
    /// every other inventory. It is read off that answer by
    /// [`WindowsVideoRead::adapters`] and is not carried into the merged
    /// inventory, whose `displays` take a name from `pnputil` when `pnputil`
    /// answers first, where the JSON's `gpus[]` has to carry the controller's.
    pub(super) video_controller: Option<Vec<VideoControllerAdapter>>,
}

/// The vendor of a video-controller adapter, as the query's script decided it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AdapterVendor {
    Amd,
    Nvidia,
}

impl AdapterVendor {
    /// The vendor a `GPU` line names in its last field. A line with no such
    /// field (the other sources print none) is taken as AMD, as every row of
    /// those sources always has been; a field that names neither vendor yields
    /// `None`, and the row is dropped rather than guessed at.
    fn from_tag(tag: Option<&str>) -> Option<Self> {
        match tag.map(str::trim) {
            None | Some("" | "AMD") => Some(Self::Amd),
            Some("NVIDIA") => Some(Self::Nvidia),
            Some(_) => None,
        }
    }
}

/// One adapter as the video controller reported it, for the examination's
/// `gpus[]`: its own name and PNP id (empty when it gave none).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VideoControllerAdapter {
    pub(crate) name: String,
    pub(crate) pnp_device_id: String,
    pub(crate) vendor: AdapterVendor,
}

/// One inspection's read of the video controller. The examination's GPU list
/// and the summary's adapter inventory both need that query, and
/// [`Examination::probe_with_summary`](crate::Examination::probe_with_summary)
/// hands them one of these, so whichever asks first runs it and the other takes
/// its answer, a failed answer included: a query that timed out is not asked
/// again by the other reader, and the two cannot disagree about it.
///
/// Not `Sync`, on purpose: one inspection runs its probes one after another. A
/// fresh value shares nothing, which is what a caller with no examination to
/// pair the summary with passes.
#[derive(Default)]
pub(crate) struct WindowsVideoRead {
    answer: std::cell::OnceCell<Option<WindowsExamineInventory>>,
}

impl WindowsVideoRead {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// The video controller's answer: `ask`'s on the first call, the same one
    /// after that.
    fn answer(
        &self,
        ask: impl FnOnce() -> Option<WindowsExamineInventory>,
    ) -> Option<WindowsExamineInventory> {
        self.answer.get_or_init(ask).clone()
    }

    /// Every adapter the video controller listed, or `None` when it could not be
    /// asked (it timed out, failed, could not start, or this is not Windows).
    /// An empty list is a controller that answered and listed nothing.
    pub(crate) fn adapters(&self) -> Option<Vec<VideoControllerAdapter>> {
        self.answer(detect_windows_examine_inventory_from_video_controller)?
            .video_controller
    }

    /// A read the video controller has already answered with `script_output`,
    /// what its script printed, or with no answer at all for `None`; so a test on
    /// any host drives the readers of the shared answer without a PowerShell.
    #[cfg(test)]
    pub(crate) fn answered_with(script_output: Option<&str>) -> Self {
        let read = Self::new();
        read.answer
            .set(script_output.map(parse_windows_video_controller_inventory))
            .unwrap_or_else(|_| unreachable!("a new read holds no answer"));
        read
    }
}

fn display_candidate(
    display: &WindowsDisplayAdapter,
) -> Option<(WindowsDisplayRank, &'static str)> {
    windows_display_candidate(
        &display.name,
        display.pnp_device_id.as_deref().unwrap_or(""),
    )
}

#[derive(Debug, Clone)]
pub(super) struct WindowsDisplayAdapter {
    pub(super) name: String,
    pub(super) driver_version: Option<String>,
    /// `yyyy-MM-dd`, only when the probe gave a date that parses.
    driver_date: Option<String>,
    pub(super) pnp_device_id: Option<String>,
}

impl WindowsExamineInventory {
    #[cfg(any(windows, test))]
    const fn is_empty(&self) -> bool {
        self.cpu_model.is_none() && self.system_ram_gib.is_none() && self.displays.is_empty()
    }

    #[cfg(any(windows, test))]
    fn merge_missing_from(&mut self, mut other: Self) {
        if self.cpu_model.is_none() {
            self.cpu_model = other.cpu_model.take();
        }
        if self.system_ram_gib.is_none() {
            self.system_ram_gib = other.system_ram_gib.take();
        }
        for display in other.displays {
            let duplicate = self.displays.iter_mut().find(|existing| {
                match (
                    existing.pnp_device_id.as_deref(),
                    display.pnp_device_id.as_deref(),
                ) {
                    (Some(left), Some(right)) => left.eq_ignore_ascii_case(right),
                    _ => {
                        !existing.name.trim().is_empty()
                            && !display.name.trim().is_empty()
                            && existing.name.eq_ignore_ascii_case(&display.name)
                    }
                }
            });
            if let Some(existing) = duplicate {
                if existing.name.trim().is_empty() && !display.name.trim().is_empty() {
                    existing.name = display.name;
                }
                if existing.driver_version.is_none() {
                    existing.driver_version = display.driver_version;
                }
                if existing.driver_date.is_none() {
                    existing.driver_date = display.driver_date;
                }
                if existing.pnp_device_id.is_none() {
                    existing.pnp_device_id = display.pnp_device_id;
                }
            } else {
                self.displays.push(display);
            }
        }
    }

    /// How many listed rows are AMD GPUs, by the stricter test the driver and
    /// GPU-name picks use (`preferred_amd_display`), not the loose name match
    /// `pnputil`'s rows are filtered with. The CIM sources do not filter by
    /// vendor, so the rows also hold devices like "AMD Bluetooth Capture Audio
    /// Device" and "Intel(R) UHD Graphics". A row counts only with an AMD PCI
    /// device id (`PCI\VEN_1002`) or a marketing name `rocm examine` recognizes.
    pub(crate) fn amd_display_count(&self) -> usize {
        self.displays
            .iter()
            .filter(|display| {
                display
                    .pnp_device_id
                    .as_deref()
                    .is_some_and(|id| id.to_ascii_uppercase().starts_with("PCI\\VEN_1002"))
                    || gfx_target_from_amd_marketing_name(&display.name).is_some()
            })
            .count()
    }

    pub(super) fn amd_display_driver_detail(&self) -> Option<String> {
        let display = self.preferred_amd_display()?;
        let name = display.name.trim();
        if name.is_empty() {
            return None;
        }
        // The Microsoft fallback driver is not an AMD driver, so the legacy
        // `driver_status` and `driver_detail` fields must not report it as one
        // either (see `amd_display_driver_info`).
        if crate::windows_driver::is_microsoft_fallback_driver(
            name,
            display.driver_version.as_deref().unwrap_or(""),
        ) {
            return None;
        }
        let detail = format!(
            "{name} driver {}",
            display.driver_version.as_deref().unwrap_or("")
        );
        Some(detail.trim().to_owned())
    }

    /// The preferred AMD adapter's driver version and date, when a version was
    /// read. `None` when there is no adapter or its version is unknown.
    ///
    /// The one place all three commands (`rocm examine`, `rocm install driver`
    /// and `rocm diagnose`) read the driver from. The Microsoft fallback driver
    /// is not an AMD driver, so it gives `None` (see
    /// [`crate::windows_driver::is_microsoft_fallback_driver`]).
    pub(super) fn amd_display_driver_info(
        &self,
    ) -> Option<crate::windows_driver::WindowsDriverInfo> {
        let display = self.preferred_amd_display()?;
        let version = display.driver_version.as_deref()?;
        if crate::windows_driver::is_microsoft_fallback_driver(&display.name, version) {
            return None;
        }
        crate::windows_driver::WindowsDriverInfo::from_probe(
            version,
            display.driver_date.as_deref().unwrap_or(""),
        )
    }

    /// The preferred AMD adapter's driver version, trimmed, or `None` when it has
    /// none or it is the Microsoft fallback driver, which is not an AMD driver.
    /// The host-driver probes read it from here so they apply the same
    /// exclusion as [`Self::amd_display_driver_info`].
    pub(super) fn amd_display_driver_version(&self) -> Option<String> {
        let display = self.preferred_amd_display()?;
        let version = display.driver_version.as_deref()?.trim();
        (!version.is_empty()
            && !crate::windows_driver::is_microsoft_fallback_driver(&display.name, version))
        .then(|| version.to_owned())
    }

    /// Whether the preferred AMD adapter still lacks a version or a date, so a
    /// second query is worth making.
    #[cfg(any(windows, test))]
    fn preferred_amd_display_misses_driver_facts(&self) -> bool {
        self.preferred_amd_display()
            .is_some_and(|d| d.driver_version.is_none() || d.driver_date.is_none())
    }

    pub(super) fn amd_display_name(&self) -> Option<String> {
        self.preferred_amd_display()
            .map(|display| display.name.trim())
            .filter(|name| !name.is_empty())
            .map(str::to_owned)
    }

    /// The adapter the host's GPU name, driver and gfx target are all read
    /// from, ranked by [`windows_display_candidate`]; the first named adapter
    /// when none is recognized.
    pub(super) fn preferred_amd_display(&self) -> Option<&WindowsDisplayAdapter> {
        self.displays
            .iter()
            .filter_map(|display| display_candidate(display).map(|(rank, _)| (rank, display)))
            // The first of equal minima, so the inventory's own order (pnputil's,
            // or WMI's when pnputil listed no adapter) breaks ties.
            .min_by_key(|(rank, _)| *rank)
            .map(|(_, display)| display)
            .or_else(|| {
                self.displays
                    .iter()
                    .find(|display| !display.name.trim().is_empty())
            })
    }

    /// The preferred adapter's gfx target: taken from the same choice the name
    /// and driver come from, rather than ranked a second time.
    fn display_gfx_target(&self) -> Option<String> {
        self.preferred_amd_display()
            .and_then(display_candidate)
            .map(|(_, target)| target.to_owned())
    }

    /// The adapters as `name\tPNP id` lines, the text the WSL guest's
    /// `parse_windows_display_gfx_target` and `parse_windows_display_name` read.
    pub(super) fn display_gfx_probe_text(&self) -> String {
        self.displays
            .iter()
            .map(|display| {
                format!(
                    "{}\t{}",
                    display.name,
                    display.pnp_device_id.as_deref().unwrap_or("")
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

#[cfg(windows)]
pub(super) fn detect_windows_amd_display_driver() -> Option<String> {
    if !runtime_is_windows() {
        return None;
    }
    let script = "$gpu = Get-CimInstance Win32_VideoController | Where-Object { $_.AdapterCompatibility -match 'AMD|Advanced Micro Devices' -or $_.Name -match 'AMD|Radeon|Instinct' } | Select-Object -First 1 -Property Name,DriverVersion; if ($gpu) { \"$($gpu.Name) driver $($gpu.DriverVersion)\" }";
    capture_optional_command("powershell", &["-NoProfile", "-Command", script])
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

#[cfg(not(windows))]
pub(super) const fn detect_windows_amd_display_driver() -> Option<String> {
    None
}

/// Which optional queries one inventory run may start.
///
/// The display list always comes from the cheapest source that has it. These
/// choose what is added on top, so a caller that never shows the driver version
/// or date does not start a process for it.
#[cfg(any(windows, test))]
#[derive(Debug, Clone, Copy)]
pub(super) struct InventoryScope {
    /// Fill a missing CPU model or RAM size from a system query.
    system: bool,
    /// Ask the video controller for the preferred adapter's driver version and
    /// date when the first source lacks them.
    driver_facts: bool,
}

#[cfg(any(windows, test))]
impl InventoryScope {
    /// Startup and engine-selection paths (`detect_host_gpu_summary_fast`, chat
    /// host facts): no driver facts. `pnputil`, the first
    /// source, never reports them, so asking for them would start a PowerShell
    /// process on every AMD host each time.
    const FAST: Self = Self {
        system: true,
        driver_facts: false,
    };
    /// `rocm examine` and `rocm install driver`, which print the driver.
    pub(super) const SUMMARY: Self = Self {
        system: true,
        driver_facts: true,
    };
    /// `rocm serve --gpu <index>`, which only counts the AMD adapters.
    const DISPLAYS_ONLY: Self = Self {
        system: false,
        driver_facts: false,
    };
    /// `rocm diagnose`, which needs the driver but not the CPU or RAM.
    pub(super) const DRIVER_ONLY: Self = Self {
        system: false,
        driver_facts: true,
    };
}

/// The queries an inventory is built from, so a test can count which ones run.
#[cfg(any(windows, test))]
pub(super) trait WindowsInventorySources {
    fn pnputil(&mut self) -> Option<WindowsExamineInventory>;
    fn video_controller(&mut self) -> Option<WindowsExamineInventory>;
    fn pnp_entity(&mut self) -> Option<WindowsExamineInventory>;
    fn system(&mut self) -> Option<WindowsExamineInventory>;
}

/// `inner`'s sources, except that the video controller is asked through `read`:
/// the first query of an inspection runs, every later one takes its answer.
#[cfg(any(windows, test))]
pub(super) struct SharedVideoSources<'a, S> {
    pub(super) inner: S,
    pub(super) read: &'a WindowsVideoRead,
}

#[cfg(any(windows, test))]
impl<S: WindowsInventorySources> WindowsInventorySources for SharedVideoSources<'_, S> {
    fn pnputil(&mut self) -> Option<WindowsExamineInventory> {
        self.inner.pnputil()
    }
    fn video_controller(&mut self) -> Option<WindowsExamineInventory> {
        let inner = &mut self.inner;
        self.read.answer(|| inner.video_controller())
    }
    fn pnp_entity(&mut self) -> Option<WindowsExamineInventory> {
        self.inner.pnp_entity()
    }
    fn system(&mut self) -> Option<WindowsExamineInventory> {
        self.inner.system()
    }
}

/// Sources lent by `&mut`, so a caller that keeps them (a test that counts which
/// queries ran) can still pass them on by value.
#[cfg(any(windows, test))]
impl<T: WindowsInventorySources + ?Sized> WindowsInventorySources for &mut T {
    fn pnputil(&mut self) -> Option<WindowsExamineInventory> {
        (**self).pnputil()
    }
    fn video_controller(&mut self) -> Option<WindowsExamineInventory> {
        (**self).video_controller()
    }
    fn pnp_entity(&mut self) -> Option<WindowsExamineInventory> {
        (**self).pnp_entity()
    }
    fn system(&mut self) -> Option<WindowsExamineInventory> {
        (**self).system()
    }
}

#[cfg(windows)]
struct LiveWindowsInventorySources;

#[cfg(windows)]
impl WindowsInventorySources for LiveWindowsInventorySources {
    fn pnputil(&mut self) -> Option<WindowsExamineInventory> {
        detect_windows_examine_inventory_from_pnputil()
    }
    fn video_controller(&mut self) -> Option<WindowsExamineInventory> {
        detect_windows_examine_inventory_from_video_controller()
    }
    fn pnp_entity(&mut self) -> Option<WindowsExamineInventory> {
        detect_windows_examine_inventory_from_pnp_entity()
    }
    fn system(&mut self) -> Option<WindowsExamineInventory> {
        detect_windows_system_inventory_from_cim()
    }
}

#[cfg(any(windows, test))]
pub(super) fn assemble_windows_inventory(
    sources: &mut impl WindowsInventorySources,
    scope: InventoryScope,
) -> Option<WindowsExamineInventory> {
    let mut inventory = WindowsExamineInventory::default();
    if let Some(pnp_util) = sources.pnputil() {
        inventory.merge_missing_from(pnp_util);
    }
    let mut video_asked = false;
    if inventory.displays.is_empty() {
        video_asked = true;
        if let Some(video) = sources.video_controller() {
            inventory.merge_missing_from(video);
        }
    }
    if inventory.displays.is_empty()
        && let Some(pnp) = sources.pnp_entity()
    {
        inventory.merge_missing_from(pnp);
    }
    // `pnputil` lists the adapter but not its driver version or date. Only a
    // caller that shows them asks the video controller for the two facts, and
    // only when something is still missing and that query has not just run.
    if scope.driver_facts
        && !video_asked
        && inventory.preferred_amd_display_misses_driver_facts()
        && let Some(video) = sources.video_controller()
    {
        inventory.merge_missing_from(video);
    }
    if scope.system
        && (inventory.cpu_model.is_none() || inventory.system_ram_gib.is_none())
        && let Some(system) = sources.system()
    {
        inventory.merge_missing_from(system);
    }

    (!inventory.is_empty()).then_some(inventory)
}

/// The inventory for startup and engine selection. Starts no query for the
/// driver version or date; see [`InventoryScope::FAST`].
#[cfg(windows)]
pub(super) fn detect_windows_examine_inventory() -> Option<WindowsExamineInventory> {
    if !runtime_is_windows() {
        return None;
    }
    assemble_windows_inventory(&mut LiveWindowsInventorySources, InventoryScope::FAST)
}

/// The inventory for `rocm examine` and `rocm install driver`, with the
/// driver version and date filled in where the first source lacks them. The
/// video controller is asked through `video`, so a caller that holds the read of
/// an examination of this host does not run that query a second time.
#[cfg(windows)]
pub(super) fn detect_windows_examine_inventory_with_driver_facts(
    video: &WindowsVideoRead,
) -> Option<WindowsExamineInventory> {
    if !runtime_is_windows() {
        return None;
    }
    summary_inventory_with(LiveWindowsInventorySources, video)
}

/// The summary's inventory over `sources`, with the video controller asked
/// through `video`. The one place the summary's sources are given the shared
/// read, so a test that passes its own sources runs the code the live call does.
#[cfg(any(windows, test))]
pub(super) fn summary_inventory_with(
    sources: impl WindowsInventorySources,
    video: &WindowsVideoRead,
) -> Option<WindowsExamineInventory> {
    assemble_windows_inventory(
        &mut SharedVideoSources {
            inner: sources,
            read: video,
        },
        InventoryScope::SUMMARY,
    )
}

/// How many AMD display adapters the Windows inventory lists, for
/// `rocm serve --gpu <index>`. Asks only `pnputil` and, when it lists none, the
/// CIM queries: no CPU, RAM or driver fact the index check never reads. `None`
/// when no source answered or none listed an AMD adapter, since that does not
/// prove the host has no GPU.
#[cfg(windows)]
pub(super) fn detect_windows_amd_display_count() -> Option<usize> {
    if !runtime_is_windows() {
        return None;
    }
    let inventory = assemble_windows_inventory(
        &mut LiveWindowsInventorySources,
        InventoryScope::DISPLAYS_ONLY,
    )?;
    Some(inventory.amd_display_count()).filter(|&count| count > 0)
}

/// The inventory for a caller that needs the display driver but not the CPU
/// or RAM.
#[cfg(windows)]
fn detect_windows_driver_inventory() -> Option<WindowsExamineInventory> {
    if !runtime_is_windows() {
        return None;
    }
    assemble_windows_inventory(
        &mut LiveWindowsInventorySources,
        InventoryScope::DRIVER_ONLY,
    )
}

#[cfg(not(windows))]
const fn detect_windows_driver_inventory() -> Option<WindowsExamineInventory> {
    None
}

/// The AMD display driver as `rocm examine` reports it, for `rocm diagnose`.
///
/// Uses the inventory pipeline and adapter selection of `ExamineSummary::gather`.
/// Separate calls can observe different inventory results or probe failures.
pub(crate) fn detect_windows_amd_driver_info() -> Option<crate::windows_driver::WindowsDriverInfo> {
    detect_windows_driver_inventory()?.amd_display_driver_info()
}

#[cfg(not(windows))]
pub(super) const fn detect_windows_examine_inventory_with_driver_facts(
    _video: &WindowsVideoRead,
) -> Option<WindowsExamineInventory> {
    None
}

#[cfg(windows)]
fn detect_windows_examine_inventory_from_pnputil() -> Option<WindowsExamineInventory> {
    if !runtime_is_windows() {
        return None;
    }
    capture_optional_command_with_timeout(
        "pnputil",
        &["/enum-devices", "/class", "Display"],
        WINDOWS_INVENTORY_QUERY_TIMEOUT,
    )
    .map(|output| parse_windows_pnputil_display_inventory(&output))
}

#[cfg(windows)]
fn detect_windows_examine_inventory_from_video_controller() -> Option<WindowsExamineInventory> {
    if !runtime_is_windows() {
        return None;
    }
    capture_optional_command_with_timeout(
        "powershell",
        &[
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            WINDOWS_VIDEO_CONTROLLER_INVENTORY_SCRIPT,
        ],
        WINDOWS_INVENTORY_QUERY_TIMEOUT,
    )
    .map(|output| parse_windows_video_controller_inventory(&output))
}

/// Off Windows there is no video controller to ask.
#[cfg(not(windows))]
const fn detect_windows_examine_inventory_from_video_controller() -> Option<WindowsExamineInventory>
{
    None
}

#[cfg(windows)]
fn detect_windows_system_inventory_from_cim() -> Option<WindowsExamineInventory> {
    if !runtime_is_windows() {
        return None;
    }
    windows_system_inventory_with(run_windows_system_query)
}

/// Run the system query's `script` under PowerShell for at most `timeout`, and
/// answer with its stdout, or `None` when it could not run, failed or timed out.
#[cfg(windows)]
pub(crate) fn run_windows_system_query(script: &str, timeout: Duration) -> Option<String> {
    capture_optional_command_with_timeout(
        "powershell",
        &[
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            script,
        ],
        timeout,
    )
}

/// Off Windows there is no PowerShell to run the system query.
#[cfg(not(windows))]
pub(crate) const fn run_windows_system_query(_script: &str, _timeout: Duration) -> Option<String> {
    None
}

/// The system inventory (CPU model and installed RAM) from one query, with the
/// query injected so a test on any host can drive it. `query` is handed the
/// script and the time [`WINDOWS_SYSTEM_INVENTORY_TIMEOUT`] allows it, and
/// answers with what the script printed, or `None` when it could not run,
/// failed or timed out.
pub(super) fn windows_system_inventory_with(
    query: impl FnOnce(&str, Duration) -> Option<String>,
) -> Option<WindowsExamineInventory> {
    query(
        WINDOWS_SYSTEM_INVENTORY_SCRIPT,
        WINDOWS_SYSTEM_INVENTORY_TIMEOUT,
    )
    .map(|output| parse_windows_examine_inventory(&output))
}

#[cfg(windows)]
fn detect_windows_examine_inventory_from_pnp_entity() -> Option<WindowsExamineInventory> {
    if !runtime_is_windows() {
        return None;
    }
    capture_optional_command_with_timeout(
        "powershell",
        &[
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            WINDOWS_PNP_ENTITY_INVENTORY_SCRIPT,
        ],
        WINDOWS_INVENTORY_QUERY_TIMEOUT,
    )
    .map(|output| parse_windows_examine_inventory(&output))
}

#[cfg(not(windows))]
pub(super) const fn detect_windows_examine_inventory() -> Option<WindowsExamineInventory> {
    None
}

#[cfg(any(windows, test))]
fn clean_windows_display_name(value: &str) -> String {
    let value = value.trim();
    let value = value.rsplit_once(';').map_or(value, |(_, name)| name);
    value.trim().to_owned()
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn parse_windows_examine_inventory(text: &str) -> WindowsExamineInventory {
    parse_windows_inventory_rows(text).0
}

/// The video controller's answer: what [`parse_windows_examine_inventory`]
/// reads, and in addition every adapter it listed, of any vendor, as the
/// controller named it. An answer that lists nothing still marks the source as
/// having answered.
#[cfg(any(windows, test))]
pub(super) fn parse_windows_video_controller_inventory(text: &str) -> WindowsExamineInventory {
    let (mut inventory, adapters) = parse_windows_inventory_rows(text);
    inventory.video_controller = Some(adapters);
    inventory
}

/// The inventory in `text`, whose `displays` hold every `GPU` line not tagged as
/// another vendor (an untagged line is AMD, see `AdapterVendor::from_tag`), and
/// every `GPU` line it carried with its vendor, in the order printed.
fn parse_windows_inventory_rows(
    text: &str,
) -> (WindowsExamineInventory, Vec<VideoControllerAdapter>) {
    let mut inventory = WindowsExamineInventory::default();
    let mut adapters = Vec::new();

    for line in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let mut fields = line.split('\t');
        match fields.next() {
            Some("CPU") => {
                let cpu_model = fields.collect::<Vec<_>>().join("\t");
                let cpu_model = normalize_cpu_model(&cpu_model);
                if !cpu_model.is_empty() {
                    inventory.cpu_model = Some(cpu_model);
                }
            }
            Some("RAM") => {
                let bytes = fields.next().unwrap_or("").trim();
                inventory.system_ram_gib = bytes_text_to_gib(bytes);
            }
            Some("GPU") => {
                let name = fields.next().unwrap_or("").trim().to_owned();
                let driver_version = fields
                    .next()
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
                    .map(str::to_owned);
                let pnp_device_id = fields
                    .next()
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
                    .map(str::to_owned);
                // Optional fifth field. A value that is not a date is dropped,
                // so an unreadable date is never mistaken for an old one.
                let driver_date = fields
                    .next()
                    .and_then(crate::windows_driver::CalendarDate::parse)
                    .map(|date| date.to_string());
                let Some(vendor) = AdapterVendor::from_tag(fields.next()) else {
                    continue;
                };
                if !name.is_empty() || driver_version.is_some() || pnp_device_id.is_some() {
                    adapters.push(VideoControllerAdapter {
                        name: name.clone(),
                        pnp_device_id: pnp_device_id.clone().unwrap_or_default(),
                        vendor,
                    });
                    if vendor == AdapterVendor::Amd {
                        inventory.displays.push(WindowsDisplayAdapter {
                            name,
                            driver_version,
                            driver_date,
                            pnp_device_id,
                        });
                    }
                }
            }
            _ => {}
        }
    }

    (inventory, adapters)
}

#[cfg(any(windows, test))]
pub(super) fn parse_windows_pnputil_display_inventory(text: &str) -> WindowsExamineInventory {
    let mut inventory = WindowsExamineInventory::default();
    let mut name: Option<String> = None;
    let mut instance_id: Option<String> = None;
    let mut driver_version: Option<String> = None;

    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            push_windows_pnputil_display(
                &mut inventory,
                &mut name,
                &mut instance_id,
                &mut driver_version,
            );
            continue;
        }
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let key = key.trim().to_ascii_lowercase();
        let value = value.trim();
        if value.is_empty() {
            continue;
        }
        match key.as_str() {
            "instance id" | "device instance id" => {
                instance_id = Some(value.to_owned());
            }
            "device description" | "friendly name" | "name" => {
                name = Some(clean_windows_display_name(value));
            }
            "driver version" => {
                driver_version = Some(value.to_owned());
            }
            _ => {}
        }
    }
    push_windows_pnputil_display(
        &mut inventory,
        &mut name,
        &mut instance_id,
        &mut driver_version,
    );

    inventory
}

/// Whether a Windows display adapter is AMD: an AMD PCI vendor id, or "AMD",
/// "Radeon" or "Instinct" as a word of its name.
#[cfg(any(windows, test))]
fn is_amd_windows_display(name: &str, pnp_device_id: Option<&str>) -> bool {
    let has_amd_id =
        pnp_device_id.is_some_and(|value| value.to_ascii_uppercase().contains("VEN_1002"));
    let has_amd_name = name
        .to_ascii_lowercase()
        .split_whitespace()
        .any(|token| matches!(token, "amd" | "radeon" | "instinct"));
    has_amd_id || has_amd_name
}

#[cfg(any(windows, test))]
fn push_windows_pnputil_display(
    inventory: &mut WindowsExamineInventory,
    name: &mut Option<String>,
    instance_id: &mut Option<String>,
    driver_version: &mut Option<String>,
) {
    let pnp = instance_id.take();
    let display_name = name.take().unwrap_or_default();
    let driver = driver_version.take();
    if !is_amd_windows_display(&display_name, pnp.as_deref()) {
        return;
    }
    inventory.displays.push(WindowsDisplayAdapter {
        name: display_name,
        driver_version: driver,
        driver_date: None,
        pnp_device_id: pnp,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx_target::parse_windows_display_gfx_target;
    use crate::host_gpu::tests::{CountingSources, DGPU_CURRENT, PNPUTIL_ONLY, pnputil_host};

    #[test]
    fn windows_display_name_cleaner_removes_inf_resource_prefix() {
        assert_eq!(
            clean_windows_display_name("@oem40.inf,%amd7550.23%;AMD Radeon RX 9070 XT"),
            "AMD Radeon RX 9070 XT"
        );
        assert_eq!(
            clean_windows_display_name("AMD Radeon RX 9070 XT"),
            "AMD Radeon RX 9070 XT"
        );
    }

    #[test]
    fn windows_examine_inventory_parser_feeds_cpu_driver_and_gfx_detection() {
        let inventory = parse_windows_examine_inventory(
            "CPU\t  AMD Ryzen 9 9950X  16-Core Processor  \nRAM\t68719476736\nGPU\tAMD Radeon RX 9070 XT\t32.0.13031.9001\tPCI\\VEN_1002&DEV_7550&SUBSYS_2435148C&REV_C0\n",
        );

        assert_eq!(
            inventory.cpu_model.as_deref(),
            Some("AMD Ryzen 9 9950X 16-Core Processor")
        );
        assert_eq!(inventory.system_ram_gib, Some(64.0));
        assert_eq!(
            inventory.amd_display_driver_detail().as_deref(),
            Some("AMD Radeon RX 9070 XT driver 32.0.13031.9001")
        );
        assert_eq!(inventory.display_gfx_target(), Some("gfx1201".to_owned()));
    }

    /// A Ryzen 9000 desktop with an RX 9070 XT: the Granite Ridge iGPU
    /// (`DEV_13C0`) is a recognized gfx1036 part, and it must not be what the
    /// host reports whichever order Windows lists the two adapters in. Were it
    /// picked, the install would resolve the gfx103X family for a gfx1201 card,
    /// and the GPU name and driver would be the iGPU's.
    #[test]
    fn windows_examine_inventory_prefers_the_discrete_card_over_a_granite_ridge_igpu() {
        // The two driver versions differ so the driver is seen to follow the
        // chosen adapter too.
        const IGPU: &str = "GPU\tAMD Radeon(TM) Graphics\t31.0.24033.1003\tPCI\\VEN_1002&DEV_13C0&SUBSYS_88771043&REV_C1\n";
        const DGPU: &str = "GPU\tAMD Radeon RX 9070 XT\t32.0.21045.16010\tPCI\\VEN_1002&DEV_7550&SUBSYS_2435148C&REV_C0\n";
        for text in [format!("{IGPU}{DGPU}"), format!("{DGPU}{IGPU}")] {
            let inventory = parse_windows_examine_inventory(&text);
            assert_eq!(
                inventory.display_gfx_target(),
                Some("gfx1201".to_owned()),
                "{text}"
            );
            assert_eq!(
                inventory.amd_display_name().as_deref(),
                Some("AMD Radeon RX 9070 XT"),
                "{text}"
            );
            assert_eq!(
                inventory.amd_display_driver_version().as_deref(),
                Some("32.0.21045.16010"),
                "{text}"
            );
        }

        // Alone, the iGPU is what the host has, and is reported as such.
        let inventory = parse_windows_examine_inventory(IGPU);
        assert_eq!(inventory.display_gfx_target(), Some("gfx1036".to_owned()));
        assert_eq!(
            inventory.amd_display_name().as_deref(),
            Some("AMD Radeon(TM) Graphics")
        );
    }

    /// Between two adapters of the same rank, the one Windows lists first is
    /// the host's, and its name, driver and target are read together.
    #[test]
    fn windows_examine_inventory_breaks_a_tie_by_listing_order() {
        const RX_9070_XT: &str =
            "GPU\tAMD Radeon RX 9070 XT\t32.0.21045.16010\tPCI\\VEN_1002&DEV_7550\n";
        const RX_6600: &str = "GPU\tAMD Radeon RX 6600\t32.0.23033.1002\tPCI\\VEN_1002&DEV_73E0\n";
        for (text, target, name, driver) in [
            (
                format!("{RX_9070_XT}{RX_6600}"),
                "gfx1201",
                "AMD Radeon RX 9070 XT",
                "32.0.21045.16010",
            ),
            (
                format!("{RX_6600}{RX_9070_XT}"),
                "gfx1032",
                "AMD Radeon RX 6600",
                "32.0.23033.1002",
            ),
        ] {
            let inventory = parse_windows_examine_inventory(&text);
            assert_eq!(
                inventory.display_gfx_target().as_deref(),
                Some(target),
                "{text}"
            );
            assert_eq!(
                inventory.amd_display_name().as_deref(),
                Some(name),
                "{text}"
            );
            assert_eq!(
                inventory.amd_display_driver_version().as_deref(),
                Some(driver),
                "{text}"
            );
        }
    }

    #[test]
    fn windows_pnputil_inventory_parser_detects_780m_device_id() {
        let inventory = parse_windows_pnputil_display_inventory(
            "\
Instance ID:                PCI\\VEN_1002&DEV_15BF&SUBSYS_15021025&REV_C1\\4&2F6D7E4A&0&0041
Device Description:        AMD Radeon 780M Graphics
Class Name:                Display
Class GUID:                {4d36e968-e325-11ce-bfc1-08002be10318}
Manufacturer Name:         Advanced Micro Devices, Inc.
Status:                    Started
Driver Name:               oem42.inf
",
        );

        assert_eq!(
            inventory.amd_display_name().as_deref(),
            Some("AMD Radeon 780M Graphics")
        );
        assert_eq!(inventory.display_gfx_target(), Some("gfx1103".to_owned()));
    }

    #[test]
    fn windows_pnputil_inventory_parser_ignores_non_amd_display() {
        let inventory = parse_windows_pnputil_display_inventory(
            "\
Instance ID:                PCI\\VEN_8086&DEV_9A49&SUBSYS_00000000
Device Description:        Intel UHD Graphics
Class Name:                Display
",
        );

        assert!(inventory.displays.is_empty());
    }

    #[test]
    fn windows_examine_inventory_prefers_real_gpu_over_noisy_amd_pnp_entries() {
        let inventory = parse_windows_examine_inventory(
            "GPU\tAMD Bluetooth Capture Audio Device\t\t{2101C4C0-2C15-4035-A0D0-EEC3C2277B11}\\CAPTURE&CP_111215637\nGPU\tAMD-OpenGL User Mode Driver\t\tSWD\\DRIVERENUM\\AMDOGL&5&BAA66E4&0\nGPU\tAMD Radeon 780M Graphics\t\tPCI\\VEN_1002&DEV_1900&SUBSYS_50EE17AA&REV_D0\\4&EB5E2B6&0&0041\n",
        );

        assert_eq!(
            inventory.amd_display_name().as_deref(),
            Some("AMD Radeon 780M Graphics")
        );
        assert_eq!(inventory.display_gfx_target(), Some("gfx1103".to_owned()));
    }

    /// The CIM driver date is a local-time `DateTime` for an instant that is
    /// midnight UTC, so formatting it unconverted gives the previous day west of
    /// UTC and would flag a driver dated exactly on the cutoff. This pins the
    /// script text only; the behaviour was checked by converting a real
    /// `DriverDate` into a UTC-8 zone in PowerShell (previous day without the
    /// conversion, the INF day with it).
    #[test]
    fn the_inventory_script_formats_the_driver_date_in_utc() {
        assert!(WINDOWS_VIDEO_CONTROLLER_INVENTORY_SCRIPT.contains(
            "$gpu.DriverDate.ToUniversalTime().ToString('yyyy-MM-dd', [System.Globalization.CultureInfo]::InvariantCulture)"
        ));
    }

    #[test]
    fn the_inventory_parser_reads_the_driver_date_and_drops_a_bad_one() {
        let inventory = parse_windows_examine_inventory(
            "GPU\tAMD Radeon(TM) Graphics\t30.0.13014.8\tPCI\\VEN_1002&DEV_1636\t2021-08-04\n",
        );
        let info = inventory.amd_display_driver_info().expect("info");
        assert_eq!(info.version, "30.0.13014.8");
        assert_eq!(
            info.date.map(|d| d.to_string()).as_deref(),
            Some("2021-08-04")
        );

        let bad = parse_windows_examine_inventory(
            "GPU\tAMD Radeon(TM) Graphics\t30.0.13014.8\tPCI\\VEN_1002&DEV_1636\tnot a date\n",
        );
        assert_eq!(bad.amd_display_driver_info().expect("info").date, None);

        let no_date = parse_windows_examine_inventory(
            "GPU\tAMD Radeon(TM) Graphics\t30.0.13014.8\tPCI\\VEN_1002&DEV_1636\n",
        );
        assert_eq!(no_date.amd_display_driver_info().expect("info").date, None);
    }

    #[test]
    fn an_adapter_missing_its_version_asks_for_a_second_query() {
        let from_pnputil = parse_windows_examine_inventory(
            "GPU\tAMD Radeon(TM) Graphics\t\tPCI\\VEN_1002&DEV_1636\n",
        );
        assert!(from_pnputil.preferred_amd_display_misses_driver_facts());
        let complete = parse_windows_examine_inventory(
            "GPU\tAMD Radeon(TM) Graphics\t30.0.13014.8\tPCI\\VEN_1002&DEV_1636\t2021-08-04\n",
        );
        assert!(!complete.preferred_amd_display_misses_driver_facts());
    }

    #[test]
    fn a_version_less_adapter_gives_no_driver_info_and_is_filled_from_the_video_controller() {
        // The pnputil shape: the adapter is listed with no driver version.
        let mut inventory = parse_windows_examine_inventory(
            "GPU\tAMD Radeon(TM) Graphics\t\tPCI\\VEN_1002&DEV_1636\n",
        );
        assert_eq!(inventory.amd_display_driver_info(), None);
        assert_eq!(
            inventory.amd_display_driver_detail().as_deref(),
            Some("AMD Radeon(TM) Graphics driver")
        );
        // The video controller answers with the same adapter id.
        inventory.merge_missing_from(parse_windows_examine_inventory(
            "GPU\tAMD Radeon(TM) Graphics\t30.0.13014.8\tPCI\\VEN_1002&DEV_1636\t2021-08-04\n",
        ));
        assert_eq!(
            inventory.amd_display_driver_detail().as_deref(),
            Some("AMD Radeon(TM) Graphics driver 30.0.13014.8")
        );
        let info = inventory.amd_display_driver_info().expect("filled");
        assert_eq!(
            info.date.map(|d| d.to_string()).as_deref(),
            Some("2021-08-04")
        );
        assert_eq!(
            inventory.displays.len(),
            1,
            "the adapter must not duplicate"
        );
    }

    #[test]
    fn the_startup_paths_do_not_start_the_driver_fact_query() {
        let mut sources = pnputil_host();
        let inventory =
            assemble_windows_inventory(&mut sources, InventoryScope::FAST).expect("an inventory");
        assert!(
            !sources.calls.contains(&"video"),
            "the fast paths run on every `rocm serve`, chat start and engine pick, and must not start a PowerShell query for a date they never print: {:?}",
            sources.calls
        );
        // The behaviour that follows: no version, so nothing to flag or print.
        assert_eq!(inventory.amd_display_driver_info(), None);
    }

    #[test]
    fn the_summary_path_starts_the_driver_fact_query_once() {
        let mut sources = pnputil_host();
        let inventory = assemble_windows_inventory(&mut sources, InventoryScope::SUMMARY)
            .expect("an inventory");
        assert_eq!(
            sources.calls.iter().filter(|c| **c == "video").count(),
            1,
            "{:?}",
            sources.calls
        );
        let info = inventory.amd_display_driver_info().expect("filled");
        assert_eq!(info.version, "32.0.23033.1002");
    }

    #[test]
    fn the_gpu_index_check_counts_amd_adapters_from_the_cheapest_source() {
        // ROCMAI-824: `rocm serve --gpu <index>` on Windows. `pnputil` lists the
        // adapter, so no PowerShell query starts for a CPU, RAM or driver fact
        // the index check never reads.
        let mut sources = pnputil_host();
        let inventory = assemble_windows_inventory(&mut sources, InventoryScope::DISPLAYS_ONLY)
            .expect("an inventory");
        assert_eq!(sources.calls, vec!["pnputil"]);
        assert_eq!(inventory.amd_display_count(), 1);
    }

    #[test]
    fn the_gpu_index_check_does_not_count_an_amd_named_non_gpu_device() {
        // The CIM rows are not vendor-filtered: this is the noisy fixture
        // `windows_examine_inventory_prefers_real_gpu_over_noisy_amd_pnp_entries`
        // reads, where an "AMD" audio device and driver entry sit beside the
        // one real GPU. Only the GPU may count, or `--gpu 1` would pass.
        let inventory = parse_windows_examine_inventory(
            "GPU\tAMD Bluetooth Capture Audio Device\t\t{2101C4C0-2C15-4035-A0D0-EEC3C2277B11}\\CAPTURE&CP_111215637\nGPU\tAMD-OpenGL User Mode Driver\t\tSWD\\DRIVERENUM\\AMDOGL&5&BAA66E4&0\nGPU\tAMD Radeon 780M Graphics\t\tPCI\\VEN_1002&DEV_1900&SUBSYS_50EE17AA&REV_D0\\4&EB5E2B6&0&0041\n",
        );
        assert_eq!(inventory.displays.len(), 3);
        assert_eq!(inventory.amd_display_count(), 1);
    }

    #[test]
    fn the_gpu_index_check_does_not_count_another_vendors_adapter() {
        // The Plug and Play fallback matches any display device named
        // "...Graphics", so an Intel iGPU can reach the inventory beside the
        // AMD one. Counting it would let `--gpu 1` through on a one-AMD-GPU host.
        let mut sources = CountingSources {
            pnp_entity: Some(
                "GPU\tAMD Radeon(TM) 8060S Graphics\t\tPCI\\VEN_1002&DEV_1586\n\
                 GPU\tIntel(R) UHD Graphics\t\tPCI\\VEN_8086&DEV_9A49\n",
            ),
            ..CountingSources::default()
        };
        let inventory = assemble_windows_inventory(&mut sources, InventoryScope::DISPLAYS_ONLY)
            .expect("an inventory");
        assert_eq!(inventory.displays.len(), 2);
        assert_eq!(inventory.amd_display_count(), 1);
    }

    #[test]
    fn the_diagnose_path_gets_the_driver_without_the_cpu_and_ram_query() {
        let mut sources = pnputil_host();
        let inventory = assemble_windows_inventory(&mut sources, InventoryScope::DRIVER_ONLY)
            .expect("an inventory");
        assert!(!sources.calls.contains(&"system"), "{:?}", sources.calls);
        assert!(inventory.amd_display_driver_info().is_some());
    }

    /// A gfx90c iGPU recognised by its *name* must not hide a discrete card
    /// either.
    ///
    /// The name table now answers gfx90c for the Vega iGPUs' codenames, which
    /// is what `examine` needs; on the install side that answer has to rank
    /// where the PCI-id answer for the same iGPU already does, below every
    /// other recognised adapter, or the first adapter's name would decide the
    /// install family for the whole host.
    #[test]
    fn windows_display_parser_does_not_let_a_named_vega_igpu_hide_a_discrete_card() {
        let text = "AMD Radeon(TM) Graphics (Renoir)\t\n\
                    AMD Radeon RX 6800M\tPCI\\VEN_1002&DEV_9999";
        assert_eq!(
            parse_windows_display_gfx_target(text),
            Some("gfx1031".to_owned())
        );
        let text = "AMD Radeon(TM) Graphics (Renoir)\t";
        assert_eq!(
            parse_windows_display_gfx_target(text),
            Some("gfx90c".to_owned()),
            "alone, the iGPU is still reported as gfx90c"
        );

        let inventory = WindowsExamineInventory {
            displays: vec![
                WindowsDisplayAdapter {
                    name: "AMD Radeon(TM) Graphics (Renoir)".to_owned(),
                    driver_version: None,
                    driver_date: None,
                    pnp_device_id: None,
                },
                WindowsDisplayAdapter {
                    name: "AMD Radeon RX 6800M".to_owned(),
                    driver_version: None,
                    driver_date: None,
                    pnp_device_id: None,
                },
            ],
            ..WindowsExamineInventory::default()
        };
        assert_eq!(
            inventory.amd_display_name().as_deref(),
            Some("AMD Radeon RX 6800M")
        );
    }

    /// The other half of the same ranking: a gfx90c iGPU recognised by its
    /// *name* still outranks an adapter nothing recognises, on both sides.
    ///
    /// `parse_windows_display_gfx_target` reports gfx90c for this host, so the
    /// adapter `preferred_amd_display` names must be the iGPU the target came
    /// from, not whichever unrecognised adapter happens to be listed first.
    ///
    /// This guards the ranking's last recognised tier: what fails it is a
    /// name-recognised gfx90c going unranked, which would leave it with the
    /// adapters nothing recognises. That gfx90c ranks below every supported
    /// adapter is covered by `windows_display_parser_does_not_let_a_named_vega_igpu_hide_a_discrete_card`
    /// and `an_adapter_identified_by_its_device_id_is_not_ranked_by_its_name`.
    #[test]
    fn a_named_vega_igpu_outranks_an_unrecognised_adapter_in_both_install_probes() {
        let unrecognised = "AMD Radeon Pro Unlisted";
        let igpu = "AMD Radeon(TM) Graphics (Renoir)";
        assert_eq!(gfx_target_from_amd_marketing_name(unrecognised), None);
        assert_eq!(
            parse_windows_display_gfx_target(&format!("{unrecognised}\t\n{igpu}\t")),
            Some("gfx90c".to_owned())
        );

        let inventory = WindowsExamineInventory {
            displays: [unrecognised, igpu]
                .into_iter()
                .map(|name| WindowsDisplayAdapter {
                    name: name.to_owned(),
                    driver_version: None,
                    driver_date: None,
                    pnp_device_id: None,
                })
                .collect(),
            ..WindowsExamineInventory::default()
        };
        assert_eq!(inventory.amd_display_name().as_deref(), Some(igpu));
    }

    /// An adapter whose device id resolves is judged by that id alone, on both
    /// install probes.
    ///
    /// `parse_windows_display_gfx_target` never reads the name of a row whose
    /// PCI id resolved, so a gfx90c iGPU (by id) whose name string matches a
    /// supported part ranks as gfx90c, below a discrete card recognised only by
    /// its name. `preferred_amd_display` must name the adapter whose target is
    /// reported, not the iGPU on the strength of its name.
    #[test]
    fn an_adapter_identified_by_its_device_id_is_not_ranked_by_its_name() {
        let igpu = ("AMD Radeon RX 6800M", "PCI\\VEN_1002&DEV_1636");
        let discrete = ("AMD Radeon RX 7900 XTX", "");
        assert_eq!(gfx_target_from_amd_marketing_name(igpu.0), Some("gfx1031"));
        assert_eq!(
            parse_windows_display_gfx_target(&format!(
                "{}\t{}\n{}\t{}",
                igpu.0, igpu.1, discrete.0, discrete.1
            )),
            Some("gfx1100".to_owned())
        );

        let inventory = WindowsExamineInventory {
            displays: [igpu, discrete]
                .into_iter()
                .map(|(name, pnp)| WindowsDisplayAdapter {
                    name: name.to_owned(),
                    driver_version: None,
                    driver_date: None,
                    pnp_device_id: (!pnp.is_empty()).then(|| pnp.to_owned()),
                })
                .collect(),
            ..WindowsExamineInventory::default()
        };
        assert_eq!(inventory.amd_display_name().as_deref(), Some(discrete.0));
    }

    #[test]
    fn a_complete_first_source_needs_no_second_query_and_none_repeats_one() {
        let mut complete = CountingSources {
            pnputil: Some(DGPU_CURRENT),
            ..CountingSources::default()
        };
        assemble_windows_inventory(&mut complete, InventoryScope::SUMMARY);
        assert!(!complete.calls.contains(&"video"), "{:?}", complete.calls);

        // No adapter from `pnputil`: the video controller is the first source,
        // and a second ask for the same facts would repeat it.
        let mut empty_first = CountingSources {
            video: Some(PNPUTIL_ONLY),
            ..CountingSources::default()
        };
        assemble_windows_inventory(&mut empty_first, InventoryScope::SUMMARY);
        assert_eq!(
            empty_first.calls.iter().filter(|c| **c == "video").count(),
            1,
            "{:?}",
            empty_first.calls
        );
    }

    /// A version without a date is the shape the date-only branch exists for:
    /// `|| d.driver_date.is_none()` in the predicate.
    #[test]
    fn an_adapter_with_a_version_and_no_date_still_asks_for_the_date() {
        let version_only = parse_windows_examine_inventory(
            "GPU\tAMD Radeon RX 6600\t32.0.23033.1002\tPCI\\VEN_1002&DEV_73E0\n",
        );
        assert!(version_only.preferred_amd_display_misses_driver_facts());

        let mut sources = CountingSources {
            pnputil: Some("GPU\tAMD Radeon RX 6600\t32.0.23033.1002\tPCI\\VEN_1002&DEV_73E0\n"),
            video: Some(DGPU_CURRENT),
            ..CountingSources::default()
        };
        let inventory = assemble_windows_inventory(&mut sources, InventoryScope::SUMMARY)
            .expect("an inventory");
        assert!(sources.calls.contains(&"video"), "{:?}", sources.calls);
        let info = inventory.amd_display_driver_info().expect("info");
        assert_eq!(
            info.date.map(|d| d.to_string()).as_deref(),
            Some("2026-05-02")
        );
    }

    #[test]
    fn the_windows_display_count_counts_amd_adapters_only() {
        let inventory = WindowsExamineInventory {
            cpu_model: None,
            system_ram_gib: None,
            displays: vec![
                WindowsDisplayAdapter {
                    name: "Intel(R) UHD Graphics".to_owned(),
                    driver_version: None,
                    driver_date: None,
                    pnp_device_id: Some("PCI\\VEN_8086&DEV_9A49".to_owned()),
                },
                WindowsDisplayAdapter {
                    name: "AMD Radeon(TM) Graphics".to_owned(),
                    driver_version: None,
                    driver_date: None,
                    pnp_device_id: Some("PCI\\VEN_1002&DEV_15BF".to_owned()),
                },
            ],
            video_controller: None,
        };
        assert_eq!(inventory.amd_display_count(), 1);
        assert_eq!(
            inventory.amd_display_name(),
            Some("AMD Radeon(TM) Graphics".to_owned())
        );
    }

    const RX_9070_XT_ROW: &str = "GPU\tAMD Radeon RX 9070 XT\t32.0.21013.1000\tPCI\\VEN_1002&DEV_7550&SUBSYS_24161002&REV_C0\\6&3a1b7c2&0&00000019\t2026-05-02\tAMD\n";
    const RTX_3090_ROW: &str = "GPU\tNVIDIA GeForce RTX 3090\t32.0.15.6094\tPCI\\VEN_10DE&DEV_2204&SUBSYS_38811462&REV_A1\\4&2283f625&0&0019\t2024-11-12\tNVIDIA\n";

    /// The script is the one place the vendor is decided now, and it cannot run
    /// on this host, so the parts of it every reader depends on are held here,
    /// in the order they have to appear: the three AMD tests it has always
    /// applied, then the assignment of `AMD` they guard, then the two NVIDIA
    /// tests and their assignment, then the `continue` that prints no line for
    /// any other vendor, then the vendor as the last printed field. The order is
    /// the point: with the two assignments swapped every fragment is still
    /// there, and every AMD card would read as NVIDIA. What the script does when
    /// PowerShell runs it is proven by the scenario
    /// `examine-windows-listed-gpu-matches-the-reported-target` on the Windows
    /// GPU lane.
    #[test]
    fn the_video_controller_script_names_the_vendor_of_every_adapter_it_prints() {
        let script = WINDOWS_VIDEO_CONTROLLER_INVENTORY_SCRIPT;
        let mut from = 0;
        for part in [
            "$gpu.PNPDeviceID -match 'VEN_1002'",
            "$gpu.AdapterCompatibility -match 'AMD|Advanced Micro Devices'",
            "$gpu.Name -match 'AMD|Radeon|Instinct'",
            "$vendor = 'AMD'",
            "$gpu.PNPDeviceID -match 'VEN_10DE'",
            "$gpu.Name -match 'NVIDIA'",
            "$vendor = 'NVIDIA'",
            "else { continue }",
            "`t$date`t$vendor\"",
        ] {
            let at = script[from..]
                .find(part)
                .unwrap_or_else(|| panic!("{part:?} is missing, or out of order, in {script}"));
            from += at + part.len();
        }
    }

    /// NVIDIA survives in the video controller's own list and never enters
    /// `displays`, so no AMD reader has to filter it out: the fallback of
    /// `preferred_amd_display` takes any named adapter, and on a host whose only
    /// GPU is NVIDIA it would otherwise be "the AMD adapter".
    #[test]
    fn an_nvidia_adapter_is_listed_by_the_video_controller_and_is_never_an_amd_display() {
        let both =
            parse_windows_video_controller_inventory(&format!("{RTX_3090_ROW}{RX_9070_XT_ROW}"));
        let listed: Vec<_> = both
            .video_controller
            .as_deref()
            .expect("the video controller answered")
            .iter()
            .map(|a| (a.name.as_str(), a.vendor))
            .collect();
        assert_eq!(
            listed,
            [
                ("NVIDIA GeForce RTX 3090", AdapterVendor::Nvidia),
                ("AMD Radeon RX 9070 XT", AdapterVendor::Amd)
            ]
        );
        assert_eq!(both.displays.len(), 1, "{:?}", both.displays);
        assert_eq!(both.amd_display_count(), 1);
        assert_eq!(
            both.amd_display_name().as_deref(),
            Some("AMD Radeon RX 9070 XT")
        );
        assert!(
            !both.display_gfx_probe_text().contains("NVIDIA"),
            "{}",
            both.display_gfx_probe_text()
        );

        let nvidia_only = parse_windows_video_controller_inventory(RTX_3090_ROW);
        assert!(
            nvidia_only.displays.is_empty(),
            "{:?}",
            nvidia_only.displays
        );
        assert_eq!(nvidia_only.amd_display_name(), None);
        assert_eq!(nvidia_only.display_gfx_target(), None);
        assert_eq!(nvidia_only.video_controller.map(|rows| rows.len()), Some(1));
    }

    /// Only the video-controller read says what the controller listed. The same
    /// text read as any other source's output (the WSL host-driver probe and the
    /// diagnostics read the script's output that way) is an inventory of AMD
    /// displays and nothing more.
    #[test]
    fn only_the_video_controller_parser_fills_the_controllers_own_list() {
        let text = format!("{RTX_3090_ROW}{RX_9070_XT_ROW}");
        let other = parse_windows_examine_inventory(&text);
        assert!(other.video_controller.is_none());
        assert_eq!(other.displays.len(), 1, "{:?}", other.displays);
        assert_eq!(
            parse_windows_video_controller_inventory(&text)
                .displays
                .len(),
            1
        );
    }

    /// A row with a vendor tag the reader does not know is dropped, not guessed
    /// at; a row with no tag (the other sources print none) is AMD.
    #[test]
    fn a_row_with_an_unknown_vendor_tag_is_dropped_and_one_with_no_tag_is_amd() {
        let inventory = parse_windows_video_controller_inventory(
            "GPU\tIntel(R) UHD Graphics\t1.0\tPCI\\VEN_8086&DEV_9A49\t\tINTEL\n\
             GPU\tAMD Radeon RX 6600\t1.0\tPCI\\VEN_1002&DEV_73E0\n",
        );
        let rows = inventory.video_controller.expect("answered");
        assert_eq!(rows.len(), 1, "{rows:?}");
        assert_eq!(rows[0].vendor, AdapterVendor::Amd);
        assert_eq!(inventory.displays.len(), 1);
    }

    /// The summary's `displays` take their name and PNP id from `pnputil` when
    /// `pnputil` answers first, and the JSON's `gpus[]` has to carry the video
    /// controller's own. `gpus[]` is read off the shared read, not off the
    /// merged inventory, so it keeps the controller's name and id.
    #[test]
    fn the_controllers_own_name_reaches_gpus_whatever_name_pnputil_gave_the_adapter() {
        let read = WindowsVideoRead::new();
        let mut sources = CountingSources {
            pnputil: Some("GPU\tAMD Radeon RX 6600\t\tPCI\\VEN_1002&DEV_73E0\n"),
            video: Some(
                "GPU\tAMD Radeon(TM) RX 6600 Series\t32.0.23033.1002\tpci\\ven_1002&dev_73e0\t2026-05-02\tAMD\n",
            ),
            ..CountingSources::default()
        };
        let inventory = summary_inventory_with(&mut sources, &read).expect("an inventory");
        assert_eq!(
            inventory.amd_display_name().as_deref(),
            Some("AMD Radeon RX 6600"),
            "the summary still names the adapter as pnputil did"
        );
        let rows = read.adapters().expect("the controller answered");
        assert_eq!(rows.len(), 1, "{rows:?}");
        assert_eq!(rows[0].name, "AMD Radeon(TM) RX 6600 Series");
        assert_eq!(rows[0].pnp_device_id, "pci\\ven_1002&dev_73e0");
    }

    /// "The controller listed nothing" and "the controller could not be asked"
    /// stay different in what the read hands the examination, which is what lets
    /// it tell an empty `gpus[]` that is an answer from one that is a failure.
    #[test]
    fn a_controller_that_listed_nothing_is_told_apart_from_one_that_did_not_answer() {
        for (video, expected) in [(Some(""), Some(Vec::new())), (None, None)] {
            let read = WindowsVideoRead::new();
            let mut sources = CountingSources {
                pnputil: Some(PNPUTIL_ONLY),
                video,
                ..CountingSources::default()
            };
            summary_inventory_with(&mut sources, &read).expect("pnputil listed an adapter");
            assert_eq!(read.adapters(), expected, "video answered {video:?}");
        }
    }

    /// The examination's GPU list and the summary's inventory share one query,
    /// whichever asks first (the `DRIVER_ONLY` run behind the Adrenalin probe is
    /// not one of the two and still asks for itself). Here the examination has
    /// already read it: the summary's inventory run takes that answer, starts no
    /// query for it, and still fills the driver version and date from it.
    #[test]
    fn the_summary_takes_an_answer_the_examination_already_read() {
        let read = WindowsVideoRead::answered_with(Some(DGPU_CURRENT));
        let mut sources = CountingSources {
            video: Some(
                "GPU\tNot the answer the read already holds\t0.0\tPCI\\VEN_1002&DEV_73E0\n",
            ),
            ..pnputil_host()
        };
        let inventory = summary_inventory_with(&mut sources, &read).expect("an inventory");
        assert_eq!(sources.calls, vec!["pnputil", "system"]);
        let info = inventory.amd_display_driver_info().expect("filled");
        assert_eq!(info.version, "32.0.23033.1002");
    }

    /// The other order: the summary asks first, and the examination takes its
    /// answer. A read that cannot ask (this is not Windows) would give `None`
    /// here, so a `Some` is the summary's answer, not a second query.
    #[test]
    fn the_examination_takes_an_answer_the_summary_already_read() {
        let read = WindowsVideoRead::new();
        let mut sources = CountingSources {
            video: Some(RX_9070_XT_ROW),
            ..pnputil_host()
        };
        summary_inventory_with(&mut sources, &read);
        assert_eq!(sources.calls, vec!["pnputil", "video", "system"]);
        let adapters = read.adapters().expect("the summary's answer");
        assert_eq!(adapters.len(), 1, "{adapters:?}");
        assert_eq!(adapters[0].name, "AMD Radeon RX 9070 XT");
    }

    /// A query that got no answer is not asked again by the other reader, so the
    /// two cannot disagree about it. (One ask still tries each `powershell`
    /// spelling in turn, after a timeout too; that loop is in
    /// `capture_optional_command_with_timeout` and not in this read.)
    #[test]
    fn a_video_controller_that_did_not_answer_is_not_asked_a_second_time() {
        let read = WindowsVideoRead::new();
        let mut first = SharedVideoSources {
            inner: CountingSources {
                video: None,
                ..CountingSources::default()
            },
            read: &read,
        };
        assert!(first.video_controller().is_none());
        let mut second = SharedVideoSources {
            inner: CountingSources {
                video: Some(RX_9070_XT_ROW),
                ..CountingSources::default()
            },
            read: &read,
        };
        assert!(second.video_controller().is_none());
        assert!(second.inner.calls.is_empty(), "{:?}", second.inner.calls);
        assert!(read.adapters().is_none());
    }
}
