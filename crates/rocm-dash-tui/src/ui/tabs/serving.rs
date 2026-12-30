// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Serving tab — install, configure, and manage serving engines + instances.
//!
//! Left Actions bento (the locked Serving verb list) + right `Details: <verb>`
//! bento. Each verb opens an EXISTING manager through the EXISTING seam
//! (`KeyAction::Open*`); the shared renderer lives in [`super::pane`] so ROCm
//! and Serving cannot drift. "Optimize a model" is a display-only `soon` row.

use ratatui::Frame;
use ratatui::layout::Rect;

use super::pane::{self, Verb};
use crate::app::{AppState, KeyAction};
use crate::ui::service_hints;
use crate::ui::theme::Theme;

/// The Serving Actions list, in display order. The last row is display-only.
pub const VERBS: &[Verb] = &[
    Verb {
        icon: "◆",
        label: "Serve a model",
        action: KeyAction::OpenServeWizard,
        summary: "Launch a model on a serving engine and expose an OpenAI-style endpoint.",
        steps: &[
            "Pick a model",
            "Leave the rest automatic, or open Advanced settings",
            "GPU is required: ROCm never falls back to CPU",
            "Launch on a local endpoint picked for you and watch it come up",
        ],
        cmd: "rocm serve <model>",
        read_only: false,
        badge: None,
    },
    Verb {
        icon: "⌬",
        label: "Engines",
        action: KeyAction::OpenEngineManager,
        summary: "Install, reinstall, or configure serving engines.",
        steps: &[
            "Browse engines — Lemonade · vLLM",
            "See install status per engine",
            "Install / reinstall an engine",
            "Adjust engine config",
        ],
        cmd: "rocm engines …",
        read_only: false,
        badge: None,
    },
    Verb {
        icon: "▤",
        label: "Running instances/services",
        action: KeyAction::OpenServices,
        summary: "See managed inference servers and stop or restart them.",
        steps: &[
            "List managed services — model · port · status · tok/s",
            "Select a running service",
            "Stop or restart it (asks first)",
            "Watch the lifecycle job complete",
        ],
        cmd: service_hints::SERVICES_FAMILY_LABEL,
        read_only: false,
        badge: None,
    },
    Verb {
        icon: "⮌",
        label: "Providers & keys",
        action: KeyAction::OpenConfig,
        summary: "Manage AI providers and API keys.",
        steps: &[
            "Show saved config",
            "Enable a provider — local · anthropic · openai",
            "Disable a provider",
            "Keys stay in your local config",
        ],
        cmd: "rocm config …",
        read_only: false,
        badge: None,
    },
    Verb {
        icon: "☰",
        label: "Logs",
        action: KeyAction::OpenLogs,
        summary: "Browse ROCm activity or follow a managed service log.",
        steps: &[
            "Select a log source",
            "Open the selected source with Enter",
            "Scroll the output or press End for the latest lines",
        ],
        cmd: "rocm logs --service <id> --follow",
        read_only: true,
        badge: None,
    },
    Verb {
        icon: "⚡",
        label: "Optimize a model",
        action: KeyAction::Nothing,
        summary: "Tune a served model for throughput / latency.",
        steps: &[
            "Pick a served model",
            "Choose an optimization profile",
            "Apply and re-benchmark",
        ],
        cmd: "",
        read_only: false,
        badge: Some("soon"),
    },
];

/// Number of rows in the Serving Actions list (its selection length).
pub const VERB_COUNT: usize = VERBS.len();

/// Resolve the seam action for the verb at `sel` (clamped).
#[must_use]
pub fn verb_action(sel: usize) -> KeyAction {
    pane::verb_action(VERBS, sel)
}

/// Map a left-click in the Serving body to an action.
#[must_use]
pub fn hit_test(area: Rect, x: u16, y: u16) -> Option<KeyAction> {
    pane::hit_test(area, x, y, VERB_COUNT)
}

pub fn draw(f: &mut Frame, area: Rect, state: &AppState, theme: &Theme) {
    pane::draw(
        f,
        area,
        "Serving actions",
        VERBS,
        state.serving_sel,
        state,
        theme,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::ActiveTab;
    use crate::ui::format;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    fn render(state: &AppState, cols: u16, rows: u16) -> String {
        let backend = TestBackend::new(cols, rows);
        let mut term = Terminal::new(backend).unwrap();
        term.draw(|f| draw(f, f.area(), state, &state.theme))
            .unwrap();
        term.backend()
            .buffer()
            .content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect()
    }

    #[test]
    fn serving_first_view_promises_no_concrete_endpoint() {
        // The CLI leases the local port at launch time, so the first thing a
        // user reads must not promise a fixed `127.0.0.1:11435` endpoint.
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = ActiveTab::Serving;
        s.serving_sel = 0; // "Serve a model"
        let out = render(&s, 200, 30);
        assert!(
            !out.contains("11435"),
            "first-view copy must not promise a fixed port: {out:?}"
        );
        assert!(
            !out.contains("127.0.0.1"),
            "first-view copy must not promise a fixed host: {out:?}"
        );
        assert!(
            out.contains("Launch on a local endpoint picked for you"),
            "automatic endpoint wording missing: {out:?}"
        );
    }

    #[test]
    fn serving_renders_its_six_rows() {
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = ActiveTab::Serving;
        let out = render(&s, 120, 28);
        for label in [
            "Serve a model",
            "Engines",
            "Running instances/services",
            "Providers & keys",
            "Logs",
            "Optimize a model",
        ] {
            assert!(
                out.contains(label),
                "Serving row {label:?} missing: {out:?}"
            );
        }
        // The display-only row carries its `soon` badge.
        assert!(out.contains("soon"), "optimize soon badge missing: {out:?}");
    }

    #[test]
    fn serving_detail_lists_running_instances_inline() {
        use rocm_dash_core::metrics::{Instance, InstanceStatus};
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = ActiveTab::Serving;
        s.serving_sel = 2; // "Running instances/services" → OpenServices
        s.instances.insert(
            "vllm-1".into(),
            Instance {
                container_name: "vllm-1".into(),
                managed: true,
                model_name: "Llama-3.1-8B".into(),
                status: InstanceStatus::Running,
                port: Some(8000),
                ..Default::default()
            },
        );
        let out = render(&s, 120, 28);
        // The running instance is shown inline in the detail pane — no popup.
        assert!(
            out.contains("Managed running"),
            "live running header missing: {out:?}"
        );
        assert!(
            out.contains("Llama-3.1-8B"),
            "running model not shown inline: {out:?}"
        );
        assert!(out.contains("8000"), "running port not shown: {out:?}");
    }

    #[test]
    fn serving_detail_counts_ready_instances_as_running() {
        // Regression: a served model reports `Ready` (readiness-probed), not
        // `Running`. The detail pane must count it as serving so the count
        // matches `rocm services`, which also treats ready as live.
        use rocm_dash_core::metrics::{Instance, InstanceStatus};
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = ActiveTab::Serving;
        s.serving_sel = 2; // "Running instances/services" → OpenServices
        s.instances.insert(
            "vllm-1".into(),
            Instance {
                container_name: "vllm-1".into(),
                managed: true,
                model_name: "Llama-3.1-8B".into(),
                status: InstanceStatus::Ready,
                port: Some(8000),
                ..Default::default()
            },
        );
        let out = render(&s, 120, 28);
        assert!(
            out.contains("Managed running — 1"),
            "ready instance not counted as running: {out:?}"
        );
        assert!(
            out.contains("Llama-3.1-8B"),
            "ready model not shown inline: {out:?}"
        );
    }

    #[test]
    fn running_now_lists_starting_service_with_stage() {
        use rocm_dash_core::metrics::{Instance, InstanceStatus, StartupPhase};
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = ActiveTab::Serving;
        s.serving_sel = 2;
        let mk = |name: &str, status| Instance {
            container_name: name.into(),
            managed: true,
            model_name: name.into(),
            status,
            ..Default::default()
        };
        s.instances.insert(
            "a".into(),
            mk(
                "Starting-Model",
                InstanceStatus::Starting {
                    phase: Some(StartupPhase::Downloading),
                },
            ),
        );
        s.instances
            .insert("b".into(), mk("Dead-Model", InstanceStatus::Stopped));
        let out = render(&s, 120, 28);
        assert!(out.contains("Managed running — 1"), "{out:?}");
        assert!(out.contains("Starting-Model"), "{out:?}");
        assert!(out.contains("downloading"), "{out:?}");
        assert!(!out.contains("none running"), "{out:?}");
        assert!(!out.contains("Dead-Model"), "{out:?}");
    }

    fn starting_inst(
        name: &str,
        phase: Option<rocm_dash_core::metrics::StartupPhase>,
    ) -> rocm_dash_core::metrics::Instance {
        rocm_dash_core::metrics::Instance {
            container_name: name.into(),
            managed: true,
            model_name: name.into(),
            status: rocm_dash_core::metrics::InstanceStatus::Starting { phase },
            ..Default::default()
        }
    }

    fn running_now_state() -> AppState {
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = ActiveTab::Serving;
        s.serving_sel = 2;
        s
    }

    #[test]
    fn running_now_starting_without_phase_says_starting() {
        let mut s = running_now_state();
        s.instances
            .insert("a".into(), starting_inst("Docker-Model", None));
        let out = render(&s, 120, 28);
        assert!(out.contains("Managed running — 1"), "{out:?}");
        assert!(
            out.contains("docker-model") || out.contains("Docker-Model"),
            "{out:?}"
        );
        assert!(out.contains("starting"), "{out:?}");
    }

    #[test]
    fn running_now_starting_in_warmup_says_warmup() {
        use rocm_dash_core::metrics::StartupPhase;
        let mut s = running_now_state();
        s.instances.insert(
            "a".into(),
            starting_inst("Warm-Model", Some(StartupPhase::Warmup)),
        );
        let out = render(&s, 120, 28);
        assert!(out.contains("warmup"), "{out:?}");
    }

    #[test]
    fn running_now_lists_serving_before_starting() {
        use rocm_dash_core::metrics::{Instance, InstanceStatus};
        let mut s = running_now_state();
        // Names chosen so alphabetical order would put the starting one first.
        s.instances
            .insert("a".into(), starting_inst("A-Starting", None));
        s.instances.insert(
            "b".into(),
            Instance {
                container_name: "Z-Serving".into(),
                managed: true,
                model_name: "Z-Serving".into(),
                status: InstanceStatus::Ready,
                ..Default::default()
            },
        );
        let out = render(&s, 120, 28);
        let serving = out.find("Z-Serving").expect("serving row");
        let starting = out.find("A-Starting").expect("starting row");
        assert!(serving < starting, "serving must precede starting: {out:?}");
    }

    #[test]
    fn running_now_caps_rows_and_counts_starting_overflow() {
        let mut s = running_now_state();
        for n in 0..7u8 {
            s.instances
                .insert(format!("s{n}"), starting_inst(&format!("Start-{n}"), None));
        }
        let out = render(&s, 120, 40);
        assert!(out.contains("Managed running — 7"), "{out:?}");
        assert!(out.contains("…and 2 more"), "{out:?}");
    }

    #[test]
    fn running_now_held_metadata_on_starting_row_adds_no_legend() {
        // A starting row never prints a gen value, so held metadata on it must
        // not summon a legend that explains nothing on screen.
        use rocm_dash_core::metrics::{ObservationFreshness, ObservationMetadata};
        let mut s = running_now_state();
        let mut i = starting_inst("Held-Starting", None);
        i.gen_tps = Some(42.0);
        i.gen_tps_observation = Some(ObservationMetadata {
            observed_at: "2023-11-15T12:00:00Z".parse().unwrap(),
            freshness: ObservationFreshness::Held,
        });
        s.instances.insert("a".into(), i);
        let out = render(&s, 120, 28);
        assert!(out.contains("Held-Starting"), "{out:?}");
        assert!(!out.contains(format::HELD_LEGEND), "{out:?}");
    }

    #[test]
    fn serving_detail_shows_held_legend_when_gen_tps_held() {
        use rocm_dash_core::metrics::{
            Instance, InstanceStatus, ObservationFreshness, ObservationMetadata,
        };
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = ActiveTab::Serving;
        s.serving_sel = 2; // "Running instances/services" → OpenServices
        s.instances.insert(
            "vllm-1".into(),
            Instance {
                container_name: "vllm-1".into(),
                managed: true,
                model_name: "Llama-3.1-8B".into(),
                status: InstanceStatus::Running,
                port: Some(8000),
                gen_tps: Some(42.0),
                gen_tps_observation: Some(ObservationMetadata {
                    observed_at: "2023-11-15T12:00:00Z".parse().unwrap(),
                    freshness: ObservationFreshness::Held,
                }),
                ..Default::default()
            },
        );
        let out = render(&s, 120, 28);
        assert!(
            out.contains(format::HELD_LEGEND),
            "HELD_LEGEND must appear when a shown instance's gen_tps is held; got:\n{out}"
        );
    }

    #[test]
    fn serving_detail_shows_held_legend_in_short_viewport_with_many_running() {
        // Regression: `live_lines` used to append HELD_LEGEND as just another
        // line, well after the (up to 5) running rows + "…and N more" line.
        // In a short viewport the clipped `Paragraph` could show a held row
        // while cutting the legend that explains it. `draw_detail` now
        // reserves a dedicated, always-visible legend row instead — assert
        // the legend still appears even when the detail pane is squeezed to
        // just tall enough to show the header and first running row.
        use rocm_dash_core::metrics::{
            Instance, InstanceStatus, ObservationFreshness, ObservationMetadata,
        };
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = ActiveTab::Serving;
        s.serving_sel = 2; // "Running instances/services" → OpenServices
        for n in 0..10u16 {
            s.instances.insert(
                format!("vllm-{n}"),
                Instance {
                    container_name: format!("vllm-{n}"),
                    managed: true,
                    model_name: format!("Model-{n}"),
                    status: InstanceStatus::Running,
                    port: Some(8000 + n),
                    gen_tps: Some(42.0),
                    gen_tps_observation: Some(ObservationMetadata {
                        observed_at: "2023-11-15T12:00:00Z".parse().unwrap(),
                        freshness: ObservationFreshness::Held,
                    }),
                    ..Default::default()
                },
            );
        }
        // area.height=8 → bento inner.height=5 for the detail column, tall
        // enough for summary + blank + "Managed running" header + the first
        // running row, but far short of the old inline legend's position
        // after 5 rows + the "…and N more" line.
        let out = render(&s, 160, 8);
        assert!(
            out.contains(format::HELD_LEGEND),
            "HELD_LEGEND must survive a short viewport when a held row is visible; got:\n{out}"
        );
    }

    #[test]
    fn serving_detail_hides_held_legend_when_all_fresh() {
        use rocm_dash_core::metrics::{
            Instance, InstanceStatus, ObservationFreshness, ObservationMetadata,
        };
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = ActiveTab::Serving;
        s.serving_sel = 2;
        s.instances.insert(
            "vllm-1".into(),
            Instance {
                container_name: "vllm-1".into(),
                managed: true,
                model_name: "Llama-3.1-8B".into(),
                status: InstanceStatus::Running,
                port: Some(8000),
                gen_tps: Some(42.0),
                gen_tps_observation: Some(ObservationMetadata {
                    observed_at: "2023-11-15T12:00:00Z".parse().unwrap(),
                    freshness: ObservationFreshness::Fresh,
                }),
                ..Default::default()
            },
        );
        let out = render(&s, 120, 28);
        assert!(
            !out.contains(format::HELD_LEGEND),
            "HELD_LEGEND must not appear when all shown instances are fresh; got:\n{out}"
        );
    }

    #[test]
    fn serving_detail_hides_held_legend_for_legacy_none_metadata() {
        use rocm_dash_core::metrics::{Instance, InstanceStatus};
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = ActiveTab::Serving;
        s.serving_sel = 2;
        s.instances.insert(
            "vllm-1".into(),
            Instance {
                container_name: "vllm-1".into(),
                managed: true,
                model_name: "Llama-3.1-8B".into(),
                status: InstanceStatus::Running,
                port: Some(8000),
                gen_tps: Some(42.0),
                gen_tps_observation: None,
                ..Default::default()
            },
        );
        let out = render(&s, 120, 28);
        assert!(
            !out.contains(format::HELD_LEGEND),
            "HELD_LEGEND must not appear for legacy None metadata; got:\n{out}"
        );
    }

    #[test]
    fn serving_detail_hides_held_legend_when_gen_tps_missing() {
        // Regression: `gen_tps_compact` never prints HELD_MARKER for a
        // `None`/non-finite gen_tps (it renders "gen -"), so held metadata
        // alone must not add an unexplained legend.
        use rocm_dash_core::metrics::{
            Instance, InstanceStatus, ObservationFreshness, ObservationMetadata,
        };
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = ActiveTab::Serving;
        s.serving_sel = 2;
        s.instances.insert(
            "vllm-1".into(),
            Instance {
                container_name: "vllm-1".into(),
                managed: true,
                model_name: "Llama-3.1-8B".into(),
                status: InstanceStatus::Running,
                port: Some(8000),
                gen_tps: None,
                gen_tps_observation: Some(ObservationMetadata {
                    observed_at: "2023-11-15T12:00:00Z".parse().unwrap(),
                    freshness: ObservationFreshness::Held,
                }),
                ..Default::default()
            },
        );
        let out = render(&s, 120, 28);
        assert!(
            !out.contains(format::HELD_LEGEND),
            "HELD_LEGEND must not appear when gen_tps is missing; got:\n{out}"
        );
    }

    #[test]
    fn serving_verb_action_maps_selection_to_seam() {
        assert_eq!(verb_action(0), KeyAction::OpenServeWizard);
        assert_eq!(verb_action(1), KeyAction::OpenEngineManager);
        // Display-only Optimize is a safe no-op.
        assert_eq!(verb_action(5), KeyAction::Nothing);
        assert_eq!(verb_action(99), KeyAction::Nothing);
    }

    #[test]
    fn serving_does_not_panic_when_squeezed() {
        let mut s = AppState::new("t".into(), "default-dark".into());
        s.active_tab = ActiveTab::Serving;
        for h in [1u16, 2, 3, 5, 10] {
            let _ = render(&s, 60, h);
        }
    }

    #[test]
    fn serving_hit_test_selects_rows_and_activates_detail() {
        let area = Rect::new(0, 0, 100, 24);
        let cols = ratatui::layout::Layout::default()
            .direction(ratatui::layout::Direction::Horizontal)
            .constraints([
                ratatui::layout::Constraint::Percentage(46),
                ratatui::layout::Constraint::Percentage(54),
            ])
            .split(area);
        let list = cols[0];
        let inner = ratatui::widgets::Block::default()
            .borders(ratatui::widgets::Borders::ALL)
            .padding(crate::ui::panel::padding_for(list))
            .inner(list);
        assert_eq!(
            hit_test(area, inner.x + 1, inner.y),
            Some(KeyAction::PaneSelect(0))
        );
        assert_eq!(hit_test(area, inner.x + 1, inner.y + 1), None);
        assert_eq!(
            hit_test(area, cols[1].x + 3, cols[1].y + 3),
            Some(KeyAction::PaneActivate)
        );
    }
}
