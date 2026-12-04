// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Model picker.
//!
//! A reusable, filterable list of model recipes — the sub-step the serve wizard
//! opens from its Model field so the user can pick a built-in recipe instead of
//! typing a model name. Selecting a recipe returns its summary; the serve
//! wizard keeps only the id and fills the Model field with it. The recipe's
//! preferred engine is shown in the list but never applied.
//!
//! Recipes are passed in as plain TUI-local [`ModelRecipeSummary`] values — the
//! bin (`apps/rocm`, which has `rocm-core`) adapts the full `ModelRecipeRecord`
//! registry into these summaries, so this layer needs no `rocm-core` dep
//! Navigation/selection is pure and testable.
//!
//! A recipe this host cannot serve carries its reason in
//! [`ModelRecipeSummary::unavailable_reason`]. The bin decides that, by asking
//! the same resolver `rocm serve` uses, and this layer only renders the verdict
//! — so the picker cannot come to disagree with the CLI about what will launch.
//! Such a recipe is marked and sorted last rather than dropped: hiding it would
//! leave the user unable to see that the model exists, or that another host
//! would serve it.

use crossterm::event::KeyCode;
use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{List, ListItem, ListState, Paragraph};

use crate::ui::panel::{centered_rect, draw_popup_frame};
use crate::ui::theme::Theme;
use crate::ui::widgets::apply_char_key;

/// A flattened model-recipe entry for the picker. Mirrors the fields of
/// `rocm-core::ModelRecipeRecord` the picker needs, with no core dependency.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRecipeSummary {
    /// Canonical model id (what `rocm serve` is invoked with).
    pub id: String,
    /// Aliases the recipe also matches (searchable).
    pub aliases: Vec<String>,
    /// Human task label (e.g. "chat", "embedding").
    pub task: String,
    /// Preferred serving engine, if the recipe declares one.
    pub preferred_engine: Option<String>,
    /// Why this host cannot serve the recipe; `None` when it can.
    pub unavailable_reason: Option<String>,
}

impl ModelRecipeSummary {
    /// Whether this host can serve the recipe.
    #[must_use]
    pub const fn is_available(&self) -> bool {
        self.unavailable_reason.is_none()
    }
}

/// Picker state: a filter query + a cursor into the filtered list.
#[derive(Debug, Clone, Default)]
pub struct ModelPicker {
    pub query: String,
    pub selected: usize,
}

/// The result of handling a key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PickerOutcome {
    /// Key consumed, still picking.
    None,
    /// The user chose a recipe. The caller owns it.
    Chosen(ModelRecipeSummary),
    /// The user chose a recipe this host cannot serve. Carries the reason, so
    /// the caller can say why instead of swallowing the keypress.
    Unavailable(String),
    /// The user dismissed the picker.
    Cancelled,
}

impl ModelPicker {
    /// The recipes matching the current query (case-insensitive substring over
    /// id + aliases), servable ones first. An empty query matches everything.
    ///
    /// The sort is stable, so catalog order survives within each group and the
    /// cursor still lands on a servable recipe by default.
    pub fn filtered<'a>(&self, recipes: &'a [ModelRecipeSummary]) -> Vec<&'a ModelRecipeSummary> {
        let q = self.query.trim().to_lowercase();
        let mut matched: Vec<&ModelRecipeSummary> = recipes
            .iter()
            .filter(|r| {
                q.is_empty()
                    || r.id.to_lowercase().contains(&q)
                    || r.aliases.iter().any(|a| a.to_lowercase().contains(&q))
            })
            .collect();
        matched.sort_by_key(|r| !r.is_available());
        matched
    }

    /// Pure key handler. Filesystem-free; only mutates the cursor/query.
    pub fn on_key(&mut self, key: KeyCode, recipes: &[ModelRecipeSummary]) -> PickerOutcome {
        let len = self.filtered(recipes).len();
        match key {
            KeyCode::Esc => PickerOutcome::Cancelled,
            KeyCode::Up | KeyCode::Left => {
                self.selected = self.selected.saturating_sub(1);
                PickerOutcome::None
            }
            KeyCode::Down | KeyCode::Right => {
                if len > 0 {
                    self.selected = (self.selected + 1).min(len - 1);
                }
                PickerOutcome::None
            }
            KeyCode::Enter => {
                self.filtered(recipes)
                    .get(self.selected)
                    .map_or(PickerOutcome::None, |r| {
                        match r.unavailable_reason.as_deref() {
                            Some(reason) => PickerOutcome::Unavailable(reason.to_owned()),
                            None => PickerOutcome::Chosen((*r).clone()),
                        }
                    })
            }
            code => {
                if apply_char_key(&mut self.query, code) {
                    self.selected = 0;
                }
                PickerOutcome::None
            }
        }
    }
}

/// Render the picker over `area`.
pub fn draw_model_picker(
    f: &mut Frame,
    area: Rect,
    picker: &ModelPicker,
    recipes: &[ModelRecipeSummary],
    theme: &Theme,
) {
    let popup = centered_rect(76, 78, 110, 28, area);
    let inner = draw_popup_frame(f, popup, "Pick a model recipe", theme);
    if inner.height == 0 {
        return;
    }

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Min(1),
            Constraint::Length(1),
        ])
        .split(inner);

    let query_display = if picker.query.is_empty() {
        "(type to filter)".to_string()
    } else {
        picker.query.clone()
    };
    f.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled("filter: ", Style::default().fg(theme.muted)),
            Span::styled(
                query_display,
                Style::default().fg(theme.fg).add_modifier(Modifier::BOLD),
            ),
        ])),
        rows[0],
    );

    let filtered = picker.filtered(recipes);
    if filtered.is_empty() {
        f.render_widget(
            Paragraph::new(Line::from(Span::styled(
                "No recipes match. Backspace to widen, or Esc to type a name directly.",
                Style::default().fg(theme.muted),
            ))),
            rows[1],
        );
    } else {
        let items: Vec<ListItem> = filtered
            .iter()
            .map(|r| {
                // An unavailable row is dimmed throughout and spends its last
                // column on the reason rather than on an engine it cannot use.
                let (name_style, trailing) = match r.unavailable_reason.as_deref() {
                    Some(reason) => (
                        Style::default().fg(theme.muted),
                        Span::styled(
                            format!("unavailable: {reason}"),
                            Style::default().fg(theme.muted),
                        ),
                    ),
                    None => (
                        Style::default().fg(theme.fg),
                        Span::styled(
                            format!("engine: {}", r.preferred_engine.as_deref().unwrap_or("—")),
                            Style::default().fg(theme.accent),
                        ),
                    ),
                };
                ListItem::new(Line::from(vec![
                    Span::styled(format!("{:<30}", trunc(&r.id, 30)), name_style),
                    Span::styled(
                        format!("{:<12}", trunc(&r.task, 12)),
                        Style::default().fg(theme.muted),
                    ),
                    trailing,
                ]))
            })
            .collect();
        let mut ls = ListState::default();
        ls.select(Some(picker.selected.min(filtered.len().saturating_sub(1))));
        let list = List::new(items).highlight_style(
            Style::default()
                .bg(theme.surface_2)
                .add_modifier(Modifier::BOLD),
        );
        f.render_stateful_widget(list, rows[1], &mut ls);
    }

    f.render_widget(
        Paragraph::new(Line::from(Span::styled(
            "type filter · ↑↓←→ select · Enter choose · Esc cancel",
            Style::default().fg(theme.muted),
        ))),
        rows[2],
    );
}

fn trunc(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let keep: String = s.chars().take(max.saturating_sub(1)).collect();
        format!("{keep}…")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn recipes() -> Vec<ModelRecipeSummary> {
        vec![
            ModelRecipeSummary {
                id: "Qwen3-4B-Instruct".into(),
                aliases: vec!["qwen".into()],
                task: "chat".into(),
                preferred_engine: Some("lemonade".into()),
                unavailable_reason: None,
            },
            ModelRecipeSummary {
                id: "GLM-4".into(),
                aliases: vec!["glm".into()],
                task: "chat".into(),
                preferred_engine: Some("vllm".into()),
                unavailable_reason: None,
            },
            ModelRecipeSummary {
                id: "Llama-3.2-3B".into(),
                aliases: vec!["llama".into()],
                task: "chat".into(),
                preferred_engine: None,
                unavailable_reason: None,
            },
        ]
    }

    /// Verbatim what `model_fit::unsupported_here_for` hands the bin.
    const WSL: &str = "vllm has no adapter on native Windows; serve it from WSL or Linux";

    /// The same three recipes with the vLLM one ruled out, as the bin marks it
    /// on native Windows. The unservable entry sits FIRST in catalog order, so
    /// a test that sees it last is seeing the sort rather than the input order.
    fn recipes_on_windows() -> Vec<ModelRecipeSummary> {
        let mut rs = recipes();
        rs.swap(0, 1);
        rs[0].unavailable_reason = Some(WSL.to_owned());
        rs
    }

    #[test]
    fn empty_query_matches_all() {
        let p = ModelPicker::default();
        assert_eq!(p.filtered(&recipes()).len(), 3);
    }

    #[test]
    fn filter_matches_id_and_alias_case_insensitive() {
        let rs = recipes();
        let mut p = ModelPicker {
            query: "QWEN".into(),
            ..Default::default()
        };
        let f = p.filtered(&rs);
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].id, "Qwen3-4B-Instruct");
        // Alias match.
        p.query = "glm".into();
        assert_eq!(p.filtered(&rs)[0].id, "GLM-4");
    }

    #[test]
    fn typing_filters_and_resets_cursor() {
        let mut p = ModelPicker {
            selected: 2,
            ..Default::default()
        };
        let out = p.on_key(KeyCode::Char('g'), &recipes());
        assert_eq!(out, PickerOutcome::None);
        assert_eq!(p.query, "g");
        assert_eq!(p.selected, 0);
    }

    #[test]
    fn backspace_resets_cursor_even_when_the_query_is_empty() {
        let mut p = ModelPicker {
            selected: 2,
            ..Default::default()
        };
        let out = p.on_key(KeyCode::Backspace, &recipes());
        assert_eq!(out, PickerOutcome::None);
        assert_eq!(p.query, "");
        assert_eq!(p.selected, 0);
    }

    #[test]
    fn a_non_edit_key_leaves_the_cursor_alone() {
        let mut p = ModelPicker {
            selected: 2,
            ..Default::default()
        };
        let out = p.on_key(KeyCode::Tab, &recipes());
        assert_eq!(out, PickerOutcome::None);
        assert_eq!(p.selected, 2);
    }

    #[test]
    fn enter_chooses_the_selected_filtered_recipe() {
        let mut p = ModelPicker {
            query: "glm".into(),
            ..Default::default()
        };
        let out = p.on_key(KeyCode::Enter, &recipes());
        match out {
            PickerOutcome::Chosen(r) => {
                assert_eq!(r.id, "GLM-4");
                assert_eq!(r.preferred_engine.as_deref(), Some("vllm"));
            }
            other => panic!("expected Chosen, got {other:?}"),
        }
    }

    #[test]
    fn down_clamps_to_filtered_len() {
        let mut p = ModelPicker::default();
        for _ in 0..10 {
            p.on_key(KeyCode::Down, &recipes());
        }
        assert_eq!(p.selected, 2);
    }

    #[test]
    fn left_right_alias_up_down() {
        let mut p = ModelPicker::default();
        for _ in 0..10 {
            p.on_key(KeyCode::Right, &recipes());
        }
        assert_eq!(p.selected, 2);
        for _ in 0..10 {
            p.on_key(KeyCode::Left, &recipes());
        }
        assert_eq!(p.selected, 0);
    }

    #[test]
    fn enter_with_no_match_is_none() {
        let mut p = ModelPicker {
            query: "zzz-nothing".into(),
            ..Default::default()
        };
        assert_eq!(p.on_key(KeyCode::Enter, &recipes()), PickerOutcome::None);
    }

    #[test]
    fn esc_cancels() {
        let mut p = ModelPicker::default();
        assert_eq!(p.on_key(KeyCode::Esc, &recipes()), PickerOutcome::Cancelled);
    }

    #[test]
    fn snapshot_lists_recipes() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        let theme = Theme::from_name("default-dark");
        let backend = TestBackend::new(116, 24);
        let mut term = Terminal::new(backend).unwrap();
        let p = ModelPicker::default();
        let rs = recipes();
        term.draw(|f| draw_model_picker(f, f.area(), &p, &rs, &theme))
            .unwrap();
        let buf = term.backend().buffer().clone();
        let out: String = buf
            .content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect();
        assert!(out.contains("Pick a model recipe"));
        assert!(out.contains("Qwen3-4B-Instruct"));
        assert!(out.contains("engine"));
    }

    #[test]
    fn an_unservable_recipe_sorts_below_the_servable_ones() {
        let rs = recipes_on_windows();
        assert_eq!(rs[0].id, "GLM-4", "the fixture feeds it in first");
        let f = ModelPicker::default().filtered(&rs);
        assert_eq!(
            f.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(),
            vec!["Qwen3-4B-Instruct", "Llama-3.2-3B", "GLM-4"],
            "unservable last, catalog order kept within each group"
        );
    }

    #[test]
    fn sinking_the_unservable_does_not_drop_it_from_a_filter_that_matches() {
        let rs = recipes_on_windows();
        let p = ModelPicker {
            query: "glm".into(),
            ..Default::default()
        };
        let f = p.filtered(&rs);
        assert_eq!(f.len(), 1, "still findable by name");
        assert_eq!(f[0].id, "GLM-4");
    }

    #[test]
    fn enter_on_an_unservable_recipe_returns_the_reason_rather_than_choosing_it() {
        let rs = recipes_on_windows();
        let mut p = ModelPicker {
            query: "glm".into(),
            ..Default::default()
        };
        assert_eq!(
            p.on_key(KeyCode::Enter, &rs),
            PickerOutcome::Unavailable(WSL.to_owned())
        );
    }

    #[test]
    fn enter_still_chooses_a_servable_recipe_on_a_host_with_unservable_ones() {
        let rs = recipes_on_windows();
        let mut p = ModelPicker::default();
        match p.on_key(KeyCode::Enter, &rs) {
            PickerOutcome::Chosen(r) => assert_eq!(r.id, "Qwen3-4B-Instruct"),
            other => panic!("expected Chosen, got {other:?}"),
        }
    }

    #[test]
    fn snapshot_marks_an_unservable_recipe_with_its_reason_and_no_engine() {
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        let theme = Theme::from_name("default-dark");
        let backend = TestBackend::new(116, 24);
        let mut term = Terminal::new(backend).unwrap();
        let p = ModelPicker::default();
        let rs = recipes_on_windows();
        term.draw(|f| draw_model_picker(f, f.area(), &p, &rs, &theme))
            .unwrap();
        let buf = term.backend().buffer().clone();
        let out: String = buf
            .content()
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect();
        assert!(out.contains("GLM-4"), "still listed, not hidden");
        assert!(
            out.contains("unavailable: vllm has no adapter"),
            "the row says why:\n{out}"
        );
        assert!(
            !out.contains("engine: vllm"),
            "an engine it cannot use is not offered:\n{out}"
        );
    }
}
