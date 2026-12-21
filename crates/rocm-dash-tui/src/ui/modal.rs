// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Re-exports only: the Modal renderers (`ui/help_modal.rs`, `ui/warnings_modal.rs`,
//! `ui/theme_picker.rs`, `ui/menu.rs`) and the popup helpers (`ui/panel.rs`) at their
//! `ui::modal` paths.

pub use crate::ui::help_modal::{draw_global_help, draw_help};
pub use crate::ui::menu::{draw_logo, draw_menu, draw_options, draw_palette, opt_row};
pub use crate::ui::panel::{centered_rect, centered_width, draw_popup_frame, grey_overlay};
pub use crate::ui::theme_picker::{draw_theme_picker, draw_theme_preview};
pub use crate::ui::warnings_modal::draw_warnings;
