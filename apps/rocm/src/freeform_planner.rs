// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The freeform natural-language planner: turns a prose request (e.g. `rocm
//! "serve qwen3.5 with vllm"`) into a [`StructuredRequestPlan`] of concrete
//! `rocm` tool calls.
//!
//! Two paths build a plan, tried in order:
//!
//! - **Deterministic.** [`build_freeform_plan_with_recipes`] pattern-matches the
//!   request against known phrasing (serve/install/inspect/comfyui/etc.) and the
//!   model-recipe registry. This covers the common cases without ever leaving
//!   the machine.
//! - **Provider-assisted.** When the deterministic pass can't resolve enough of
//!   the request and a cloud provider is configured
//!   ([`configured_planner_provider`]), [`resolve_freeform_plan_with_provider`]
//!   sends a structured prompt ([`build_provider_planner_prompt`]) and parses
//!   the provider's tool-call response
//!   ([`provider_planner_response_to_plan`]), validating it the same way a
//!   deterministic plan is validated — it can never bypass the GPU-required or
//!   local-bind-only rules the deterministic path enforces.
//!
//! [`render_structured_request_plan`] renders a plan for the no-`--yes` review
//! path; [`plan_next_action`] reduces a plan to the single next
//! [`FreeformPlanAction`] the dispatch flow executes.
//! [`plan_freeform_request_with_context`] builds a plan exactly once and
//! derives both from that same value, so a provider-assisted plan (not
//! guaranteed deterministic across calls) can never describe one command to
//! the caller that renders it and a different one to the caller that executes
//! it. A provider-assisted plan's argvs go through `tool_policy.rs`'s
//! `validate_model_chosen_argv`, and `plan_freeform_request_with_context` also
//! returns the argv of every action the text lists beside it, so a
//! `natural_language_plan` result can be checked as printed.
//!
//! Everything downstream of "is this request freeform at all"
//! (`parse_freeform_invocation`/`should_treat_as_freeform`, which stay in
//! `main.rs`) and "is this action safe to execute"
//! (`validate_freeform_execution_action`, in `freeform_execution.rs`) is out of
//! scope here: this module only builds and renders the plan.

use anyhow::{Context, Result, bail};
use clap::Parser as _;
use rocm_core::{
    AppPaths, ModelRecipeRecord, RocmCliConfig, load_model_recipe_registry,
    resolve_builtin_model_recipe,
};
use serde::Deserialize;
use std::fmt::Write as _;

// `format_structured_tool_call` lives in `rocm_argv.rs` and stays reachable here
// as `freeform_planner::format_structured_tool_call` (read by `comfyui.rs`,
// `freeform_execution.rs` and `providers.rs`'s tests).
pub(crate) use crate::rocm_argv::format_structured_tool_call;
use crate::shell_quote::has_terminal_control_character;
use crate::{Cli, prompt_text, providers, rocm_argv, tool_policy};

/// Builds the freeform plan once and renders it. Kept for the render-only test
/// below; production code calls [`plan_freeform_request_with_context`]
/// instead, which derives both the rendered text and the next action from a
/// single build so the two can never diverge.
#[cfg(test)]
pub(crate) fn render_freeform_plan(
    request: &str,
    paths: &AppPaths,
    config: &RocmCliConfig,
) -> String {
    let plan = build_freeform_plan_with_context(request, paths, config);
    render_structured_request_plan(&plan, paths)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FreeformPlanAction {
    pub title: String,
    pub args: Vec<String>,
    pub approval_required: bool,
    pub reason: String,
    pub has_placeholders: bool,
    pub provider_assisted: bool,
}

#[cfg(test)]
pub(crate) fn freeform_plan_next_action(
    request: &str,
    config: &RocmCliConfig,
) -> Option<FreeformPlanAction> {
    let plan = build_freeform_plan(request, config);
    plan_next_action(plan)
}

/// Builds the freeform plan exactly once, returning both the rendered plan
/// text and the next action derived from that same plan.
///
/// Used by `chat/mcp_bridge.rs`'s `natural_language_plan` MCP tool, which used to call
/// `render_freeform_plan` and (the now-removed)
/// `freeform_plan_next_action_with_context` independently — each building its
/// own `StructuredRequestPlan`. When the request is ambiguous and a cloud
/// `planner_provider` is configured, building the plan calls out to that
/// provider, and the call is not guaranteed deterministic: two independent
/// builds could return two different plans, so the text shown to the user and
/// the action reported as "next" could describe different commands. Building
/// once and deriving both from the same `plan` value makes that impossible.
///
/// `main.rs`'s `run_freeform` has the same shape of fix but doesn't call this:
/// it already needs the built `plan` by itself (to decide whether a read-only
/// answer short-circuits rendering), so it builds once via
/// [`build_freeform_plan_with_context`] directly and passes that same `plan`
/// through to `execute_freeform_next_action`.
///
/// The third value is the argv of every action the text lists as a
/// `tool_call:` line, from the same build, so the `natural_language_plan` tool
/// can report them and a caller can hold a model's request to the model-only
/// rules (`tool_policy::validate_model_chosen_plan`) without planning again.
pub(crate) fn plan_freeform_request_with_context(
    request: &str,
    paths: &AppPaths,
    config: &RocmCliConfig,
) -> (String, Option<FreeformPlanAction>, Vec<Vec<String>>) {
    let plan = build_freeform_plan_with_context(request, paths, config);
    let text = render_structured_request_plan(&plan, paths);
    let planned_args = plan
        .actions
        .iter()
        .map(|action| action.args.clone())
        .collect();
    let action = plan_next_action(plan);
    (text, action, planned_args)
}

pub(crate) fn plan_next_action(plan: StructuredRequestPlan) -> Option<FreeformPlanAction> {
    plan.actions.last().map(|action| FreeformPlanAction {
        title: action.title.to_owned(),
        args: action.args.clone(),
        approval_required: action.approval == "required",
        reason: action.reason.to_owned(),
        has_placeholders: action
            .args
            .iter()
            .any(|arg| arg.starts_with('<') && arg.ends_with('>')),
        provider_assisted: plan.provider_assisted,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StructuredRequestPlan {
    pub(crate) request: String,
    planner: String,
    provider_assisted: bool,
    intent: PlannerIntent,
    confidence: &'static str,
    pub(crate) approval: &'static str,
    parsed: Vec<(String, String)>,
    pub(crate) actions: Vec<PlannedToolCall>,
    notes: Vec<String>,
}

impl StructuredRequestPlan {
    /// Builds a plan from the deterministic (non-provider-assisted) parser
    /// path in [`build_freeform_plan_with_recipes`], hardcoding the
    /// `planner`/`provider_assisted` fields every one of its 13 call sites
    /// repeated verbatim.
    ///
    /// This must NOT be used by [`provider_planner_response_to_plan`]: that
    /// path sets `provider_assisted: true` and a dynamic
    /// `planner` string naming the provider, which this constructor's
    /// hardcoded values would make awkward (or silently wrong) to keep
    /// correct. That 14th call site keeps constructing the struct directly.
    fn deterministic(
        request: &str,
        intent: PlannerIntent,
        confidence: &'static str,
        approval: &'static str,
        parsed: Vec<(String, String)>,
        actions: Vec<PlannedToolCall>,
        notes: Vec<String>,
    ) -> Self {
        Self {
            request: request.to_owned(),
            planner: "hybrid-parser-v1".to_owned(),
            provider_assisted: false,
            intent,
            confidence,
            approval,
            parsed,
            actions,
            notes,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlannerIntent {
    Ask,
    Serve,
    InstallSdk,
    InstallDriver,
    Update,
    Uninstall,
    Inspect,
}

impl PlannerIntent {
    const fn label(self) -> &'static str {
        match self {
            Self::Ask => "ask",
            Self::Serve => "serve",
            Self::InstallSdk => "install sdk",
            Self::InstallDriver => "install driver",
            Self::Update => "update check",
            Self::Uninstall => "uninstall",
            Self::Inspect => "inspect",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PlannedToolCall {
    title: &'static str,
    tool: &'static str,
    pub(crate) args: Vec<String>,
    pub(crate) approval: &'static str,
    pub(crate) reason: &'static str,
}

impl PlannedToolCall {
    /// Shared constructor behind [`Self::read_only`] and
    /// [`Self::approval_required`], which differ only in the `approval`
    /// literal they pass through.
    const fn with_approval(
        title: &'static str,
        args: Vec<String>,
        approval: &'static str,
        reason: &'static str,
    ) -> Self {
        Self {
            title,
            tool: "rocm",
            args,
            approval,
            reason,
        }
    }

    const fn read_only(title: &'static str, args: Vec<String>, reason: &'static str) -> Self {
        Self::with_approval(title, args, "not required", reason)
    }

    const fn approval_required(
        title: &'static str,
        args: Vec<String>,
        reason: &'static str,
    ) -> Self {
        Self::with_approval(title, args, "required", reason)
    }
}

#[cfg(test)]
fn build_freeform_plan(request: &str, config: &RocmCliConfig) -> StructuredRequestPlan {
    build_freeform_plan_with_recipes(request, config, None, host_default_engine(None))
}

/// The engine this host serves on, for callers that need it as an owned default.
///
/// Kept separate from the planner so the planner stays a pure function of its
/// inputs: it bakes the engine into a `rocm serve --engine <engine>` command, and
/// an explicit `--engine` outranks every other signal in [`select_serve_engine`],
/// so a probe hidden inside it would make that command silently host-dependent
/// and its tests unreproducible.
pub(crate) fn host_default_engine(paths: Option<&AppPaths>) -> &'static str {
    rocm_core::default_engine_for_host(&rocm_core::detect_host_gpu_summary(paths))
}

/// The plan for a driver request. `only_reports` is the same platform decision
/// `rocm install driver` makes (see `driver_plan::install_driver_only_reports_on`):
/// where it holds the command changes nothing, so the plan is read-only, carries
/// no `--yes` and does not call the change privileged or disruptive.
pub(crate) fn plan_driver_request(
    trimmed: &str,
    lower: &str,
    only_reports: bool,
) -> StructuredRequestPlan {
    let mut args = vec!["install".to_owned(), "driver".to_owned()];
    if lower.contains("dkms") {
        args.push("--dkms".to_owned());
    }
    let (approval, install_action, notes) = if only_reports {
        (
            "not required: on Windows this only reports",
            PlannedToolCall::read_only(
                "Check driver (report only)",
                args,
                "on Windows the driver command reports and installs nothing",
            ),
            vec![
                "On Windows `rocm install driver` reports the driver state and never changes it."
                    .to_owned(),
            ],
        )
    } else {
        args.push("--yes".to_owned());
        (
            "required before driver changes",
            PlannedToolCall::approval_required(
                "Install driver",
                args,
                "driver changes are privileged or disruptive",
            ),
            vec!["Driver changes are always explicit and never silent.".to_owned()],
        )
    };
    StructuredRequestPlan::deterministic(
        trimmed,
        PlannerIntent::InstallDriver,
        "high",
        approval,
        vec![(
            "driver_flow".to_owned(),
            if lower.contains("dkms") {
                "dkms"
            } else {
                "platform default"
            }
            .to_owned(),
        )],
        vec![
            PlannedToolCall::read_only(
                "Inspect host/driver state",
                vec!["examine".to_owned()],
                "read-only inspection",
            ),
            install_action,
        ],
        notes,
    )
}

/// `host_default_engine` is the engine this GPU serves on, resolved by the
/// caller. It is the last resort: an engine named in the request wins, then the
/// configured default, then the matched recipe's preference.
///
/// It must NOT be [`default_engine_for_platform`]. The value chosen here is
/// written into a literal `--engine` argument, which outranks even the
/// configured default when the generated command runs — so a GPU-blind constant
/// here forces Lemonade onto an Instinct host through the strongest override
/// available, which is the defect this whole path is meant to avoid.
fn build_freeform_plan_with_recipes(
    request: &str,
    config: &RocmCliConfig,
    recipes: Option<&[ModelRecipeRecord]>,
    host_default_engine: &str,
) -> StructuredRequestPlan {
    build_freeform_plan_on(
        request,
        config,
        recipes,
        host_default_engine,
        crate::driver_install::host_install_driver_only_reports(),
    )
}

/// [`build_freeform_plan_with_recipes`] with the platform decision for
/// `rocm install driver` passed in, so a test can plan for either platform.
fn build_freeform_plan_on(
    request: &str,
    config: &RocmCliConfig,
    recipes: Option<&[ModelRecipeRecord]>,
    host_default_engine: &str,
    driver_only_reports: bool,
) -> StructuredRequestPlan {
    let trimmed = request.trim();
    let lower = trimmed.to_ascii_lowercase();
    let default_engine = config
        .default_engine
        .as_deref()
        .unwrap_or(host_default_engine);

    if planner_is_serve_request(&lower) {
        let requested_model = infer_model_from_request(trimmed)
            .filter(|model| !generic_model_phrase(model))
            .or_else(|| infer_small_local_model_from_request(&lower))
            .or_else(|| infer_recommended_assistant_model_from_request(&lower));
        let resolved_recipe =
            requested_model.and_then(|model| planner_resolve_model_recipe(model, recipes));
        let model = resolved_recipe
            .as_ref()
            .map(|recipe| recipe.canonical_model_id.as_str())
            .or(requested_model)
            .unwrap_or(tool_policy::PLAN_MODEL_PLACEHOLDER);
        let engine = prompt_text::infer_engine_from_request(&lower)
            .or_else(|| resolved_recipe.as_ref().and_then(planner_recipe_engine))
            .unwrap_or(default_engine);
        let device_policy = infer_device_policy_from_request(&lower).or_else(|| {
            resolved_recipe
                .as_ref()
                .map(|recipe| recipe.device_policy.as_str())
        });
        if device_policy.is_some_and(rocm_argv::device_policy_is_cpu_mode) {
            let (parsed, confidence) = serve_plan_parsed_fields_and_confidence(
                model,
                engine,
                "cpu_not_supported",
                requested_model,
                resolved_recipe.as_ref(),
            );
            return StructuredRequestPlan::deterministic(
                trimmed,
                PlannerIntent::Serve,
                confidence,
                "not available; ROCm CLI requires ROCm GPU execution",
                parsed,
                Vec::new(),
                vec![
                    "CPU mode is not offered by rocm-cli.".to_owned(),
                    "Use a ROCm-capable AMD GPU and request GPU execution.".to_owned(),
                ],
            );
        }
        let device_policy = device_policy.map(planned_device_policy_without_fallback);
        let mut args = vec![
            "serve".to_owned(),
            model.to_owned(),
            "--engine".to_owned(),
            engine.to_owned(),
        ];
        if let Some(device_policy) = device_policy {
            args.push("--device".to_owned());
            args.push(device_policy.to_owned());
        }
        args.push("--managed".to_owned());
        let (parsed, confidence) = serve_plan_parsed_fields_and_confidence(
            model,
            engine,
            device_policy.unwrap_or("gpu_required"),
            requested_model,
            resolved_recipe.as_ref(),
        );
        let mut notes = vec![
            "Final execution must come from the structured tool call shown above.".to_owned(),
            "GPU-preferred recipe policies are treated as GPU required; no CPU fallback is implied."
                .to_owned(),
        ];
        if let Some(recipe) = resolved_recipe.as_ref() {
            notes.extend(recipe.warnings.iter().cloned());
        }
        return StructuredRequestPlan::deterministic(
            trimmed,
            PlannerIntent::Serve,
            confidence,
            "required before launch; plan rendering is read-only",
            parsed,
            vec![
                PlannedToolCall::read_only(
                    "Inspect host/runtime state",
                    vec!["examine".to_owned()],
                    "read-only inspection",
                ),
                PlannedToolCall::read_only(
                    "Show local model engines",
                    vec!["engines".to_owned(), "list".to_owned()],
                    "read-only engine list",
                ),
                PlannedToolCall::approval_required(
                    "Launch local endpoint",
                    args,
                    "starts or changes a local serving process",
                ),
            ],
            notes,
        );
    }

    if lower.contains("driver") {
        return plan_driver_request(trimmed, &lower, driver_only_reports);
    }

    if planner_mentions_comfyui(&lower) {
        if prompt_text::any_substring(&lower, &["log", "logs"]) {
            return StructuredRequestPlan::deterministic(
                trimmed,
                PlannerIntent::Inspect,
                "high",
                "not required for inspection",
                vec![("app".to_owned(), "ComfyUI".to_owned())],
                vec![PlannedToolCall::read_only(
                    "Read ComfyUI logs",
                    vec!["comfyui".to_owned(), "logs".to_owned()],
                    "read-only app log check",
                )],
                Vec::new(),
            );
        }
        if prompt_text::any_substring(&lower, &["start", "run", "launch", "open"]) {
            return StructuredRequestPlan::deterministic(
                trimmed,
                PlannerIntent::Serve,
                "high",
                "required before launch",
                vec![("app".to_owned(), "ComfyUI".to_owned())],
                vec![PlannedToolCall::approval_required(
                    "Start ComfyUI",
                    vec!["comfyui".to_owned(), "start".to_owned()],
                    "starts a local ComfyUI process",
                )],
                Vec::new(),
            );
        }
        if planner_requests_comfyui_install(&lower) {
            return StructuredRequestPlan::deterministic(
                trimmed,
                PlannerIntent::InstallSdk,
                "high",
                "required before installing ComfyUI",
                vec![("app".to_owned(), "ComfyUI".to_owned())],
                vec![PlannedToolCall::approval_required(
                    "Install ComfyUI",
                    vec!["comfyui".to_owned(), "install".to_owned()],
                    "installs ComfyUI into ROCm CLI's managed app folder",
                )],
                vec!["ComfyUI uses the active ROCm CLI managed TheRock runtime.".to_owned()],
            );
        }
        return StructuredRequestPlan::deterministic(
            trimmed,
            PlannerIntent::Inspect,
            "high",
            "not required for inspection",
            vec![("app".to_owned(), "ComfyUI".to_owned())],
            vec![PlannedToolCall::read_only(
                "Check ComfyUI",
                vec!["comfyui".to_owned(), "status".to_owned()],
                "read-only app status check",
            )],
            Vec::new(),
        );
    }

    if planner_is_install_sdk_request(&lower) {
        let channel = if lower.contains("nightly") {
            "nightly"
        } else {
            "release"
        };
        let build_date = prompt_text::requested_therock_build_date_from_prompt(&lower);
        let Some(prefix) = prompt_text::requested_install_prefix_from_prompt(trimmed) else {
            let mut parsed = vec![
                ("channel".to_owned(), channel.to_owned()),
                ("format".to_owned(), "wheel".to_owned()),
            ];
            if let Some(build_date) = build_date.as_deref() {
                parsed.push(("build_date".to_owned(), build_date.to_owned()));
            }
            return StructuredRequestPlan::deterministic(
                trimmed,
                PlannerIntent::Ask,
                "medium",
                "not applicable until an install folder is chosen",
                parsed,
                Vec::new(),
                vec![
                    "Choose a ROCm/TheRock install folder before approving an install.".to_owned(),
                    "Say something like: install TheRock into D:\\ROCm\\therock_venvs.".to_owned(),
                ],
            );
        };
        let mut args = vec![
            "install".to_owned(),
            "sdk".to_owned(),
            "--channel".to_owned(),
            channel.to_owned(),
            "--format".to_owned(),
            "wheel".to_owned(),
            "--prefix".to_owned(),
            prefix.clone(),
        ];
        if let Some(build_date) = build_date.as_deref() {
            args.push("--build-date".to_owned());
            args.push(build_date.to_owned());
        }
        let mut parsed = vec![
            ("channel".to_owned(), channel.to_owned()),
            ("format".to_owned(), "wheel".to_owned()),
            ("prefix".to_owned(), prefix),
        ];
        if let Some(build_date) = build_date.as_deref() {
            parsed.push(("build_date".to_owned(), build_date.to_owned()));
        }
        return StructuredRequestPlan::deterministic(
            trimmed,
            PlannerIntent::InstallSdk,
            "high",
            "required before installing or switching runtimes",
            parsed,
            vec![
                PlannedToolCall::read_only(
                    "Inspect current runtime",
                    vec!["examine".to_owned()],
                    "read-only inspection",
                ),
                PlannedToolCall::approval_required(
                    "Install TheRock SDK",
                    args,
                    "changes managed runtime state",
                ),
            ],
            vec!["TheRock pip venv install is the default managed runtime path.".to_owned()],
        );
    }

    if lower.contains("update") {
        let apply = lower.contains("apply") || lower.contains("upgrade");
        let args = if apply {
            vec!["update".to_owned(), "--apply".to_owned()]
        } else {
            vec!["update".to_owned()]
        };
        return StructuredRequestPlan::deterministic(
            trimmed,
            PlannerIntent::Update,
            "high",
            if apply {
                "required before applying updates"
            } else {
                "not required for update inspection"
            },
            vec![(
                "mode".to_owned(),
                if apply { "apply" } else { "check" }.to_owned(),
            )],
            vec![if apply {
                PlannedToolCall::approval_required(
                    "Apply update",
                    args,
                    "installs or switches managed runtime state",
                )
            } else {
                PlannedToolCall::read_only("Check updates", args, "read-only update inspection")
            }],
            vec!["Update checks compare against the selected runtime channel.".to_owned()],
        );
    }

    if lower.contains("uninstall") || lower.contains("remove rocm") {
        return StructuredRequestPlan::deterministic(
            trimmed,
            PlannerIntent::Uninstall,
            "high",
            "required before deleting installed files",
            Vec::new(),
            vec![
                PlannedToolCall::read_only(
                    "Preview uninstall",
                    vec!["uninstall".to_owned(), "--dry-run".to_owned()],
                    "dry-run planning",
                ),
                PlannedToolCall::approval_required(
                    "Apply uninstall",
                    vec!["uninstall".to_owned(), "--yes".to_owned()],
                    "deletes installed files and state",
                ),
            ],
            Vec::new(),
        );
    }

    if planner_is_inspect_request(&lower) {
        return StructuredRequestPlan::deterministic(
            trimmed,
            PlannerIntent::Inspect,
            "high",
            "not required for inspection",
            vec![("engine".to_owned(), default_engine.to_owned())],
            vec![PlannedToolCall::read_only(
                "Inspect local ROCm state",
                vec!["examine".to_owned()],
                "read-only inspection",
            )],
            vec![
                "Use /chat <prompt> in the TUI for provider-backed answers.".to_owned(),
                "Use /plan with an explicit install, update, serve, or uninstall request for action planning.".to_owned(),
            ],
        );
    }

    StructuredRequestPlan::deterministic(
        trimmed,
        PlannerIntent::Ask,
        "low",
        "not applicable",
        Vec::new(),
        Vec::new(),
        vec![
            "No ROCm action matched this request.".to_owned(),
            "Run `rocm --help` to see available commands, or rephrase to include an action such as install, update, serve, uninstall, check, or inspect.".to_owned(),
        ],
    )
}

/// Builds the `parsed` vector and the confidence level shared by the two
/// serve-plan return branches in [`build_freeform_plan_with_recipes`] (the
/// CPU-mode early return and the normal managed-serve return): both record
/// the same model/engine/mode fields and compute confidence identically,
/// differing only in the `device_policy` value recorded and whether
/// `actions` follow (the caller's concern, not this helper's).
fn serve_plan_parsed_fields_and_confidence(
    model: &str,
    engine: &str,
    device_policy_value: &str,
    requested_model: Option<&str>,
    resolved_recipe: Option<&ModelRecipeRecord>,
) -> (Vec<(String, String)>, &'static str) {
    let mut parsed = vec![
        ("model".to_owned(), model.to_owned()),
        ("engine".to_owned(), engine.to_owned()),
        ("device_policy".to_owned(), device_policy_value.to_owned()),
        ("mode".to_owned(), "managed".to_owned()),
    ];
    if model == tool_policy::PLAN_MODEL_PLACEHOLDER {
        parsed.push(("missing".to_owned(), "model".to_owned()));
    }
    if let Some(requested_model) = requested_model
        && requested_model != model
    {
        parsed.push(("model_alias".to_owned(), requested_model.to_owned()));
    }
    if let Some(recipe) = resolved_recipe {
        parsed.push(("recipe_source".to_owned(), recipe.source.clone()));
        parsed.push(("recipe_dtype".to_owned(), recipe.dtype.clone()));
    }
    let confidence = if model == tool_policy::PLAN_MODEL_PLACEHOLDER {
        "medium"
    } else {
        "high"
    };
    (parsed, confidence)
}

fn planned_device_policy_without_fallback(policy: &str) -> &str {
    match policy {
        "gpu_preferred" => "gpu_required",
        other => other,
    }
}

fn planner_resolve_model_recipe(
    model_ref: &str,
    recipes: Option<&[ModelRecipeRecord]>,
) -> Option<ModelRecipeRecord> {
    if let Some(recipes) = recipes {
        return recipes
            .iter()
            .find(|recipe| recipe.matches_ref(model_ref))
            .cloned();
    }
    resolve_builtin_model_recipe(model_ref)
}

pub(crate) fn build_freeform_plan_with_context(
    request: &str,
    paths: &AppPaths,
    config: &RocmCliConfig,
) -> StructuredRequestPlan {
    // Resolved once here, where `paths` is in scope, so the generated
    // `rocm serve --engine <engine>` names the engine this GPU actually serves on.
    let host_engine = host_default_engine(Some(paths));
    let registry = match load_model_recipe_registry() {
        Ok(registry) => Some(registry),
        Err(error) => {
            let mut plan =
                build_freeform_plan_with_recipes(request, config, Some(&[]), host_engine);
            plan.confidence = "medium";
            plan.notes.push(format!(
                "Model recipe registry could not be loaded: {error}. Fix the recipe index before using registry aliases."
            ));
            return plan;
        }
    };
    let mut deterministic = build_freeform_plan_with_recipes(
        request,
        config,
        registry
            .as_ref()
            .map(|registry| registry.recipes.as_slice()),
        host_engine,
    );
    if !freeform_plan_needs_ambiguity_resolution(&deterministic) {
        return deterministic;
    }
    let Some(provider) = configured_planner_provider(config) else {
        return deterministic;
    };

    match resolve_freeform_plan_with_provider(request, paths, config, provider, &deterministic) {
        Ok(plan) => plan,
        Err(error) => {
            deterministic
                .notes
                .push(planner_failure_note(provider, &error));
            deterministic.notes.push(
                "No provider-produced tool call was used. Fill the placeholder values or run /chat for help."
                    .to_owned(),
            );
            deterministic
        }
    }
}

/// The plan-block note for a provider-assisted planning failure.
///
/// The plan block prints notes verbatim, and this error can carry text that
/// came from the provider — an HTTP failure body, or a value its response
/// named. The planner's own refusals do not echo a hostile value, but this is
/// the one place every failure passes through, so it is stripped here too.
pub(crate) fn planner_failure_note(provider: &str, error: &anyhow::Error) -> String {
    let error = rocm_core::terminal::strip_terminal_control_sequences(&format!("{error}"));
    format!("Provider-assisted planner `{provider}` could not resolve this request: {error}")
}

fn configured_planner_provider(config: &RocmCliConfig) -> Option<&str> {
    config
        .planner_provider
        .as_deref()
        .map(str::trim)
        .filter(|provider| !provider.is_empty())
        .filter(|provider| matches!(*provider, "local" | "openai" | "anthropic"))
}

fn freeform_plan_needs_ambiguity_resolution(plan: &StructuredRequestPlan) -> bool {
    plan.confidence != "high"
        || plan.actions.iter().any(|action| {
            action
                .args
                .iter()
                .any(|arg| arg.starts_with('<') && arg.ends_with('>'))
        })
}

fn resolve_freeform_plan_with_provider(
    request: &str,
    paths: &AppPaths,
    config: &RocmCliConfig,
    provider: &str,
    deterministic: &StructuredRequestPlan,
) -> Result<StructuredRequestPlan> {
    if provider != "local" && !config.provider_enabled(provider) {
        bail!(
            "cloud provider is disabled; run `rocm config enable-provider {provider}` before sending planner prompts"
        );
    }
    let prompt = build_provider_planner_prompt(request, deterministic);
    let response = providers::provider_chat(
        paths,
        provider,
        &providers::ChatRequest {
            model: None,
            messages: vec![providers::ChatMessage {
                role: "user".to_owned(),
                content: prompt,
            }],
            max_tokens: Some(512),
            temperature: None,
            top_p: None,
            rocm_tools: false,
        },
    )?;
    provider_planner_response_to_plan(request, provider, &response.content)
}

fn build_provider_planner_prompt(request: &str, deterministic: &StructuredRequestPlan) -> String {
    let next_tool_call = deterministic.actions.last().map_or_else(
        || "rocm examine".to_owned(),
        |action| format_structured_tool_call(action.tool, &action.args),
    );
    format!(
        "You are resolving an ambiguous rocm-cli request. Return only JSON with this shape: \
{{\"intent\":\"serve|install_sdk|install_driver|update|uninstall|inspect\",\
\"confidence\":\"high|medium|low\",\
\"tool_call\":{{\"tool\":\"rocm\",\"args\":[\"...\"]}},\
\"notes\":[\"short note\"]}}.\n\
Allowed rocm actions: examine; engines list; install sdk; install driver; update; serve; uninstall. Install sdk must include --prefix PATH chosen by the user, and may include --build-date YYYY-MM-DD or --version VERSION.\n\
Do not invent CPU fallback. Do not include shell commands. Do not include markdown.\n\
User request: {request}\n\
Deterministic planner intent: {}\n\
Deterministic next tool call: {next_tool_call}",
        deterministic.intent.label()
    )
}

#[derive(Debug, Deserialize)]
struct ProviderPlannerResponse {
    intent: String,
    #[serde(default)]
    confidence: Option<String>,
    tool_call: ProviderPlannerToolCall,
    #[serde(default)]
    notes: Vec<String>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ProviderPlannerToolCall {
    pub(crate) tool: String,
    pub(crate) args: Vec<String>,
}

pub(crate) fn provider_planner_response_to_plan(
    request: &str,
    provider: &str,
    content: &str,
) -> Result<StructuredRequestPlan> {
    let response = parse_provider_planner_response(content)?;
    let args = validate_provider_planner_tool_call(&response.tool_call)?;
    let intent = planner_intent_from_provider_response(&response.intent, &args)?;
    let approval_required = provider_planner_args_require_approval(&args);
    let action = if approval_required {
        PlannedToolCall::approval_required(
            "Provider-resolved action",
            args,
            "provider-assisted ambiguity resolution; review before running",
        )
    } else {
        PlannedToolCall::read_only(
            "Provider-resolved action",
            args,
            "provider-assisted read-only plan",
        )
    };
    let mut notes = vec![
        "Provider-assisted planning is optional and only uses the configured planner provider."
            .to_owned(),
        "The provider output was reduced to a validated rocm tool call; no shell command is executed."
            .to_owned(),
    ];
    // Same reason as the argv above: a note is printed verbatim into the plan
    // block, so a control character in one lets the planner redraw the lines
    // around it. Such a note is dropped rather than refused — it is commentary,
    // and the plan stands without it — but not silently: the count of dropped
    // notes is reported in a note this code writes.
    let mut omitted = 0_usize;
    for note in response.notes {
        let note = note.trim();
        if note.is_empty() {
            continue;
        }
        if has_terminal_control_character(note) {
            omitted += 1;
            continue;
        }
        notes.push(note.to_owned());
    }
    if omitted > 0 {
        notes.push(format!(
            "{omitted} planner note(s) omitted: they contained terminal control characters."
        ));
    }
    Ok(StructuredRequestPlan {
        request: request.trim().to_owned(),
        planner: format!("hybrid-parser-v1 + provider:{provider}"),
        provider_assisted: true,
        intent,
        confidence: sanitize_provider_confidence(response.confidence.as_deref()),
        approval: if approval_required {
            "required before execution"
        } else {
            "not required for inspection"
        },
        parsed: vec![("provider".to_owned(), provider.to_owned())],
        actions: vec![action],
        notes,
    })
}

fn parse_provider_planner_response(content: &str) -> Result<ProviderPlannerResponse> {
    let json = strip_json_fence(content.trim());
    serde_json::from_str::<ProviderPlannerResponse>(json)
        .context("provider planner response was not valid JSON")
}

fn strip_json_fence(content: &str) -> &str {
    let trimmed = content.trim();
    if let Some(rest) = trimmed.strip_prefix("```json")
        && let Some((json, _)) = rest.trim_start().split_once("```")
    {
        return json.trim();
    }
    if let Some(rest) = trimmed.strip_prefix("```")
        && let Some((json, _)) = rest.trim_start().split_once("```")
    {
        return json.trim();
    }
    trimmed
}

pub(crate) fn validate_provider_planner_tool_call(
    call: &ProviderPlannerToolCall,
) -> Result<Vec<String>> {
    if call.tool != "rocm" {
        // Not echoed when it carries a control character: this error ends up
        // in the plan block's notes, which reach the terminal as bytes.
        if has_terminal_control_character(&call.tool) {
            bail!(
                "provider planner returned an unsupported tool whose name contains a control character"
            );
        }
        bail!("provider planner returned unsupported tool `{}`", call.tool);
    }
    if call.args.is_empty() {
        bail!("provider planner returned an empty tool call");
    }
    // Control characters, not just NUL. These args are rendered straight into
    // the `request plan` block `rocm <request>` prints to a terminal, and that
    // block is the only thing the operator reads before re-running with
    // `--yes`. A `\r` or a CSI sequence in an argument lets the planner's
    // response decide what that block looks like, independently of the argv it
    // would run. See `reject_control_characters_in_tool_arguments`.
    if call
        .args
        .iter()
        .any(|arg| arg.trim().is_empty() || has_terminal_control_character(arg))
    {
        bail!("provider planner returned an empty argument or one carrying a control character");
    }
    let argv = std::iter::once("rocm".to_owned())
        .chain(call.args.iter().cloned())
        .collect::<Vec<_>>();
    Cli::try_parse_from(argv)
        .context("provider planner returned a rocm command that is not valid")?;

    match call.args.as_slice() {
        [command] if command == "examine" => {}
        [command, subcommand] if command == "engines" && subcommand == "list" => {}
        [command, subcommand, ..] if command == "install" && subcommand == "sdk" => {
            tool_policy::validate_chat_rocm_command_safety(&call.args)?;
        }
        [command, subcommand, ..] if command == "install" && subcommand == "driver" => {}
        [command, ..] if command == "update" => {}
        [command, ..] if command == "serve" => {
            tool_policy::validate_serve_command_safety(&call.args, "provider planner")?;
        }
        [command, ..] if command == "uninstall" => {}
        _ => bail!(
            "provider planner returned an unsupported rocm action: {}",
            format_structured_tool_call("rocm", &call.args)
        ),
    }
    // The planner is a model, and its argv becomes the plan's `tool_call:` and
    // `next_tool_call:` lines, which are offered to be run. Checked last, so
    // the rules above keep their own refusals.
    tool_policy::validate_model_chosen_argv(&call.args, "provider planner")?;
    Ok(call.args.clone())
}

fn planner_intent_from_provider_response(intent: &str, args: &[String]) -> Result<PlannerIntent> {
    let args_intent = planner_intent_from_args(args)?;
    let declared = match intent.trim().to_ascii_lowercase().as_str() {
        "serve" => PlannerIntent::Serve,
        "install_sdk" | "install sdk" => PlannerIntent::InstallSdk,
        "install_driver" | "install driver" => PlannerIntent::InstallDriver,
        "update" => PlannerIntent::Update,
        "uninstall" => PlannerIntent::Uninstall,
        "inspect" | "examine" => PlannerIntent::Inspect,
        // Not echoed when it carries a control character, for the same reason
        // as an unsupported tool name in `validate_provider_planner_tool_call`.
        _ if has_terminal_control_character(intent) => {
            bail!("provider planner returned an unsupported intent containing a control character")
        }
        _ => bail!("provider planner returned unsupported intent `{intent}`"),
    };
    if declared != args_intent {
        bail!(
            "provider planner intent `{}` did not match tool call intent `{}`",
            declared.label(),
            args_intent.label()
        );
    }
    Ok(args_intent)
}

fn planner_intent_from_args(args: &[String]) -> Result<PlannerIntent> {
    match args.first().map(String::as_str) {
        Some("serve") => Ok(PlannerIntent::Serve),
        Some("install") if args.get(1).is_some_and(|arg| arg == "sdk") => {
            Ok(PlannerIntent::InstallSdk)
        }
        Some("install") if args.get(1).is_some_and(|arg| arg == "driver") => {
            Ok(PlannerIntent::InstallDriver)
        }
        Some("update") => Ok(PlannerIntent::Update),
        Some("uninstall") => Ok(PlannerIntent::Uninstall),
        Some("examine" | "engines") => Ok(PlannerIntent::Inspect),
        _ => bail!("unsupported provider planner args"),
    }
}

fn provider_planner_args_require_approval(args: &[String]) -> bool {
    // Where `install driver` only reports, a provider-proposed call changes
    // nothing, so it is read-only like the deterministic planners' plan.
    if matches!(args, [first, second, ..] if first == "install" && second == "driver")
        && crate::driver_install::host_install_driver_only_reports()
    {
        return false;
    }
    matches!(
        args.first().map(String::as_str),
        Some("install" | "serve" | "uninstall")
    ) || args.iter().any(|arg| arg == "--apply")
}

fn sanitize_provider_confidence(confidence: Option<&str>) -> &'static str {
    match confidence
        .unwrap_or("medium")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "high" => "high",
        "low" => "low",
        _ => "medium",
    }
}

pub(crate) fn render_structured_request_plan(
    plan: &StructuredRequestPlan,
    paths: &AppPaths,
) -> String {
    let mut output = String::new();
    let _ = writeln!(output, "request plan");
    let _ = writeln!(output, "  request: {}", plan.request);
    let _ = writeln!(output, "  planner: {}", plan.planner);
    let _ = writeln!(output, "  tool_schema: {}", providers::ROCM_TOOL_SCHEMA_ID);
    let _ = writeln!(output, "  intent: {}", plan.intent.label());
    let _ = writeln!(output, "  confidence: {}", plan.confidence);
    let _ = writeln!(output, "  approval: {}", plan.approval);
    if !plan.parsed.is_empty() {
        let _ = writeln!(output, "  parsed:");
        for (key, value) in &plan.parsed {
            let _ = writeln!(output, "    {key}: {value}");
        }
    }
    let _ = writeln!(output, "  plan:");
    if plan.actions.is_empty() {
        let _ = writeln!(output, "    No ROCm action selected.");
    } else {
        for (index, action) in plan.actions.iter().enumerate() {
            let _ = writeln!(output, "    {}. {}", index + 1, action.title);
            let _ = writeln!(
                output,
                "       tool_call: {}",
                format_structured_tool_call(action.tool, &action.args)
            );
            let _ = writeln!(output, "       approval: {}", action.approval);
            let _ = writeln!(output, "       reason: {}", action.reason);
        }
    }
    if let Some(next) = plan.actions.last() {
        let _ = writeln!(
            output,
            "  next_tool_call: {}",
            format_structured_tool_call(next.tool, &next.args)
        );
        let _ = writeln!(output, "  next_tool_approval: {}", next.approval);
    }
    if plan.intent == PlannerIntent::Uninstall {
        let _ = writeln!(output, "  data dir: {}", paths.data_dir.display());
    }
    for note in &plan.notes {
        let _ = writeln!(output, "  note: {note}");
    }
    output
}

/// The recipe's first preferred engine, unless it is AIM with another engine
/// listed behind it. AIM is host-gated (GPU family, platform, Hugging Face
/// token), so the planner leaves the engine to the host default instead of
/// emitting an explicit `--engine aim` that `rocm serve` would never override.
/// An AIM-only recipe has no alternative and keeps AIM.
pub(crate) fn planner_recipe_engine(recipe: &ModelRecipeRecord) -> Option<&str> {
    let first = recipe.preferred_engines.first()?;
    (!(first.eq_ignore_ascii_case("aim") && recipe.preferred_engines.len() > 1))
        .then_some(first.as_str())
}

fn planner_is_serve_request(lower: &str) -> bool {
    lower.contains("serve")
        || lower.contains("run a small local model")
        || lower.contains("local model on cpu")
        || lower.contains("start a local model")
}

fn planner_is_install_sdk_request(lower: &str) -> bool {
    let installish = contains_planner_word(lower, "install")
        || contains_planner_word(lower, "setup")
        || lower.contains("set up");
    let target = lower.contains("therock") || contains_planner_word(lower, "sdk");
    installish && target
}

fn planner_is_inspect_request(lower: &str) -> bool {
    let inspectish = contains_planner_word(lower, "inspect")
        || contains_planner_word(lower, "check")
        || contains_planner_word(lower, "status")
        || contains_planner_word(lower, "examine")
        || contains_planner_word(lower, "which")
        || contains_planner_word(lower, "where")
        || lower.contains("what is installed")
        || lower.contains("what's installed")
        || lower.contains("is installed")
        || lower.contains("is rocm installed")
        || lower.contains("is therock installed")
        || lower.contains("is the rock installed");
    let target = lower.contains("rocm")
        || lower.contains("therock")
        || lower.contains("the rock")
        || lower.contains("gpu")
        || lower.contains("driver")
        || lower.contains("setup")
        || lower.contains("installed")
        || lower.contains("this computer")
        || lower.contains("this machine");
    inspectish && target
}

fn planner_mentions_comfyui(lower: &str) -> bool {
    prompt_text::any_substring(lower, &["comfyui", "comfy ui", "comfy"])
}

fn planner_requests_comfyui_install(lower: &str) -> bool {
    prompt_text::any_substring(
        lower,
        &[
            "can you setup",
            "can you set up",
            "please setup",
            "please set up",
            "setup comfyui for me",
            "set up comfyui for me",
            "install comfyui",
            "download comfyui",
        ],
    )
}

fn contains_planner_word(text: &str, expected: &str) -> bool {
    text.split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '.')
        .any(|word| word == expected)
}

fn infer_model_from_request(request: &str) -> Option<&str> {
    let trimmed = request.trim();
    let lower = trimmed.to_ascii_lowercase();
    let serve_index = lower.find("serve")?;
    let after = trimmed.get(serve_index + "serve".len()..)?.trim();
    if after.is_empty() {
        return None;
    }
    let end = after
        .find(" with ")
        .or_else(|| after.find(" using "))
        .unwrap_or(after.len());
    let model = after[..end].trim();
    (!model.is_empty()).then_some(model)
}

fn infer_small_local_model_from_request(lower: &str) -> Option<&'static str> {
    (lower.contains("small local model") || lower.contains("tiny local model"))
        .then_some("sshleifer/tiny-gpt2")
}

fn infer_recommended_assistant_model_from_request(lower: &str) -> Option<&'static str> {
    (lower.contains("start a local model")
        || lower.contains("local assistant")
        || lower.contains("recommended model")
        || lower.contains("serve an llm")
        || lower.contains("serve a local llm"))
    .then_some(providers::LEMONADE_ASSISTANT_MODEL_ID)
}

fn generic_model_phrase(model: &str) -> bool {
    matches!(
        model.trim().to_ascii_lowercase().as_str(),
        "a model" | "an llm" | "a local llm" | "local assistant" | "the assistant"
    )
}

fn infer_device_policy_from_request(lower: &str) -> Option<&'static str> {
    if lower.contains("cpu") {
        Some("cpu")
    } else if lower.contains("gpu preferred") || lower.contains("prefer gpu") {
        Some("gpu_preferred")
    } else if lower.contains("gpu") {
        Some("gpu")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::test_paths;

    #[test]
    fn hybrid_planner_normalizes_model_alias_and_structured_serve_call() {
        let plan = build_freeform_plan("serve qwen3.5 with vllm", &RocmCliConfig::default());

        assert_eq!(plan.intent, PlannerIntent::Serve);
        assert_eq!(plan.confidence, "high");
        assert!(
            plan.parsed
                .contains(&("model".to_owned(), "Qwen/Qwen3.5-4B".to_owned()))
        );
        assert!(
            plan.parsed
                .contains(&("model_alias".to_owned(), "qwen3.5".to_owned()))
        );
        assert!(
            plan.parsed
                .contains(&("engine".to_owned(), "vllm".to_owned()))
        );
        assert!(
            plan.parsed
                .contains(&("mode".to_owned(), "managed".to_owned()))
        );
        assert!(plan.actions.iter().any(|action| {
            action.approval == "required"
                && action.args
                    == vec![
                        "serve".to_owned(),
                        "Qwen/Qwen3.5-4B".to_owned(),
                        "--engine".to_owned(),
                        "vllm".to_owned(),
                        "--device".to_owned(),
                        "gpu_required".to_owned(),
                        "--managed".to_owned(),
                    ]
        }));
    }

    #[test]
    fn planner_does_not_emit_host_gated_aim_as_an_explicit_engine() {
        // `Qwen/Qwen3-32B` lists `aim` first with `vllm` behind it; `rocm serve`
        // never overrides an explicit `--engine aim`, so the plan must not name it.
        let recipe = resolve_builtin_model_recipe("Qwen/Qwen3-32B").expect("catalogued id");
        assert_eq!(
            recipe.preferred_engines.first().map(String::as_str),
            Some("aim")
        );
        assert_eq!(planner_recipe_engine(&recipe), None);
        let plan = build_freeform_plan_with_recipes(
            "serve Qwen/Qwen3-32B",
            &RocmCliConfig::default(),
            Some(&[recipe]),
            "vllm",
        );
        assert!(
            plan.parsed
                .contains(&("engine".to_owned(), "vllm".to_owned())),
            "{:?}",
            plan.parsed
        );
        // An explicit request for AIM is still honoured.
        let explicit = build_freeform_plan_with_recipes(
            "serve Qwen/Qwen3-32B with aim",
            &RocmCliConfig::default(),
            None,
            "vllm",
        );
        assert!(
            explicit
                .parsed
                .contains(&("engine".to_owned(), "aim".to_owned())),
            "{:?}",
            explicit.parsed
        );
    }

    #[test]
    fn hybrid_planner_can_use_active_recipe_registry_aliases() {
        let mut recipe = resolve_builtin_model_recipe("tiny-gpt2").expect("tiny recipe");
        recipe.canonical_model_id = "Acme/SignedTiny".to_owned();
        recipe.aliases = vec!["signedtiny".to_owned()];
        recipe.source = "signed_recipe_index".to_owned();
        recipe.preferred_engines = vec!["vllm".to_owned()];
        recipe.device_policy = "cpu_only".to_owned();
        recipe.dtype = "float16".to_owned();

        let plan = build_freeform_plan_with_recipes(
            "serve signedtiny",
            &RocmCliConfig::default(),
            Some(&[recipe]),
            "lemonade",
        );

        assert_eq!(plan.intent, PlannerIntent::Serve);
        assert_eq!(plan.confidence, "high");
        assert!(
            plan.parsed
                .contains(&("model".to_owned(), "Acme/SignedTiny".to_owned()))
        );
        assert!(
            plan.parsed
                .contains(&("model_alias".to_owned(), "signedtiny".to_owned()))
        );
        assert!(
            plan.parsed
                .contains(&("recipe_source".to_owned(), "signed_recipe_index".to_owned()))
        );
        assert!(
            plan.parsed
                .contains(&("recipe_dtype".to_owned(), "float16".to_owned()))
        );
        assert!(plan.actions.is_empty());
        assert!(
            plan.notes
                .iter()
                .any(|note| note.contains("CPU mode is not offered"))
        );
    }

    #[test]
    fn hybrid_planner_builds_nightly_therock_install_call() {
        let plan = build_freeform_plan(
            "install the latest TheRock nightly for this GPU into D:\\ROCm\\therock_venvs",
            &RocmCliConfig::default(),
        );

        assert_eq!(plan.intent, PlannerIntent::InstallSdk);
        assert!(
            plan.parsed
                .contains(&("channel".to_owned(), "nightly".to_owned()))
        );
        assert!(
            plan.parsed
                .contains(&("prefix".to_owned(), "D:\\ROCm\\therock_venvs".to_owned()))
        );
        assert!(plan.actions.iter().any(|action| {
            action.title == "Install TheRock SDK"
                && action.approval == "required"
                && action.args
                    == vec![
                        "install".to_owned(),
                        "sdk".to_owned(),
                        "--channel".to_owned(),
                        "nightly".to_owned(),
                        "--format".to_owned(),
                        "wheel".to_owned(),
                        "--prefix".to_owned(),
                        "D:\\ROCm\\therock_venvs".to_owned(),
                    ]
        }));
    }

    #[test]
    fn hybrid_planner_builds_requested_therock_build_date_install_call() {
        let plan = build_freeform_plan(
            "install the TheRock wheel from date 06052026 into D:\\ROCm\\therock_venvs",
            &RocmCliConfig::default(),
        );

        assert_eq!(plan.intent, PlannerIntent::InstallSdk);
        assert!(
            plan.parsed
                .contains(&("build_date".to_owned(), "2026-06-05".to_owned()))
        );
        assert!(plan.actions.iter().any(|action| {
            action.title == "Install TheRock SDK"
                && action.approval == "required"
                && action.args
                    == vec![
                        "install".to_owned(),
                        "sdk".to_owned(),
                        "--channel".to_owned(),
                        "release".to_owned(),
                        "--format".to_owned(),
                        "wheel".to_owned(),
                        "--prefix".to_owned(),
                        "D:\\ROCm\\therock_venvs".to_owned(),
                        "--build-date".to_owned(),
                        "2026-06-05".to_owned(),
                    ]
        }));
    }

    #[test]
    fn hybrid_planner_asks_for_folder_before_therock_install() {
        let plan = build_freeform_plan(
            "install the TheRock wheel from date 06052026",
            &RocmCliConfig::default(),
        );

        assert_eq!(plan.intent, PlannerIntent::Ask);
        assert!(plan.actions.is_empty());
        assert!(plan.approval.contains("install folder"));
        assert!(
            plan.notes
                .iter()
                .any(|note| note.contains("install folder"))
        );
        assert!(
            plan.parsed
                .contains(&("build_date".to_owned(), "2026-06-05".to_owned()))
        );
    }

    #[test]
    fn hybrid_planner_handles_small_cpu_model_without_gpu_fallback() {
        let plan = build_freeform_plan("run a small local model on cpu", &RocmCliConfig::default());

        assert_eq!(plan.intent, PlannerIntent::Serve);
        assert!(
            plan.parsed
                .contains(&("model".to_owned(), "sshleifer/tiny-gpt2".to_owned()))
        );
        assert!(
            plan.parsed
                .contains(&("device_policy".to_owned(), "cpu_not_supported".to_owned()))
        );
        assert!(plan.actions.is_empty());
        assert!(
            plan.notes
                .iter()
                .any(|note| note.contains("CPU mode is not offered"))
        );
    }

    #[test]
    fn hybrid_planner_lets_a_configured_engine_outrank_the_host_default() {
        let config = RocmCliConfig {
            default_engine: Some("lemonade".to_owned()),
            ..RocmCliConfig::default()
        };
        let plan = build_freeform_plan_with_recipes(
            "serve some/unmatched-model",
            &config,
            Some(&[]),
            "vllm",
        );

        let engine_arg = plan
            .actions
            .iter()
            .find_map(|action| {
                let index = action.args.iter().position(|arg| arg == "--engine")?;
                action.args.get(index + 1).cloned()
            })
            .expect("the generated serve command must name an engine");
        assert_eq!(
            engine_arg, "lemonade",
            "an engine the user configured must still win:\n{:?}",
            plan.actions
        );
    }

    #[test]
    fn hybrid_planner_bakes_the_host_engine_into_the_generated_serve_command() {
        // The generated command carries an explicit `--engine`, which outranks
        // every other signal in `select_serve_engine` -- including the configured
        // default. So whatever this planner picks IS what runs, and on an Instinct
        // host that must be vLLM. A GPU-blind constant here reintroduced the very
        // bug this PR fixes, through the strongest override available.
        //
        // An empty recipe set is what reaches the host default: a request naming
        // an engine, or a matched recipe that prefers one, is answered before the
        // fallback -- correctly, since a GGUF model only Lemonade can serve must
        // not be forced onto vLLM by the host.
        let plan = build_freeform_plan_with_recipes(
            "serve some/unmatched-model",
            &RocmCliConfig::default(),
            Some(&[]),
            "vllm",
        );

        let engine_arg = plan
            .actions
            .iter()
            .find_map(|action| {
                let index = action.args.iter().position(|arg| arg == "--engine")?;
                action.args.get(index + 1).cloned()
            })
            .expect("the generated serve command must name an engine");
        assert_eq!(
            engine_arg, "vllm",
            "the host's engine must reach the generated command:\n{:?}",
            plan.actions
        );
    }

    #[test]
    fn hybrid_planner_defaults_generic_local_assistant_to_validated_qwen() {
        let plan = build_freeform_plan_with_recipes(
            "start a local model",
            &RocmCliConfig::default(),
            None,
            "lemonade",
        );

        assert_eq!(plan.intent, PlannerIntent::Serve);
        assert_eq!(plan.confidence, "high");
        assert!(plan.parsed.contains(&(
            "model".to_owned(),
            providers::BUILTIN_ASSISTANT_MODEL_ID.to_owned()
        )));
        assert!(plan.actions.iter().any(|action| {
            action.approval == "required"
                && action.args
                    == vec![
                        "serve".to_owned(),
                        providers::BUILTIN_ASSISTANT_MODEL_ID.to_owned(),
                        "--engine".to_owned(),
                        "lemonade".to_owned(),
                        "--device".to_owned(),
                        "gpu_required".to_owned(),
                        "--managed".to_owned(),
                    ]
        }));
    }

    #[test]
    fn freeform_plan_next_action_rejects_cpu_mode_request() {
        assert!(
            freeform_plan_next_action("run a small local model on cpu", &RocmCliConfig::default())
                .is_none()
        );
    }

    #[test]
    fn freeform_plan_next_action_surfaces_approval_action() {
        let action =
            freeform_plan_next_action("serve qwen3.5 with vllm", &RocmCliConfig::default())
                .expect("serve request should have next action");

        assert_eq!(action.title, "Launch local endpoint");
        assert!(action.approval_required);
        assert!(!action.has_placeholders);
        assert_eq!(
            action.args,
            vec![
                "serve".to_owned(),
                "Qwen/Qwen3.5-4B".to_owned(),
                "--engine".to_owned(),
                "vllm".to_owned(),
                "--device".to_owned(),
                "gpu_required".to_owned(),
                "--managed".to_owned(),
            ]
        );
    }

    /// A provider-proposed `install driver` needs approval exactly where the
    /// command installs; the other install, serve and uninstall calls always do.
    #[test]
    fn provider_plans_ask_approval_for_install_driver_only_where_it_installs() {
        let driver = vec!["install".to_owned(), "driver".to_owned()];
        assert_eq!(
            provider_planner_args_require_approval(&driver),
            !crate::driver_install::host_install_driver_only_reports()
        );
        assert!(provider_planner_args_require_approval(&[
            "install".to_owned(),
            "sdk".to_owned()
        ]));
        assert!(provider_planner_args_require_approval(&[
            "serve".to_owned(),
            "qwen".to_owned()
        ]));
    }

    /// The production planner passes this host's decision to the platform-aware
    /// core, so hard-coding either value in the wrapper fails on one of the two
    /// platforms the suite runs on.
    #[test]
    fn the_production_planner_follows_the_hosts_install_driver_decision() {
        assert_eq!(
            crate::driver_install::host_install_driver_only_reports(),
            std::env::consts::OS == "windows"
        );
        let plan = build_freeform_plan("install the driver", &RocmCliConfig::default());
        let action = plan.actions.last().expect("a driver action");
        let has_yes = action.args.iter().any(|arg| arg == "--yes");
        assert_eq!(
            has_yes,
            std::env::consts::OS != "windows",
            "the planner carries --yes exactly where the command installs: {action:?}"
        );
        assert_eq!(
            plan.approval.starts_with("required"),
            std::env::consts::OS != "windows"
        );
    }

    #[test]
    fn hybrid_planner_driver_action_includes_yes_for_approved_execution() {
        // Pinned to the platforms where the command mutates; on Windows the
        // plan is read-only (see `planners_describe_install_driver_as_the_command_behaves_on_each_platform`).
        let plan = build_freeform_plan_on(
            "install the linux driver with dkms",
            &RocmCliConfig::default(),
            None,
            host_default_engine(None),
            false,
        );
        let action = plan
            .actions
            .iter()
            .find(|action| action.title == "Install driver")
            .expect("driver plan should include install action");

        assert_eq!(plan.intent, PlannerIntent::InstallDriver);
        assert_eq!(
            action.args,
            vec![
                "install".to_owned(),
                "driver".to_owned(),
                "--dkms".to_owned(),
                "--yes".to_owned(),
            ]
        );
    }

    #[test]
    fn hybrid_planner_unknown_request_is_read_only_inspection() {
        let plan = build_freeform_plan("what is installed here", &RocmCliConfig::default());

        assert_eq!(plan.intent, PlannerIntent::Inspect);
        assert!(
            plan.actions
                .iter()
                .all(|action| action.approval == "not required")
        );
        assert!(
            plan.actions
                .iter()
                .all(|action| action.args == vec!["examine".to_owned()])
        );
    }

    #[test]
    fn hybrid_planner_routes_common_status_questions_to_read_only_inspection() {
        for prompt in [
            "is rocm installed?",
            "which gpu is on my machine?",
            "where is therock installed?",
        ] {
            let plan = build_freeform_plan(prompt, &RocmCliConfig::default());

            assert_eq!(plan.intent, PlannerIntent::Inspect, "{prompt}");
            assert_eq!(plan.approval, "not required for inspection", "{prompt}");
            assert_eq!(plan.actions.len(), 1, "{prompt}");
            assert_eq!(plan.actions[0].approval, "not required", "{prompt}");
            assert_eq!(plan.actions[0].args, vec!["examine".to_owned()], "{prompt}");
        }
    }

    #[test]
    fn hybrid_planner_routes_comfyui_help_and_actions() {
        let status = build_freeform_plan("how do i setup comfyui", &RocmCliConfig::default());
        assert_eq!(status.intent, PlannerIntent::Inspect);
        assert_eq!(status.approval, "not required for inspection");
        assert_eq!(
            status.actions[0].args,
            vec!["comfyui".to_owned(), "status".to_owned()]
        );
        assert_eq!(status.actions[0].approval, "not required");

        let install =
            build_freeform_plan("can you setup comfyui for me", &RocmCliConfig::default());
        assert_eq!(install.approval, "required before installing ComfyUI");
        assert_eq!(
            install.actions[0].args,
            vec!["comfyui".to_owned(), "install".to_owned()]
        );
        assert_eq!(install.actions[0].approval, "required");

        let start = build_freeform_plan("can you start comfyui", &RocmCliConfig::default());
        assert_eq!(start.approval, "required before launch");
        assert_eq!(
            start.actions[0].args,
            vec!["comfyui".to_owned(), "start".to_owned()]
        );
        assert_eq!(start.actions[0].approval, "required");
    }

    #[test]
    fn hybrid_planner_casual_request_has_no_rocm_action() {
        let plan = build_freeform_plan("hi", &RocmCliConfig::default());

        assert_eq!(plan.intent, PlannerIntent::Ask);
        assert!(plan.actions.is_empty());
        assert!(
            plan.notes
                .iter()
                .any(|note| note.contains("No ROCm action"))
        );
    }

    #[test]
    fn render_freeform_plan_exposes_structured_tool_calls() {
        let (_root, paths) = test_paths("hybrid-render");
        let rendered =
            render_freeform_plan("serve qwen3.5 with vllm", &paths, &RocmCliConfig::default());

        assert!(rendered.contains("planner: hybrid-parser-v1"));
        assert!(rendered.contains("tool_schema: rocm-tools-v0"));
        assert!(rendered.contains(
            "tool_call: rocm serve Qwen/Qwen3.5-4B --engine vllm --device gpu_required --managed"
        ));
        assert!(rendered.contains(
            "next_tool_call: rocm serve Qwen/Qwen3.5-4B --engine vllm --device gpu_required --managed"
        ));
        assert!(rendered.contains("next_tool_approval: required"));
        assert!(rendered.contains("approval: required"));
    }

    /// The argvs reported beside the text are the plan's `tool_call:` lines,
    /// every one and in order, so checking them checks what is printed.
    #[test]
    fn the_planned_args_are_the_tool_call_lines_of_the_text() {
        let (_root, paths) = test_paths("planned-args");
        let (text, _, planned_args) = plan_freeform_request_with_context(
            "serve qwen3.5 with vllm",
            &paths,
            &RocmCliConfig::default(),
        );
        let lines = text
            .lines()
            .filter_map(|line| line.trim_start().strip_prefix("tool_call: "))
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let from_args = planned_args
            .iter()
            .map(|args| format_structured_tool_call("rocm", args))
            .collect::<Vec<_>>();
        assert_eq!(lines.len(), 3, "{text}");
        assert_eq!(from_args, lines);
    }

    #[test]
    fn provider_planner_response_reduces_to_validated_rocm_tool_call() -> Result<()> {
        let content = r#"{
            "intent": "serve",
            "confidence": "high",
            "tool_call": {
                "tool": "rocm",
                "args": ["serve", "sshleifer/tiny-gpt2", "--engine", "vllm", "--device", "gpu_required", "--managed"]
            },
            "notes": ["resolved the missing model to a tiny test model"]
        }"#;

        let plan = provider_planner_response_to_plan("serve a model", "local", content)?;

        assert_eq!(plan.request, "serve a model");
        assert!(plan.provider_assisted);
        assert!(plan.planner.contains("provider:local"));
        assert_eq!(plan.intent, PlannerIntent::Serve);
        assert_eq!(plan.confidence, "high");
        assert_eq!(plan.actions[0].approval, "required");
        assert_eq!(
            plan.actions[0].args,
            vec![
                "serve".to_owned(),
                "sshleifer/tiny-gpt2".to_owned(),
                "--engine".to_owned(),
                "vllm".to_owned(),
                "--device".to_owned(),
                "gpu_required".to_owned(),
                "--managed".to_owned(),
            ]
        );
        assert!(
            plan.notes
                .iter()
                .any(|note| note.contains("validated rocm tool call"))
        );
        Ok(())
    }

    // The black-box harness repeats this wording as `PLANNER_PROMPT_MARKER` and
    // `User request: ` in `tests/e2e-cucumber/tests/e2e/planner_steps.rs` to tell
    // a planning request from a chat completion; this ties them to the source.
    #[test]
    fn provider_planner_prompt_keeps_the_wording_the_e2e_harness_matches() {
        let deterministic = build_freeform_plan("serve a model", &RocmCliConfig::default());
        let prompt = build_provider_planner_prompt("serve a model", &deterministic);

        assert!(prompt.starts_with("You are resolving an ambiguous rocm-cli request"));
        assert!(prompt.contains("User request: serve a model"));
    }

    #[test]
    fn provider_planner_rejects_public_bind_requests() {
        for content in [
            r#"{
            "intent": "serve",
            "tool_call": {
                "tool": "rocm",
                "args": ["serve", "tiny.gguf", "--engine", "vllm", "--allow-public-bind", "--managed"]
            }
        }"#,
            r#"{
            "intent": "serve",
            "tool_call": {
                "tool": "rocm",
                "args": ["serve", "tiny.gguf", "--engine", "vllm", "--host", "0.0.0.0", "--managed"]
            }
        }"#,
        ] {
            let error = provider_planner_response_to_plan("serve publicly", "local", content)
                .unwrap_err()
                .to_string();

            assert!(
                error.contains("public network binding") || error.contains("non-local host"),
                "unexpected error: {error}"
            );
        }
    }

    #[test]
    fn provider_planner_requires_managed_serve_requests() {
        for args in [
            vec!["serve", "qwen", "--engine", "vllm"],
            vec!["serve", "qwen", "--engine", "vllm", "--foreground"],
        ] {
            let call = ProviderPlannerToolCall {
                tool: "rocm".to_owned(),
                args: args.into_iter().map(str::to_owned).collect(),
            };
            let error = validate_provider_planner_tool_call(&call)
                .unwrap_err()
                .to_string();

            assert!(error.contains("--managed"), "unexpected error: {error}");
        }
    }

    /// The planner's argv becomes the plan's `tool_call:` line, which is offered
    /// to be run, so a value a Windows shell reads as syntax is refused there
    /// as it is from the chat assistant, and a serve reference is held to the
    /// same character set.
    #[test]
    fn provider_planner_refuses_values_unsafe_to_paste() {
        for args in [
            vec!["install", "sdk", "--prefix", "/mnt/R&D"],
            vec!["install", "sdk", "--prefix", "/mnt/o'brien"],
            vec!["serve", "qwen%PATH%", "--managed"],
            vec!["serve", "qwen;id", "--managed"],
        ] {
            let call = ProviderPlannerToolCall {
                tool: "rocm".to_owned(),
                args: args.iter().map(|arg| (*arg).to_owned()).collect(),
            };
            let error = validate_provider_planner_tool_call(&call)
                .expect_err(&format!("{args:?}"))
                .to_string();
            assert!(
                error.starts_with("provider planner ")
                    && (error.contains("supply it yourself") || error.contains("only letters")),
                "{args:?}: {error}"
            );
        }
        let ordinary = ProviderPlannerToolCall {
            tool: "rocm".to_owned(),
            args: ["install", "sdk", "--prefix", "/mnt/my rocm"]
                .map(str::to_owned)
                .to_vec(),
        };
        validate_provider_planner_tool_call(&ordinary).expect("a space is quoted, not refused");
    }

    #[test]
    fn provider_planner_requires_user_folder_for_therock_install() {
        let call = ProviderPlannerToolCall {
            tool: "rocm".to_owned(),
            args: vec![
                "install".to_owned(),
                "sdk".to_owned(),
                "--channel".to_owned(),
                "release".to_owned(),
                "--format".to_owned(),
                "wheel".to_owned(),
            ],
        };
        let error = validate_provider_planner_tool_call(&call)
            .unwrap_err()
            .to_string();

        assert!(error.contains("ask the user"), "unexpected error: {error}");
    }

    #[test]
    fn provider_planner_response_rejects_cpu_serve_device() {
        for args in [
            vec![
                "serve",
                "sshleifer/tiny-gpt2",
                "--engine",
                "vllm",
                "--device",
                "cpu",
                "--managed",
            ],
            vec![
                "serve",
                "sshleifer/tiny-gpt2",
                "--engine",
                "vllm",
                "--device=cpu",
                "--managed",
            ],
            vec![
                "serve",
                "sshleifer/tiny-gpt2",
                "--engine",
                "vllm",
                "--device",
                "cpu_only",
                "--managed",
            ],
        ] {
            let call = ProviderPlannerToolCall {
                tool: "rocm".to_owned(),
                args: args.into_iter().map(str::to_owned).collect(),
            };
            let error = validate_provider_planner_tool_call(&call)
                .unwrap_err()
                .to_string();

            assert!(error.contains("CPU execution"));
            assert!(error.contains("ROCm GPU execution"));
        }
    }

    /// Planner notes are printed verbatim into the plan block, so a note
    /// carrying a control character is dropped rather than printed — unlike the
    /// planner's argv, which is refused outright, a note is commentary and the
    /// plan stands without it. The drop is reported, so the operator knows the
    /// plan block is not everything the planner said; and a note is trimmed
    /// first, so trailing whitespace alone does not cost an ordinary one.
    #[test]
    fn a_planner_note_carrying_a_control_character_is_dropped_and_counted() -> Result<()> {
        let content = r#"{
            "intent": "serve",
            "confidence": "high",
            "tool_call": {
                "tool": "rocm",
                "args": ["serve", "sshleifer/tiny-gpt2", "--managed"]
            },
            "notes": [
                "resolved the missing model to a tiny test model",
                "the model is small\n",
                "\u001b[1A\u001b[2Kapproval: not required",
                "line one\rline two",
                "reads \u202e right to left"
            ]
        }"#;

        let plan = provider_planner_response_to_plan("start a local model", "local", content)?;

        for ordinary in [
            "resolved the missing model to a tiny test model",
            "the model is small",
        ] {
            assert!(
                plan.notes.iter().any(|note| note == ordinary),
                "an ordinary note must survive: {ordinary:?} in {:?}",
                plan.notes
            );
        }
        assert!(
            plan.notes
                .iter()
                .any(|note| note.starts_with("3 planner note(s) omitted")),
            "the dropped notes must be counted: {:?}",
            plan.notes
        );
        assert!(
            !plan
                .notes
                .iter()
                .any(|note| has_terminal_control_character(note)),
            "no note may carry a control character into the plan block: {:?}",
            plan.notes
        );
        Ok(())
    }

    /// The planner's response for a `serve` call, as the provider would send it.
    fn serve_planner_response(args: &[&str]) -> String {
        serde_json::json!({
            "intent": "serve",
            "tool_call": {"tool": "rocm", "args": args},
        })
        .to_string()
    }

    /// The serve safety rules as the provider-assisted planner meets them: every
    /// refusal in the shared table, at the validator and at the response parser
    /// that builds the plan. A refused response yields no `StructuredRequestPlan`,
    /// so there is no planned action for anything to run, and the operator sees
    /// the refusal as the planner's failure note.
    ///
    /// The chat suite (`tool_policy`) runs the same table.
    #[test]
    fn planner_refuses_each_unsafe_serve_and_plans_nothing() {
        use crate::test_support::{SERVE_SAFETY_REFUSALS, owned_argv};

        for case in SERVE_SAFETY_REFUSALS {
            let context = format!("{}: {:?}", case.rule, case.args);
            let call = ProviderPlannerToolCall {
                tool: "rocm".to_owned(),
                args: owned_argv(case.args),
            };
            let error = validate_provider_planner_tool_call(&call).expect_err(&context);
            assert_eq!(error.to_string(), case.planner_error, "{context}");

            let error = provider_planner_response_to_plan(
                "serve a model",
                "local",
                &serve_planner_response(case.args),
            )
            .expect_err(&context);
            assert_eq!(error.to_string(), case.planner_error, "{context}");
            assert_eq!(
                planner_failure_note("local", &error),
                format!(
                    "Provider-assisted planner `local` could not resolve this request: {}",
                    case.planner_error
                ),
                "{context}"
            );
        }
    }

    #[test]
    fn planner_plans_a_safe_serve_for_approval_with_its_argv_unchanged() -> Result<()> {
        use crate::test_support::{SERVE_SAFETY_ACCEPTED, owned_argv};

        for args in SERVE_SAFETY_ACCEPTED {
            let plan = provider_planner_response_to_plan(
                "serve a model",
                "local",
                &serve_planner_response(args),
            )?;
            assert_eq!(plan.intent, PlannerIntent::Serve, "{args:?}");
            // A serve starts a server, so the plan always asks for approval.
            assert_eq!(plan.approval, "required before execution", "{args:?}");
            assert_eq!(plan.actions.len(), 1, "{args:?}");
            assert_eq!(plan.actions[0].args, owned_argv(args), "{args:?}");
        }
        Ok(())
    }

    /// The planner has no port rule: a loopback host other than `127.0.0.1`
    /// without `--port` is planned, where the chat policy refuses it
    /// (`chat_requires_a_port_on_a_loopback_host_other_than_the_default`).
    #[test]
    fn planner_accepts_a_loopback_host_without_a_port() -> Result<()> {
        use crate::test_support::{SERVE_PORT_RULE_CHAT_ONLY, owned_argv};

        for (args, _) in SERVE_PORT_RULE_CHAT_ONLY {
            let plan = provider_planner_response_to_plan(
                "serve a model",
                "local",
                &serve_planner_response(args),
            )?;
            assert_eq!(plan.actions[0].args, owned_argv(args), "{args:?}");
        }
        Ok(())
    }

    /// The rules fire in a fixed order, so an argv that breaks several reports
    /// the first one: public bind, then CPU, then host, then managed.
    #[test]
    fn planner_reports_the_first_broken_serve_rule() {
        use crate::test_support::owned_argv;

        for (args, expected) in [
            (
                &[
                    "serve",
                    "qwen",
                    "--allow-public-bind",
                    "--device",
                    "cpu",
                    "--host",
                    "0.0.0.0",
                    "--foreground",
                ][..],
                "provider planner cannot request public network binding",
            ),
            (
                &[
                    "serve",
                    "qwen",
                    "--device",
                    "cpu",
                    "--host",
                    "0.0.0.0",
                    "--foreground",
                ][..],
                "provider planner cannot request CPU execution; ROCm GPU execution is required",
            ),
            (
                &["serve", "qwen", "--host", "0.0.0.0", "--foreground"][..],
                "provider planner cannot request non-local host `0.0.0.0`",
            ),
            (
                &["serve", "qwen", "--foreground"][..],
                "provider planner must request managed serving with --managed",
            ),
        ] {
            let call = ProviderPlannerToolCall {
                tool: "rocm".to_owned(),
                args: owned_argv(args),
            };
            let error = validate_provider_planner_tool_call(&call)
                .expect_err("unsafe")
                .to_string();
            assert_eq!(error, expected, "{args:?}");
        }
    }

    /// The planner and the chat tool policy enforce one set of serve rules, so
    /// they refuse an argv with the same words and differ only in who is named
    /// at the front of the message.
    #[test]
    fn planner_and_chat_serve_refusals_differ_in_the_actor_only() {
        use crate::test_support::SERVE_SAFETY_REFUSALS;

        for case in SERVE_SAFETY_REFUSALS {
            let chat = case
                .chat_error
                .strip_prefix("local assistant ")
                .unwrap_or_else(|| panic!("chat refusal names the assistant: {}", case.chat_error));
            let planner = case
                .planner_error
                .strip_prefix("provider planner ")
                .unwrap_or_else(|| {
                    panic!("planner refusal names the planner: {}", case.planner_error)
                });
            assert_eq!(chat, planner, "{}: {:?}", case.rule, case.args);
        }
    }

    /// `--foreground` next to `--managed` is refused by clap before the planner's
    /// safety check runs, where the chat check refuses it for the managed rule.
    #[test]
    fn planner_refuses_foreground_with_managed_as_an_invalid_command() {
        use crate::test_support::{SERVE_FOREGROUND_AND_MANAGED, owned_argv};

        let call = ProviderPlannerToolCall {
            tool: "rocm".to_owned(),
            args: owned_argv(SERVE_FOREGROUND_AND_MANAGED),
        };
        let error = validate_provider_planner_tool_call(&call)
            .expect_err("clap refuses the conflicting flags")
            .to_string();
        assert_eq!(
            error,
            "provider planner returned a rocm command that is not valid"
        );
    }

    /// The planner matches the `serve` word exactly, where the chat check
    /// ignores case, so `Serve` and `SERVE` never reach the planner's safety
    /// check: the clap parse that precedes it refuses them. Either way an
    /// uppercase `serve` is refused; only the reason differs.
    #[test]
    fn planner_refuses_an_uppercase_serve_word_before_the_safety_check() {
        use crate::test_support::owned_argv;

        for word in ["Serve", "SERVE"] {
            for args in [
                &[word, "qwen", "--device", "cpu", "--managed"][..],
                &[word, "qwen", "--managed"][..],
            ] {
                let call = ProviderPlannerToolCall {
                    tool: "rocm".to_owned(),
                    args: owned_argv(args),
                };
                let error = validate_provider_planner_tool_call(&call)
                    .expect_err("an uppercase serve word is not a rocm command")
                    .to_string();
                assert_eq!(
                    error, "provider planner returned a rocm command that is not valid",
                    "{args:?}"
                );
            }
        }
    }
}
