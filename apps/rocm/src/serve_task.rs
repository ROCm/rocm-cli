// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Which engines may serve a model, by the model's task: `rocm serve`'s
//! refusal to hand a speech-to-text model to an engine that does not
//! advertise that task, and the command it names instead. Called from
//! [`crate::serve_cmd`] before the GPU gate, so the reason shows on any host.

use anyhow::{Context, Result, bail};
use rocm_core::{AppPaths, ModelRecipeRecord};
use rocm_engine_protocol::{EngineCapabilities, EngineMethod};

use crate::engine_ipc::engine_request;

/// Refuse to hand `engine` a model whose task it does not advertise.
///
/// The engine's own capabilities decide, so an external plugin that predates
/// tasks — and therefore reports chat only — is refused here too, rather than
/// being launched with a model it would treat as a chat model.
pub(crate) fn ensure_engine_serves_task(
    paths: &AppPaths,
    engine: &str,
    task: rocm_core::ModelTask,
    model: &str,
    recipe: Option<&ModelRecipeRecord>,
) -> Result<()> {
    let capabilities = engine_request::<_, EngineCapabilities>(
        Some(paths),
        engine,
        EngineMethod::Capabilities,
        &serde_json::json!({}),
    )
    .with_context(|| format!("failed to read the capabilities of engine `{engine}`"))?;
    if capabilities.serves(task) {
        return Ok(());
    }
    bail!("{}", unsupported_task_message(engine, task, model, recipe))
}

fn unsupported_task_message(
    engine: &str,
    task: rocm_core::ModelTask,
    model: &str,
    recipe: Option<&ModelRecipeRecord>,
) -> String {
    let kind = task.display_name();
    let alternative = recipe.and_then(|recipe| {
        recipe
            .preferred_engines
            .iter()
            .find(|candidate| !candidate.eq_ignore_ascii_case(engine))
    });
    match alternative {
        Some(alternative) => format!(
            "`{model}` is a {kind} model, which the {engine} engine cannot serve; \
             serve it with `rocm serve {model} --engine {alternative}`"
        ),
        None => format!("`{model}` is a {kind} model, which the {engine} engine cannot serve"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rocm_core::resolve_builtin_model_recipe;

    #[test]
    fn a_speech_to_text_model_is_refused_by_an_engine_that_only_serves_chat() {
        let recipe = resolve_builtin_model_recipe("whisper").expect("whisper recipe");
        assert_eq!(
            recipe.model_task().expect("valid task"),
            rocm_core::ModelTask::Transcription
        );
        let root = std::env::temp_dir().join(format!(
            "rocm-serve-task-check-{}",
            rocm_core::unix_time_millis()
        ));
        let paths = AppPaths {
            config_dir: root.join("config"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
        };

        let error = ensure_engine_serves_task(
            &paths,
            "vllm",
            rocm_core::ModelTask::Transcription,
            "whisper",
            Some(&recipe),
        )
        .expect_err("vLLM advertises chat only")
        .to_string();
        assert_eq!(
            error,
            "`whisper` is a speech-to-text model, which the vllm engine cannot serve; \
             serve it with `rocm serve whisper --engine lemonade`"
        );
        // The named remedy passes this same check; the e2e scenario
        // `@id:speech-to-text-model-refused-by-chat-only-engine` runs it.
        ensure_engine_serves_task(
            &paths,
            "lemonade",
            rocm_core::ModelTask::Transcription,
            "whisper",
            Some(&recipe),
        )
        .expect("Lemonade advertises speech-to-text");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn unsupported_task_message_offers_no_engine_when_the_recipe_names_none_other() {
        // A recipe whose only preferred engine is the one refusing it has no
        // other engine to name; naming the same engine would be a remedy that
        // cannot clear the refusal.
        let mut recipe = resolve_builtin_model_recipe("whisper").expect("whisper recipe");
        recipe.preferred_engines = vec!["lemonade".to_owned()];
        assert_eq!(
            unsupported_task_message(
                "lemonade",
                rocm_core::ModelTask::Transcription,
                "whisper",
                Some(&recipe)
            ),
            "`whisper` is a speech-to-text model, which the lemonade engine cannot serve"
        );
        assert_eq!(
            unsupported_task_message(
                "lemonade",
                rocm_core::ModelTask::Transcription,
                "custom-asr",
                None
            ),
            "`custom-asr` is a speech-to-text model, which the lemonade engine cannot serve"
        );
    }
}
