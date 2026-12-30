// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The launch arguments every engine crate parses from its command line.
//!
//! `rocm` and `rocmd` pass `--gpu` and `--engine-recipe-json` to the internal
//! serve subcommand of every engine; they are parsed here so an engine cannot
//! read the same argument differently from another.

use crate::{ENGINE_RECIPE_CONTRACT_VERSION, EngineRecipeHint, GpuSelection, launch_gpu_indices};
use anyhow::{Context, Result, bail};

/// Parse a `--gpu` CLI value into an optional [`GpuSelection`] for a launch
/// request. `None` stays `None`.
///
/// # Errors
///
/// Returns the parser's message for a value that is neither `auto` nor an index.
pub fn parse_gpu_selection_arg(value: Option<&str>) -> Result<Option<GpuSelection>> {
    value
        .map(|raw| GpuSelection::parse_cli_value(raw).map_err(anyhow::Error::msg))
        .transpose()
}

/// Parse a `--gpu` CLI value into explicit device ordinals (empty for `auto`
/// and for no value).
///
/// # Errors
///
/// As [`parse_gpu_selection_arg`].
pub fn parse_gpu_indices_arg(value: Option<&str>) -> Result<Vec<u32>> {
    Ok(launch_gpu_indices(parse_gpu_selection_arg(value)?.as_ref()))
}

/// Accept an engine recipe hint only when it targets `engine` and speaks the
/// contract version this build speaks.
///
/// # Errors
///
/// Returns an error naming the mismatch.
pub fn accepted_engine_recipe(
    engine: &str,
    engine_recipe: Option<EngineRecipeHint>,
) -> Result<Option<EngineRecipeHint>> {
    if let Some(hint) = &engine_recipe {
        if hint.engine != engine {
            bail!(
                "engine_recipe target `{}` does not match adapter `{engine}`",
                hint.engine
            );
        }
        if hint.contract_version != ENGINE_RECIPE_CONTRACT_VERSION {
            bail!(
                "engine_recipe contract `{}` is unsupported; expected `{ENGINE_RECIPE_CONTRACT_VERSION}`",
                hint.contract_version
            );
        }
    }
    Ok(engine_recipe)
}

/// Parse a `--engine-recipe-json` payload and accept it for `engine`
/// ([`accepted_engine_recipe`]).
///
/// # Errors
///
/// Returns an error for text that is not an engine recipe hint, or one the
/// engine does not accept.
pub fn parse_engine_recipe_json(
    engine: &str,
    value: Option<String>,
) -> Result<Option<EngineRecipeHint>> {
    value
        .map(|text| {
            serde_json::from_str::<EngineRecipeHint>(&text)
                .context("failed to parse engine recipe JSON")
        })
        .transpose()
        .and_then(|hint| accepted_engine_recipe(engine, hint))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hint(engine: &str, contract_version: &str) -> EngineRecipeHint {
        EngineRecipeHint {
            engine: engine.to_owned(),
            contract_version: contract_version.to_owned(),
            ..EngineRecipeHint::default()
        }
    }

    #[test]
    fn gpu_arguments_parse_alike_for_every_engine() {
        assert_eq!(parse_gpu_selection_arg(None).unwrap(), None);
        assert_eq!(
            parse_gpu_selection_arg(Some("auto")).unwrap(),
            Some(GpuSelection::Auto)
        );
        assert_eq!(
            parse_gpu_selection_arg(Some("2")).unwrap(),
            Some(GpuSelection::Index(2))
        );
        assert!(parse_gpu_selection_arg(Some("gpu0")).is_err());

        assert_eq!(parse_gpu_indices_arg(None).unwrap(), Vec::<u32>::new());
        assert_eq!(
            parse_gpu_indices_arg(Some("auto")).unwrap(),
            Vec::<u32>::new()
        );
        assert_eq!(parse_gpu_indices_arg(Some("3")).unwrap(), vec![3]);
        assert!(parse_gpu_indices_arg(Some("-1")).is_err());
    }

    #[test]
    fn an_engine_recipe_is_accepted_only_for_its_own_engine_and_contract() {
        let ok = hint("vllm", ENGINE_RECIPE_CONTRACT_VERSION);
        assert_eq!(accepted_engine_recipe("vllm", None).unwrap(), None);
        assert!(
            accepted_engine_recipe("vllm", Some(ok.clone()))
                .unwrap()
                .is_some()
        );

        let wrong_engine = accepted_engine_recipe("aim", Some(ok)).unwrap_err();
        assert!(
            wrong_engine
                .to_string()
                .contains("target `vllm` does not match adapter `aim`"),
            "{wrong_engine:#}"
        );
        let wrong_contract =
            accepted_engine_recipe("vllm", Some(hint("vllm", "9.9.9"))).unwrap_err();
        assert!(
            wrong_contract
                .to_string()
                .contains("contract `9.9.9` is unsupported"),
            "{wrong_contract:#}"
        );
    }

    #[test]
    fn engine_recipe_json_is_parsed_then_accepted_for_the_engine() {
        let json =
            serde_json::to_string(&hint("lemonade", ENGINE_RECIPE_CONTRACT_VERSION)).unwrap();
        assert_eq!(parse_engine_recipe_json("lemonade", None).unwrap(), None);
        assert!(
            parse_engine_recipe_json("lemonade", Some(json.clone()))
                .unwrap()
                .is_some()
        );
        let error = parse_engine_recipe_json("aim", Some(json)).unwrap_err();
        assert!(
            error.to_string().contains("does not match adapter"),
            "{error:#}"
        );
        let error = parse_engine_recipe_json("aim", Some("{".to_owned())).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("failed to parse engine recipe JSON"),
            "{error:#}"
        );
    }
}
