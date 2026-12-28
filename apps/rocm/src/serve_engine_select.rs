// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Which engine serves a model, and what model ref that engine wants.

use rocm_core::{
    GfxSupport, ModelRecipeRecord, default_engine_for_platform, engine_recipe_gfx_support,
    preferred_serve_engine_for_host_gpu_summary,
};

#[derive(Debug, Clone, Eq, PartialEq)]
pub(crate) struct ServeEngineSelection {
    pub(crate) engine: String,
    pub(crate) source: &'static str,
}

pub(crate) fn select_serve_engine(
    explicit_engine: Option<&str>,
    configured_default: Option<&str>,
    recipe: Option<&ModelRecipeRecord>,
    host_gpu_summary: Option<&rocm_core::HostGpuSummary>,
) -> ServeEngineSelection {
    select_serve_engine_on(
        explicit_engine,
        configured_default,
        recipe,
        host_gpu_summary,
        cfg!(windows),
    )
}

/// [`select_serve_engine`] with the host's OS injected.
///
/// `cfg!(windows)` is fixed at compile time, so a caller that reads it can only
/// be tested on the platform it was built for. The dash asks this directly —
/// it must answer "what would `rocm serve` choose here" for a host it is only
/// describing, and its answer has to be assertable on both branches from Linux
/// CI. Everything else keeps calling [`select_serve_engine`].
///
/// `windows` reaches the recipe branch only. The GPU-preference branch calls
/// [`preferred_serve_engine_for_host_gpu_summary`], which reads `cfg!(windows)`
/// itself and so still answers for the compile target. That branch cannot fire
/// for the host this parameter exists to describe — it only prefers vLLM for
/// the Instinct families, which native Windows does not have, and the dash
/// passes no GPU summary at all — but a future caller passing one while
/// setting `windows` would get the compile target's answer for it.
pub(crate) fn select_serve_engine_on(
    explicit_engine: Option<&str>,
    configured_default: Option<&str>,
    recipe: Option<&ModelRecipeRecord>,
    host_gpu_summary: Option<&rocm_core::HostGpuSummary>,
    windows: bool,
) -> ServeEngineSelection {
    if let Some(engine) = explicit_engine.filter(|value| !value.trim().is_empty()) {
        return ServeEngineSelection {
            engine: engine.to_owned(),
            source: "explicit --engine",
        };
    }

    if let Some(engine) = configured_default.filter(|value| !value.trim().is_empty()) {
        return ServeEngineSelection {
            engine: engine.to_owned(),
            source: "configured default_engine",
        };
    }

    if let Some(engine) = host_gpu_summary.and_then(preferred_serve_engine_for_host_gpu_summary) {
        // Only honor the GPU preference when the model's recipe can actually run on
        // that engine. A recipe that exists but does not support the preferred engine
        // (for example a GGUF model that only Lemonade can serve) must fall through to
        // its own preferred engine instead of being forced onto an incompatible engine.
        let recipe_supports_preferred =
            recipe.is_none_or(|recipe| model_recipe_supports_engine(recipe, engine));
        if recipe_supports_preferred {
            return ServeEngineSelection {
                engine: engine.to_owned(),
                source: "detected ROCm GPU family prefers vLLM",
            };
        }
    }

    if let Some(engine) = recipe
        .and_then(|recipe| recipe_preferred_engine(recipe, host_gpu_summary, windows))
        .filter(|value| !value.trim().is_empty())
    {
        return ServeEngineSelection {
            engine: engine.to_owned(),
            source: "recipe preferred engine; pass --engine <engine> to override; no automatic fallback",
        };
    }

    ServeEngineSelection {
        engine: default_engine_for_platform().to_owned(),
        source: "platform default",
    }
}

/// The recipe's first preferred engine that can run on this host. AIM is only
/// chosen on its own when the detected GPU family is one the image has a profile
/// for and the host is Linux or WSL, so an undetected GPU or native Windows is not,
/// and on native Windows vLLM is not an option once AIM has been passed over. When no listed engine fits, the
/// platform default applies, as it did before the recipe was catalogued. An
/// explicit `--engine aim` never comes through here, and still gets the refusal
/// that names the supported GPUs.
pub(crate) fn recipe_preferred_engine<'a>(
    recipe: &'a ModelRecipeRecord,
    host_gpu_summary: Option<&rocm_core::HostGpuSummary>,
    windows: bool,
) -> Option<&'a str> {
    let is_aim = |engine: &str| engine.eq_ignore_ascii_case("aim");
    let aim_usable = !windows
        && recipe
            .engine_recipes
            .iter()
            .find(|record| is_aim(&record.engine))
            .is_none_or(|record| {
                matches!(
                    engine_recipe_gfx_support(
                        record,
                        host_gpu_summary.and_then(|summary| summary.therock_family.as_deref()),
                    ),
                    GfxSupport::Supported(_)
                ) || record.supported_gfx_families.is_empty()
            });
    // Native Windows has no vLLM, but a recipe whose first engine is vLLM keeps
    // it there, as it does without the AIM catalog: the skip applies only when
    // falling past an AIM first choice that was not usable.
    let mut passed_unusable_aim = false;
    recipe
        .preferred_engines
        .iter()
        .map(String::as_str)
        .find(|engine| {
            if is_aim(engine) {
                passed_unusable_aim |= !aim_usable;
                aim_usable
            } else {
                !(windows && passed_unusable_aim && engine.eq_ignore_ascii_case("vllm"))
            }
        })
}

/// The recipe's first preferred engine, unless it is AIM with another engine
/// listed behind it. AIM is host-gated (GPU family, platform, Hugging Face
/// token), so a caller that names an engine up front leaves it to the host
/// default instead of emitting an explicit `--engine aim` that `rocm serve`
/// would never override. An AIM-only recipe has no alternative and keeps AIM.
pub(crate) fn recipe_leading_engine(recipe: &ModelRecipeRecord) -> Option<&str> {
    let first = recipe.preferred_engines.first()?;
    (!(first.eq_ignore_ascii_case("aim") && recipe.preferred_engines.len() > 1))
        .then_some(first.as_str())
}

pub(crate) fn model_recipe_supports_engine(recipe: &ModelRecipeRecord, engine: &str) -> bool {
    recipe
        .preferred_engines
        .iter()
        .any(|candidate| candidate.eq_ignore_ascii_case(engine))
        || recipe
            .engine_recipes
            .iter()
            .any(|candidate| candidate.engine.eq_ignore_ascii_case(engine))
}

pub(crate) fn serve_model_ref_for_engine(
    model: &str,
    recipe: Option<&ModelRecipeRecord>,
    selected_engine: &str,
) -> String {
    let Some(recipe) =
        recipe.filter(|recipe| model_recipe_supports_engine(recipe, selected_engine))
    else {
        return model.to_owned();
    };
    let engine_recipe = recipe
        .engine_recipes
        .iter()
        .find(|engine_recipe| engine_recipe.engine.eq_ignore_ascii_case(selected_engine));
    let base = engine_recipe
        .and_then(|engine_recipe| engine_recipe.model_id_override.as_deref())
        .filter(|value| !value.trim().is_empty())
        .map_or_else(|| recipe.canonical_model_id.clone(), ToOwned::to_owned);
    // Pins a container-based engine (e.g. AIM) to the catalog's `image_digest`
    // rather than a floating tag, so a `docker pull`/`run` keyed on this ref
    // actually enforces it instead of the field being purely informational.
    match engine_recipe.and_then(|engine_recipe| engine_recipe.image_digest.as_deref()) {
        Some(digest) if !digest.trim().is_empty() => format!("{base}@{digest}"),
        _ => base,
    }
}

pub(crate) fn serve_engine_selection_line(selection: &ServeEngineSelection) -> String {
    format!("  engine_selection: {}", selection.source)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rocm_core::resolve_builtin_model_recipe;

    #[test]
    fn serve_engine_selection_uses_shared_recipe_when_no_override_exists() {
        let recipe = resolve_builtin_model_recipe("qwen32b").expect("qwen32b recipe");

        let selection = select_serve_engine(None, None, Some(&recipe), None);

        assert_eq!(
            selection,
            ServeEngineSelection {
                engine: "vllm".to_owned(),
                source: "recipe preferred engine; pass --engine <engine> to override; no automatic fallback",
            }
        );
        assert_eq!(
            serve_engine_selection_line(&selection),
            "  engine_selection: recipe preferred engine; pass --engine <engine> to override; no automatic fallback"
        );
        assert_eq!(
            serve_model_ref_for_engine("qwen32b", Some(&recipe), "vllm"),
            "Qwen/Qwen3-32B-FP8"
        );
    }

    #[test]
    fn serve_engine_selection_prefers_vllm_for_supported_gpus() {
        let summary = rocm_core::HostGpuSummary {
            therock_family: Some("gfx90a".to_owned()),
            ..rocm_core::HostGpuSummary::default()
        };

        let selection = select_serve_engine(None, None, None, Some(&summary));

        // vLLM is unsupported on native Windows, so the GPU-family preference is gated
        // off there and selection falls back to the platform default.
        let expected = if cfg!(windows) {
            ServeEngineSelection {
                engine: "lemonade".to_owned(),
                source: "platform default",
            }
        } else {
            ServeEngineSelection {
                engine: "vllm".to_owned(),
                source: "detected ROCm GPU family prefers vLLM",
            }
        };
        assert_eq!(selection, expected);
    }

    #[test]
    fn serve_engine_selection_keeps_recipe_engine_when_gpu_preference_is_incompatible() {
        // qwen-smoke is a tiny GGUF model that only Lemonade can serve and has no vLLM
        // recipe. Even on a vLLM-preferred GPU it must stay on Lemonade rather than being
        // forced onto vLLM (which cannot load the GGUF and fails to locate the model).
        let recipe = resolve_builtin_model_recipe("qwen-smoke").expect("qwen-smoke recipe");
        let summary = rocm_core::HostGpuSummary {
            therock_family: Some("gfx90a".to_owned()),
            ..rocm_core::HostGpuSummary::default()
        };

        let selection = select_serve_engine(None, None, Some(&recipe), Some(&summary));

        assert_eq!(
            selection,
            ServeEngineSelection {
                engine: "lemonade".to_owned(),
                source: "recipe preferred engine; pass --engine <engine> to override; no automatic fallback",
            }
        );
    }

    #[test]
    fn aim_catalogued_hf_ids_pick_aim_only_on_a_gpu_it_supports() {
        // These ids had no recipe before the AIM catalog; cataloguing them must not
        // move an Instinct host off vLLM, nor send a host the image has no profile
        // for (or an undetected GPU, or native Windows) to an engine that refuses it.
        let host = |family: Option<&str>| rocm_core::HostGpuSummary {
            therock_family: family.map(str::to_owned),
            ..rocm_core::HostGpuSummary::default()
        };
        let instinct = host(Some("gfx94X-dcgpu"));
        let radeon = host(Some("gfx110X-all"));
        let strix = host(Some("gfx1151"));
        let undetected = host(None);

        // An Instinct-only image (`Qwen/Qwen3-32B`) and a Radeon one
        // (`Qwen/Qwen3.5-9B`) each get AIM on their own family and their next
        // listed engine (vLLM) elsewhere, or the platform default on Windows.
        let instinct_image = resolve_builtin_model_recipe("Qwen/Qwen3-32B").unwrap();
        let radeon_image = resolve_builtin_model_recipe("Qwen/Qwen3.5-9B").unwrap();
        for (recipe, family, windows, expected) in [
            (&instinct_image, &instinct, false, Some("aim")),
            (&instinct_image, &instinct, true, None),
            (&instinct_image, &radeon, false, Some("vllm")),
            (&instinct_image, &strix, false, Some("vllm")),
            (&instinct_image, &undetected, false, Some("vllm")),
            (&radeon_image, &radeon, false, Some("aim")),
            (&radeon_image, &radeon, true, None),
            (&radeon_image, &instinct, false, Some("vllm")),
            (&radeon_image, &strix, false, Some("vllm")),
        ] {
            assert_eq!(
                recipe_preferred_engine(recipe, Some(family), windows),
                expected,
                "{} on {:?} (windows: {windows})",
                recipe.canonical_model_id,
                family.therock_family
            );
        }
        // No GPU summary at all is treated like an undetected GPU.
        assert_eq!(
            recipe_preferred_engine(&radeon_image, None, false),
            Some("vllm")
        );
        // Recipes that do not prefer AIM are untouched.
        let vllm_only = resolve_builtin_model_recipe("meta-llama/Llama-3.2-3B-Instruct").unwrap();
        assert_eq!(
            recipe_preferred_engine(&vllm_only, Some(&strix), false),
            Some("vllm")
        );
        // A recipe that lists vLLM first keeps it on native Windows (the skip
        // applies only past an unusable AIM first choice), as it does on main.
        assert_eq!(
            recipe_preferred_engine(&vllm_only, Some(&strix), true),
            Some("vllm")
        );

        // End to end through the selector. A vLLM-preferred host keeps vLLM; the
        // rest follow the table above (the platform default is OS-specific, so
        // compare against it rather than a literal).
        let on_instinct = select_serve_engine(None, None, Some(&instinct_image), Some(&instinct));
        if !cfg!(windows) {
            assert_eq!(on_instinct.engine, "vllm");
            let on_radeon = select_serve_engine(None, None, Some(&radeon_image), Some(&radeon));
            assert_eq!(on_radeon.engine, "aim");
        }
        let on_strix = select_serve_engine(None, None, Some(&radeon_image), Some(&strix));
        // AIM has no profile for Strix Halo, so the recipe's next engine is used;
        // native Windows has no vLLM either, so it takes the platform default.
        assert_eq!(
            on_strix.engine,
            if cfg!(windows) {
                default_engine_for_platform()
            } else {
                "vllm"
            }
        );
        // An explicit engine is never overridden.
        let explicit = select_serve_engine(Some("aim"), None, Some(&radeon_image), Some(&strix));
        assert_eq!(explicit.engine, "aim");
    }

    #[test]
    fn serve_qwen_uses_vllm_with_hf_repo_on_vllm_preferred_gpu() {
        // The qwen alias serves the GGUF via Lemonade by default, but on a vLLM-preferred
        // GPU it must serve the non-GGUF Hugging Face repo through vLLM.
        let recipe = resolve_builtin_model_recipe("qwen").expect("qwen recipe");
        let summary = rocm_core::HostGpuSummary {
            therock_family: Some("gfx94X-dcgpu".to_owned()),
            ..rocm_core::HostGpuSummary::default()
        };

        let selection = select_serve_engine(None, None, Some(&recipe), Some(&summary));
        // On native Windows the vLLM preference is gated off, so the qwen recipe stays on
        // its own preferred engine (Lemonade) instead of being routed to vLLM.
        let expected = if cfg!(windows) {
            ServeEngineSelection {
                engine: "lemonade".to_owned(),
                source: "recipe preferred engine; pass --engine <engine> to override; no automatic fallback",
            }
        } else {
            ServeEngineSelection {
                engine: "vllm".to_owned(),
                source: "detected ROCm GPU family prefers vLLM",
            }
        };
        assert_eq!(selection, expected);
        assert_eq!(
            serve_model_ref_for_engine("qwen", Some(&recipe), "vllm"),
            "Qwen/Qwen3-4B-Instruct-2507"
        );
        // Lemonade keeps the GGUF canonical id.
        assert_eq!(
            serve_model_ref_for_engine("qwen", Some(&recipe), "lemonade"),
            "Qwen3-4B-Instruct-2507-GGUF"
        );
    }

    #[test]
    fn serve_small_assistant_resolves_the_gguf_build_on_lemonade() {
        // The small assistant recipe is published as safetensors under its
        // canonical id and as GGUF under a companion repo. Lemonade can only
        // serve the latter, and only with a quantization variant pinned, so
        // every way of naming the recipe has to arrive at that ref.
        for model in [
            "qwen2.5",
            "qwen2.5-1.5b",
            "qwen2.5-1.5b-instruct",
            "qwen-small",
            "Qwen/Qwen2.5-1.5B-Instruct",
        ] {
            let recipe = resolve_builtin_model_recipe(model)
                .unwrap_or_else(|| panic!("{model} resolves to a recipe"));
            // With no engine named and no GPU family preferring one, automatic
            // selection follows the recipe. A host whose family prefers vLLM
            // takes the earlier branch in `select_serve_engine` and is not
            // covered here; the ref each engine resolves to is, below.
            assert_eq!(
                select_serve_engine(None, None, Some(&recipe), None),
                ServeEngineSelection {
                    engine: "lemonade".to_owned(),
                    source: "recipe preferred engine; pass --engine <engine> to override; no automatic fallback",
                },
                "{model}"
            );
            assert_eq!(
                serve_model_ref_for_engine(model, Some(&recipe), "lemonade"),
                "Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M",
                "{model}"
            );
            // vLLM keeps the safetensors repo the canonical id names.
            assert_eq!(
                serve_model_ref_for_engine(model, Some(&recipe), "vllm"),
                "Qwen/Qwen2.5-1.5B-Instruct",
                "{model}"
            );
        }
    }

    #[test]
    fn every_lemonade_catalog_recipe_resolves_to_a_servable_ref() {
        // Lemonade passes a Hugging Face `owner/repo` through untouched, and the
        // engine then refuses it without a `:variant` -- on Windows from inside
        // the detached engine process, where the user never sees the reason. The
        // catalog is what has to supply the variant, so no recipe that lists
        // Lemonade may resolve to a bare `owner/repo`. A bare registry name (no
        // `/`) is a Lemonade model id, not a Hugging Face repo, and is fine.
        //
        // Scope: recipes that list Lemonade, and only those. Lemonade can still
        // be reached for a recipe that does not -- an explicit `--engine
        // lemonade`, a configured `default_engine`, or the platform default when
        // nothing else fits -- and that recipe is handed its canonical id, which
        // is what a recipe with no Lemonade build should get. Refusing a bare
        // ref before the engine starts is the other half of that, and is not
        // this test's job.
        let offenders = rocm_core::builtin_model_recipes()
            .into_iter()
            .filter(|recipe| model_recipe_supports_engine(recipe, "lemonade"))
            .map(|recipe| {
                let resolved = serve_model_ref_for_engine(
                    &recipe.canonical_model_id,
                    Some(&recipe),
                    "lemonade",
                );
                (recipe.canonical_model_id, resolved)
            })
            .filter(|(_, resolved)| {
                // A trailing `:` is as unservable as no colon at all, so the
                // variant has to be there, not merely the separator.
                resolved.contains('/')
                    && resolved
                        .rsplit('/')
                        .next()
                        .and_then(|name| name.split_once(':'))
                        .is_none_or(|(_, variant)| variant.trim().is_empty())
            })
            .collect::<Vec<_>>();
        assert!(
            offenders.is_empty(),
            "these recipes hand Lemonade a Hugging Face repo with no `:variant`, which the \
             engine refuses after it has already been launched; give each one a lemonade \
             engine_recipes entry whose model_id_override names the GGUF repo and variant: \
             {offenders:?}"
        );
    }

    #[test]
    fn serve_model_ref_for_engine_pins_the_shipped_aim_image_to_its_digest() {
        let recipe = resolve_builtin_model_recipe("aim-qwen3.5-9b").expect("aim catalog entry");
        let pinned = serve_model_ref_for_engine("aim-qwen3.5-9b", Some(&recipe), "aim");
        let (image, digest) = pinned
            .split_once('@')
            .expect("the AIM entry must be pinned");
        assert_eq!(
            image,
            "amdenterpriseai/aim-radeon-qwen-qwen3-5-9b:0.12.0-preview"
        );
        assert!(
            digest.starts_with("sha256:") && digest.len() == "sha256:".len() + 64,
            "{digest}"
        );
        // Other engines are unaffected by the AIM entry's pin.
        let qwen32b = resolve_builtin_model_recipe("qwen32b").expect("qwen32b recipe");
        assert_eq!(
            serve_model_ref_for_engine("qwen32b", Some(&qwen32b), "vllm"),
            "Qwen/Qwen3-32B-FP8"
        );
    }

    #[test]
    fn recipe_leading_engine_leaves_host_gated_aim_to_the_host_default() {
        // `Qwen/Qwen3-32B` lists `aim` first with `vllm` behind it.
        let mut recipe = resolve_builtin_model_recipe("Qwen/Qwen3-32B").expect("catalogued id");
        assert_eq!(
            recipe.preferred_engines.first().map(String::as_str),
            Some("aim")
        );
        assert_eq!(recipe_leading_engine(&recipe), None);
        recipe.preferred_engines = vec!["AIM".to_owned()];
        assert_eq!(recipe_leading_engine(&recipe), Some("AIM"));
        recipe.preferred_engines = vec!["vllm".to_owned(), "aim".to_owned()];
        assert_eq!(recipe_leading_engine(&recipe), Some("vllm"));
        recipe.preferred_engines.clear();
        assert_eq!(recipe_leading_engine(&recipe), None);
    }

    #[test]
    fn recipe_preferred_engine_treats_unrestricted_and_missing_aim_records_as_usable() {
        let host = rocm_core::HostGpuSummary {
            therock_family: Some("gfx1151".to_owned()),
            ..rocm_core::HostGpuSummary::default()
        };
        let mut recipe = resolve_builtin_model_recipe("Qwen/Qwen3-32B").unwrap();
        assert_eq!(
            recipe_preferred_engine(&recipe, Some(&host), false),
            Some("vllm")
        );
        // Only a signed external index reaches these two arms, so they are built
        // here: an AIM record that restricts no family is usable on any GPU, and
        // a recipe that lists AIM first but carries no AIM record has nothing to
        // gate it.
        for record in &mut recipe.engine_recipes {
            if record.engine == "aim" {
                record.supported_gfx_families.clear();
            }
        }
        assert_eq!(
            recipe_preferred_engine(&recipe, Some(&host), false),
            Some("aim")
        );
        recipe
            .engine_recipes
            .retain(|record| record.engine != "aim");
        assert_eq!(
            recipe_preferred_engine(&recipe, Some(&host), false),
            Some("aim")
        );
        assert_eq!(recipe_preferred_engine(&recipe, Some(&host), true), None);
    }

    #[test]
    fn explicit_engine_override_keeps_alias_when_shared_recipe_is_for_another_engine() {
        // `qwen-smoke` is a Lemonade-only GGUF recipe (no vLLM engine recipe).
        let recipe = resolve_builtin_model_recipe("qwen-smoke").expect("qwen-smoke recipe");

        // Served under the engine it targets, the alias resolves to the canonical id.
        assert_eq!(
            serve_model_ref_for_engine("qwen-smoke", Some(&recipe), "lemonade"),
            "Qwen3-0.6B-GGUF"
        );
        // Under an engine the recipe does not support, the raw alias flows through unchanged.
        assert_eq!(
            serve_model_ref_for_engine("qwen-smoke", Some(&recipe), "vllm"),
            "qwen-smoke"
        );
    }

    #[test]
    fn serve_model_ref_for_engine_ignores_blank_image_digest() {
        let mut recipe = resolve_builtin_model_recipe("qwen32b").expect("qwen32b recipe");
        recipe
            .engine_recipes
            .iter_mut()
            .find(|engine_recipe| engine_recipe.engine == "vllm")
            .expect("vllm engine recipe")
            .image_digest = Some("   ".to_owned());

        assert_eq!(
            serve_model_ref_for_engine("qwen32b", Some(&recipe), "vllm"),
            "Qwen/Qwen3-32B-FP8"
        );
    }

    #[test]
    fn serve_engine_selection_respects_explicit_and_configured_engines() {
        let recipe = resolve_builtin_model_recipe("qwen32b").expect("qwen32b recipe");

        let explicit = select_serve_engine(Some("vllm"), Some("lemonade"), Some(&recipe), None);
        let configured = select_serve_engine(None, Some("lemonade"), Some(&recipe), None);

        assert_eq!(
            explicit,
            ServeEngineSelection {
                engine: "vllm".to_owned(),
                source: "explicit --engine",
            }
        );
        assert_eq!(
            configured,
            ServeEngineSelection {
                engine: "lemonade".to_owned(),
                source: "configured default_engine",
            }
        );
    }
}
