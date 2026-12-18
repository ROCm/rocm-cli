// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The recipe a launch asks for, with the shared-memory default decided inside
//! the launch transaction.
//!
//! On a GPU that shares system memory `rocm serve` starts vLLM with a smaller
//! memory reservation when nothing chose one (see
//! [`crate::serve_recipe::engine_recipe_with_shared_memory_default`]), except where
//! a running service started without it would be reused as it is: reuse requires
//! the recorded recipe to equal the requested one, so a server started before the
//! default existed would otherwise be refused over "different serve options".
//!
//! Which of the two a request gets depends on whether such a service is live, and
//! that can change between any early look and the launch. So the early caller
//! (`serve()`) passes only what is stable (the request as the user made it, and
//! whether the host's GPU shares system memory), and [`LaunchRecipes::for_reuse`]
//! and [`LaunchRecipes::for_new_launch`] settle it from the live services the
//! transaction itself reads, under the launch lock
//! ([`rocm_core::AppPaths::managed_launch_lock_path`]) that
//! [`super::spawn::spawn_managed_engine_child`] runs in. A matching service that
//! died after the early look therefore no longer costs the launch its default.
//! The reservation that was applied travels on `ManagedLaunchReport`
//! (`shared_memory_default`), and the note about it is printed from that value.

use anyhow::{Context, Result};
use rocm_core::ManagedServiceRecord;
use rocm_engine_protocol::{DevicePolicy, EngineRecipeHint};

use super::launch_transaction::{ManagedReuseRefusal, managed_service_reuse_refusal};
use crate::serve_recipe::{
    SHARED_MEMORY_GPU_MEMORY_UTILIZATION, engine_recipe_with_shared_memory_default,
};

/// The recipe a launch was asked for, and whether the host's GPU shares system
/// memory, so the default may be added to it.
///
/// `shared_memory_default` is a fact about the host, read before the lock because
/// probing the machine does not belong inside it and does not change while a
/// launch waits for it. Whether the default *applies* is not: that is
/// [`LaunchRecipes`]'s to settle.
#[derive(Clone, Copy, Default)]
pub(crate) struct RequestedRecipe<'a> {
    pub(crate) base: Option<&'a EngineRecipeHint>,
    pub(crate) shared_memory_default: bool,
}

impl<'a> RequestedRecipe<'a> {
    pub(crate) const fn new(
        base: Option<&'a EngineRecipeHint>,
        shared_memory_default: bool,
    ) -> Self {
        Self {
            base,
            shared_memory_default,
        }
    }

    /// Both recipes this request could launch or reuse a server under, encoded
    /// once so the decision below compares exactly what is recorded.
    pub(crate) fn encode(self, engine: &str) -> Result<LaunchRecipes> {
        let plain = Recipe::new(self.base.cloned(), None)?;
        let defaulted = if self.shared_memory_default {
            engine_recipe_with_shared_memory_default(engine, self.base)
                .map(|hint| Recipe::new(Some(hint), Some(SHARED_MEMORY_GPU_MEMORY_UTILIZATION)))
                .transpose()?
        } else {
            None
        };
        Ok(LaunchRecipes { plain, defaulted })
    }
}

/// A caller that has only the request's own recipe: no default is in play.
impl<'a> From<Option<&'a EngineRecipeHint>> for RequestedRecipe<'a> {
    fn from(base: Option<&'a EngineRecipeHint>) -> Self {
        Self::new(base, false)
    }
}

/// One recipe a launch may run under, with what is recorded for it.
pub(crate) struct Recipe {
    pub(crate) hint: Option<EngineRecipeHint>,
    /// The form [`ManagedServiceRecord::engine_recipe_json`] holds, which reuse
    /// compares.
    pub(crate) json: Option<String>,
    /// The reservation `rocm serve` chose for this recipe, `None` when the
    /// recipe is the request as the user made it.
    pub(crate) shared_memory_default: Option<f64>,
}

impl Recipe {
    /// The reservation the engine is launched with under this recipe, as the
    /// engine itself reads it off its argv (it cannot tell a default `rocm serve`
    /// chose from a value somebody chose; [`Self::shared_memory_default`] can).
    #[cfg(feature = "e2e-oom-fault-injection")]
    pub(crate) fn reservation(&self) -> rocm_core::VllmMemoryReservation {
        rocm_core::VllmMemoryReservation::from_launch_flags(
            self.hint
                .as_ref()
                .map_or(&[][..], |hint| hint.required_flags.as_slice()),
        )
    }

    fn new(hint: Option<EngineRecipeHint>, shared_memory_default: Option<f64>) -> Result<Self> {
        let json = hint
            .as_ref()
            .map(serde_json::to_string)
            .transpose()
            .context("failed to encode engine recipe hint")?;
        Ok(Self {
            hint,
            json,
            shared_memory_default,
        })
    }
}

/// The recipes a request can run under: as made, and with the shared-memory
/// default when the host and the request allow it.
pub(crate) struct LaunchRecipes {
    plain: Recipe,
    defaulted: Option<Recipe>,
}

impl LaunchRecipes {
    /// The recipe for a launch that spawns a new server: the one with the default
    /// when it applies, since there is then no running service the plain recipe
    /// would have to match.
    pub(crate) fn for_new_launch(&self) -> &Recipe {
        self.defaulted.as_ref().unwrap_or(&self.plain)
    }

    /// The recipe a running service answers to, or why it cannot be reused.
    ///
    /// The plain recipe is tried first, so a server started without the default
    /// (by a build that predates it) is reused as it is; the defaulted one second,
    /// so a server this build started with it is reused too. A server that matches
    /// neither is refused as a recipe mismatch. Any other refusal (a missing API
    /// key, a device policy) is the one the matching recipe produced.
    pub(crate) fn for_reuse(
        &self,
        existing: &ManagedServiceRecord,
        require_api_key: bool,
        device_policy: &DevicePolicy,
    ) -> Result<&Recipe, ManagedReuseRefusal> {
        let refusal = |recipe: &Recipe| {
            managed_service_reuse_refusal(
                existing,
                recipe.json.as_deref(),
                require_api_key,
                device_policy,
            )
        };
        // The defaulted recipe is retried only after a `RecipeMismatch`. That is
        // correct because `managed_service_reuse_refusal` checks the recipe first
        // and the other two refusals (`MissingApiKey`, `DevicePolicyTooWeak`)
        // read the record, `require_api_key` and the policy, never the recipe's
        // content, so the other recipe could not change them. A refusal that
        // starts to depend on the recipe has to be retried here as well.
        match refusal(&self.plain) {
            None => Ok(&self.plain),
            Some(ManagedReuseRefusal::RecipeMismatch) => match &self.defaulted {
                Some(defaulted) => refusal(defaulted).map_or(Ok(defaulted), Err),
                None => Err(ManagedReuseRefusal::RecipeMismatch),
            },
            Some(other) => Err(other),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::service_launch::test_support::reusable_record;
    use crate::tests::test_paths;
    use rocm_engine_protocol::ENGINE_RECIPE_CONTRACT_VERSION;

    fn hint(flags: &[&str]) -> EngineRecipeHint {
        EngineRecipeHint {
            contract_version: ENGINE_RECIPE_CONTRACT_VERSION.to_owned(),
            engine: "vllm".to_owned(),
            required_flags: flags.iter().map(|flag| (*flag).to_owned()).collect(),
            ..EngineRecipeHint::default()
        }
    }

    fn record_started_with(recipe: Option<&EngineRecipeHint>) -> ManagedServiceRecord {
        let (_root, paths) = test_paths("launch-recipe");
        let mut record = reusable_record(&paths);
        record.engine_recipe_json = recipe.map(|hint| serde_json::to_string(hint).unwrap());
        record
    }

    #[test]
    fn a_host_that_does_not_share_memory_has_one_recipe_the_request_as_made() {
        let base = hint(&["--enable-auto-tool-choice"]);
        let recipes = RequestedRecipe::new(Some(&base), false)
            .encode("vllm")
            .unwrap();
        assert!(recipes.defaulted.is_none());
        assert_eq!(recipes.for_new_launch().hint.as_ref(), Some(&base));
        assert_eq!(recipes.for_new_launch().shared_memory_default, None);
    }

    #[test]
    fn a_new_launch_on_a_host_that_shares_memory_gets_the_default() {
        let base = hint(&["--enable-auto-tool-choice"]);
        let recipes = RequestedRecipe::new(Some(&base), true)
            .encode("vllm")
            .unwrap();
        let launch = recipes.for_new_launch();
        assert_eq!(launch.shared_memory_default, Some(0.3));
        assert_eq!(
            launch.hint.as_ref().unwrap().required_flags,
            vec![
                "--enable-auto-tool-choice".to_owned(),
                "--gpu-memory-utilization".to_owned(),
                "0.3".to_owned(),
            ]
        );
        assert_eq!(
            launch.json,
            launch
                .hint
                .as_ref()
                .map(|hint| serde_json::to_string(hint).unwrap()),
            "what is recorded is the recipe the engine is given"
        );
    }

    #[test]
    fn a_reservation_somebody_chose_is_not_replaced() {
        let base = hint(&["--gpu-memory-utilization", "0.8"]);
        let recipes = RequestedRecipe::new(Some(&base), true)
            .encode("vllm")
            .unwrap();
        assert!(recipes.defaulted.is_none());
        assert_eq!(recipes.for_new_launch().hint.as_ref(), Some(&base));
    }

    #[test]
    fn a_server_started_without_the_default_is_reused_as_it_is() {
        let base = hint(&["--enable-auto-tool-choice"]);
        let recipes = RequestedRecipe::new(Some(&base), true)
            .encode("vllm")
            .unwrap();
        let existing = record_started_with(Some(&base));
        let reused = recipes
            .for_reuse(&existing, false, &DevicePolicy::GpuRequired)
            .ok()
            .expect("a server started without the default is reusable");
        assert_eq!(reused.shared_memory_default, None);
    }

    #[test]
    fn a_server_this_build_started_with_the_default_is_reused_and_says_so() {
        let base = hint(&["--enable-auto-tool-choice"]);
        let recipes = RequestedRecipe::new(Some(&base), true)
            .encode("vllm")
            .unwrap();
        let existing = record_started_with(recipes.for_new_launch().hint.as_ref());
        let reused = recipes
            .for_reuse(&existing, false, &DevicePolicy::GpuRequired)
            .ok()
            .expect("a server started with the default is reusable");
        assert_eq!(reused.shared_memory_default, Some(0.3));
    }

    #[test]
    fn a_server_started_with_other_options_is_refused_as_a_recipe_mismatch() {
        let base = hint(&["--enable-auto-tool-choice"]);
        let recipes = RequestedRecipe::new(Some(&base), true)
            .encode("vllm")
            .unwrap();
        let existing = record_started_with(Some(&hint(&["--something-else"])));
        assert!(matches!(
            recipes.for_reuse(&existing, false, &DevicePolicy::GpuRequired),
            Err(ManagedReuseRefusal::RecipeMismatch)
        ));
    }

    #[test]
    fn another_refusal_is_the_one_the_matching_recipe_produced() {
        // A server started with the default but with no key is refused for the
        // key, not for its recipe, which it matches.
        let base = hint(&["--enable-auto-tool-choice"]);
        let recipes = RequestedRecipe::new(Some(&base), true)
            .encode("vllm")
            .unwrap();
        let mut existing = record_started_with(recipes.for_new_launch().hint.as_ref());
        existing.requires_api_key = false;
        assert!(matches!(
            recipes.for_reuse(&existing, true, &DevicePolicy::GpuRequired),
            Err(ManagedReuseRefusal::MissingApiKey)
        ));
    }
}
