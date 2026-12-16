// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The `rocm serve` arguments the "serve the host's model" preconditions run.
//!
//! A scenario that sends tool definitions to a served model needs that model
//! launched so it accepts them. Lemonade needs nothing for that (these scenarios
//! pass on its lanes), but vLLM answers HTTP 400 to any request that carries
//! tools unless it was started with `--enable-auto-tool-choice` and a matching
//! `--tool-call-parser`, and `rocm serve` never guesses the parser: a catalog
//! model carries one in its recipe, any other model needs `--tool-call-parser`
//! (see "Tool calling" in docs/vllm.md). The host's model, `Qwen/Qwen3.5-0.8B`,
//! has no catalog recipe, so the scenarios that send tools pass the flag.

/// The vLLM tool-call parser the tool-sending scenarios serve with.
///
/// `hermes` is the parser docs/vllm.md gives as its example for a model with no
/// recipe, and the one the catalog authors for the same Qwen3.5 family
/// (`Qwen/Qwen3.5-4B` in `crates/rocm-core/src/model_catalog.json`). Whether
/// vLLM's Hermes parser loads against the Qwen3.5-0.8B tokenizer has not been
/// run: it needs a GPU host. A launch that fails on it fails the serve step.
pub const TOOL_CALL_PARSER: &str = "hermes";

/// The `rocm serve` arguments that launch `model` on `engine` as a managed
/// service, with tool calling enabled when `tool_calling` is set.
///
/// The parser goes on a vLLM launch only. `rocm serve` ignores the flag for any
/// other engine and prints a note that it applies only to vLLM (built and
/// printed in the `serve` function in `apps/rocm/src/serve_cmd.rs`), so passing
/// it there would add that note to a serve that needs no flag.
#[must_use]
pub fn managed_serve_args<'a>(model: &'a str, engine: &'a str, tool_calling: bool) -> Vec<&'a str> {
    let mut args = vec!["serve", model, "--engine", engine, "--managed"];
    if tool_calling && engine.eq_ignore_ascii_case("vllm") {
        args.extend(["--tool-call-parser", TOOL_CALL_PARSER]);
    }
    args
}

#[cfg(test)]
mod tests {
    use super::{TOOL_CALL_PARSER, managed_serve_args};

    #[test]
    fn a_vllm_launch_that_must_accept_tools_names_the_parser() {
        assert_eq!(
            managed_serve_args("Qwen/Qwen3.5-0.8B", "vllm", true),
            [
                "serve",
                "Qwen/Qwen3.5-0.8B",
                "--engine",
                "vllm",
                "--managed",
                "--tool-call-parser",
                TOOL_CALL_PARSER,
            ]
        );
    }

    #[test]
    fn a_vllm_launch_that_sends_no_tools_is_unchanged() {
        // Every other scenario that serves the host's model keeps the launch it
        // had before the parser was added.
        assert_eq!(
            managed_serve_args("Qwen/Qwen3.5-0.8B", "vllm", false),
            [
                "serve",
                "Qwen/Qwen3.5-0.8B",
                "--engine",
                "vllm",
                "--managed"
            ]
        );
    }

    #[test]
    fn another_engine_is_not_given_a_vllm_only_flag() {
        assert_eq!(
            managed_serve_args("Qwen3-0.6B-GGUF", "lemonade", true),
            [
                "serve",
                "Qwen3-0.6B-GGUF",
                "--engine",
                "lemonade",
                "--managed"
            ]
        );
    }
}
