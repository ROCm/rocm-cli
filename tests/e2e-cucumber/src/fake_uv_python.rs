// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! Where `fake-uv` puts an interpreter, and how a scenario recognises one.
//!
//! `fake-uv`'s `uv python install` (the `FAKE_UV_INSTALLS_PYTHON` mode) writes the
//! interpreter, and the steps of the managed-Python uninstall scenario
//! (`uninstall-28`) look for it. The two sit in different targets and share only
//! this module, so the folder name, the file inside it and the default install
//! directory are defined once here: a rename on the producing side cannot leave
//! the consuming side matching nothing. The unit tests below tie the two halves
//! together.
//!
//! The names of the environment variables the CLI hands `uv` are defined here too,
//! because `fake-uv` is a `[[bin]]` target and cannot reach `rocm-core`, which this
//! crate depends on only as a dev-dependency. A unit test ties each to the constant
//! the CLI sets it with, so a rename there cannot leave the stand-in reading a name
//! nothing sets.

use std::path::{Path, PathBuf};

/// The environment variable `fake-uv` reads the install directory from, as the real
/// `uv` does. Tied to `rocm_core::uv::UV_PYTHON_INSTALL_DIR_ENV` by a unit test below.
///
/// `shared_runtime::python_install_dir_env` returns it too, as the variable the harness
/// sets for a scenario that shares the runtimes tree: this library cannot reach
/// `rocm-core`, so it takes the name from here.
pub const INSTALL_DIR_ENV: &str = "UV_PYTHON_INSTALL_DIR";

/// The environment variable `fake-uv` reads to learn whether `uv` may download a Python
/// (`never` forbids it), as the real `uv` does. Tied to
/// `rocm_core::uv::UV_PYTHON_DOWNLOADS_ENV` by a unit test below.
pub const DOWNLOADS_ENV: &str = "UV_PYTHON_DOWNLOADS";

/// The file `fake-uv` leaves in the interpreter folder's `bin` folder.
pub const INTERPRETER_FILE: &str = "python";

/// What every interpreter folder name `fake-uv` makes starts with, as uv's own do.
const FOLDER_PREFIX: &str = "cpython-";

/// What every interpreter folder name `fake-uv` makes ends with, so a real uv's
/// interpreter is never mistaken for the stand-in's.
const FOLDER_SUFFIX: &str = "-fake";

/// The name of the folder `fake-uv` makes for `version` inside the install directory.
#[must_use]
pub fn interpreter_folder_name(version: &str) -> String {
    format!("{FOLDER_PREFIX}{version}{FOLDER_SUFFIX}")
}

/// The interpreter `fake-uv` writes for `version` under `install_dir`:
/// `<install_dir>/<folder>/bin/python`.
#[must_use]
pub fn interpreter_path(install_dir: &Path, version: &str) -> PathBuf {
    install_dir
        .join(interpreter_folder_name(version))
        .join("bin")
        .join(INTERPRETER_FILE)
}

/// Whether `path` has the shape of an interpreter [`interpreter_path`] writes.
#[must_use]
pub fn is_interpreter_path(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|name| name == INTERPRETER_FILE)
        && path
            .parent()
            .and_then(Path::parent)
            .and_then(Path::file_name)
            .is_some_and(|folder| {
                let folder = folder.to_string_lossy();
                folder.starts_with(FOLDER_PREFIX) && folder.ends_with(FOLDER_SUFFIX)
            })
}

/// Where `fake-uv` installs when the CLI sets no install directory: uv's own
/// default on Linux, under `home`.
#[must_use]
pub fn default_install_dir(home: &Path) -> PathBuf {
    home.join(".local").join("share").join("uv").join("python")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The consumer recognises what the producer writes, for any version, and
    /// refuses a path that is not shaped like it.
    #[test]
    fn the_scenario_recognises_exactly_what_fake_uv_writes() {
        let dir = Path::new("/data/python");
        for version in ["3.12", "3.13.1", "3.11.9"] {
            let written = interpreter_path(dir, version);
            assert!(
                is_interpreter_path(&written),
                "{} is not recognised as an interpreter",
                written.display()
            );
        }
        assert!(!is_interpreter_path(
            &dir.join("cpython-3.12-fake/bin/python3")
        ));
        assert!(!is_interpreter_path(
            &dir.join("cpython-3.12.4-linux-x86_64-gnu/bin/python")
        ));
        assert!(!is_interpreter_path(
            &dir.join("other-3.12-fake/bin/python")
        ));
        assert!(!is_interpreter_path(&dir.join("cpython-3.12-fake/python")));
    }

    /// The variable `fake-uv` reads is the one the CLI sets on the `uv` it spawns.
    #[test]
    fn the_install_dir_variable_is_the_one_the_cli_sets() {
        assert_eq!(INSTALL_DIR_ENV, rocm_core::uv::UV_PYTHON_INSTALL_DIR_ENV);
    }

    /// The variable `fake-uv` reads to decide whether to download is the one the CLI
    /// sets on the `uv` it spawns to forbid it.
    #[test]
    fn the_downloads_variable_is_the_one_the_cli_sets() {
        assert_eq!(DOWNLOADS_ENV, rocm_core::uv::UV_PYTHON_DOWNLOADS_ENV);
    }

    #[test]
    fn the_default_install_dir_is_uvs_own_under_home() {
        assert_eq!(
            default_install_dir(Path::new("/home/u")),
            Path::new("/home/u/.local/share/uv/python")
        );
    }
}
