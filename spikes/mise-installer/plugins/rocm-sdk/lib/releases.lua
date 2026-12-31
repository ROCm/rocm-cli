-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- Each version is one lock file per OS, at a fixed commit.
return {
    ["10.1.0"] = {
        linux = {
            url = "https://raw.githubusercontent.com/ROCm/rocm-cli/d2851ec74d10effe4b48fbfc13cca0f2ac165192/spikes/mise-installer/locks/pylock.sdk-rocm10-1-linux.toml",
            sha256 = "a737f271d476fb0237fd27d9b673a6fe49eb1e682f914b116685e1a629e0de69",
        },
        windows = {
            url = "https://raw.githubusercontent.com/ROCm/rocm-cli/d2851ec74d10effe4b48fbfc13cca0f2ac165192/spikes/mise-installer/locks/pylock.sdk-rocm10-1-windows.toml",
            sha256 = "dc2ae92b641ea69cc433d2665da66ef5a0751c189795259d2aa618dea3efc401",
        },
    },
}
