-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- Each version is one lock file per OS, at a fixed commit.
return {
    ["25.1.0"] = {
        linux = {
            url = "https://raw.githubusercontent.com/ROCm/rocm-cli/446df5acca541823df43b8f939bd9e60947a4192/spikes/mise-installer/locks/pylock.demo-app-25-1-0-linux.toml",
            sha256 = "c02aba868d895a5c9352fc4c3cb0d4c8085f3c858d6cc39c55c814dbaaf3a77d",
        },
        windows = {
            url = "https://raw.githubusercontent.com/ROCm/rocm-cli/446df5acca541823df43b8f939bd9e60947a4192/spikes/mise-installer/locks/pylock.demo-app-25-1-0-windows.toml",
            sha256 = "a1d025ae8bb411fbbf2fd7201e8f6213bccaff3432131220a6c5b4e1b78a2cd7",
        },
    },
    ["25.9.0"] = {
        linux = {
            url = "https://raw.githubusercontent.com/ROCm/rocm-cli/446df5acca541823df43b8f939bd9e60947a4192/spikes/mise-installer/locks/pylock.demo-app-25-9-0-linux.toml",
            sha256 = "2f03ca96dd1be3d074e5f38413db1a760da1bf3fabb826393500a4cf3dcf4688",
        },
        windows = {
            url = "https://raw.githubusercontent.com/ROCm/rocm-cli/446df5acca541823df43b8f939bd9e60947a4192/spikes/mise-installer/locks/pylock.demo-app-25-9-0-windows.toml",
            sha256 = "8c2af7c6253ff058d0880a0413699fa6292815972e48bc202c26e7c896ba82c3",
        },
    },
}
