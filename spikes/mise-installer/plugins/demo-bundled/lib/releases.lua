-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- The lock files are in the plugin's own `locks` directory, so nothing is
-- downloaded and `mise.lock` records only the version. The hashes here check them.
return {
    ["25.1.0"] = {
        linux = { file = "pylock.demo-app-25-1-0-linux.toml", sha256 = "c02aba868d895a5c9352fc4c3cb0d4c8085f3c858d6cc39c55c814dbaaf3a77d" },
        windows = { file = "pylock.demo-app-25-1-0-windows.toml", sha256 = "a1d025ae8bb411fbbf2fd7201e8f6213bccaff3432131220a6c5b4e1b78a2cd7" },
    },
}
