-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

function PLUGIN:EnvKeys(ctx)
    local file = require("file")
    local bin = RUNTIME.osType == "windows" and "Scripts" or "bin"
    return { { key = "PATH", value = file.join_path(ctx.path, "venv", bin) } }
end
