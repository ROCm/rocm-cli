-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- mise does not know the GPU, so on its own it would keep the stack built for
-- another one. PostInstall writes the record last, so an install without it is
-- unfinished. A caller that names no GPU accepts the one that is installed.
function PLUGIN:MiseInstallSatisfied(ctx)
    local file = require("file")
    local gpu = os.getenv("ROCM_GFX_TARGET")
    local record = file.join_path(ctx.path, "gpu.txt")
    if not file.exists(record) then return { satisfied = false, reason = "unfinished install" } end
    if not gpu or gpu == "" then return { satisfied = true } end
    local installed = file.read(record)
    if installed == "" or installed == gpu then return { satisfied = true } end
    return { satisfied = false, reason = "installed for " .. installed .. ", not " .. gpu }
end
