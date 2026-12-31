-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

function PLUGIN:PreInstall(ctx)
    local release = require("releases")[ctx.version] or error("unknown version " .. ctx.version)
    local lock = release[RUNTIME.osType] or error("no lock for " .. RUNTIME.osType)
    -- A lock file inside the plugin needs no download; PostInstall checks its hash.
    if lock.file then return { version = ctx.version } end
    return { version = ctx.version, url = lock.url, sha256 = lock.sha256 }
end
