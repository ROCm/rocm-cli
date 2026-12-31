-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

function PLUGIN:Available(ctx)
    local result = {}
    for version in pairs(require("releases")) do
        result[#result + 1] = { version = version }
    end
    table.sort(result, function(a, b) return a.version > b.version end)
    return result
end
