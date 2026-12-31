-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

local function write(path, text)
    local handle = assert(io.open(path, "w"))
    handle:write(text)
    handle:close()
end

-- mise has already checked a downloaded lock file against `mise.lock`; one that
-- ships in the plugin is checked here. uv then checks every package against the
-- hashes in the lock file. mise also runs this again on an existing install when
-- the GPU has changed (see mise_install_satisfied.lua).
function PLUGIN:PostInstall(ctx)
    local file = require("file")
    local cmd = require("cmd")
    local pylock = require("pylock")
    local lock = require("releases")[ctx.runtimeVersion][RUNTIME.osType]
    local source
    if lock.file then
        source = file.join_path(RUNTIME.pluginDirPath, "locks", lock.file)
        require("checksum").verify(source, "sha256:" .. lock.sha256)
    else
        local found = file.glob(file.join_path(ctx.rootPath, "pylock.*.toml"))
        if #found ~= 1 then error("expected one lock file in " .. ctx.rootPath .. ", found " .. #found) end
        source = found[1]
    end

    local gpu = os.getenv("ROCM_GFX_TARGET")
    if gpu == "" then gpu = nil end
    local selected = pylock.for_gpu(file.read(source), gpu)
    write(file.join_path(ctx.rootPath, "pylock.toml"), selected)

    -- Relative paths from the install directory, so nothing needs shell quoting.
    local python = RUNTIME.osType == "windows" and "venv\\Scripts\\python.exe" or "venv/bin/python"
    local options = { cwd = ctx.rootPath }
    local sync = "uv pip sync --no-config --python " .. python
    local constraints = pylock.build_constraints(selected)
    if constraints then
        write(file.join_path(ctx.rootPath, "build-constraints.txt"), constraints)
        sync = sync .. " --build-constraints build-constraints.txt"
    end
    -- Without this record a half-finished install never counts as one for this GPU.
    local record = file.join_path(ctx.rootPath, "gpu.txt")
    if file.exists(record) then file.remove(record) end
    cmd.exec("uv venv --no-config --clear --managed-python --python " .. require("python_version") .. " venv", options)
    cmd.exec(sync .. " pylock.toml", options)
    write(record, gpu or "")
end
