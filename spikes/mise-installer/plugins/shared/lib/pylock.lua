-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- Reads the pylock files uv writes. Each `[[packages]]` table starts on its own
-- line, so splitting there is enough.
local M = {}

local MARK = "\n[[packages]]\n"

-- Device packages built for a family of GPUs, beside the ones for a single GPU.
local families = {
    gfx110x = { gfx1100 = true, gfx1101 = true, gfx1102 = true, gfx1103 = true },
    gfx115x = { gfx1150 = true, gfx1151 = true, gfx1152 = true, gfx1153 = true },
    ["gfx12-0"] = { gfx1200 = true, gfx1201 = true },
}

local function split(text)
    text = text:gsub("\r\n", "\n")
    local start = text:find(MARK, 1, true) or error("not a pylock file: no packages")
    local header, blocks = text:sub(1, start - 1), {}
    while start do
        local next_start = text:find(MARK, start + 1, true)
        blocks[#blocks + 1] = text:sub(start, (next_start or #text + 1) - 1)
        start = next_start
    end
    return header, blocks
end

local function name_of(block)
    return block:match('\nname = "([^"]+)"') or error("a package has no name")
end

-- Returns the lock text to install. Raises unless every kind of device package in
-- the lock (the SDK's and PyTorch's, say) has one for exactly this GPU: without
-- them that part of the stack could not use it.
function M.for_gpu(text, gpu)
    local header, blocks = split(text)
    local out, kinds = { header }, {}
    for _, block in ipairs(blocks) do
        local kind, target = name_of(block):match("^(.-%-device)%-(gfx.+)$")
        if kind then
            kinds[kind] = kinds[kind] or (target == gpu and not families[target])
        end
        if not kind or target == gpu or (families[target] or {})[gpu or ""] then
            out[#out + 1] = block
        end
    end
    if next(kinds) and not gpu then
        error("this stack is built per GPU: set ROCM_GFX_TARGET, for example gfx1151")
    end
    for kind, found in pairs(kinds) do
        if not found then
            error("this lock has no " .. kind .. " package for GPU " .. gpu .. "; refusing to install a stack that could not use it")
        end
    end
    return table.concat(out)
end

-- Returns pins with hashes for what a source-only package needs to build, or nil
-- when every package has a wheel. uv takes build tools from the newest release
-- otherwise, whatever the lock says. setuptools is the only one in these locks.
function M.build_constraints(text)
    local _, blocks = split(text)
    local source_only, pin = false, nil
    for _, block in ipairs(blocks) do
        if not block:find("\nwheels = ", 1, true) then source_only = true end
        if name_of(block) == "setuptools" then
            pin = "setuptools==" .. block:match('\nversion = "([^"]+)"')
            for digest in block:gmatch('sha256 = "(%x+)"') do
                pin = pin .. " --hash=sha256:" .. digest
            end
        end
    end
    if not source_only then return nil end
    return (pin or error("a package needs building, but the lock does not pin setuptools")) .. "\n"
end

return M
