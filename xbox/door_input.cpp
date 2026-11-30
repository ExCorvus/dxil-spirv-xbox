/* Copyright (c) 2026 ExCorvus
 *
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */
#include "door_input.hpp"

#include "shader_container.hpp"

#include <cstring>

namespace xbox_door {

namespace {

constexpr std::uint32_t kPsv0Fourcc = 0x30565350u;  // 'PSV0' little-endian
constexpr std::uint32_t kChunkHeaderBytes = 8;

std::uint32_t dword(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

DoorInput refuse(DoorInput in, const std::string& reason) {
    in.ok = false;
    in.reason = reason;
    return in;
}

} // namespace

bool is_machine_code_blob(const void* bitcode, std::size_t size) {
    return bitcode && size == 4 && std::memcmp(bitcode, "NOBC", 4) == 0;
}

DoorInput read_door_input(const std::uint8_t* data, std::size_t size) {
    DoorInput in;
    const ShaderContainer container = read_shader_container(data, size);
    if (!container.ok() || container.kind != ContainerKind::kDxbc) {
        return refuse(in, "the container could not be read: " + container.reason);
    }

    // 'PSV0': the runtime information block (public layout PSVRuntimeInfo0..3).
    for (const ShaderChunk& chunk : container.chunks) {
        if (chunk.fourcc != kPsv0Fourcc) {
            continue;
        }
        const std::uint8_t* part = data + chunk.offset + kChunkHeaderBytes;
        if (chunk.size < 4) {
            break;
        }
        const std::uint32_t info = dword(part);
        if (info > chunk.size - 4) {
            break;
        }
        const std::uint8_t* p = part + 4;
        in.has_psv = true;
        in.psv_info_bytes = info;
        if (info >= 24) {
            in.wave_lanes_min = dword(p + 16);
            in.wave_lanes_max = dword(p + 20);
        }
        if (info >= 36) {
            in.has_stage = true;
            in.stage = p[24];
        }
        if (info >= 48) {
            in.has_threads = true;
            in.threads[0] = dword(p + 36);
            in.threads[1] = dword(p + 40);
            in.threads[2] = dword(p + 44);
        }
        break;
    }

    PackedProgram packed = read_packed_program(data, size);
    if (!packed.ok()) {
        return refuse(in, "the program block could not be read: " + packed.reason);
    }
    in.entries = packed.entries;
    for (const ProgramDirectoryEntry& entry : packed.entries) {
        std::vector<std::uint32_t>* words = entry.kind == 0x7 ? &in.words_7 : entry.kind == 0x12 ? &in.words_12 : nullptr;
        if (!words || entry.size % 4) {
            continue;
        }
        const std::uint8_t* at = data + packed.part_offset + entry.offset;
        for (std::uint32_t i = 0; i < entry.size / 4; ++i) {
            words->push_back(dword(at + 4 * i));
        }
    }
    in.module = std::move(packed.bytes);

    in.program = find_module_program(in.module.data(), in.module.size());
    if (!in.program.found) {
        return refuse(in, "the program could not be found in its module: " + in.program.reason);
    }
    in.tables = read_module_tables(in.module.data(), in.module.size(), in.program);
    if (!in.tables.found) {
        return refuse(in, "the module's tables could not be read: " + in.tables.reason);
    }
    if (!in.tables.understood) {
        return refuse(in, "the module's tables hold an entry of a kind not read yet: " + in.tables.not_understood);
    }

    const ShaderStage stage = in.has_stage && in.stage == 5 ? ShaderStage::kCompute : ShaderStage::kUnknown;
    in.shader = decode_program(in.module.data() + in.program.code_offset, in.program.code_bytes,
                               in.program.program_bytes, stage);
    if (!in.shader.ok) {
        return refuse(in, "the program could not be read to its end: " + in.shader.bad_reason);
    }
    in.ok = true;
    return in;
}

} // namespace xbox_door
