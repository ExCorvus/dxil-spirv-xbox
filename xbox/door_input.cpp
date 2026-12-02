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

// The elements 'PSV0' lists after its resources (public layout, DirectXShaderCompiler's
// DxilPipelineStateValidation.h): the resource count and, when it is not zero, the record size and the records;
// then the string table (its size, its bytes), the semantic index table (its count, its 32-bit entries), and,
// when the runtime information names any element, the element size and the input, output and patch-constant or
// primitive elements, in that order. An element (16 bytes at least): the name's offset in the string table, the
// offset of its first semantic index in the index table, its rows, its first row, its columns (bits 0-3) and
// first column (bits 4-5), its semantic kind, its component type, its interpolation mode, its dynamic mask and
// stream. Anything that does not fit leaves the elements unread and says so in signature_reason.
void read_psv_elements(DoorInput& in, const std::uint8_t* part, std::size_t size, std::uint32_t info,
                       std::uint32_t inputs, std::uint32_t outputs, std::uint32_t patch) {
    const auto fail = [&in](const std::string& why) {
        in.psv_inputs.clear();
        in.psv_outputs.clear();
        in.psv_patch_or_primitive.clear();
        if (in.signature_reason.empty()) {
            in.signature_reason = "its 'PSV0' elements could not be read: " + why;
        }
    };
    std::uint64_t at = 4ull + info;
    if (at + 4 > size) {
        return fail("no resource count after the runtime information");
    }
    const std::uint64_t resources = dword(part + at);
    at += 4;
    if (resources) {
        if (at + 4 > size) {
            return fail("no resource record size");
        }
        const std::uint64_t record = dword(part + at);
        at += 4 + resources * record;
    }
    if (at + 4 > size) {
        return fail("no string table size");
    }
    const std::uint64_t strings_bytes = dword(part + at);
    const std::uint64_t strings_at = at + 4;
    at = strings_at + strings_bytes;
    if (at + 4 > size) {
        return fail("the string table runs past the part");
    }
    const std::uint64_t index_count = dword(part + at);
    const std::uint64_t indexes_at = at + 4;
    at = indexes_at + 4 * index_count;
    if (at > size) {
        return fail("the semantic index table runs past the part");
    }
    const std::uint64_t total = std::uint64_t(inputs) + outputs + patch;
    if (!total) {
        in.has_psv_elements = true;
        return;
    }
    if (at + 4 > size) {
        return fail("no element size");
    }
    const std::uint64_t element = dword(part + at);
    at += 4;
    if (element < 16 || at + total * element > size) {
        return fail("the elements do not fit in the part (" + std::to_string(element) + " bytes each)");
    }
    for (std::uint64_t i = 0; i < total; ++i) {
        const std::uint8_t* e = part + at + i * element;
        DoorInput::PsvElement out;
        const std::uint64_t name_at = dword(e);
        const std::uint64_t index_at = dword(e + 4);
        out.rows = e[8];
        out.start_row = e[9];
        out.columns = e[10] & 0xF;
        out.start_column = (e[10] >> 4) & 0x3;
        out.kind = e[11];
        out.component_type = e[12];
        out.interpolation = e[13];
        out.dynamic_mask_and_stream = e[14];
        if (name_at >= strings_bytes) {
            return fail("an element's name lies outside the string table");
        }
        for (std::uint64_t c = strings_at + name_at; c < strings_at + strings_bytes && part[c]; ++c) {
            out.name.push_back(static_cast<char>(part[c]));
        }
        if (index_at + out.rows > index_count) {
            return fail("an element's semantic indexes lie outside the index table");
        }
        for (std::uint32_t r = 0; r < out.rows; ++r) {
            out.indexes.push_back(dword(part + indexes_at + 4 * (index_at + r)));
        }
        (i < inputs ? in.psv_inputs : i < std::uint64_t(inputs) + outputs ? in.psv_outputs : in.psv_patch_or_primitive)
            .push_back(std::move(out));
    }
    in.has_psv_elements = true;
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
        if (info >= 36) {
            read_psv_elements(in, part, chunk.size, info, p[28], p[29], p[30]);
        }
        break;
    }

    // The signature parts.
    for (const ShaderChunk& chunk : container.chunks) {
        char name[5] = {};
        std::memcpy(name, &chunk.fourcc, 4);
        const std::string tag(name);
        const bool input = tag == "ISG1" || tag == "ISGN";
        const bool output = tag == "OSG1" || tag == "OSGN" || tag == "OSG5";
        if (!input && !output) {
            continue;
        }
        Signature read = read_signature(name, data + chunk.offset + kChunkHeaderBytes, chunk.size);
        if (!read.found) {
            if (in.signature_reason.empty()) {
                in.signature_reason = "its '" + tag + "' part could not be read: " + read.reason;
            }
            continue;
        }
        if (input) {
            in.has_inputs = true;
            in.inputs = std::move(read);
        } else {
            in.has_outputs = true;
            in.outputs = std::move(read);
        }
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

    const ShaderStage stage = !in.has_stage    ? ShaderStage::kUnknown
                              : in.stage == 5 ? ShaderStage::kCompute
                              : in.stage == 1 ? ShaderStage::kVertex
                              : in.stage == 0 ? ShaderStage::kPixel
                                              : ShaderStage::kUnknown;
    in.shader = decode_program(in.module.data() + in.program.code_offset, in.program.code_bytes,
                               in.program.program_bytes, stage);
    if (!in.shader.ok) {
        return refuse(in, "the program could not be read to its end: " + in.shader.bad_reason);
    }
    in.ok = true;
    return in;
}

} // namespace xbox_door
