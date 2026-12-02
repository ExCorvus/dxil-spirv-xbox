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
// The door's input: everything the translator needs from one container whose DXIL part carries the GPU's own
// machine code instead of LLVM bitcode (the four bytes "NOBC" where the bitcode would be).
//
// Read from the container, in memory only:
//   * the public 'PSV0' part: the shader stage, the thread-group size and the wave lane counts it declares;
//   * the 'DXIL' part's directory (shader_program.*): the packed module, unpacked; its program, decoded linearly
//     to the program's last end word (several end words are normal in a compute program); its two tables;
//   * the directory entries of kind 0x7 and 0x12 as words. What they mean is not established; the translator
//     checks one reading of kind 0x7 against facts it can see (the thread-group size from 'PSV0', the registers
//     the program reads before writing them) and uses it only when every check holds.
#ifndef XBOX_DOOR_DOOR_INPUT_HPP
#define XBOX_DOOR_DOOR_INPUT_HPP

#include "shader_isa.hpp"
#include "shader_program.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xbox_door {

// The bitcode a container of the GPU's own machine code carries instead of LLVM bitcode.
bool is_machine_code_blob(const void* bitcode, std::size_t size);

struct DoorInput {
    bool ok = false;
    std::string reason;  // filled unless ok

    // 'PSV0' (public layout: the size of the runtime information, then the information itself).
    bool has_psv = false;
    std::uint32_t psv_info_bytes = 0;
    std::uint32_t wave_lanes_min = 0;   // MinimumExpectedWaveLaneCount
    std::uint32_t wave_lanes_max = 0;   // MaximumExpectedWaveLaneCount
    bool has_stage = false;
    std::uint32_t stage = 0;            // PSVShaderKind: 0 pixel, 1 vertex, 5 compute, 13 mesh, 14 amplification
    bool has_threads = false;
    std::uint32_t threads[3] = {0, 0, 0};

    // The inputs and outputs a drawing stage declares, exactly as the program wrote them: the container's
    // signature parts ('ISG1' / 'OSG1', or the older 'ISGN' / 'OSGN' / 'OSG5'), and the elements 'PSV0' lists
    // after its resources when its runtime information is of the second public version or later (they also carry
    // each element's interpolation mode). A part that is there but cannot be read is said in signature_reason.
    bool has_inputs = false, has_outputs = false;
    Signature inputs, outputs;
    std::string signature_reason;
    struct PsvElement {
        std::string name;
        std::vector<std::uint32_t> indexes;  // one semantic index per row
        std::uint8_t rows = 0, start_row = 0, columns = 0, start_column = 0;
        std::uint8_t kind = 0;               // PSVSemanticKind (the system value of the element)
        std::uint8_t component_type = 0;     // PSVComponentType
        std::uint8_t interpolation = 0;      // PSVInterpolationMode (0 undefined, 1 constant, 2 linear, ...)
        std::uint8_t dynamic_mask_and_stream = 0;
    };
    bool has_psv_elements = false;
    std::vector<PsvElement> psv_inputs, psv_outputs, psv_patch_or_primitive;

    // The 'DXIL' part's directory.
    std::vector<ProgramDirectoryEntry> entries;
    std::vector<std::uint32_t> words_7;   // the entry of kind 0x7, as words (empty when there is none)
    std::vector<std::uint32_t> words_12;  // the entry of kind 0x12

    // The unpacked module, its program and its tables.
    std::vector<std::uint8_t> module;
    ModuleProgram program;
    ModuleTables tables;
    DecodedShader shader;
};

DoorInput read_door_input(const std::uint8_t* data, std::size_t size);

} // namespace xbox_door

#endif // XBOX_DOOR_DOOR_INPUT_HPP
