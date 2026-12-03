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
// A check of the door on shaders made by hand. Each container below has the shape of the containers the Windows
// console's shader compiler writes (a 'DXBC' container with a 'PSV0' part and a 'DXIL' part whose bitcode is the
// four bytes "NOBC", a directory, and a packed module holding the program and its two tables), and holds a small
// calculating program in the GPU's machine code, written word by word below. Each goes through dxil-spirv's C
// interface; the SPIR-V written for it is saved for spirv-val. No game data: every byte is made here.
//
// Build (x64 Visual Studio prompt, after vkd3d-xbox is built; paths from E:\vkd3d-fork):
//   cl /nologo /std:c++17 /EHsc /MT /I subprojects\dxil-spirv subprojects\dxil-spirv\xbox\door_test.cpp
//      build\subprojects\dxil-spirv\libdxil-spirv.a build\subprojects\dxil-spirv\libxbox_door.a
//      build\subprojects\dxil-spirv\libdxbc_spv_module.a
//      build\subprojects\dxil-spirv\subprojects\dxbc-spirv\libdxbc_spv.a
// Run: door_test <folder for the .spv files>; then spirv-val each file.

#include "dxil_spirv_c.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace
{
using Bytes = std::vector<uint8_t>;

void put32(Bytes &b, uint32_t v)
{
	for (int i = 0; i < 4; i++)
		b.push_back(uint8_t(v >> (8 * i)));
}

void set32(Bytes &b, size_t at, uint32_t v)
{
	for (int i = 0; i < 4; i++)
		b[at + i] = uint8_t(v >> (8 * i));
}

void put_tag(Bytes &b, const char *tag)
{
	b.insert(b.end(), tag, tag + 4);
}

// A zlib stream of stored (uncompressed) blocks around `data`.
Bytes zlib_stored(const Bytes &data)
{
	Bytes z = { 0x78, 0x01 };
	size_t at = 0;
	do
	{
		const size_t n = std::min<size_t>(data.size() - at, 65535);
		z.push_back(at + n == data.size() ? 1 : 0);
		z.push_back(uint8_t(n));
		z.push_back(uint8_t(n >> 8));
		z.push_back(uint8_t(~n));
		z.push_back(uint8_t(~n >> 8));
		z.insert(z.end(), data.begin() + at, data.begin() + at + n);
		at += n;
	} while (at < data.size());
	uint32_t a = 1, b = 0;
	for (uint8_t c : data)
	{
		a = (a + c) % 65521;
		b = (b + a) % 65521;
	}
	const uint32_t adler = (b << 16) | a;
	for (int shift = 24; shift >= 0; shift -= 8)
		z.push_back(uint8_t(adler >> shift));
	return z;
}

struct TableEntry
{
	uint32_t a, b, c, d, e;
};

// The setup words the Windows console's shader compiler keeps before the code (FINDINGS 2026-12-01): COMPUTE_PGM_RSRC2 and
// the thread counts; the record names the user registers (+0x14, upper half) and the group memory used (+0x4C).
struct Setup
{
	uint32_t rsrc2;
	uint32_t threads[3];
	uint32_t lds_used;
};

// The module: header (its number at +0x40), record at +0xC0 (0x70 bytes), an eight-byte place, the setup words, code
// at +0x150 with filler to a multiple of 64 bytes, the first table, the second table, the name record.
Bytes module_of(const std::vector<uint32_t> &code, const std::vector<TableEntry> &first,
                const std::vector<TableEntry> &second, const Setup &setup)
{
	constexpr size_t kRecordAt = 0xC0, kCodeAt = 0x150;
	Bytes m;
	put_tag(m, "FSSM");
	put32(m, 0x101);
	put32(m, 0);
	put32(m, 0);
	put32(m, 6);
	put32(m, 0);
	while (m.size() < 0x78)
		put32(m, 0xDEADBEEFu);
	set32(m, 0x40, uint32_t(kRecordAt - 0x10));
	set32(m, 0x44, 0);
	while (m.size() < kCodeAt)
		put32(m, 0);
	for (uint32_t w : code)
		put32(m, w);
	while ((m.size() - kCodeAt) % 64)
		put32(m, 0xBF9F0000u);
	const size_t code_bytes = m.size() - kCodeAt;
	const size_t first_at = m.size();
	for (const TableEntry &e : first)
	{
		put32(m, e.a);
		put32(m, e.b);
		put32(m, e.c);
		put32(m, e.d);
		put32(m, e.e);
	}
	const size_t second_at = m.size();
	for (const TableEntry &e : second)
	{
		put32(m, e.a);
		put32(m, e.b);
		put32(m, e.c);
		put32(m, e.d);
		put32(m, e.e);
	}
	const size_t name_at = m.size();
	static const char kName[] = "CS_Door_Test";
	const uint32_t length = uint32_t(sizeof(kName) - 1);
	put32(m, 0);
	put32(m, 0);
	put32(m, 0xFFFFFFFFu);
	put32(m, 0);
	put32(m, length << 16);
	m.insert(m.end(), kName, kName + length);
	set32(m, 8, uint32_t(m.size() - 16));
	set32(m, kRecordAt, uint32_t(kCodeAt - 0x10));
	set32(m, kRecordAt + 8, uint32_t(code_bytes));
	set32(m, kRecordAt + 0x28, uint32_t(first_at - 0x10));
	set32(m, kRecordAt + 0x30, second.empty() ? 0xDEADBEEFu : uint32_t(second_at - 0x10));
	set32(m, kRecordAt + 0x38, uint32_t(first.size()));
	set32(m, kRecordAt + 0x3C, uint32_t(second.size()));
	set32(m, kRecordAt + 0x60, uint32_t(name_at - 0x10));
	set32(m, kRecordAt + 0x68, 1);
	set32(m, kRecordAt + 0x6C, 20 + length);
	set32(m, kRecordAt + 0x14, ((setup.rsrc2 >> 1) & 31) << 16);
	set32(m, kRecordAt + 0x4C, setup.lds_used);
	set32(m, kRecordAt + 0x70, 0xDEADBEEFu);
	set32(m, kRecordAt + 0x74, 0xDEADBEEFu);
	set32(m, kRecordAt + 0x78, setup.rsrc2);
	for (int i = 0; i < 3; i++)
		set32(m, kRecordAt + 0x7C + 4 * i, setup.threads[i]);
	return m;
}

struct Shader
{
	const char *name;
	std::vector<uint32_t> code;
	std::vector<TableEntry> first, second;
	uint32_t threads[3];
	uint32_t lanes;                // the wave lane count 'PSV0' declares (minimum and maximum; 0: left open)
	uint32_t rsrc2;                // the setup word COMPUTE_PGM_RSRC2
	uint32_t lds_used;             // the group memory the record says the shader uses
	bool setup_mismatch;           // the setup words' thread counts differ from 'PSV0's
	bool expect_made;
	uint32_t stage = 5;            // 'PSV0's stage: 5 calculating, 1 vertex, 0 pixel
	// A drawing stage's lists, as the program's containers carry them: 'ISG1' / 'OSG1' and 'PSV0's own elements.
	struct Element
	{
		const char *name;
		uint32_t index, system_value, component_type, shader_register, mask, interpolation;
		uint32_t use = ~0u;  // the components the shader reads (the mask word's second byte); all of the mask if not given
	};
	std::vector<Element> inputs = {}, outputs = {};
};

// A signature part ('ISG1' / 'OSG1'): the count, the number 8, eight words per element (stream, name offset, index,
// system value, component type, register, mask word, minimum precision), then the names.
Bytes signature_part(const std::vector<Shader::Element> &elements)
{
	Bytes b;
	put32(b, uint32_t(elements.size()));
	put32(b, 8);
	const size_t records = b.size();
	for (size_t i = 0; i < elements.size(); i++)
		for (int w = 0; w < 8; w++)
			put32(b, 0);
	for (size_t i = 0; i < elements.size(); i++)
	{
		const Shader::Element &e = elements[i];
		const size_t at = records + 32 * i;
		set32(b, at + 4, uint32_t(b.size()));
		set32(b, at + 8, e.index);
		set32(b, at + 12, e.system_value);
		set32(b, at + 16, e.component_type);
		set32(b, at + 20, e.shader_register);
		set32(b, at + 24, e.mask | ((e.use == ~0u ? e.mask : e.use) << 8));
		b.insert(b.end(), e.name, e.name + std::strlen(e.name) + 1);
	}
	while (b.size() % 4)
		b.push_back(0);
	return b;
}

Bytes container_of(const Shader &s)
{
	// 'PSV0': the size of the runtime information, then the information (stage at +24, lanes at +16/+20,
	// thread-group size at +36).
	Bytes psv;
	put32(psv, 52);
	for (int i = 0; i < 13; i++)
		put32(psv, 0);
	set32(psv, 4 + 16, s.lanes);
	set32(psv, 4 + 20, s.lanes);
	psv[4 + 24] = uint8_t(s.stage);
	set32(psv, 4 + 36, s.threads[0]);
	set32(psv, 4 + 40, s.threads[1]);
	set32(psv, 4 + 44, s.threads[2]);
	put32(psv, 0);  // no resource records
	if (s.stage != 5)
	{
		// The elements after the resources: the string table, the semantic index table, the element size, the
		// elements (16 bytes: name offset, index offset, rows, first row, columns, kind, component type,
		// interpolation mode, dynamic mask and stream, reserved).
		psv[4 + 28] = uint8_t(s.inputs.size());
		psv[4 + 29] = uint8_t(s.outputs.size());
		Bytes strings, elements;
		std::vector<uint32_t> indexes;
		auto add = [&](const Shader::Element &e, uint8_t row) {
			put32(elements, uint32_t(strings.size()));
			put32(elements, uint32_t(indexes.size()));
			elements.push_back(1);
			elements.push_back(row);
			elements.push_back(4);
			elements.push_back(uint8_t(e.system_value == 1 ? 3 : e.system_value == 64 ? 16 : 0));
			elements.push_back(uint8_t(e.component_type == 3 ? 9 : 0));
			elements.push_back(uint8_t(e.interpolation));
			elements.push_back(uint8_t(e.mask));
			elements.push_back(0);
			strings.insert(strings.end(), e.name, e.name + std::strlen(e.name) + 1);
			indexes.push_back(e.index);
		};
		for (const auto &e : s.inputs)
			add(e, uint8_t(e.shader_register));
		for (const auto &e : s.outputs)
			add(e, uint8_t(e.shader_register));
		while (strings.size() % 4)
			strings.push_back(0);
		put32(psv, uint32_t(strings.size()));
		psv.insert(psv.end(), strings.begin(), strings.end());
		put32(psv, uint32_t(indexes.size()));
		for (uint32_t i : indexes)
			put32(psv, i);
		put32(psv, 16);
		psv.insert(psv.end(), elements.begin(), elements.end());
	}

	// 'DXIL': program header, directory, the entries' bytes, then "NOBC" where the bitcode offset points.
	Setup setup = { s.rsrc2, { s.threads[0] + (s.setup_mismatch ? 1u : 0u), s.threads[1], s.threads[2] }, s.lds_used };
	const Bytes module = module_of(s.code, s.first, s.second, setup);
	const Bytes stream = zlib_stored(module);
	Bytes block;
	put_tag(block, "XBCH");
	put32(block, 3);
	put32(block, uint32_t(stream.size()));
	put32(block, 0);
	put32(block, uint32_t(module.size()));
	put32(block, 0);
	block.insert(block.end(), stream.begin(), stream.end());
	// The entry of kind 0x7: the part's own program header and the four bytes where the bitcode would be, as in the
	// Windows console's containers (FINDINGS 2026-12-01).
	Bytes words7;
	for (uint32_t w : { 0x00050066u, 0x80000000u, 0x4C495844u, 0x106u, 0x10u, 4u, 0x43424F4Eu })
		put32(words7, w);
	const Bytes words12(16, 0);

	Bytes part;
	put32(part, 0x00050060);
	put32(part, 0);
	put_tag(part, "DXIL");
	put32(part, 0x100);
	put32(part, 0);  // bitcode offset, set below
	put32(part, 4);
	put_tag(part, "XDAT");
	put32(part, 3);
	put32(part, 3 * 12);
	uint32_t at = uint32_t(part.size() + 3 * 12);
	const Bytes *entries[3] = { &words12, &block, &words7 };
	const uint32_t kinds[3] = { 0x12, 0x0D, 0x07 };
	for (int i = 0; i < 3; i++)
	{
		put32(part, kinds[i]);
		put32(part, at);
		put32(part, uint32_t(entries[i]->size()));
		at += uint32_t(entries[i]->size());
	}
	for (const Bytes *e : entries)
		part.insert(part.end(), e->begin(), e->end());
	while (part.size() % 4)
		part.push_back(0);
	set32(part, 16, uint32_t(part.size() - 8));
	put_tag(part, "NOBC");
	set32(part, 4, uint32_t(part.size() / 4));

	std::vector<std::pair<const char *, Bytes>> chunks;
	if (s.stage != 5)
	{
		chunks.emplace_back("ISG1", signature_part(s.inputs));
		chunks.emplace_back("OSG1", signature_part(s.outputs));
	}
	chunks.emplace_back("PSV0", psv);
	chunks.emplace_back("DXIL", part);

	Bytes c;
	put_tag(c, "DXBC");
	for (int i = 0; i < 16; i++)
		c.push_back(0);
	put32(c, 1);
	put32(c, 0);
	put32(c, uint32_t(chunks.size()));
	const size_t table = c.size();
	for (size_t i = 0; i < chunks.size(); i++)
		put32(c, 0);
	for (size_t i = 0; i < chunks.size(); i++)
	{
		set32(c, table + 4 * i, uint32_t(c.size()));
		put_tag(c, chunks[i].first);
		put32(c, uint32_t(chunks[i].second.size()));
		c.insert(c.end(), chunks[i].second.begin(), chunks[i].second.end());
	}
	set32(c, 0x18, uint32_t(c.size()));
	return c;
}

void log_line(void *, dxil_spv_log_level, const char *msg)
{
	std::printf("    dxil-spirv: %s", msg);
}

// The graphics library's answer for a view taken from the resource heap by number, as vkd3d gives it in the port
// (libs/vkd3d-shader/dxil.c, dxil_resource_is_global_heap): a binding over the whole heap (register, space and count
// all UINT32_MAX) is answered from the heap; here in a set of its own for read-only and for writable views. Every
// other binding gets dxil-spirv's own default answer (dxil_spirv_c.cpp), so the other tests run as before.
bool whole_heap(const dxil_spv_d3d_binding &d)
{
	return d.register_index == UINT32_MAX && d.register_space == UINT32_MAX && d.range_size == UINT32_MAX;
}

dxil_spv_bool srv_answer(void *, const dxil_spv_d3d_binding *d, dxil_spv_srv_vulkan_binding *v)
{
	*v = {};
	const bool heap = whole_heap(*d);
	v->buffer_binding.set = heap ? 10 : d->register_space;
	v->buffer_binding.binding = heap ? 0 : d->register_index;
	v->buffer_binding.bindless.use_heap = heap ? DXIL_SPV_TRUE : DXIL_SPV_FALSE;
	v->buffer_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
	return DXIL_SPV_TRUE;
}

dxil_spv_bool uav_answer(void *, const dxil_spv_uav_d3d_binding *d, dxil_spv_uav_vulkan_binding *v)
{
	*v = {};
	const bool heap = whole_heap(d->d3d_binding);
	v->buffer_binding.set = heap ? 11 : d->d3d_binding.register_space;
	v->buffer_binding.binding = heap ? 0 : d->d3d_binding.register_index;
	v->buffer_binding.bindless.use_heap = heap ? DXIL_SPV_TRUE : DXIL_SPV_FALSE;
	v->buffer_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
	v->counter_binding.set = heap ? 12 : d->d3d_binding.register_space + 1;
	v->counter_binding.binding = heap ? 0 : d->d3d_binding.register_index;
	v->counter_binding.bindless.use_heap = heap ? DXIL_SPV_TRUE : DXIL_SPV_FALSE;
	v->counter_binding.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
	return DXIL_SPV_TRUE;
}

// Returns true when the shader came out as the test expects.
bool run(const Shader &s, const std::string &folder)
{
	const Bytes c = container_of(s);
	std::printf("%s (%u bytes):\n", s.name, unsigned(c.size()));
	dxil_spv_begin_thread_allocator_context();
	dxil_spv_set_thread_log_callback(log_line, nullptr);
	dxil_spv_parsed_blob blob = nullptr;
	dxil_spv_converter converter = nullptr;
	bool made = false;
	if (dxil_spv_parse_dxil_blob(c.data(), c.size(), &blob) == DXIL_SPV_SUCCESS &&
	    dxil_spv_create_converter(blob, &converter) == DXIL_SPV_SUCCESS &&
	    (dxil_spv_converter_set_srv_remapper(converter, srv_answer, nullptr),
	     dxil_spv_converter_set_uav_remapper(converter, uav_answer, nullptr),
	     dxil_spv_converter_run(converter) == DXIL_SPV_SUCCESS))
	{
		dxil_spv_compiled_spirv spirv = {};
		if (dxil_spv_converter_get_compiled_spirv(converter, &spirv) == DXIL_SPV_SUCCESS && spirv.size)
		{
			const std::string path = folder + "\\" + s.name + ".spv";
			if (FILE *f = std::fopen(path.c_str(), "wb"))
			{
				std::fwrite(spirv.data, 1, spirv.size, f);
				std::fclose(f);
				made = true;
				std::printf("    made: %u bytes of SPIR-V -> %s\n", unsigned(spirv.size), path.c_str());
			}
		}
	}
	if (converter)
		dxil_spv_converter_free(converter);
	if (blob)
		dxil_spv_parsed_blob_free(blob);
	dxil_spv_end_thread_allocator_context();
	if (!made)
		std::printf("    not made\n");
	const bool ok = made == s.expect_made;
	std::printf("    %s\n", ok ? "as expected" : "NOT as expected");
	return ok;
}

} // namespace

int main(int argc, char **argv)
{
	const std::string folder = argc > 1 ? argv[1] : ".";

	// A descriptor table in s2 (root parameter 0), holding at its place 0 a writable raw buffer.
	const std::vector<TableEntry> table_s2 = { { 3, 0, 1, 0, 2 } };
	const std::vector<TableEntry> buffer_uav = { { 0x0303, 0, 0, 0, 0x0204 } };
	// COMPUTE_PGM_RSRC2: four user registers (s0..s3), and what the hardware fills after them.
	constexpr uint32_t kUser4 = 4u << 1, kTgidX = 1u << 7, kTgSize = 1u << 10, kTwoThreadNumbers = 1u << 11;
	constexpr uint32_t kGroupMemory512 = 1u << 15;

	// Wave64, 64 x 1 x 1 threads, its group's number in s4, the group's shared memory (512 bytes reserved), a
	// barrier, a swizzle, a lane mask, a buffer store.
	Shader lanes_and_memory = {
		"door_wave64_lds_buffer",
		{
			0xBE830380u,               // s_mov_b32 s3, 0
			0xF4080201u, 0xFA000000u,  // s_load_dwordx4 s[8:11], s[2:3], 0x0
			0x8F058604u,               // s_lshl_b32 s5, s4, 6
			0x4A020005u,               // v_add_nc_u32 v1, s5, v0
			0x34020282u,               // v_lshlrev_b32 v1, 2, v1
			0x34060082u,               // v_lshlrev_b32 v3, 2, v0
			0xD8340000u, 0x00000103u,  // ds_write_b32 v3, v1
			0xBF8CC07Fu,               // s_waitcnt lgkmcnt(0)
			0xBF8A0000u,               // s_barrier
			0xD8D80004u, 0x04000003u,  // ds_read_b32 v4, v3 offset:4
			0xD8D480B1u, 0x05000100u,  // ds_swizzle_b32 v5, v1 offset:swizzle(QUAD_PERM,1,0,3,2)
			0x4A080B04u,               // v_add_nc_u32 v4, v4, v5
			0x7D8800BFu,               // v_cmp_gt_u32 vcc, 63, v0
			0xBE8C246Au,               // s_and_saveexec_b64 s[12:13], vcc
			0xBF880003u,               // s_cbranch_execz 3 (to s_or_b64)
			0x7E040D04u,               // v_cvt_f32_u32 v2, v4
			0xE0701000u, 0x80020201u,  // buffer_store_dword v2, v1, s[8:11], 0 offen
			0x88FE0C7Eu,               // s_or_b64 exec, exec, s[12:13]
			0xBF810000u,               // s_endpgm
		},
		table_s2, buffer_uav, { 64, 1, 1 }, 0, kUser4 | kTgidX | kGroupMemory512, 260, false, true,
	};

	// The same with a lane permute across 16 lanes in place of the swizzle: v_permlane16_b32 v5, v1, s6, s7, the
	// selects in s6 (lanes 0-7) and s7 (lanes 8-15) turning each group of 16 around. Made.
	Shader permlane16 = lanes_and_memory;
	permlane16.name = "door_wave64_permlane16";
	permlane16.code.erase(permlane16.code.begin() + 13, permlane16.code.begin() + 15);
	permlane16.code.insert(permlane16.code.begin() + 13, {
		0xBE8603FFu, 0x89ABCDEFu,  // s_mov_b32 s6, 0x89abcdef
		0xBE8703FFu, 0x01234567u,  // s_mov_b32 s7, 0x01234567
		0xD7770005u, 0x001C0D01u,  // v_permlane16_b32 v5, v1, s6, s7
	});
	// The same across the two groups of 16 (v_permlanex16_b32), with fetch inactive and bound control set (op_sel
	// bits 0 and 1). Made.
	Shader permlanex16 = permlane16;
	permlanex16.name = "door_wave64_permlanex16_fi_bound_ctrl";
	permlanex16.code[17] = 0xD7781805u;  // v_permlanex16_b32 v5, v1, s6, s7 op_sel:[1,1]

	// The same with the 16-bit class test in place of its compare: v_cmp_class_f16 vcc, v1, v0 (VOPC opcode 143), the
	// kinds asked for in v0. Made.
	Shader class_f16 = lanes_and_memory;
	class_f16.name = "door_wave64_cmp_class_f16";
	class_f16.code[16] = 0x7D1E0101u;  // v_cmp_class_f16 vcc, v1, v0
	// Its VOP3 form, the high half of v1 (op_sel bit 0), abs and neg on it. Made.
	Shader class_f16_vop3 = lanes_and_memory;
	class_f16_vop3.name = "door_wave64_cmp_class_f16_vop3_hi_abs_neg";
	class_f16_vop3.code[16] = 0xD48F096Au;  // v_cmp_class_f16 vcc, -|v1.h|, v0
	class_f16_vop3.code.insert(class_f16_vop3.code.begin() + 17, 0x20020101u);
	// The form that writes the lane mask (v_cmpx_class_f16, VOPC opcode 159). Made.
	Shader cmpx_class_f16 = lanes_and_memory;
	cmpx_class_f16.name = "door_wave64_cmpx_class_f16";
	cmpx_class_f16.code[16] = 0x7D3E0101u;  // v_cmpx_class_f16 v1, v0
	// The three mix multiply-adds in place of the conversion before the store (VOP3P opcodes 32, 33 and 34; two
	// words each, so the branch over them is one word longer). All sources 32-bit floats, the result 32-bit. Made.
	Shader fma_mix = lanes_and_memory;
	fma_mix.name = "door_wave64_fma_mix_f32";
	fma_mix.code[18] = 0xBF880004u;  // s_cbranch_execz 4
	fma_mix.code[19] = 0xCC200002u;  // v_fma_mix_f32 v2, v4, v5, v1
	fma_mix.code.insert(fma_mix.code.begin() + 20, 0x04060B04u);
	// All sources 16-bit floats from the low halves, the result narrowed into the low half of v2. Made.
	Shader fma_mixlo = lanes_and_memory;
	fma_mixlo.name = "door_wave64_fma_mixlo_f16";
	fma_mixlo.code[18] = 0xBF880004u;
	fma_mixlo.code[19] = 0xCC214002u;  // v_fma_mixlo_f16 v2, v4.l, v5.l, v1.l
	fma_mixlo.code.insert(fma_mixlo.code.begin() + 20, 0x1C060B04u);
	// The first source from the high half, the second absolute, the third negated, clamped, the result into the
	// high half of v2. Made.
	Shader fma_mixhi = lanes_and_memory;
	fma_mixhi.name = "door_wave64_fma_mixhi_f16_hi_abs_neg_clamp";
	fma_mixhi.code[18] = 0xBF880004u;
	fma_mixhi.code[19] = 0xCC22CA02u;  // v_fma_mixhi_f16 v2, v4.h, |v5.l|, -v1.l clamp
	fma_mixhi.code.insert(fma_mixhi.code.begin() + 20, 0x9C060B04u);

	// A lane read into a scalar register that nothing else writes, and a vector add that takes it: the register
	// is written by the program, so it is no value expected at the start. Made.
	Shader readlane_scalar = lanes_and_memory;
	readlane_scalar.name = "door_wave64_readlane_into_scalar";
	readlane_scalar.code[13] = 0xD760000Eu;  // v_readlane_b32 s14, v1, 0
	readlane_scalar.code[14] = 0x00010101u;
	readlane_scalar.code[15] = 0x4A08080Eu;  // v_add_nc_u32 v4, s14, v4

	// Wave32, 8 x 8 x 1 threads; a read-only texture at place 0 and a writable texture at place 1 of the table in
	// s2; thread numbers in v0 and v1.
	Shader images = {
		"door_wave32_images",
		{
			0xBE830380u,               // s_mov_b32 s3, 0
			0xF40C0201u, 0xFA000000u,  // s_load_dwordx8 s[8:15], s[2:3], 0x0
			0xF40C0401u, 0xFA000020u,  // s_load_dwordx8 s[16:23], s[2:3], 0x20
			0xBF8CC07Fu,               // s_waitcnt lgkmcnt(0)
			0xF0001F08u, 0x00020400u,  // image_load v[4:7], v[0:1], s[8:15] dmask:0xf dim:2D unorm
			0xF0201F08u, 0x00040400u,  // image_store v[4:7], v[0:1], s[16:23] dmask:0xf dim:2D unorm
			0xBF810000u,               // s_endpgm
		},
		table_s2, { { 0x0300, 0, 0, 0, 0x0208 }, { 0x0303, 8, 1, 0, 0x0208 } }, { 8, 8, 1 }, 32,
		kUser4 | kTwoThreadNumbers, 0, false, true,
	};

	// As above with 16-bit addresses and data (a16, d16): the place (x, y) packed into one register, the four values
	// read and written two to a register as halves.
	Shader images_16bit = {
		"door_wave32_images_16bit",
		{
			0xBE830380u,               // s_mov_b32 s3, 0
			0xF40C0201u, 0xFA000000u,  // s_load_dwordx8 s[8:15], s[2:3], 0x0
			0xF40C0401u, 0xFA000020u,  // s_load_dwordx8 s[16:23], s[2:3], 0x20
			0xBF8CC07Fu,               // s_waitcnt lgkmcnt(0)
			0x34040290u,               // v_lshlrev_b32 v2, 16, v1
			0x38040500u,               // v_or_b32 v2, v0, v2
			0xF0001F08u, 0xC0020402u,  // image_load v[4:5], v2, s[8:15] dmask:0xf dim:2D unorm a16 d16
			0xF0201F08u, 0xC0040402u,  // image_store v[4:5], v2, s[16:23] dmask:0xf dim:2D unorm a16 d16
			0xBF810000u,               // s_endpgm
		},
		table_s2, { { 0x0300, 0, 0, 0, 0x0208 }, { 0x0303, 8, 1, 0, 0x0208 } }, { 8, 8, 1 }, 32,
		kUser4 | kTwoThreadNumbers, 0, false, true,
	};

	// A store into a three-dimensional picture with 16-bit addresses and data, like a volume filled slice by slice:
	// (x, y) in one register, z (the group's number) in the next, four halves in two registers.
	Shader volume_16bit = {
		"door_wave64_volume_16bit",
		{
			0xBE830380u,               // s_mov_b32 s3, 0
			0xF40C0401u, 0xFA000020u,  // s_load_dwordx8 s[16:23], s[2:3], 0x20
			0xBF8CC07Fu,               // s_waitcnt lgkmcnt(0)
			0x34040290u,               // v_lshlrev_b32 v2, 16, v1
			0x38040500u,               // v_or_b32 v2, v0, v2
			0x7E060204u,               // v_mov_b32 v3, s4
			0x7E0802FFu, 0x3C003800u,  // v_mov_b32 v4, 0x3c003800 (0.5 and 1.0 as halves)
			0x7E0A02FFu, 0x3C000000u,  // v_mov_b32 v5, 0x3c000000 (0.0 and 1.0 as halves)
			0xF0201F10u, 0xC0040402u,  // image_store v[4:5], v[2:3], s[16:23] dmask:0xf dim:3D unorm a16 d16
			0xBF810000u,               // s_endpgm
		},
		table_s2, { { 0x0303, 8, 1, 0, 0x0208 } }, { 8, 8, 1 }, 64, kUser4 | kTgidX | kTwoThreadNumbers, 0, false, true,
	};

	// Made for 32 lanes, keeping a value in vcc_hi (free there) and saving EXEC in its 32-lane form: the door must take
	// it as a 32-lane program, not as one using both forms.
	Shader wave32_vcc_hi = {
		"door_wave32_vcc_hi",
		{
			0xBEEB0387u,  // s_mov_b32 vcc_hi, 7
			0x7D88008Fu,  // v_cmp_gt_u32 vcc_lo, 15, v0
			0xBE8C3C6Au,  // s_and_saveexec_b32 s12, vcc_lo
			0x4A02006Bu,  // v_add_nc_u32 v1, vcc_hi, v0
			0x887E0C7Eu,  // s_or_b32 exec_lo, exec_lo, s12
			0xBF810000u,  // s_endpgm
		},
		table_s2, buffer_uav, { 32, 1, 1 }, 0, kUser4, 0, false, true,
	};

	// Reads its group's number in s4, the first register the hardware fills after the four user registers.
	Shader group_number = {
		"door_group_number",
		{
			0x4A020004u,  // v_add_nc_u32 v1, s4, v0
			0xBF810000u,  // s_endpgm
		},
		table_s2, buffer_uav, { 64, 1, 1 }, 0, kUser4 | kTgidX, 0, false, true,
	};

	// Made for 64 lanes, reads its group's wave count and place in s5 (after the group number in s4).
	Shader wave_place = {
		"door_wave64_wave_place",
		{
			0x7D8800BFu,  // v_cmp_gt_u32 vcc, 63, v0
			0xBE8C246Au,  // s_and_saveexec_b64 s[12:13], vcc
			0x4A020005u,  // v_add_nc_u32 v1, s5, v0
			0x88FE0C7Eu,  // s_or_b64 exec, exec, s[12:13]
			0xBF810000u,  // s_endpgm
		},
		table_s2, buffer_uav, { 128, 1, 1 }, 0, kUser4 | kTgidX | kTgSize, 0, false, true,
	};

	// s0 written in one layer only (inside a region the lanes may skip) and read after the layers meet: no value the
	// program expects at its start; made.
	Shader written_in_one_layer = {
		"door_wave32_written_in_one_layer",
		{
			0x7D88008Fu,  // v_cmp_gt_u32 vcc_lo, 15, v0
			0xBE8C3C6Au,  // s_and_saveexec_b32 s12, vcc_lo
			0xBF880001u,  // s_cbranch_execz 1 (over the s_mov)
			0xBE800385u,  // s_mov_b32 s0, 5
			0x887E0C7Eu,  // s_or_b32 exec_lo, exec_lo, s12
			0x4A020000u,  // v_add_nc_u32 v1, s0, v0
			0xBF810000u,  // s_endpgm
		},
		table_s2, buffer_uav, { 32, 1, 1 }, 32, kUser4, 0, false, true,
	};

	// v2 written in one layer only and read after the layers meet, in a shader whose setup words give it one thread
	// number: no value the program expects at its start; made (the same rule as for s0 above, on the vector side).
	Shader vector_written_in_one_layer = {
		"door_wave32_vector_written_in_one_layer",
		{
			0x7D88008Fu,  // v_cmp_gt_u32 vcc_lo, 15, v0
			0xBE8C3C6Au,  // s_and_saveexec_b32 s12, vcc_lo
			0xBF880001u,  // s_cbranch_execz 1 (over the v_mov)
			0x7E040280u,  // v_mov_b32 v2, 0
			0x887E0C7Eu,  // s_or_b32 exec_lo, exec_lo, s12
			0x4A020102u,  // v_add_nc_u32 v1, v2, v0
			0xBF810000u,  // s_endpgm
		},
		table_s2, buffer_uav, { 32, 1, 1 }, 32, kUser4, 0, false, true,
	};

	// A buffer's descriptor loaded in one layer only and used after the layers meet: the way that skipped the load
	// does not make the descriptor differ; made.
	Shader descriptor_in_one_layer = {
		"door_wave32_descriptor_in_one_layer",
		{
			0xBE830380u,               // s_mov_b32 s3, 0
			0x34020082u,               // v_lshlrev_b32 v1, 2, v0
			0x7E040300u,               // v_mov_b32 v2, v0
			0x7D88008Fu,               // v_cmp_gt_u32 vcc_lo, 15, v0
			0xBE8C3C6Au,               // s_and_saveexec_b32 s12, vcc_lo
			0xBF880002u,               // s_cbranch_execz 2 (over the load)
			0xF4080201u, 0xFA000000u,  // s_load_dwordx4 s[8:11], s[2:3], 0x0
			0x887E0C7Eu,               // s_or_b32 exec_lo, exec_lo, s12
			0xBF8CC07Fu,               // s_waitcnt lgkmcnt(0)
			0xE0701000u, 0x80020201u,  // buffer_store_dword v2, v1, s[8:11], 0 offen
			0xBF810000u,               // s_endpgm
		},
		table_s2, buffer_uav, { 32, 1, 1 }, 32, kUser4, 0, false, true,
	};

	// The shapes of the loops the program's lighting shaders are full of (FINDINGS 2026-12-01, "the door's layers": the
	// structurizer met one it could not place). Each should be made.
	// A loop that runs lane by lane: one lane's value, the lanes that share it, the work, those lanes left out, again
	// while lanes are left.
	Shader shape_lane_loop = {
		"door_shape_lane_loop",
		{
			0xBE830380u,               // s_mov_b32 s3, 0
			0xF4080201u, 0xFA000000u,  // s_load_dwordx4 s[8:11], s[2:3], 0x0
			0xBF8CC07Fu,               // s_waitcnt lgkmcnt(0)
			0x34020082u,               // v_lshlrev_b32 v1, 2, v0
			0x7E040280u,               // v_mov_b32 v2, 0
			0xBE86037Eu,               // s_mov_b32 s6, exec_lo
			0x7E080500u,               // LOOP: v_readfirstlane_b32 s4, v0
			0x7D840004u,               // v_cmp_eq_u32 vcc_lo, s4, v0
			0xBE853C6Au,               // s_and_saveexec_b32 s5, vcc_lo
			0x4A040404u,               // v_add_nc_u32 v2, s4, v2
			0xE0701000u, 0x80020201u,  // buffer_store_dword v2, v1, s[8:11], 0 offen
			0x897E057Eu,               // s_xor_b32 exec_lo, exec_lo, s5
			0xBF89FFF8u,               // s_cbranch_execnz LOOP
			0xBEFE0306u,               // s_mov_b32 exec_lo, s6
			0xBF810000u,               // s_endpgm
		},
		table_s2, buffer_uav, { 32, 1, 1 }, 32, kUser4, 0, false, true,
	};

	// A loop with an end of the program inside it.
	Shader shape_end_in_loop = {
		"door_shape_end_in_loop",
		{
			0xBE840380u,  // s_mov_b32 s4, 0
			0x80048104u,  // LOOP: s_add_u32 s4, s4, 1
			0xBF068504u,  // s_cmp_eq_u32 s4, 5
			0xBF840001u,  // s_cbranch_scc0 1 (over the end)
			0xBF810000u,  // s_endpgm
			0xBF0A8804u,  // s_cmp_lt_u32 s4, 8
			0xBF85FFFAu,  // s_cbranch_scc1 LOOP
			0x4A020004u,  // v_add_nc_u32 v1, s4, v0
			0xBF810000u,  // s_endpgm
		},
		table_s2, buffer_uav, { 32, 1, 1 }, 32, kUser4, 0, false, true,
	};

	// A loop whose work is skipped when no lane needs it, the skip going to the loop's own latch.
	Shader shape_skip_to_latch = {
		"door_shape_skip_to_latch",
		{
			0xBE830380u,               // s_mov_b32 s3, 0
			0xF4080201u, 0xFA000000u,  // s_load_dwordx4 s[8:11], s[2:3], 0x0
			0xBF8CC07Fu,               // s_waitcnt lgkmcnt(0)
			0x34020082u,               // v_lshlrev_b32 v1, 2, v0
			0x7E040280u,               // v_mov_b32 v2, 0
			0xBE840380u,               // s_mov_b32 s4, 0
			0x7D880004u,               // LOOP: v_cmp_gt_u32 vcc_lo, s4, v0
			0xBE853C6Au,               // s_and_saveexec_b32 s5, vcc_lo
			0xBF880003u,               // s_cbranch_execz 3 (to LATCH)
			0x4A040404u,               // v_add_nc_u32 v2, s4, v2
			0xE0701000u, 0x80020201u,  // buffer_store_dword v2, v1, s[8:11], 0 offen
			0x887E057Eu,               // LATCH: s_or_b32 exec_lo, exec_lo, s5
			0x80048104u,               // s_add_u32 s4, s4, 1
			0xBF0A8804u,               // s_cmp_lt_u32 s4, 8
			0xBF85FFF6u,               // s_cbranch_scc1 LOOP
			0xBF810000u,               // s_endpgm
		},
		table_s2, buffer_uav, { 32, 1, 1 }, 32, kUser4, 0, false, true,
	};

	// A loop left in its middle when no lane is left.
	Shader shape_break_when_no_lanes = {
		"door_shape_break_when_no_lanes",
		{
			0xBE830380u,               // s_mov_b32 s3, 0
			0xF4080201u, 0xFA000000u,  // s_load_dwordx4 s[8:11], s[2:3], 0x0
			0xBF8CC07Fu,               // s_waitcnt lgkmcnt(0)
			0x34020082u,               // v_lshlrev_b32 v1, 2, v0
			0x7E040280u,               // v_mov_b32 v2, 0
			0xBE840380u,               // s_mov_b32 s4, 0
			0x7D880004u,               // LOOP: v_cmp_gt_u32 vcc_lo, s4, v0
			0x877E6A7Eu,               // s_and_b32 exec_lo, exec_lo, vcc_lo
			0xBF880007u,               // s_cbranch_execz 7 (to AFTER)
			0x4A040404u,               // v_add_nc_u32 v2, s4, v2
			0xE0701000u, 0x80020201u,  // buffer_store_dword v2, v1, s[8:11], 0 offen
			0x80048104u,               // s_add_u32 s4, s4, 1
			0xBF0A8804u,               // s_cmp_lt_u32 s4, 8
			0xBF85FFF7u,               // s_cbranch_scc1 LOOP
			0x4A040404u,               // v_add_nc_u32 v2, s4, v2
			0xBF810000u,               // AFTER: s_endpgm
		},
		table_s2, buffer_uav, { 32, 1, 1 }, 32, kUser4, 0, false, true,
	};

	// An inner loop that jumps straight back to the start of the outer loop.
	Shader shape_inner_to_outer = {
		"door_shape_inner_to_outer",
		{
			0xBE840380u,  // s_mov_b32 s4, 0
			0xBE870380u,  // OUTER: s_mov_b32 s7, 0
			0x7D880007u,  // INNER: v_cmp_gt_u32 vcc_lo, s7, v0
			0xBF86FFFDu,  // s_cbranch_vccz OUTER
			0x80078107u,  // s_add_u32 s7, s7, 1
			0xBF0A8407u,  // s_cmp_lt_u32 s7, 4
			0xBF85FFFBu,  // s_cbranch_scc1 INNER
			0x80048104u,  // s_add_u32 s4, s4, 1
			0xBF0A8804u,  // s_cmp_lt_u32 s4, 8
			0xBF85FFF7u,  // s_cbranch_scc1 OUTER
			0x4A020004u,  // v_add_nc_u32 v1, s4, v0
			0xBF810000u,  // s_endpgm
		},
		table_s2, buffer_uav, { 32, 1, 1 }, 32, kUser4, 0, false, true,
	};

	// A loop with two ways back to its start, the second from inside a fork.
	Shader shape_two_ways_back = {
		"door_shape_two_ways_back",
		{
			0xBE840380u,  // s_mov_b32 s4, 0
			0x80048104u,  // LOOP: s_add_u32 s4, s4, 1
			0x7D880004u,  // v_cmp_gt_u32 vcc_lo, s4, v0
			0xBF870002u,  // s_cbranch_vccnz 2 (to B)
			0xBF0A8804u,  // s_cmp_lt_u32 s4, 8
			0xBF85FFFBu,  // s_cbranch_scc1 LOOP
			0xBF0A8C04u,  // B: s_cmp_lt_u32 s4, 12
			0xBF85FFF9u,  // s_cbranch_scc1 LOOP
			0xBF810000u,  // s_endpgm
		},
		table_s2, buffer_uav, { 32, 1, 1 }, 32, kUser4, 0, false, true,
	};

	// A jump into the middle of a loop from before it: a loop with two ways in.
	Shader shape_jump_into_loop = {
		"door_shape_jump_into_loop",
		{
			0xBE840380u,  // s_mov_b32 s4, 0
			0x7D880004u,  // v_cmp_gt_u32 vcc_lo, s4, v0
			0xBF870001u,  // s_cbranch_vccnz 1 (to BODY)
			0x80048104u,  // HEAD: s_add_u32 s4, s4, 1
			0x80048204u,  // BODY: s_add_u32 s4, s4, 2
			0xBF0A8804u,  // s_cmp_lt_u32 s4, 8
			0xBF85FFFCu,  // s_cbranch_scc1 HEAD
			0x4A020004u,  // v_add_nc_u32 v1, s4, v0
			0xBF810000u,  // s_endpgm
		},
		table_s2, buffer_uav, { 32, 1, 1 }, 32, kUser4, 0, false, true,
	};

	// A loop with two ways in, inside another loop.
	Shader shape_jump_into_inner_loop = {
		"door_shape_jump_into_inner_loop",
		{
			0xBE840380u,  // s_mov_b32 s4, 0
			0xBE870380u,  // OUTER: s_mov_b32 s7, 0
			0x7D880004u,  // v_cmp_gt_u32 vcc_lo, s4, v0
			0xBF870001u,  // s_cbranch_vccnz 1 (to IBODY)
			0x80078107u,  // IHEAD: s_add_u32 s7, s7, 1
			0x80078207u,  // IBODY: s_add_u32 s7, s7, 2
			0xBF0A8807u,  // s_cmp_lt_u32 s7, 8
			0xBF85FFFCu,  // s_cbranch_scc1 IHEAD
			0x80048104u,  // s_add_u32 s4, s4, 1
			0xBF0A8404u,  // s_cmp_lt_u32 s4, 4
			0xBF85FFF6u,  // s_cbranch_scc1 OUTER
			0x4A020004u,  // v_add_nc_u32 v1, s4, v0
			0xBF810000u,  // s_endpgm
		},
		table_s2, buffer_uav, { 32, 1, 1 }, 32, kUser4, 0, false, true,
	};

	// Reads s0, a user register its table does not name, before anything writes it: refused.
	Shader unnamed_user = {
		"door_refused_unnamed_user_register",
		{
			0x4A020000u,  // v_add_nc_u32 v1, s0, v0
			0xBF810000u,  // s_endpgm
		},
		table_s2, buffer_uav, { 64, 1, 1 }, 0, kUser4, 0, false, false,
	};

	// Setup words whose thread counts differ from 'PSV0's: refused, never used.
	Shader mismatch = {
		"door_refused_setup_mismatch",
		{
			0x4A020004u,  // v_add_nc_u32 v1, s4, v0
			0xBF810000u,  // s_endpgm
		},
		table_s2, buffer_uav, { 64, 1, 1 }, 0, kUser4 | kTgidX, 0, true, false,
	};

	// A message to the hardware, which the door does not read: the shader is refused, with the reason in the log.
	Shader refused = {
		"door_refused_sendmsg",
		{
			0xBF900001u,  // s_sendmsg 1
			0xBF810000u,  // s_endpgm
		},
		table_s2, buffer_uav, { 64, 1, 1 }, 64, kUser4, 0, false, false,
	};

	// door_test <folder> [parts of names, separated by commas]: only the shaders whose name holds one of those parts.
	std::vector<std::string> only;
	if (argc > 2)
	{
		std::string list = argv[2];
		for (size_t at = 0; at <= list.size();)
		{
			const size_t comma = list.find(',', at);
			const size_t end = comma == std::string::npos ? list.size() : comma;
			if (end > at)
				only.push_back(list.substr(at, end - at));
			at = end + 1;
		}
	}
	const auto wanted = [&](const char *name) {
		if (only.empty())
			return true;
		for (auto &part : only)
			if (std::string(name).find(part) != std::string::npos)
				return true;
		return false;
	};
	// The images shader with s_setreg_imm32_b32 first: into the flat-scratch base (hardware register 20, all 32 bits,
	// to 0, as the program's shaders do) it is the driver's and the shader is made; into another register (2, STATUS)
	// it is refused, the register named.
	Shader flat_scratch = images;
	flat_scratch.name = "door_setreg_flat_scratch";
	flat_scratch.code.insert(flat_scratch.code.begin(), { 0xB0000000u | (21u << 23) | (20u | (0u << 6) | (31u << 11)), 0u });
	Shader other_register = images;
	other_register.name = "door_setreg_other_register";
	other_register.code.insert(other_register.code.begin(), { 0xB0000000u | (21u << 23) | (2u | (0u << 6) | (0u << 11)), 1u });
	other_register.expect_made = false;
	// The images shader with its table's address moved into s[104:105] and read from there: on RDNA 102..105 are
	// ordinary scalar registers. Made.
	Shader high_registers = {
		"door_registers_102_to_105",
		{
			0xBE830380u,               // s_mov_b32 s3, 0
			0xBEE80402u,               // s_mov_b64 s[104:105], s[2:3]
			0xF40C0234u, 0xFA000000u,  // s_load_dwordx8 s[8:15], s[104:105], 0x0
			0xF40C0434u, 0xFA000020u,  // s_load_dwordx8 s[16:23], s[104:105], 0x20
			0xBF8CC07Fu,               // s_waitcnt lgkmcnt(0)
			0xF0001F08u, 0x00020400u,  // image_load v[4:7], v[0:1], s[8:15] dmask:0xf dim:2D unorm
			0xF0201F08u, 0x00040400u,  // image_store v[4:7], v[0:1], s[16:23] dmask:0xf dim:2D unorm
			0xBF810000u,               // s_endpgm
		},
		table_s2, { { 0x0300, 0, 0, 0, 0x0208 }, { 0x0303, 8, 1, 0, 0x0208 } }, { 8, 8, 1 }, 32,
		kUser4 | kTwoThreadNumbers, 0, false, true,
	};

	// A buffer read and written by element number (idxen): the description at place 0 of the table in s2, a writable
	// buffer whose element size the second table gives as 16 bytes (word 3). Made: element v0 times 16. With no size
	// given (0), refused by name.
	Shader by_element = {
		"door_buffer_by_element",
		{
			0xBE830380u,               // s_mov_b32 s3, 0
			0xF4080401u, 0xFA000000u,  // s_load_dwordx4 s[16:19], s[2:3], 0x0
			0xBF8CC07Fu,               // s_waitcnt lgkmcnt(0)
			0xE0302000u, 0x80040200u,  // buffer_load_dword v2, v0, s[16:19], 0 idxen
			0xE0702004u, 0x80040200u,  // buffer_store_dword v2, v0, s[16:19], 0 idxen offset:4
			0xBF810000u,               // s_endpgm
		},
		table_s2, { { 0x0303, 0, 0, 16, 0x0204 } }, { 64, 1, 1 }, 32, kUser4, 0, false, true,
	};
	Shader by_element_no_size = by_element;
	by_element_no_size.name = "door_refused_buffer_by_element_no_size";
	by_element_no_size.second = { { 0x0303, 0, 0, 0, 0x0204 } };
	by_element_no_size.expect_made = false;
	// A constant buffer read by element number: the table gives no element size for a constant buffer (word 3 is 0);
	// its element is taken to be 16 bytes. Four words of element v0, and one word at byte 4 of it. Made.
	Shader by_element_constants = {
		"door_constant_buffer_by_element",
		{
			0xBE830380u,               // s_mov_b32 s3, 0
			0xF4080401u, 0xFA000000u,  // s_load_dwordx4 s[16:19], s[2:3], 0x0
			0xBF8CC07Fu,               // s_waitcnt lgkmcnt(0)
			0xE0382000u, 0x80040200u,  // buffer_load_dwordx4 v[2:5], v0, s[16:19], 0 idxen
			0xE0302004u, 0x80040600u,  // buffer_load_dword v6, v0, s[16:19], 0 idxen offset:4
			0xBF810000u,               // s_endpgm
		},
		table_s2, { { 0x0302, 0, 0, 0, 0x0204 } }, { 64, 1, 1 }, 32, kUser4, 0, false, true,
	};

	// A fixed sampler as the module describes it: the first table's kind-4 entry (shader register s7) arrives through
	// the pair s0:s1 (low byte of its last word) as number 1 (second byte); the program loads that sampler's 16 bytes
	// at byte 16 of the table in s0:s1 and samples the texture of place 0 of the table in s2 with it, then writes the
	// texture of place 1. Made: the sampler is the root signature's fixed sampler number 1.
	Shader fixed_sampler = {
		"door_fixed_sampler_in_s0",
		{
			0xBE830380u,               // s_mov_b32 s3, 0
			0xF40C0201u, 0xFA000000u,  // s_load_dwordx8 s[8:15], s[2:3], 0x0
			0xF40C0501u, 0xFA000020u,  // s_load_dwordx8 s[20:27], s[2:3], 0x20
			0xF4080400u, 0xFA000010u,  // s_load_dwordx4 s[16:19], s[0:1], 0x10
			0xBF8CC07Fu,               // s_waitcnt lgkmcnt(0)
			0xF09C0F08u, 0x00820400u,  // image_sample_lz v[4:7], v[0:1], s[8:15], s[16:19] dmask:0xf dim:2D
			0xF0201F08u, 0x00050400u,  // image_store v[4:7], v[0:1], s[20:27] dmask:0xf dim:2D unorm
			0xBF810000u,               // s_endpgm
		},
		{ { 3, 0, 1, 0, 2 }, { 4, 0, 0, 7, (1u << 8) | 0u } },
		{ { 0x0300, 0, 0, 0, 0x0208 }, { 0x0303, 8, 1, 0, 0x0208 } }, { 8, 8, 1 }, 32,
		kUser4 | kTwoThreadNumbers, 0, false, true,
	};

	// The resource heap taken by number: the module's first table names the heap itself in s2 (kind 5). The fixed
	// sampler shader with its two pictures taken from places 0 and 1 of the heap instead of a table: the sampled one
	// is a read-only view, the written one a writable view, by what the instructions do. Made: "view number 0 / 1 of
	// the heap", which the graphics library answers.
	Shader heap_sample_and_store = fixed_sampler;
	heap_sample_and_store.name = "door_heap_sample_and_store";
	heap_sample_and_store.first = { { 5, 0, 1, 0, 2 }, { 4, 0, 0, 7, (1u << 8) | 0u } };
	heap_sample_and_store.second = {};
	// The images shader with the heap in s2: its first picture is only read. The heap's places are not sorted into
	// read-only and writable ones: a read names a read-only view. Made.
	Shader heap_only_read = images;
	heap_only_read.name = "door_heap_only_read";
	heap_only_read.first = { { 5, 0, 1, 0, 2 } };
	heap_only_read.second = {};
	// A picture written at a place the shader computes itself: root constant s0 times 32 as the load's offset
	// register. Made: view number s0 of the heap.
	Shader heap_computed_place = {
		"door_heap_store_at_computed_place",
		{
			0xBE830380u,               // s_mov_b32 s3, 0
			0x8F058500u,               // s_lshl_b32 s5, s0, 5
			0xF40C0401u, 0x0A000000u,  // s_load_dwordx8 s[16:23], s[2:3], s5
			0xBF8CC07Fu,               // s_waitcnt lgkmcnt(0)
			0xF0201F08u, 0x00040400u,  // image_store v[4:7], v[0:1], s[16:23] dmask:0xf dim:2D unorm
			0xBF810000u,               // s_endpgm
		},
		{ { 0, 0, 1, 0, 0 }, { 5, 0, 1, 0, 2 } }, {}, { 8, 8, 1 }, 32, kUser4 | kTwoThreadNumbers, 0, false, true,
	};
	// A raw buffer written through the second half of place 1 of the heap (byte 0x30), where both the program and
	// the graphics library keep a buffer's description. Made: view number 1 of the heap, a writable buffer.
	Shader heap_buffer_second_half = {
		"door_heap_buffer_second_half",
		{
			0xBE830380u,               // s_mov_b32 s3, 0
			0xF4080201u, 0xFA000030u,  // s_load_dwordx4 s[8:11], s[2:3], 0x30
			0x34020082u,               // v_lshlrev_b32 v1, 2, v0
			0x7E040D00u,               // v_cvt_f32_u32 v2, v0
			0xBF8CC07Fu,               // s_waitcnt lgkmcnt(0)
			0xE0701000u, 0x80020201u,  // buffer_store_dword v2, v1, s[8:11], 0 offen
			0xBF810000u,               // s_endpgm
		},
		{ { 5, 0, 1, 0, 2 } }, {}, { 32, 1, 1 }, 32, kUser4, 0, false, true,
	};

	// The images shader with two numbers of the turn from brightness and colour to red, green and blue in its code
	// (1.402 and 1.772 of BT.601, as literal operands of v_mul_f32) between its read and its write: made as before,
	// and the log names it ("a shader that turns brightness and colour layers into red, green and blue").
	Shader colour_turn = images;
	colour_turn.name = "door_colour_turn_named";
	colour_turn.code.insert(colour_turn.code.end() - 3, { 0x100808FFu, 0x3FB374BCu,    // v_mul_f32 v4, 1.402, v4
	                                                      0x100A0AFFu, 0x3FE2D0E5u }); // v_mul_f32 v5, 1.772, v5

	// Constants read through a description from the resource heap: the description from the second half of place 0
	// of the heap (byte 0x10), one word read from it with s_buffer_load_dword, and written into a writable buffer from
	// the second half of place 1. Made: a read-only view of place 0 (the scalar buffer load only reads).
	Shader heap_constants = {
		"door_heap_constants_read",
		{
			0xBE830380u,               // s_mov_b32 s3, 0
			0xF4080201u, 0xFA000010u,  // s_load_dwordx4 s[8:11], s[2:3], 0x10
			0xF4080301u, 0xFA000030u,  // s_load_dwordx4 s[12:15], s[2:3], 0x30
			0xBF8CC07Fu,               // s_waitcnt lgkmcnt(0)
			0xF4200404u, 0xFA000000u,  // s_buffer_load_dword s16, s[8:11], 0x0
			0xBF8CC07Fu,               // s_waitcnt lgkmcnt(0)
			0x7E040210u,               // v_mov_b32 v2, s16
			0x34020082u,               // v_lshlrev_b32 v1, 2, v0
			0xE0701000u, 0x80030201u,  // buffer_store_dword v2, v1, s[12:15], 0 offen
			0xBF810000u,               // s_endpgm
		},
		{ { 5, 0, 1, 0, 2 } }, {}, { 32, 1, 1 }, 32, kUser4, 0, false, true,
	};

	// Both vendors' lane forms woven into one shader: the images shader with s_mov_b32 exec_lo, exec_lo (a 32-lane
	// form) and s_mov_b64 exec, exec (a 64-lane form) first, both changing nothing, is made: in the size the shader
	// declares (32 here), else in the vendor's form (AMD's 64 lanes by default).
	Shader both_forms = images;
	both_forms.name = "door_both_lane_forms";
	both_forms.code.insert(both_forms.code.begin(), { 0xBE800000u | (126u << 16) | (3u << 8) | 126u,
	                                                  0xBE800000u | (126u << 16) | (4u << 8) | 126u });

	// Drawing stages (D1, D2 of workbench/FLOW-DRAWING-SHADERS-TO-THE-DRIVER.md in the weave's repository), each with
	// its lists ('ISG1', 'OSG1' and 'PSV0's elements): a vertex shader that exports a fixed position and a parameter,
	// a pixel shader that exports a fixed colour, both made; a vertex shader that reads a vector register at its start
	// (the vertex's own values come with the next pieces): not yet.
	Shader drawing_vertex = {
		"door_drawing_vertex_position",
		{
			0x7E0002F2u,               // v_mov_b32 v0, 1.0
			0x7E020280u,               // v_mov_b32 v1, 0
			0xF8000203u, 0x00000001u,  // exp param0 v1, v0 (x, y)
			0xF80008CFu, 0x00010100u,  // exp pos0 v0, v1, v1, v0 done
			0xBF810000u,               // s_endpgm
		},
		{}, {}, { 0, 0, 0 }, 0, 0, 0, false, true, 1,
		{ { "POSITION", 0, 0, 3, 0, 0xF, 0 } },
		{ { "SV_Position", 0, 1, 3, 0, 0xF, 0 }, { "TEXCOORD", 0, 0, 3, 1, 0x3, 0 } },
	};
	Shader drawing_pixel = {
		"door_drawing_pixel_colour",
		{
			0x7E0002F2u,               // v_mov_b32 v0, 1.0
			0x7E020280u,               // v_mov_b32 v1, 0
			0xF800180Fu, 0x00010100u,  // exp mrt0 v0, v1, v1, v0 done vm
			0xBF810000u,               // s_endpgm
		},
		{}, {}, { 0, 0, 0 }, 0, 0, 0, false, true, 0,
		{ { "SV_Position", 0, 1, 3, 0, 0xF, 4 }, { "TEXCOORD", 0, 0, 3, 1, 0x3, 2 } },
		{ { "SV_Target", 0, 64, 3, 0, 0xF, 0 } },
	};
	// A vertex shader's inputs (D4): input element r is found in v[4 + 4r .. 7 + 4r]. One that reads v4 at its start
	// with an element at register 0, made; one that reads v12 with no element at register 2, not made; one that calls
	// the input stage through a pair of registers (s_swappc_b64) and exports what it comes back with, made.
	Shader drawing_vertex_reads_start = drawing_vertex;
	drawing_vertex_reads_start.name = "door_drawing_vertex_input_at_start";
	drawing_vertex_reads_start.code[0] = 0x7E000304u;  // v_mov_b32 v0, v4 (the first component of input element 0)
	Shader drawing_vertex_no_element = drawing_vertex;
	drawing_vertex_no_element.name = "door_drawing_vertex_input_without_element";
	drawing_vertex_no_element.code[0] = 0x7E00030Cu;  // v_mov_b32 v0, v12 (element 2: the list has none)
	drawing_vertex_no_element.expect_made = false;
	Shader drawing_vertex_fetch = drawing_vertex;
	drawing_vertex_fetch.name = "door_drawing_vertex_fetch_call";
	drawing_vertex_fetch.code = {
		0xBE800000u | (20u << 16) | (33u << 8) | 22u,  // s_swappc_b64 s[20:21], s[22:23] (the input stage)
		0xF8000203u, 0x00000908u,                      // exp param0 v8, v9 (x, y)
		0xF80008CFu, 0x07060504u,                      // exp pos0 v4, v5, v6, v7 done
		0xBF810000u,                                   // s_endpgm
	};
	drawing_vertex_fetch.inputs = { { "POSITION", 0, 0, 3, 0, 0x7, 0 }, { "TEXCOORD", 0, 0, 3, 1, 0x3, 0 } };

	// What a drawing shader receives at its start (D3): a vertex shader whose list names the vertex's number finds it
	// in v0, made; one that reads v3 (taken to be the instance number, not confirmed) is not yet, by name. A pixel
	// shader whose list says it reads exactly the x and y of its position finds them in v2 and v3, made; the register
	// after its table's registers (s8 here) only moved into M0 is the chip's interpolation value, which the PC does
	// not need, made; an interpolation weight (v0) read as a number is not yet.
	Shader drawing_vertex_number = drawing_vertex;
	drawing_vertex_number.name = "door_drawing_vertex_number";
	drawing_vertex_number.code = {
		0x7E020D00u,               // v_cvt_f32_u32 v1, v0 (the vertex's number)
		0x7E0402F2u,               // v_mov_b32 v2, 1.0
		0xF8000203u, 0x00000001u,  // exp param0 v1, v0 (x, y)
		0xF80008CFu, 0x02010101u,  // exp pos0 v1, v1, v1, v2 done
		0xBF810000u,               // s_endpgm
	};
	drawing_vertex_number.inputs = { { "SV_VertexID", 0, 6, 1, 0, 0x1, 0 } };
	Shader drawing_vertex_reads_v3 = drawing_vertex;
	drawing_vertex_reads_v3.name = "door_drawing_vertex_reads_v3_not_yet";
	drawing_vertex_reads_v3.code[0] = 0x7E000303u;  // v_mov_b32 v0, v3
	drawing_vertex_reads_v3.expect_made = false;
	Shader drawing_pixel_position = drawing_pixel;
	drawing_pixel_position.name = "door_drawing_pixel_position";
	drawing_pixel_position.code[0] = 0x7E000302u;  // v_mov_b32 v0, v2 (the position's x)
	drawing_pixel_position.code[1] = 0x7E020303u;  // v_mov_b32 v1, v3 (the position's y)
	drawing_pixel_position.inputs = { { "SV_Position", 0, 1, 3, 0, 0xF, 4, 0x3 }, { "TEXCOORD", 0, 0, 3, 1, 0x3, 2 } };
	Shader drawing_pixel_m0 = drawing_pixel;
	drawing_pixel_m0.name = "door_drawing_pixel_interpolation_value";
	drawing_pixel_m0.code.insert(drawing_pixel_m0.code.begin(), 0xBE800000u | (124u << 16) | (3u << 8) | 8u);  // s_mov_b32 m0, s8
	// The same value saved first into another register, s8 written anew, and the copy moved into M0 (the way the
	// program's pixel shaders at 7 s hold it): made. The copy read as a number as well: not yet.
	Shader drawing_pixel_m0_copy = drawing_pixel;
	drawing_pixel_m0_copy.name = "door_drawing_pixel_interpolation_value_through_a_copy";
	drawing_pixel_m0_copy.code.insert(drawing_pixel_m0_copy.code.begin(),
	                                  { 0xBE800000u | (40u << 16) | (3u << 8) | 8u,      // s_mov_b32 s40, s8
	                                    0xBE800000u | (8u << 16) | (3u << 8) | 128u,     // s_mov_b32 s8, 0
	                                    0xBE800000u | (124u << 16) | (3u << 8) | 40u }); // s_mov_b32 m0, s40
	Shader drawing_pixel_m0_copy_used = drawing_pixel;
	drawing_pixel_m0_copy_used.name = "door_refused_pixel_interpolation_value_copy_used_otherwise";
	drawing_pixel_m0_copy_used.code.insert(drawing_pixel_m0_copy_used.code.begin(),
	                                       { 0xBE800000u | (40u << 16) | (3u << 8) | 8u,       // s_mov_b32 s40, s8
	                                         0xBE800000u | (124u << 16) | (3u << 8) | 40u,     // s_mov_b32 m0, s40
	                                         0x80000000u | (41u << 16) | (129u << 8) | 40u }); // s_add_u32 s41, s40, 1
	drawing_pixel_m0_copy_used.expect_made = false;
	// The copy moved into M0, then its register written anew and read for something else (the way the program's
	// pixel shaders at 7 s use s2 again): the copy's value goes only into M0, made.
	Shader drawing_pixel_m0_copy_reused = drawing_pixel;
	drawing_pixel_m0_copy_reused.name = "door_drawing_pixel_interpolation_value_copy_register_reused";
	drawing_pixel_m0_copy_reused.code.insert(drawing_pixel_m0_copy_reused.code.begin(),
	                                         { 0xBE800000u | (40u << 16) | (3u << 8) | 8u,       // s_mov_b32 s40, s8
	                                           0xBE800000u | (124u << 16) | (3u << 8) | 40u,     // s_mov_b32 m0, s40
	                                           0xBE800000u | (40u << 16) | (3u << 8) | 129u,     // s_mov_b32 s40, 1
	                                           0x80000000u | (41u << 16) | (129u << 8) | 40u }); // s_add_u32 s41, s40, 1
	// The same with a branch between the move into M0 and the copy's register written anew, which lies in a later
	// block (the way a second pixel shader of the program has it): made.
	Shader drawing_pixel_m0_copy_reused_later = drawing_pixel;
	drawing_pixel_m0_copy_reused_later.name = "door_drawing_pixel_interpolation_value_copy_reused_in_a_later_block";
	drawing_pixel_m0_copy_reused_later.code.insert(drawing_pixel_m0_copy_reused_later.code.begin(),
	                                               { 0xBE800000u | (40u << 16) | (3u << 8) | 8u,       // s_mov_b32 s40, s8
	                                                 0xBE800000u | (124u << 16) | (3u << 8) | 40u,     // s_mov_b32 m0, s40
	                                                 0xBE800000u | (41u << 16) | (3u << 8) | 128u,     // s_mov_b32 s41, 0
	                                                 0xBF068029u,                                       // s_cmp_eq_u32 s41, 0
	                                                 0xBF850001u,                                       // s_cbranch_scc1 past the next
	                                                 0xBF800000u,                                       // s_nop 0
	                                                 0xBE800000u | (40u << 16) | (3u << 8) | 129u,     // s_mov_b32 s40, 1
	                                                 0x80000000u | (41u << 16) | (129u << 8) | 40u }); // s_add_u32 s41, s40, 1
	// The same where the branch passes by the register's new write, so the copy reaches the read: not made.
	Shader drawing_pixel_m0_copy_reaches_read = drawing_pixel_m0_copy_reused_later;
	drawing_pixel_m0_copy_reaches_read.name = "door_refused_pixel_interpolation_value_copy_reaches_a_read";
	drawing_pixel_m0_copy_reaches_read.code[5] = 0xBE800000u | (40u << 16) | (3u << 8) | 129u;  // s_mov_b32 s40, 1 (skipped)
	drawing_pixel_m0_copy_reaches_read.code[6] = 0xBF800000u;                                    // s_nop 0
	drawing_pixel_m0_copy_reaches_read.expect_made = false;
	Shader drawing_pixel_weight = drawing_pixel;
	drawing_pixel_weight.name = "door_drawing_pixel_weight_as_number_not_yet";
	drawing_pixel_weight.code[1] = 0x7E020300u;  // v_mov_b32 v1, v0 ... after v0 is written: so read it first
	drawing_pixel_weight.code[0] = 0x7E020300u;  // v_mov_b32 v1, v0 (a weight read as a number)
	drawing_pixel_weight.expect_made = false;

	// A vertex shader's outputs (D5): a whole register exported to a parameter of two components, the other two left
	// out, made; a parameter exported by a shader whose list has nothing but the position, left out, made; a second
	// parameter when the list has one register for parameters, not made; a further position slot, not yet.
	Shader drawing_vertex_whole_register = drawing_vertex;
	drawing_vertex_whole_register.name = "door_drawing_vertex_whole_register";
	drawing_vertex_whole_register.code[2] = 0xF800020Fu;  // exp param0 v1, v0, v0, v1 (all four channels)
	drawing_vertex_whole_register.code[3] = 0x01000001u;
	Shader drawing_vertex_position_only = drawing_vertex;
	drawing_vertex_position_only.name = "door_drawing_vertex_position_only";
	drawing_vertex_position_only.outputs = { { "SV_Position", 0, 1, 3, 0, 0xF, 0 } };
	Shader drawing_vertex_parameter_past = drawing_vertex;
	drawing_vertex_parameter_past.name = "door_drawing_vertex_parameter_past_list";
	drawing_vertex_parameter_past.code[2] = 0xF8000213u;  // exp param1 v1, v0 (x, y): the list has one parameter
	drawing_vertex_parameter_past.expect_made = false;
	Shader drawing_vertex_position_slot = drawing_vertex;
	drawing_vertex_position_slot.name = "door_drawing_vertex_further_position_slot_not_yet";
	drawing_vertex_position_slot.code[2] = 0xF80000D3u;  // exp pos1 v1, v0 (x, y)
	drawing_vertex_position_slot.expect_made = false;

	// A pixel shader's inputs (D6): attribute 0, channel x, interpolated in the chip's two steps into v2 and exported
	// as the colour, made; the same taken with the interpolation move (the first vertex's value), made as a flat input;
	// a second step without its first, not made; an attribute the list does not have, not made.
	const auto vintrp = [](uint32_t op, uint32_t vdst, uint32_t attr, uint32_t chan, uint32_t vsrc) {
		return 0xC8000000u | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc;
	};
	Shader drawing_pixel_interpolated = drawing_pixel;
	drawing_pixel_interpolated.name = "door_drawing_pixel_input_interpolated";
	drawing_pixel_interpolated.code = {
		vintrp(0, 2, 0, 0, 0),     // v_interp_p1_f32 v2, v0, attr0.x
		vintrp(1, 2, 0, 0, 1),     // v_interp_p2_f32 v2, v1, attr0.x
		0xF800180Fu, 0x02020202u,  // exp mrt0 v2, v2, v2, v2 done vm
		0xBF810000u,               // s_endpgm
	};
	Shader drawing_pixel_flat = drawing_pixel_interpolated;
	drawing_pixel_flat.name = "door_drawing_pixel_input_flat";
	drawing_pixel_flat.code[0] = 0x7E060280u;           // v_mov_b32 v3, 0
	drawing_pixel_flat.code[1] = vintrp(2, 2, 0, 0, 2);  // v_interp_mov_f32 v2, p0, attr0.x
	Shader drawing_pixel_second_alone = drawing_pixel_interpolated;
	drawing_pixel_second_alone.name = "door_drawing_pixel_second_step_alone";
	drawing_pixel_second_alone.code[0] = 0x7E040280u;  // v_mov_b32 v2, 0 (no first step)
	drawing_pixel_second_alone.expect_made = false;
	Shader drawing_pixel_no_attribute = drawing_pixel_interpolated;
	drawing_pixel_no_attribute.name = "door_drawing_pixel_attribute_not_in_list";
	drawing_pixel_no_attribute.code[0] = vintrp(0, 2, 1, 0, 0);
	drawing_pixel_no_attribute.code[1] = vintrp(1, 2, 1, 0, 1);
	drawing_pixel_no_attribute.expect_made = false;

	// A pixel shader's outputs, the rest (D7): a colour exported in the compressed form (two 16-bit floats in each
	// register), made; a depth exported beside the colour, made; a stencil value beside the depth, not yet; an export
	// naming the live pixels after the shader has taken lanes out of its mask, made with the pixel thrown away there;
	// a colour output that is not float, not yet.
	Shader drawing_pixel_compressed = drawing_pixel;
	drawing_pixel_compressed.name = "door_drawing_pixel_colour_compressed";
	drawing_pixel_compressed.code = {
		0x7E0002FFu, 0x3C003C00u,  // v_mov_b32 v0, 0x3c003c00 (1.0 and 1.0 as 16-bit floats)
		0xF8001C0Fu, 0x00000000u,  // exp mrt0 v0, v0 compr done vm
		0xBF810000u,               // s_endpgm
	};
	Shader drawing_pixel_depth = drawing_pixel;
	drawing_pixel_depth.name = "door_drawing_pixel_depth";
	drawing_pixel_depth.code = {
		0x7E0002F2u,               // v_mov_b32 v0, 1.0
		0x7E020280u,               // v_mov_b32 v1, 0
		0xF8000081u, 0x00000001u,  // exp mrtz v1 (the depth)
		0xF800180Fu, 0x00010100u,  // exp mrt0 v0, v1, v1, v0 done vm
		0xBF810000u,               // s_endpgm
	};
	drawing_pixel_depth.outputs = { { "SV_Target", 0, 64, 3, 0, 0xF, 0 }, { "SV_Depth", 0, 65, 3, 1, 0x1, 0 } };
	Shader drawing_pixel_stencil = drawing_pixel_depth;
	drawing_pixel_stencil.name = "door_drawing_pixel_stencil_not_yet";
	drawing_pixel_stencil.code[2] = 0xF8000083u;  // exp mrtz v1, v0 (depth and stencil)
	drawing_pixel_stencil.expect_made = false;
	Shader drawing_pixel_thrown = drawing_pixel;
	drawing_pixel_thrown.name = "door_drawing_pixel_thrown_away";
	drawing_pixel_thrown.code.insert(drawing_pixel_thrown.code.begin() + 2,
	                                 0xBE800000u | (126u << 16) | (3u << 8) | 128u);  // s_mov_b32 exec_lo, 0
	Shader drawing_pixel_integer = drawing_pixel;
	drawing_pixel_integer.name = "door_drawing_pixel_integer_colour_not_yet";
	drawing_pixel_integer.outputs = { { "SV_Target", 0, 64, 1, 0, 0xF, 0 } };
	drawing_pixel_integer.expect_made = false;

	// The lane count in drawing stages (D10): a shader that changes its lane mask names the count it was made for as
	// its wave size. A pixel shader may name 32 or 64 (the thrown-away case above names 32). A vertex shader cannot
	// be given a count by the PC's driver and runs with the vendor's ordinary one (AMD's 64 unless the switch says
	// NVIDIA): one in the 64-lane form is made, one in the 32-lane form is not yet.
	Shader drawing_vertex_lanes64 = drawing_vertex;
	drawing_vertex_lanes64.name = "door_drawing_vertex_64_lanes";
	drawing_vertex_lanes64.code.insert(drawing_vertex_lanes64.code.begin(),
	                                   0xBE800000u | (126u << 16) | (4u << 8) | 126u);  // s_mov_b64 exec, exec
	Shader drawing_vertex_lanes32 = drawing_vertex;
	drawing_vertex_lanes32.name = "door_drawing_vertex_32_lanes_not_yet";
	drawing_vertex_lanes32.code.insert(drawing_vertex_lanes32.code.begin(),
	                                   0xBE800000u | (126u << 16) | (3u << 8) | 126u);  // s_mov_b32 exec_lo, exec_lo
	drawing_vertex_lanes32.expect_made = false;

	// Sampling in a pixel shader (D8): the fixed-sampler shader's picture and sampler, sampled at an interpolated
	// input with the level of detail the card works out from the neighbouring pixels, the colour exported, made; the
	// same with a bias, made; the same sample in a calculating shader, not made.
	Shader drawing_pixel_sample = drawing_pixel;
	drawing_pixel_sample.name = "door_drawing_pixel_sample";
	drawing_pixel_sample.code = {
		0xBE830380u,               // s_mov_b32 s3, 0
		0xF40C0201u, 0xFA000000u,  // s_load_dwordx8 s[8:15], s[2:3], 0x0
		0xF4080400u, 0xFA000010u,  // s_load_dwordx4 s[16:19], s[0:1], 0x10
		0xBF8CC07Fu,               // s_waitcnt lgkmcnt(0)
		vintrp(0, 0, 0, 0, 0),     // v_interp_p1_f32 v0, v0, attr0.x
		vintrp(1, 0, 0, 0, 1),     // v_interp_p2_f32 v0, v1, attr0.x
		vintrp(0, 1, 0, 1, 0),     // v_interp_p1_f32 v1, v0, attr0.y
		vintrp(1, 1, 0, 1, 1),     // v_interp_p2_f32 v1, v1, attr0.y
		0xF0800F08u, 0x00820400u,  // image_sample v[4:7], v[0:1], s[8:15], s[16:19] dmask:0xf dim:2D
		0xF800180Fu, 0x07060504u,  // exp mrt0 v4, v5, v6, v7 done vm
		0xBF810000u,               // s_endpgm
	};
	drawing_pixel_sample.first = fixed_sampler.first;
	drawing_pixel_sample.second = { { 0x0300, 0, 0, 0, 0x0208 } };
	drawing_pixel_sample.rsrc2 = kUser4;
	Shader drawing_pixel_sample_bias = drawing_pixel_sample;
	drawing_pixel_sample_bias.name = "door_drawing_pixel_sample_bias";
	drawing_pixel_sample_bias.code = {
		0xBE830380u,               // s_mov_b32 s3, 0
		0xF40C0201u, 0xFA000000u,  // s_load_dwordx8 s[8:15], s[2:3], 0x0
		0xF4080400u, 0xFA000010u,  // s_load_dwordx4 s[16:19], s[0:1], 0x10
		0xBF8CC07Fu,               // s_waitcnt lgkmcnt(0)
		vintrp(0, 1, 0, 0, 0),     // v_interp_p1_f32 v1, v0, attr0.x
		vintrp(1, 1, 0, 0, 1),     // v_interp_p2_f32 v1, v1, attr0.x
		vintrp(0, 2, 0, 1, 0),     // v_interp_p1_f32 v2, v0, attr0.y
		vintrp(1, 2, 0, 1, 1),     // v_interp_p2_f32 v2, v1, attr0.y
		0x7E0002F2u,               // v_mov_b32 v0, 1.0 (the bias)
		0xF0940F08u, 0x00820400u,  // image_sample_b v[4:7], v[0:2], s[8:15], s[16:19] dmask:0xf dim:2D
		0xF800180Fu, 0x07060504u,  // exp mrt0 v4, v5, v6, v7 done vm
		0xBF810000u,               // s_endpgm
	};
	// The same pixel shader with its sampler's four words put together in the code instead of loaded (all four 0:
	// point filters, no levels, wrap, transparent black border): made, the sampler written as the door's own (a
	// sampler range of one in a space with the two top bits set, carrying the words).
	Shader drawing_pixel_code_sampler = drawing_pixel_sample;
	drawing_pixel_code_sampler.name = "door_pixel_sampler_built_in_the_code";
	drawing_pixel_code_sampler.code.erase(drawing_pixel_code_sampler.code.begin() + 3, drawing_pixel_code_sampler.code.begin() + 5);
	drawing_pixel_code_sampler.code.insert(drawing_pixel_code_sampler.code.begin() + 3,
	                                       { 0xBE900380u, 0xBE910380u, 0xBE920380u, 0xBE930380u });  // s_mov_b32 s16..s19, 0
	drawing_pixel_code_sampler.expect_made = true;
	// The same with a sampler as a program writes one: clamp to the edge in all three directions, levels 0 to all,
	// bilinear filters, linear between levels; each word a literal: made.
	Shader drawing_pixel_code_sampler_linear = drawing_pixel_sample;
	drawing_pixel_code_sampler_linear.name = "door_pixel_sampler_built_in_the_code_linear";
	drawing_pixel_code_sampler_linear.code.erase(drawing_pixel_code_sampler_linear.code.begin() + 3,
	                                             drawing_pixel_code_sampler_linear.code.begin() + 5);
	drawing_pixel_code_sampler_linear.code.insert(drawing_pixel_code_sampler_linear.code.begin() + 3,
	                                              { 0xBE9003FFu, 0x00000092u,    // s_mov_b32 s16, 0x92
	                                                0xBE9103FFu, 0x00FFF000u,    // s_mov_b32 s17, 0x00fff000
	                                                0xBE9203FFu, 0x08500000u,    // s_mov_b32 s18, 0x08500000
	                                                0xBE930380u });              // s_mov_b32 s19, 0
	drawing_pixel_code_sampler_linear.expect_made = true;
	// The same sampler put together the way the program's shaders do it: a 16-bit move, a plain move of a literal,
	// a 64-bit move of 0 into two registers and an OR of a literal into one of them: made.
	Shader drawing_pixel_code_sampler_built = drawing_pixel_sample;
	drawing_pixel_code_sampler_built.name = "door_pixel_sampler_built_in_the_code_by_steps";
	drawing_pixel_code_sampler_built.code.erase(drawing_pixel_code_sampler_built.code.begin() + 3,
	                                            drawing_pixel_code_sampler_built.code.begin() + 5);
	drawing_pixel_code_sampler_built.code.insert(drawing_pixel_code_sampler_built.code.begin() + 3,
	                                             { 0xB0100092u,                 // s_movk_i32 s16, 0x92
	                                               0xBE9103FFu, 0x00FFF000u,    // s_mov_b32 s17, 0x00fff000
	                                               0xBE920480u,                 // s_mov_b64 s[18:19], 0
	                                               0x8812FF12u, 0x08500000u }); // s_or_b32 s18, s18, 0x08500000
	drawing_pixel_code_sampler_built.expect_made = true;
	// The same sampler with words 2 and 3 written by one 64-bit move of a literal word (the form the program's own
	// shaders use, measured 2026-11-29): the literal is word 2, word 3 is 0 (its top bit is clear): made.
	Shader drawing_pixel_code_sampler_literal64 = drawing_pixel_sample;
	drawing_pixel_code_sampler_literal64.name = "door_pixel_sampler_built_with_a_64_bit_literal_move";
	drawing_pixel_code_sampler_literal64.code.erase(drawing_pixel_code_sampler_literal64.code.begin() + 3,
	                                                drawing_pixel_code_sampler_literal64.code.begin() + 5);
	drawing_pixel_code_sampler_literal64.code.insert(drawing_pixel_code_sampler_literal64.code.begin() + 3,
	                                                 { 0xB0100092u,                 // s_movk_i32 s16, 0x92
	                                                   0xBE9103FFu, 0x00FFF000u,    // s_mov_b32 s17, 0x00fff000
	                                                   0xBE9204FFu, 0x08500000u }); // s_mov_b64 s[18:19], 0x08500000
	drawing_pixel_code_sampler_literal64.expect_made = true;
	// The same with the literal's top bit set (its upper half not settled yet): not made.
	Shader drawing_pixel_code_sampler_literal64_top = drawing_pixel_code_sampler_literal64;
	drawing_pixel_code_sampler_literal64_top.name = "door_refused_pixel_sampler_64_bit_literal_top_bit_set";
	drawing_pixel_code_sampler_literal64_top.code[7] = 0x88500000u;
	drawing_pixel_code_sampler_literal64_top.expect_made = false;
	// The same sampler put together before a branch, and sampled in the block both ways meet in (the way the
	// program's first calculating shaders hold it at 12 s): made, the words being the same on both ways.
	Shader drawing_pixel_code_sampler_branch = drawing_pixel_code_sampler_built;
	drawing_pixel_code_sampler_branch.name = "door_pixel_sampler_built_before_a_branch";
	drawing_pixel_code_sampler_branch.code.insert(drawing_pixel_code_sampler_branch.code.begin() + 10,
	                                              { 0xBF068003u,     // s_cmp_eq_u32 s3, 0
	                                                0xBF850001u,     // s_cbranch_scc1 past the next instruction
	                                                0xBF800000u });  // s_nop 0
	drawing_pixel_code_sampler_branch.expect_made = true;
	// The same, with one way writing s16 again with another value: the sampler differs between the ways, not made.
	Shader drawing_pixel_code_sampler_ways_differ = drawing_pixel_code_sampler_branch;
	drawing_pixel_code_sampler_ways_differ.name = "door_refused_pixel_sampler_differs_between_ways";
	drawing_pixel_code_sampler_ways_differ.code[12] = 0xB0100090u;  // s_movk_i32 s16, 0x90 on the way not branched
	drawing_pixel_code_sampler_ways_differ.expect_made = false;
	// A sampler built in the code that turns sRGB into linear itself (word 0 bit 20): not made, with that reason.
	Shader drawing_pixel_code_sampler_degamma = drawing_pixel_code_sampler_linear;
	drawing_pixel_code_sampler_degamma.name = "door_refused_pixel_sampler_built_in_the_code_degamma";
	drawing_pixel_code_sampler_degamma.code[4] = 0x00100092u;
	drawing_pixel_code_sampler_degamma.expect_made = false;
	// The same pixel shader reading s20 at its start (beyond its user registers, and not the register after the
	// table's last): not made, and the line names the instruction that first reads it.
	Shader drawing_pixel_start_register = drawing_pixel_sample;
	drawing_pixel_start_register.name = "door_refused_pixel_start_register";
	drawing_pixel_start_register.code.insert(drawing_pixel_start_register.code.begin(), 0xBE950314u);  // s_mov_b32 s21, s20
	drawing_pixel_start_register.expect_made = false;
	Shader sample_outside_pixel = fixed_sampler;
	sample_outside_pixel.name = "door_sample_from_neighbours_outside_pixel";
	sample_outside_pixel.code[8] = 0xF0800F08u;  // image_sample instead of image_sample_lz
	sample_outside_pixel.expect_made = false;

	int failures = 0;
	for (const Shader *s : { &drawing_pixel_code_sampler, &drawing_pixel_code_sampler_linear, &drawing_pixel_code_sampler_built, &drawing_pixel_code_sampler_literal64, &drawing_pixel_code_sampler_literal64_top, &drawing_pixel_code_sampler_branch,&drawing_pixel_code_sampler_ways_differ, &drawing_pixel_code_sampler_degamma, &drawing_pixel_start_register, &drawing_pixel_sample, &drawing_pixel_sample_bias, &sample_outside_pixel, &drawing_vertex_lanes64, &drawing_vertex_lanes32, &drawing_pixel_compressed, &drawing_pixel_depth, &drawing_pixel_stencil, &drawing_pixel_thrown, &drawing_pixel_integer, &drawing_pixel_interpolated, &drawing_pixel_flat, &drawing_pixel_second_alone, &drawing_pixel_no_attribute, &drawing_vertex_whole_register, &drawing_vertex_position_only, &drawing_vertex_parameter_past, &drawing_vertex_position_slot, &drawing_vertex, &drawing_pixel, &drawing_vertex_reads_start, &drawing_vertex_no_element, &drawing_vertex_fetch, &drawing_vertex_number, &drawing_vertex_reads_v3,
	                         &drawing_pixel_position, &drawing_pixel_m0, &drawing_pixel_m0_copy, &drawing_pixel_m0_copy_used, &drawing_pixel_m0_copy_reused, &drawing_pixel_m0_copy_reused_later, &drawing_pixel_m0_copy_reaches_read, &drawing_pixel_weight, &heap_constants, &colour_turn, &heap_sample_and_store, &heap_only_read, &heap_computed_place, &heap_buffer_second_half,
	                         &high_registers, &by_element, &by_element_no_size, &by_element_constants, &fixed_sampler, &both_forms, &flat_scratch, &other_register, &lanes_and_memory, &permlane16, &permlanex16, &class_f16, &class_f16_vop3, &cmpx_class_f16, &fma_mix, &fma_mixlo, &fma_mixhi, &readlane_scalar, &images, &images_16bit, &volume_16bit, &wave32_vcc_hi, &group_number,
	                         &wave_place, &written_in_one_layer, &vector_written_in_one_layer, &descriptor_in_one_layer, &shape_lane_loop,
	                         &shape_end_in_loop, &shape_skip_to_latch, &shape_break_when_no_lanes,
	                         &shape_inner_to_outer, &shape_two_ways_back, &shape_jump_into_loop,
	                         &shape_jump_into_inner_loop, &unnamed_user, &mismatch, &refused })
	{
		if (!wanted(s->name))
			continue;
		failures += run(*s, folder) ? 0 : 1;
	}
	std::printf("%s\n", failures ? "door test: FAILED" : "door test: all as expected");
	return failures ? 1 : 0;
}
