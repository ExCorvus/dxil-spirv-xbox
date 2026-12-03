/* Copyright (c) 2026 ExCorvus
 * SPDX-License-Identifier: MIT
 */
// The door's instruction reader, compared as a whole with a second, independent reading.
//
// For every opcode number of every instruction format this program builds one instruction word by hand (fixed
// register numbers, no game data), lets the door's reader read it, and writes two files:
//   <folder>\door.txt   one line per instruction: format, opcode number, the words, and what the door reads
//   <folder>\words.txt  the same instructions as bytes, one per line, in the form LLVM's llvm-mc reads
// llvm-mc (LLVM's public tool, not part of this repository) then prints what LLVM reads for each line, and
// door_compare.py lays the two readings side by side. Nothing here runs on the graphics card.
//
// Build and run: workbench\shaders\door_compare.cmd in the whiwhi repository.
#include "shader_isa.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace xbox_door;

namespace
{
struct Made
{
	const char *format;
	unsigned opcode;
	std::vector<uint32_t> words;
};

// Second word of the two-word vector forms: v6, v7, v8 in the three source fields.
constexpr uint32_t kThreeSources = 0x106u | (0x107u << 9) | (0x108u << 18);

std::vector<Made> all()
{
	std::vector<Made> v;
	for (unsigned op = 0; op < 0x60; op++)
		v.push_back({ "SOP2", op, { 0x80000000u | (op << 23) | (5u << 16) | (7u << 8) | 6u } });
	for (unsigned op = 0; op < 32; op++)
		v.push_back({ "SOPK", op, { 0xB0000000u | (op << 23) | (5u << 16) | 0x12u } });
	for (unsigned op = 0; op < 256; op++)
		v.push_back({ "SOP1", op, { 0xBE800000u | (5u << 16) | (op << 8) | 6u } });
	for (unsigned op = 0; op < 128; op++)
		v.push_back({ "SOPC", op, { 0xBF000000u | (op << 16) | (7u << 8) | 6u } });
	for (unsigned op = 0; op < 128; op++)
		v.push_back({ "SOPP", op, { 0xBF800000u | (op << 16) | 2u } });
	for (unsigned op = 0; op < 0x3E; op++)
		v.push_back({ "VOP2", op, { (op << 25) | (5u << 17) | (7u << 9) | 0x106u } });
	for (unsigned op = 0; op < 256; op++)
		v.push_back({ "VOP1", op, { 0x7E000000u | (5u << 17) | (op << 9) | 0x106u } });
	for (unsigned op = 0; op < 256; op++)
		v.push_back({ "VOPC", op, { 0x7C000000u | (op << 17) | (7u << 9) | 0x106u } });
	for (unsigned op = 0; op < 1024; op++)
		v.push_back({ "VOP3", op, { 0xD4000000u | (op << 16) | 5u, kThreeSources } });
	for (unsigned op = 0; op < 128; op++)
		v.push_back({ "VOP3P", op, { 0xCC000000u | (op << 16) | 5u, kThreeSources } });
	for (unsigned op = 0; op < 256; op++)
		v.push_back({ "SMEM", op, { 0xF4000000u | (op << 18) | (5u << 6) | 2u, (0x7Du << 25) | 0x10u } });
	for (unsigned op = 0; op < 128; op++)
		v.push_back({ "MUBUF", op, { 0xE0000000u | (op << 18) | 16u, 6u | (5u << 8) | (2u << 16) | (0x80u << 24) } });
	for (unsigned op = 0; op < 16; op++)
		v.push_back({ "MTBUF", op, { 0xE8000000u | ((op & 7u) << 16) | (20u << 19) | 16u,
		                             6u | (5u << 8) | (2u << 16) | ((op >> 3) << 21) | (0x80u << 24) } });
	for (unsigned op = 0; op < 256; op++)
		v.push_back({ "DS", op, { 0xD8000000u | (op << 18), 6u | (7u << 8) | (8u << 16) | (5u << 24) } });
	for (unsigned op = 0; op < 128; op++)
		v.push_back({ "FLAT", op, { 0xDC000000u | (op << 18), 6u | (7u << 8) | (0x7Du << 16) | (5u << 24) } });
	for (unsigned op = 0; op < 256; op++)
		v.push_back({ "MIMG", op, { 0xF0000000u | ((op & 0x7Fu) << 18) | (op >> 7) | (1u << 8) | (1u << 3),
		                            6u | (5u << 8) | (2u << 16) | (3u << 21) } });
	for (unsigned op = 0; op < 4; op++)
		v.push_back({ "VINTRP", op, { 0xC8000000u | (5u << 18) | (op << 16) | (3u << 10) | (1u << 8) | 6u } });
	return v;
}
}

int main(int argc, char **argv)
{
	if (argc < 2)
	{
		std::fprintf(stderr, "door_compare <folder>\n");
		return 2;
	}
	const std::string folder = argv[1];
	FILE *door = std::fopen((folder + "/door.txt").c_str(), "w");
	FILE *words = std::fopen((folder + "/words.txt").c_str(), "w");
	if (!door || !words)
		return 2;
	for (const Made &m : all())
	{
		// The instruction, then the end of the program, so that the door's walk has an end to land on.
		std::vector<uint32_t> program = m.words;
		const bool ends_itself = m.words.size() == 1 && m.words[0] == kEndOfProgramWord;
		if (!ends_itself)
			program.push_back(kEndOfProgramWord);
		std::string hex;
		for (uint32_t w : m.words)
		{
			char t[12];
			std::snprintf(t, sizeof t, "%08x ", w);
			hex += t;
			for (int i = 0; i < 4; i++)
				std::fprintf(words, "0x%02x ", unsigned((w >> (8 * i)) & 0xff));
		}
		std::fprintf(words, "\n");
		const DecodedShader d = decode_program(reinterpret_cast<const uint8_t *>(program.data()),
		                                       program.size() * 4, program.size() * 4, ShaderStage::kCompute);
		std::string reading;
		if (!d.instructions.empty() && d.instructions[0].pc == 0)
		{
			const Instruction &i = d.instructions[0];
			reading = "words=" + std::to_string(unsigned(i.word_count)) + " | " + describe_instruction(i);
			if (!d.ok)
				reading += " | then: " + d.bad_reason;
		}
		else
			reading = "not read: " + d.bad_reason;
		std::fprintf(door, "%s\t%u\t%s\t%s\n", m.format, m.opcode, hex.c_str(), reading.c_str());
	}
	std::fclose(door);
	std::fclose(words);
	return 0;
}
