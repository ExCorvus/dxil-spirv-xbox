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
// The door: a shader whose container carries the GPU's own machine code (the bytes "NOBC" where LLVM bitcode would
// be) is read back into the LLVM form the rest of dxil-spirv reads, and leaves as SPIR-V by the same road as every
// other shader.
//
// The machine code is the Windows console GPU's (an RDNA2-class part); the instruction words are read by xbox/shader_isa.*.
// The meaning of each instruction is the public one (AMD's RDNA ISA guides; LLVM's AMDGPU backend and Mesa's ACO,
// read for the encodings and for what each instruction does). This file models the wave the way the hardware runs it:
//
//   * every scalar and vector register is a variable of its own; the program's own branches are the function's
//     blocks (they depend on scalar values only, so the whole subgroup takes them together);
//   * EXEC is a pair of scalar registers like any other; each lane reads its own bit of it. A vector write keeps the
//     old value in a lane whose bit is clear; a memory write is skipped there; a compare writes the subgroup's ballot
//     of the lanes whose bit is set;
//   * the root signature's parameters reach the program through scalar registers, as the module's own first table
//     says (xbox/shader_program.hpp). The PC root signature the weave makes for the same program names each
//     parameter p by register space p (descriptor table p: every range from register 0, so place k of the table is
//     register k of space p; root constants and root buffers: register 0 of space p). A table's address register
//     holds, here, the byte offset from the table's start, so that the program's own address arithmetic works; a
//     descriptor the program loads from a table is that table's place, taken as a handle when the program uses it.
//     The descriptor's words themselves are never read (the heap belongs to the PC library).
//
// What this file cannot read yet it refuses, naming the instruction or the fact that is missing; the caller then
// keeps the shader where it was. Nothing is guessed silently.

#include "module.hpp"
#include "context.hpp"
#include "metadata.hpp"
#include "cast.hpp"
#include "function.hpp"
#include "instruction.hpp"
#include "type.hpp"
#include "value.hpp"
#include "logging.hpp"

#include "../dxil.hpp"
#include "../xbox/door_input.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <system_error>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#define _getpid getpid
#endif

namespace LLVMBC
{
using namespace xbox_door;
// The chip's instruction, as the reader decodes it (LLVM's own Instruction is a different thing).
using MInst = xbox_door::Instruction;

namespace
{
// What the door made and what it could not make yet, said in the log (dxil-spirv's errors reach the log of the
// library that loads it): the first few made one by one; a stop once for each shader the program has (by its
// fingerprint), the first 64 of them, so that one shader asked again and again does not take the lines of the
// others (start 2026-12-03 17:13); and the counts with the most frequent causes at 1-4 shaders and at every power
// of two.
std::mutex g_door_lock;
std::map<std::string, unsigned> g_door_reasons;
unsigned g_door_made = 0;
unsigned g_door_waiting = 0;
std::set<std::string> g_door_stopped_named;

void note_door_result(bool made, const std::string &reason, const std::string &name)
{
	std::lock_guard<std::mutex> hold(g_door_lock);
	if (made)
	{
		g_door_made++;
		if (g_door_made <= 8)
			LOGE("xbox door: a shader of the program made (%s)\n", name.c_str());
	}
	else
	{
		g_door_waiting++;
		g_door_reasons[reason]++;
		if (g_door_stopped_named.size() < 64 && g_door_stopped_named.insert(name).second)
			LOGE("xbox door: a shader of the program (%s): the reading stops at: %s\n", name.c_str(), reason.c_str());
	}
	unsigned seen = g_door_made + g_door_waiting;
	if (seen <= 4 || (seen & (seen - 1)) == 0)
	{
		std::vector<std::pair<unsigned, std::string>> top;
		for (auto &r : g_door_reasons)
			top.push_back({ r.second, r.first });
		std::sort(top.begin(), top.end(), [](const std::pair<unsigned, std::string> &a,
		                                     const std::pair<unsigned, std::string> &b) { return a.first > b.first; });
		std::string text;
		for (size_t i = 0; i < top.size() && i < 10; i++)
		{
			char count[16];
			snprintf(count, sizeof(count), "%u", top[i].first);
			text += "\n    ";
			text += count;
			text += "x ";
			text += top[i].second;
		}
		// Worded as a state, not as a list of things to do (AGENTS.md rule 14 of whiwhi; ExCorvus, 2026-12-03).
		LOGE("xbox door: %u shaders of the program seen: %u written for the card, %u where the reading stops%s%s\n",
		     seen, g_door_made, g_door_waiting, top.empty() ? "" : "; where it stops:", text.c_str());
	}
}

// Whether this is a measuring run: the weave's switch WHIWHI_MEASURE=1, read once.
bool door_notes_wanted()
{
	static const bool wanted = [] {
		const char *value = getenv("WHIWHI_MEASURE");
		return value && value[0] == '1';
	}();
	return wanted;
}

// The readings of the first 64 shaders go to a file on this PC, in the weave's own folder: never into the project,
// for they hold words of the program's own shaders. They are there to find where a shader states its settings.
// What every shader's code does, counted, goes to a file of its own beside the readings (on this PC only).
void note_analysis(const std::string &label, const char *category, const std::string &outcome, const std::string &text)
{
	std::lock_guard<std::mutex> hold(g_door_lock);
	static bool tried = false;
	static std::string path;
	if (!tried)
	{
		tried = true;
		const char *base = getenv("LOCALAPPDATA");
		if (!base || !*base)
			return;
		const std::string folder = std::string(base) + "\\whiwhi\\door";
		std::error_code error;
		std::filesystem::create_directories(folder, error);
		char name[64];
		snprintf(name, sizeof(name), "\\analysis-%lu.txt", static_cast<unsigned long>(_getpid()));
		path = folder + name;
		LOGE("xbox door: what the code of every shader does, counted, goes to %s (on this PC only)\n", path.c_str());
	}
	if (path.empty())
		return;
	FILE *f = fopen(path.c_str(), "ab");
	if (!f)
		return;
	fprintf(f, "shader %s [%s]: %s\n%s\n", label.c_str(), category, outcome.c_str(), text.c_str());
	fclose(f);
}

// A shader that carries the numbers of the turn from brightness and colour layers to red, green and blue
// (Door::colour_turn), said in the log with its fingerprint and what became of it: up to sixteen.
void note_colour_turn(const std::string &label, const std::string &outcome, const std::string &turn)
{
	static std::atomic<int> said{ 0 };
	if (said.fetch_add(1) < 16)
		LOGE("xbox door: a shader that turns brightness and colour layers into red, green and blue (%s): %s; %s\n",
		     label.c_str(), turn.c_str(), outcome.c_str());
}

// Up to sixteen shaders of each kind of lane work the code shows (Door::lane_category).
std::atomic<int> g_readings_left[5] = { { 16 }, { 16 }, { 16 }, { 16 }, { 16 } };
const char *const kLaneCategories[5] = { "no lane work", "32-lane forms only", "64-lane forms only",
                                         "both forms", "lane work without either form" };

void note_reading(int category, const std::string &label, const std::string &outcome, const std::string &text)
{
	std::lock_guard<std::mutex> hold(g_door_lock);
	static bool tried = false;
	static std::string path;
	if (category < 0 || category > 4 || g_readings_left[category].load() <= 0)
		return;
	if (!tried)
	{
		tried = true;
		const char *base = getenv("LOCALAPPDATA");
		if (!base || !*base)
			return;
		const std::string folder = std::string(base) + "\\whiwhi\\door";
		std::error_code error;
		std::filesystem::create_directories(folder, error);
		char name[64];
		snprintf(name, sizeof(name), "\\readings-%lu.txt", static_cast<unsigned long>(_getpid()));
		path = folder + name;
		LOGE("xbox door: what it reads of up to sixteen shaders of each kind of lane work goes to %s (on this PC only)\n",
		     path.c_str());
	}
	if (path.empty())
		return;
	FILE *f = fopen(path.c_str(), "ab");
	if (!f)
		return;
	fprintf(f, "shader %s [%s]: %s\n%s\n", label.c_str(), kLaneCategories[category], outcome.c_str(), text.c_str());
	fclose(f);
	g_readings_left[category]--;
}

// Scalar register codes of this generation (AMDGPUDisassembler decodeSpecialReg32, before GFX11).
constexpr unsigned kVccLo = 106;
constexpr unsigned kVccHi = 107;
constexpr unsigned kM0 = 124;
constexpr unsigned kNull = 125;
constexpr unsigned kExecLo = 126;
constexpr unsigned kExecHi = 127;
constexpr unsigned kLastSgpr = 105;

// Source codes beyond the inline constants (SIDefines.h): src_vccz, src_execz, src_scc.
constexpr unsigned kSrcVccz = 251;
constexpr unsigned kSrcExecz = 252;
constexpr unsigned kSrcScc = 253;
constexpr unsigned kDpp16 = 0xFA;
constexpr unsigned kDpp8 = 0xE9;
constexpr unsigned kDpp8Fi = 0xEA;
constexpr unsigned kSdwa = 0xF9;

// What a scalar register holds, as far as resources go. The value variable holds the plain value; for an address
// kind it holds the byte offset from the start of what the address points at.
enum class FactKind : uint8_t
{
	None,
	Table,       // a descriptor table's address (root parameter `space`), low half
	TableHi,
	SamplerTable,
	SamplerTableHi,
	RootBuffer,  // a root buffer's address (root parameter `space`), low half
	RootBufferHi,
	Heap,        // the resource heap's own address (the module's first table, kind 5), low half
	Desc,        // word `word` of a descriptor taken from a table, or from the resource heap (`heap`); its place is in
	             // the register's shadow variable
	SamplerDesc, // word `word` of a sampler taken from a sampler table; place in the shadow
	Conflict     // different on different paths
};

struct Fact
{
	FactKind kind = FactKind::None;
	uint8_t word = 0;
	uint8_t cls = 0xff;       // for Desc: 0 SRV, 2 CBV, 3 UAV (the second table's classes), 0xff not known
	uint8_t dwords = 0;       // for Desc: how many words the descriptor has (4 buffer, 8 image), 0 not known
	uint16_t space = 0;       // root parameter number
	uint16_t root_reg = 0xffff; // the scalar register the root parameter arrived in
	uint32_t stride = 0;      // for Desc and RootBuffer: the element size the shader's second table gives (0 none)
	bool heap = false;        // for Desc: taken from the resource heap by number, not from a table
	bool operator==(const Fact &o) const
	{
		return kind == o.kind && word == o.word && cls == o.cls && dwords == o.dwords && space == o.space &&
		       root_reg == o.root_reg && stride == o.stride && heap == o.heap;
	}
	bool operator!=(const Fact &o) const { return !(*this == o); }
};

using Facts = std::array<Fact, 128>;

struct Block
{
	size_t first = 0, last = 0;
	std::vector<int> succ, pred;
	BasicBlock *bb = nullptr;
	Facts in_facts;
	bool facts_known = false;
	std::array<bool, 128> written_in{};  // scalar registers written on every path to here
	bool written_known = false;
	std::array<bool, 128> may_out{};  // scalar registers written on some path from the start to the end of this block
};

struct RangeKey
{
	uint8_t cls;
	uint8_t kind;
	uint8_t comp;
	uint32_t space;
	uint32_t lower;
	uint32_t size;
	bool operator<(const RangeKey &o) const
	{
		return std::tie(cls, kind, comp, space, lower, size) < std::tie(o.cls, o.kind, o.comp, o.space, o.lower, o.size);
	}
};

class Door
{
public:
	Door(LLVMContext &context_, Module &module_, const DoorInput &in_)
	    : ctx(context_), mod(module_), in(in_)
	{
	}

	bool translate();
	// Why the shader was not made (the same text for the same cause, so that causes can be counted), what this
	// shader showed of it, and where in the program it stopped.
	const std::string &reason() const { return why; }
	const std::string &detail() const { return why_detail; }
	// What the door reads of the shader and what its code shows, for the readings file (bc/module_xbox_ir.cpp,
	// note_reading), and which of the kinds of lane work its code shows (kLaneCategories).
	std::string reading() const;
	int lane_category() const;
	// What the shader's code does, counted (see Door::analysis).
	std::string analysis() const;
	// Whether the shader turns a brightness layer and two colour layers into red, green and blue: the numbers of
	// that turn it carries in its code, and how many pictures it reads and writes; empty when it carries fewer than
	// two of the numbers (see Door::colour_turn).
	std::string colour_turn() const;
	std::string where() const
	{
		if (!why_has_pc)
			return std::string();
		char text[32];
		snprintf(text, sizeof(text), " at pc 0x%x", unsigned(why_pc));
		return text;
	}
	// What the door read about a shader it made.
	std::string summary() const
	{
		char text[160];
		snprintf(text, sizeof(text), "%u instructions, %u x %u x %u threads, wave %u%s%s",
		         unsigned(code().size()), threads[0], threads[1], threads[2], wave,
		         exec_dynamic ? ", lane masks written" : "", uses_lds ? ", group memory" : "");
		return text;
	}

private:
	LLVMContext &ctx;
	Module &mod;
	const DoorInput &in;
	std::string why;
	std::string why_detail;
	uint32_t why_pc = 0;
	bool why_has_pc = false;
	uint64_t tween = 0;
	uint64_t md_tween = 0;
	uint32_t threads[3] = { 0, 0, 0 };

	const std::vector<MInst> &code() const { return in.shader.instructions; }

	bool refuse(const std::string &text)
	{
		if (why.empty())
			why = text;
		return false;
	}
	bool refuse(const std::string &text, const std::string &detail_text)
	{
		if (why.empty())
		{
			why = text;
			why_detail = detail_text;
		}
		return false;
	}
	bool refuse_at(const MInst &ins, const char *text)
	{
		if (!why.empty())
			return false;
		char name[96];
		if (ins.name)
			snprintf(name, sizeof(name), " (%s)", ins.name);
		else
			snprintf(name, sizeof(name), " (%s opcode %u)", isa_format_name(ins.format), unsigned(ins.opcode));
		why_pc = ins.pc;
		why_has_pc = true;
		return refuse(std::string(text) + name);
	}

	// ---------------------------------------------------------------------------------------------- analysis
	std::vector<Block> blocks;
	std::vector<int> block_of;  // instruction index -> block
	unsigned wave = 0;          // 32 or 64; 0 = the program does not depend on it
	bool exec_dynamic = false;
	bool uses_lds = false;
	uint32_t lds_bytes = 0;
	// From the shader's setup words (read_setup_words): its user registers, then, as the hardware fills them, the
	// group number's parts, the group's wave count and place, the scratch offset.
	uint32_t rsrc2 = 0;
	unsigned user_sgprs = 0;
	int tgid_reg[3] = { -1, -1, -1 };
	int tg_size_reg = -1;
	int scratch_reg = -1;
	bool reads_tg_size = false;
	unsigned thread_id_vgprs = 1;
	// A drawing stage (a vertex or pixel shader, 'PSV0' stage 1 or 0): no group, no thread numbers; its inputs and
	// outputs are the program's own lists ('ISG1', 'OSG1'). The parameters a vertex shader exports (targets 32 and
	// up) are the registers of every output element but the position, in rising order, each register once (the
	// weave's translator, measured on the program's vertex shaders).
	bool drawing = false;
	std::vector<uint32_t> param_registers;
	// What a drawing stage finds in its registers at its start, as far as it is known (check_inputs):
	// a vertex shader's v0 is the vertex's number (the input element with system value 6); a pixel shader's v2 and
	// v3 are the x and y of its position (the input element with system value 1); and the scalar register right
	// after the ones the module's first table names holds what the chip's interpolation reads through M0, which the
	// PC does not need. -1: not given to this shader.
	int vertex_number_element = -1;
	int position_element = -1;
	int interpolation_reg = -1;
	// A register read at the start by something other than a move into M0 or, in a vertex shader, the call that
	// fetches the vertex inputs (find_inputs).
	std::array<bool, 128> start_read_not_m0{};
	// A vertex shader's inputs (D4). The Windows console's input stage is a piece of code the vertex shader calls
	// through a pair of registers (s_swappc_b64); it comes back with input element r in v[4 + 4r .. 7 + 4r], one
	// register for each component (the weave's translator, measured on the program's vertex shaders; that the call
	// comes back with them in place is taken to be so, not established). A shader without the call that reads those
	// registers at its start finds them there the same way.
	bool vertex_fetch_call(const MInst &ins) const
	{
		return drawing && in.stage == 1 && ins.format == WalkFormat::kSop1 && ins.opcode == 33;
	}
	bool vertex_inputs_at_start = false;
	void emit_vertex_inputs(bool at_start);
	// A pixel shader's inputs (D6). The chip interpolates an attribute's component in two steps into one register
	// (v_interp_p1, v_interp_p2), or takes the first vertex's value without interpolating (v_interp_mov with P0).
	// Attribute n is the n-th register of the input elements without a system value, in rising order; the channel
	// is that register's component (the weave's translator, measured on the program's pixel shaders). The PC
	// interpolates itself: the second step, or the move, is the read of the input. An element read by the move is
	// a constant (flat) input, whatever 'PSV0' says of it; one read both ways stops the shader.
	std::vector<uint32_t> input_registers;
	std::set<unsigned> flat_inputs, interpolated_inputs;
	bool input_element(const MInst &ins, unsigned *id, unsigned *col, bool *is_float) const;
	bool check_pixel_inputs();
	bool emit_vintrp(const MInst &ins);
	bool read_drawing_setup();
	bool emit_exp(const MInst &ins);
	bool output_element(const MInst &ins, unsigned channel, unsigned *id, unsigned *col, bool *is_float);
	std::array<bool, 128> input_s{};
	std::array<bool, 256> input_v{};
	// Scalar registers read where no path from the start has written them: what the program really expects at its
	// start (find_inputs). A register in input_s but not here is written on some ways to the read and not on others.
	std::array<bool, 128> strong_s{};
	std::array<bool, 256> strong_v{};

	bool build_blocks();
	void wave_evidence(unsigned *w32, unsigned *w64, bool *lane_level, std::string *which = nullptr) const;
	bool decide_wave();
	void register_use(const MInst &ins, std::array<bool, 128> &rs, std::array<bool, 128> &ws,
	                  std::array<bool, 256> &rv, std::array<bool, 256> &wv) const;
	bool find_inputs();
	bool read_setup_words();
	bool check_inputs();
	bool named_by_table(unsigned reg) const;
	int fixed_sampler_table() const;
	bool given_at_start(unsigned reg) const;

	// Loops the program can enter at more than one place (find_front_doors). Nodes are the blocks (0 to the count of
	// blocks - 1), then the front doors in the order they are made; the program's start is node -1.
	struct FrontDoor
	{
		std::vector<int> ways;     // the nodes the loop is entered at; the way taken is noted as its index
		AllocaInst *which = nullptr;
		BasicBlock *bb = nullptr;
	};
	std::vector<FrontDoor> front_doors;
	std::map<std::pair<int, int>, std::pair<int, int>> through_door;  // (from, to) -> (front door, way)
	bool find_front_doors();
	void front_doors_in(const std::vector<int> &nodes, std::vector<std::vector<int>> &succ, int depth);
	BasicBlock *edge_target(int from, int to);
	void emit_front_doors();
	Facts entry_facts() const;
	void transfer(const MInst &ins, Facts &f) const;
	bool run_facts();
	const ModuleResourceEntry *second_table_entry(unsigned root_reg, uint32_t offset_words, uint8_t arrival) const;
	uint8_t table_class(unsigned root_reg, uint32_t offset_bytes, uint8_t *dwords) const;
	uint32_t element_size(unsigned root_reg, uint32_t offset_words, uint8_t arrival) const;

	// ---------------------------------------------------------------------------------------------- emission
	Function *func = nullptr;
	BasicBlock *entry = nullptr;
	BasicBlock *cur = nullptr;
	Vector<BasicBlock *> all_bbs;
	std::array<AllocaInst *, 128> sreg{};
	std::array<AllocaInst *, 106> shadow{};
	std::array<AllocaInst *, 256> vreg{};
	AllocaInst *scc = nullptr;
	Value *lane = nullptr;
	Value *active_cache = nullptr;
	GlobalVariable *lds = nullptr;
	uint32_t lds_words = 0;   // the words of the memory the group shares, as the program reserves it
	bool lds_spare = false;   // one word more lies behind them, for accesses outside the share
	Facts facts;  // the facts before the instruction being emitted
	std::map<RangeKey, uint32_t> ranges;
	Vector<MDOperand *> srv_nodes, uav_nodes, cbv_nodes, sampler_nodes;
	std::map<std::pair<unsigned, Type *>, Function *> dx_functions;
	std::map<std::string, Function *> xbox_functions;
	unsigned max_vgpr = 0;

	Type *t_void() { return Type::getVoidTy(ctx); }
	Type *t_i1() { return Type::getInt1Ty(ctx); }
	Type *t_i32() { return Type::getInt32Ty(ctx); }
	Type *t_i64() { return Type::getInt64Ty(ctx); }
	Type *t_f32() { return Type::getFloatTy(ctx); }
	Type *t_handle() { return PointerType::get(Type::getVoidTy(ctx), 0); }
	Type *t_v4(Type *t) { return VectorType::get(4, t); }
	Type *t_v2(Type *t) { return VectorType::get(2, t); }

	ConstantInt *c32(uint32_t v) { return ConstantInt::get(t_i32(), v); }
	ConstantInt *c64(uint64_t v) { return ConstantInt::get(t_i64(), v); }
	ConstantInt *cb(bool v) { return ConstantInt::get(t_i1(), v ? 1 : 0); }
	Constant *cf(float v)
	{
		uint32_t bits;
		memcpy(&bits, &v, 4);
		return ConstantFP::get(t_f32(), bits);
	}

	template <typename T>
	T *emit(T *inst)
	{
		inst->set_tween_id(++tween);
		cur->add_instruction(inst);
		return inst;
	}

	Value *bin(Instruction::BinaryOps op, Value *a, Value *b)
	{
		return emit(ctx.construct<BinaryOperator>(a, b, op));
	}
	Value *add(Value *a, Value *b) { return bin(Instruction::Add, a, b); }
	Value *sub(Value *a, Value *b) { return bin(Instruction::Sub, a, b); }
	Value *mul(Value *a, Value *b) { return bin(Instruction::Mul, a, b); }
	Value *band(Value *a, Value *b) { return bin(Instruction::And, a, b); }
	Value *bor(Value *a, Value *b) { return bin(Instruction::Or, a, b); }
	Value *bxor(Value *a, Value *b) { return bin(Instruction::Xor, a, b); }
	Value *shl(Value *a, Value *b) { return bin(Instruction::Shl, a, b); }
	Value *lshr(Value *a, Value *b) { return bin(Instruction::LShr, a, b); }
	Value *ashr(Value *a, Value *b) { return bin(Instruction::AShr, a, b); }
	Value *bnot(Value *a) { return bxor(a, a->getType() == t_i64() ? (Value *)c64(~0ull) : (Value *)c32(~0u)); }
	Value *icmp(Instruction::Predicate p, Value *a, Value *b) { return emit(ctx.construct<ICmpInst>(p, a, b)); }
	Value *fcmp(Instruction::Predicate p, Value *a, Value *b) { return emit(ctx.construct<FCmpInst>(p, a, b)); }
	Value *sel(Value *c, Value *t, Value *f) { return emit(ctx.construct<SelectInst>(t, f, c)); }
	Value *conv(Instruction::CastOps op, Type *t, Value *v) { return emit(ctx.construct<CastInst>(t, v, op)); }
	Value *as_f(Value *v) { return conv(Instruction::BitCast, t_f32(), v); }
	Value *as_i(Value *v) { return conv(Instruction::BitCast, t_i32(), v); }
	Value *zext(Value *v) { return conv(Instruction::ZExt, t_i32(), v); }
	Value *zext64(Value *v) { return conv(Instruction::ZExt, t_i64(), v); }
	Value *sext64(Value *v) { return conv(Instruction::SExt, t_i64(), v); }
	Value *trunc32(Value *v) { return conv(Instruction::Trunc, t_i32(), v); }
	Value *nz(Value *v) { return icmp(Instruction::ICMP_NE, v, v->getType() == t_i64() ? (Value *)c64(0) : (Value *)c32(0)); }
	Value *b_and(Value *a, Value *b) { return bin(Instruction::And, a, b); }
	Value *b_or(Value *a, Value *b) { return bin(Instruction::Or, a, b); }
	Value *b_not(Value *a) { return bin(Instruction::Xor, a, cb(true)); }
	Value *pair64(Value *lo, Value *hi) { return bor(zext64(lo), shl(zext64(hi), c64(32))); }
	Value *lo32(Value *v) { return trunc32(v); }
	Value *hi32(Value *v) { return trunc32(lshr(v, c64(32))); }
	Value *extract(Value *agg, unsigned i, Type *t)
	{
		return emit(ctx.construct<ExtractValueInst>(t, agg, Vector<unsigned>{ i }));
	}

	Value *dx(DXIL::Op op, Type *ret, Type *overload, Vector<Value *> args);
	Value *xbox(const char *name, Type *ret, Vector<Value *> args);

	// registers
	Value *rs(unsigned code);
	void ws(unsigned code, Value *v);
	Value *rs64(unsigned code) { return pair64(rs(code), rs(code + 1)); }
	void ws64(unsigned code, Value *v)
	{
		ws(code, lo32(v));
		ws(code + 1, hi32(v));
	}
	Value *rv(unsigned i);
	void wv(unsigned i, Value *v);
	void wv_raw(unsigned i, Value *v);
	Value *read_shadow(unsigned code);
	void write_shadow(unsigned code, Value *v);
	Value *get_scc();
	void set_scc(Value *b);
	Value *active();
	Value *lane_bit(Value *lo, Value *hi);
	Value *mask_bit(const Operand &mask);
	Value *ballot(Value *cond_i1);
	void write_mask(unsigned code, Value *cond_i1);
	void guard_begin(BasicBlock **cont);
	void guard_end(BasicBlock *cont);

	// operands
	bool src_value(const Operand &op, Value **out, bool wide = false);
	Value *src(const Operand &op);
	Value *src64(const Operand &op);

	// resources
	uint32_t range(DXIL::ResourceType cls, DXIL::ResourceKind kind, uint32_t space, uint32_t lower, uint32_t size,
	               DXIL::ComponentType comp = DXIL::ComponentType::F32);
	Value *handle(DXIL::ResourceType cls, uint32_t range_index, Value *index);
	Value *cbuffer_word(Value *h, Value *byte_offset);
	bool descriptor_handle(const MInst &ins, unsigned first_reg, unsigned words, int want_cls,
	                       DXIL::ResourceKind kind, Value **h, DXIL::ResourceType *cls_out, Value **base_offset,
	                       DXIL::ComponentType comp = DXIL::ComponentType::F32);
	bool heap_handle(const MInst &ins, unsigned first_reg, unsigned words, int want_cls, DXIL::ResourceKind kind,
	                 Value **h, DXIL::ResourceType *cls_out, DXIL::ComponentType comp);
	bool sampler_handle(const MInst &ins, unsigned first_reg, Value **h, bool compare = false);
	bool fixed_sampler_handle(const MInst &ins, unsigned first_reg, bool compare, Value **h);
	// The scalar registers whose value is a constant, at the start of each block: known only where every way into
	// the block brings the same value (worked out once per shader, when a sampler built in the code is first met).
	struct Consts
	{
		std::array<bool, 128> known{};
		std::array<uint32_t, 128> val{};
	};
	void const_step(const MInst &c, Consts &s) const;
	bool run_consts();
	std::vector<Consts> const_in;
	bool consts_done = false, consts_ok = false;

	// the memory the group shares
	Value *lds_pointer(Value *byte, Value **inside);
	Value *lds_load(Value *byte);
	void lds_store(Value *byte, Value *v);

	// emission
	bool emit_prologue();
	bool emit_block(Block &b);
	bool emit_instruction(const MInst &ins, size_t index);
	bool emit_sop2(const MInst &ins);
	bool emit_sop1(const MInst &ins);
	bool emit_sopc(const MInst &ins);
	bool emit_sopk(const MInst &ins);
	bool emit_sopp(const MInst &ins);
	bool emit_smem(const MInst &ins);
	bool emit_vop(const MInst &ins);
	bool emit_ds(const MInst &ins);
	bool emit_mubuf(const MInst &ins, bool typed_format, uint32_t mtbuf_format);
	bool emit_mimg(const MInst &ins);
	bool valu(const MInst &ins, unsigned op3, Value *s[3], const Operand ops[3], unsigned dst, bool sdst_valid,
	          unsigned sdst, bool vop3);
	bool emit_metadata();
};

// ---------------------------------------------------------------------------------------------------- calls

Value *Door::dx(DXIL::Op op, Type *ret, Type *overload, Vector<Value *> args)
{
	auto key = std::make_pair(unsigned(op), overload);
	Function *f = dx_functions[key];
	if (!f)
	{
		Vector<Type *> types;
		types.push_back(t_i32());
		for (auto *a : args)
			types.push_back(a->getType());
		auto *ft = ctx.construct<FunctionType>(ctx, ret, types);
		f = ctx.construct<Function>(ft, ++tween, mod);
		mod.add_value_name(tween, "dx.op.intrinsic");
		dx_functions[key] = f;
	}
	args.insert(args.begin(), c32(uint32_t(op)));
	return emit(ctx.construct<CallInst>(f->getFunctionType(), f, std::move(args)));
}

Value *Door::xbox(const char *name, Type *ret, Vector<Value *> args)
{
	Function *&f = xbox_functions[name];
	args.insert(args.begin(), c32(0));
	if (!f)
	{
		Vector<Type *> types;
		for (auto *a : args)
			types.push_back(a->getType());
		auto *ft = ctx.construct<FunctionType>(ctx, ret, types);
		f = ctx.construct<Function>(ft, ++tween, mod);
		mod.add_value_name(tween, name);
	}
	return emit(ctx.construct<CallInst>(f->getFunctionType(), f, std::move(args)));
}

// ---------------------------------------------------------------------------------------------------- registers

Value *Door::rs(unsigned code)
{
	if (code == kNull)
		return c32(0);
	if (code >= 128 || !sreg[code])
		return c32(0);
	return emit(ctx.construct<LoadInst>(t_i32(), sreg[code]));
}

void Door::ws(unsigned code, Value *v)
{
	if (code >= 128 || code == kNull || !sreg[code])
		return;
	if (wave == 32 && code == kExecHi)
		v = c32(0);
	emit(ctx.construct<StoreInst>(sreg[code], v));
	if (code == kExecLo || code == kExecHi)
		active_cache = nullptr;
}

Value *Door::read_shadow(unsigned code)
{
	if (code > kLastSgpr || !shadow[code])
		return c32(0);
	return emit(ctx.construct<LoadInst>(t_i32(), shadow[code]));
}

void Door::write_shadow(unsigned code, Value *v)
{
	if (code > kLastSgpr || !shadow[code])
		return;
	emit(ctx.construct<StoreInst>(shadow[code], v));
}

Value *Door::rv(unsigned i)
{
	if (i >= 256 || !vreg[i])
		return c32(0);
	return emit(ctx.construct<LoadInst>(t_i32(), vreg[i]));
}

void Door::wv_raw(unsigned i, Value *v)
{
	if (i >= 256 || !vreg[i])
		return;
	emit(ctx.construct<StoreInst>(vreg[i], v));
}

void Door::wv(unsigned i, Value *v)
{
	if (i >= 256 || !vreg[i])
		return;
	if (exec_dynamic)
		v = sel(active(), v, rv(i));
	wv_raw(i, v);
}

Value *Door::get_scc() { return nz(emit(ctx.construct<LoadInst>(t_i32(), scc))); }
void Door::set_scc(Value *b) { emit(ctx.construct<StoreInst>(scc, zext(b))); }

Value *Door::lane_bit(Value *lo, Value *hi)
{
	Value *word = lo;
	if (wave != 32)
		word = sel(icmp(Instruction::ICMP_ULT, lane, c32(32)), lo, hi);
	Value *bit = band(lshr(word, band(lane, c32(31))), c32(1));
	return nz(bit);
}

Value *Door::active()
{
	if (!exec_dynamic)
		return cb(true);
	if (!active_cache)
		active_cache = lane_bit(rs(kExecLo), rs(kExecHi));
	return active_cache;
}

Value *Door::mask_bit(const Operand &mask)
{
	if (mask.kind == OperandKind::kInline || mask.kind == OperandKind::kLiteral)
	{
		uint32_t v = mask.value;
		uint32_t hi = (mask.kind == OperandKind::kInline && (int32_t)v < 0) ? ~0u : 0u;
		return lane_bit(c32(v), c32(hi));
	}
	return lane_bit(rs(mask.index), wave == 32 ? c32(0) : rs(mask.index + 1));
}

Value *Door::ballot(Value *cond_i1)
{
	Value *c = cond_i1;
	if (exec_dynamic)
		c = b_and(c, active());
	return xbox("xbox.Ballot64", t_v2(t_i32()), { zext(c) });
}

void Door::write_mask(unsigned code, Value *cond_i1)
{
	Value *b = ballot(cond_i1);
	ws(code, extract(b, 0, t_i32()));
	if (wave != 32)
		ws(code + 1, extract(b, 1, t_i32()));
}

void Door::guard_begin(BasicBlock **cont)
{
	if (!exec_dynamic)
	{
		*cont = nullptr;
		return;
	}
	Value *c = active();
	auto *then_bb = ctx.construct<BasicBlock>(ctx);
	auto *cont_bb = ctx.construct<BasicBlock>(ctx);
	all_bbs.push_back(then_bb);
	all_bbs.push_back(cont_bb);
	cur->add_successor(then_bb);
	cur->add_successor(cont_bb);
	emit(ctx.construct<BranchInst>(then_bb, cont_bb, c));
	cur = then_bb;
	*cont = cont_bb;
}

void Door::guard_end(BasicBlock *cont)
{
	if (!cont)
		return;
	cur->add_successor(cont);
	emit(ctx.construct<BranchInst>(cont));
	cur = cont;
	active_cache = nullptr;
}

// ---------------------------------------------------------------------------------------------------- operands

bool Door::src_value(const Operand &op, Value **out, bool wide)
{
	switch (op.kind)
	{
	case OperandKind::kSgpr:
		*out = wide ? rs64(op.index) : rs(op.index);
		return true;
	case OperandKind::kSpecialRegister:
		if (op.index == kVccLo || op.index == kVccHi || op.index == kM0 || op.index == kNull || op.index == kExecLo ||
		    op.index == kExecHi)
		{
			*out = wide ? rs64(op.index) : rs(op.index);
			return true;
		}
		return refuse("a scalar register this door does not carry", "code " + std::to_string(op.index));
	case OperandKind::kVgpr:
		*out = wide ? pair64(rv(op.index), rv(op.index + 1)) : rv(op.index);
		return true;
	case OperandKind::kLiteral:
		if (!op.value_known)
			return refuse("a constant word that is missing");
		*out = wide ? (Value *)c64(op.value) : (Value *)c32(op.value);
		return true;
	case OperandKind::kInline:
		if (op.index == kSrcScc)
		{
			*out = zext(get_scc());
			if (wide)
				*out = zext64(*out);
			return true;
		}
		if (op.index == kSrcVccz || op.index == kSrcExecz)
		{
			unsigned base = op.index == kSrcVccz ? kVccLo : kExecLo;
			Value *z = wave == 32 ? icmp(Instruction::ICMP_EQ, rs(base), c32(0))
			                      : icmp(Instruction::ICMP_EQ, bor(rs(base), rs(base + 1)), c32(0));
			*out = zext(z);
			if (wide)
				*out = zext64(*out);
			return true;
		}
		if (!op.value_known)
			return refuse("an inline constant this door does not name", "code " + std::to_string(op.index));
		if (wide)
		{
			if (op.index >= 240 && op.index <= 248)
			{
				// 64-bit operations take the float constants as doubles.
				static const uint64_t doubles[9] = { 0x3FE0000000000000ull, 0xBFE0000000000000ull,
				                                     0x3FF0000000000000ull, 0xBFF0000000000000ull,
				                                     0x4000000000000000ull, 0xC000000000000000ull,
				                                     0x4010000000000000ull, 0xC010000000000000ull,
				                                     0x3FC45F306DC9C882ull };
				*out = c64(doubles[op.index - 240]);
			}
			else
				*out = c64(uint64_t(int64_t(int32_t(op.value))));
		}
		else
			*out = c32(op.value);
		return true;
	default:
		return refuse("an operand of a kind this door does not read");
	}
}

Value *Door::src(const Operand &op)
{
	Value *v = nullptr;
	if (!src_value(op, &v, false))
		return nullptr;
	return v;
}

Value *Door::src64(const Operand &op)
{
	Value *v = nullptr;
	if (!src_value(op, &v, true))
		return nullptr;
	return v;
}

// ---------------------------------------------------------------------------------------------------- resources

uint32_t Door::range(DXIL::ResourceType cls, DXIL::ResourceKind kind, uint32_t space, uint32_t lower, uint32_t size,
                     DXIL::ComponentType comp)
{
	RangeKey key = { uint8_t(cls), uint8_t(kind), uint8_t(comp), space, lower, size };
	auto it = ranges.find(key);
	if (it != ranges.end())
		return it->second;

	auto meta_u = [&](uint32_t v) -> MDOperand * {
		return ctx.construct<ConstantAsMetadata>(&mod, c32(v));
	};
	auto meta_null = [&]() -> MDOperand * { return ctx.construct<MDOperand>(&mod, MetadataKind::None); };
	auto node = [&](Vector<MDOperand *> ops) -> MDNode * {
		auto *n = ctx.construct<MDNode>(&mod, std::move(ops));
		n->set_tween_id(++md_tween);
		mod.add_unnamed_metadata(n);
		return n;
	};
	auto name = [&]() -> MDOperand * { return ctx.construct<MDString>(&mod, ""); };

	Vector<MDOperand *> *list = nullptr;
	MDNode *n = nullptr;
	uint32_t index = 0;
	bool buffer = kind == DXIL::ResourceKind::RawBuffer || kind == DXIL::ResourceKind::StructuredBuffer;
	switch (cls)
	{
	case DXIL::ResourceType::SRV:
		list = &srv_nodes;
		index = uint32_t(list->size());
		n = node({ meta_u(index), meta_null(), name(), meta_u(space), meta_u(lower), meta_u(size), meta_u(uint32_t(kind)),
		           meta_null(),
		           buffer ? node({ meta_u(1), meta_u(0) }) : node({ meta_u(0), meta_u(uint32_t(comp)) }) });
		break;
	case DXIL::ResourceType::UAV:
		list = &uav_nodes;
		index = uint32_t(list->size());
		n = node({ meta_u(index), meta_null(), name(), meta_u(space), meta_u(lower), meta_u(size), meta_u(uint32_t(kind)),
		           meta_u(0), meta_u(0), meta_u(0),
		           buffer ? node({ meta_u(1), meta_u(0) }) : node({ meta_u(0), meta_u(uint32_t(comp)) }) });
		break;
	case DXIL::ResourceType::CBV:
		list = &cbv_nodes;
		index = uint32_t(list->size());
		n = node({ meta_u(index), meta_null(), name(), meta_u(space), meta_u(lower), meta_u(size), meta_u(65536) });
		break;
	case DXIL::ResourceType::Sampler:
		list = &sampler_nodes;
		index = uint32_t(list->size());
		n = node({ meta_u(index), meta_null(), name(), meta_u(space), meta_u(lower), meta_u(size) });
		break;
	}
	list->push_back(n);
	ranges[key] = index;
	return index;
}

Value *Door::handle(DXIL::ResourceType cls, uint32_t range_index, Value *index)
{
	return dx(DXIL::Op::CreateHandle, t_handle(), nullptr, { c32(uint32_t(cls)), c32(range_index), index, cb(false) });
}

// One 32-bit word of a constant buffer at a byte offset (a whole word; the program reads constants by words).
Value *Door::cbuffer_word(Value *h, Value *byte_offset)
{
	Value *element = lshr(byte_offset, c32(4));
	Value *row = dx(DXIL::Op::CBufferLoadLegacy, t_v4(t_i32()), t_v4(t_i32()), { h, element });
	Value *comp = band(lshr(byte_offset, c32(2)), c32(3));
	if (auto *k = dyn_cast<ConstantInt>(comp))
		return extract(row, unsigned(k->getUniqueInteger().getZExtValue()), t_i32());
	Value *x = extract(row, 0, t_i32());
	Value *y = extract(row, 1, t_i32());
	Value *z = extract(row, 2, t_i32());
	Value *w = extract(row, 3, t_i32());
	Value *xy = sel(icmp(Instruction::ICMP_EQ, comp, c32(0)), x, y);
	Value *zw = sel(icmp(Instruction::ICMP_EQ, comp, c32(2)), z, w);
	return sel(icmp(Instruction::ICMP_ULT, comp, c32(2)), xy, zw);
}

const ModuleResourceEntry *Door::second_table_entry(unsigned root_reg, uint32_t offset_words, uint8_t arrival) const
{
	for (auto &r : in.tables.resources)
		if (r.arrival == arrival && r.scalar_register == root_reg && r.offset_words == offset_words)
			return &r;
	return nullptr;
}

// The element size of the buffer at a table place (arrival 3) or of a root buffer (arrival 1, place 0), from the
// shader's own second table: the entry's word 3, which its compiler fills with the element's size for a read-only or
// writable resource (0 for a constant buffer; e.g. 48, 176, 12, 68 for buffers; FINDINGS 2026-12-01 "element size").
// The hardware takes the same size from the buffer's description, which the program made from the same declaration.
uint32_t Door::element_size(unsigned root_reg, uint32_t offset_words, uint8_t arrival) const
{
	auto *r = second_table_entry(root_reg, offset_words, arrival);
	if (!r || (r->resource_class != 0 && r->resource_class != 3))
		return 0;
	return r->word3;
}

// The class of the descriptor at a table place, from the shader's own second table: the entry for that place, or,
// when no entry names the place, the one class every entry of that table shares.
uint8_t Door::table_class(unsigned root_reg, uint32_t offset_bytes, uint8_t *dwords) const
{
	*dwords = 0;
	if (auto *r = second_table_entry(root_reg, offset_bytes / 4, 3))
	{
		*dwords = r->descriptor_words;
		return r->resource_class;
	}
	uint8_t cls = 0xff;
	bool one = true;
	uint8_t words = 0;
	for (auto &r : in.tables.resources)
	{
		if (r.arrival != 3 || r.scalar_register != root_reg || r.resource_class == 1)
			continue;
		if (cls == 0xff)
		{
			cls = r.resource_class;
			words = r.descriptor_words;
		}
		else if (cls != r.resource_class)
			one = false;
	}
	if (!one)
		return 0xff;
	*dwords = words;
	return cls;
}

// The descriptor in scalar registers first_reg.. as a PC handle. `want_cls` is the class the instruction itself
// asks for (-1: whatever the table says; 3: a write, which only a writable descriptor takes; 0: a sample or a
// gather, which only a read-only view takes; 2: words read with the scalar buffer load. 0 and 2 settle a description
// from the resource heap (heap_handle); for the tables they are taken as -1). A buffer descriptor the program built from a root buffer's address becomes that root buffer, with the
// address's byte offset in *base_offset. A class that neither the shader's table nor the instruction settles is not
// guessed.
bool Door::descriptor_handle(const MInst &ins, unsigned first_reg, unsigned words, int want_cls,
                             DXIL::ResourceKind kind, Value **h, DXIL::ResourceType *cls_out, Value **base_offset,
                             DXIL::ComponentType comp)
{
	*base_offset = c32(0);
	if (first_reg + words - 1 > kLastSgpr)
		return refuse_at(ins, "a descriptor in registers past the ordinary ones");
	const Fact &f0 = facts[first_reg];
	if (f0.kind == FactKind::Desc && f0.heap)
		return heap_handle(ins, first_reg, words, want_cls, kind, h, cls_out, comp);
	if (f0.kind == FactKind::RootBuffer)
	{
		// word 0 holds the root buffer's address: the program put the descriptor together itself.
		auto *entry = second_table_entry(f0.root_reg, 0, 1);
		uint8_t cls = entry ? entry->resource_class : 0xff;
		if (cls == 0xff)
		{
			if (want_cls != 3)
				return refuse_at(ins, "a root buffer whose class the shader's table does not say");
			cls = 3;
		}
		DXIL::ResourceType t = cls == 2 ? DXIL::ResourceType::CBV : cls == 3 ? DXIL::ResourceType::UAV :
		                                                                       DXIL::ResourceType::SRV;
		if (t == DXIL::ResourceType::CBV && kind != DXIL::ResourceKind::CBuffer)
			kind = DXIL::ResourceKind::CBuffer;
		if (t != DXIL::ResourceType::CBV && kind == DXIL::ResourceKind::CBuffer)
			kind = DXIL::ResourceKind::RawBuffer;
		uint32_t r = range(t, kind, f0.space, 0, 1);
		*h = handle(t, r, c32(0));
		*cls_out = t;
		*base_offset = rs(first_reg);
		return true;
	}
	if (f0.kind != FactKind::Desc || f0.word != 0)
	{
		if (f0.kind == FactKind::Conflict)
			return refuse_at(ins, "a descriptor that differs on the paths that reach its use");
		return refuse_at(ins, "a descriptor the door cannot trace to a table place");
	}
	for (unsigned i = 1; i < words; i++)
	{
		const Fact &fi = facts[first_reg + i];
		if (fi.kind != FactKind::Desc || fi.word != i || fi.space != f0.space || fi.root_reg != f0.root_reg)
			return refuse_at(ins, "a descriptor whose words do not come from one table place");
	}
	uint8_t cls = f0.cls;
	if (cls == 0xff)
	{
		if (want_cls != 3)
			return refuse_at(ins, "a descriptor whose class (read-only, writable or constants) the shader's table "
			                      "does not say");
		cls = 3;
	}
	else if (want_cls == 3 && cls != 3)
		return refuse_at(ins, "a write through a descriptor the shader declares read-only");
	DXIL::ResourceType t = cls == 2 ? DXIL::ResourceType::CBV : cls == 3 ? DXIL::ResourceType::UAV :
	                                                                       DXIL::ResourceType::SRV;
	if (cls == 1)
		return refuse_at(ins, "a sampler used as a resource");
	if (t == DXIL::ResourceType::CBV)
		kind = DXIL::ResourceKind::CBuffer;
	else if (kind == DXIL::ResourceKind::CBuffer)
		kind = DXIL::ResourceKind::RawBuffer;
	uint32_t r = range(t, kind, f0.space, 0, ~0u, kind == DXIL::ResourceKind::RawBuffer ? DXIL::ComponentType::U32 : comp);
	*h = handle(t, r, read_shadow(first_reg));
	*cls_out = t;
	return true;
}

// A description the shader takes from the resource heap by number: the module's first table names the heap itself
// (kind 5), and the program's root signature carries Windows' flag CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED, which the
// weave passes on unchanged. It is written in the card's own words for it, the shader language's "view number n of
// the heap" (createHandleFromHeap, annotated with the kind of view), and Windows' graphics library answers it from
// the heap the program set on its list; the weave adds nothing. The number is the place's: the shader's byte offset
// from the heap's start divided by 32, the size of a place on both sides. A picture's or a typed buffer's
// description lies in the first half of a place, a raw or constant buffer's in the second, on the PC
// (packed_raw_buffer_offset) as in the program; either half names the same place. Read-only or writable is settled
// by what the instruction does, by Windows' own rules: a sample or a gather takes a read-only view, a write or an
// atomic a writable one, and words read with the scalar buffer load a read-only view (it can only read). Any other
// plain read names a read-only view as well: the heap's places are not sorted.
bool Door::heap_handle(const MInst &ins, unsigned first_reg, unsigned words, int want_cls, DXIL::ResourceKind kind,
                       Value **h, DXIL::ResourceType *cls_out, DXIL::ComponentType comp)
{
	const Fact &f0 = facts[first_reg];
	if (!(f0.word == 0 || (words == 4 && f0.word == 4)))
		return refuse_at(ins, "a description from the resource heap that does not begin at a half of its place");
	for (unsigned i = 1; i < words; i++)
	{
		const Fact &fi = facts[first_reg + i];
		if (fi.kind != FactKind::Desc || !fi.heap || fi.word != f0.word + i)
			return refuse_at(ins, "a description from the resource heap whose words do not come from one place");
	}
	DXIL::ResourceType t;
	if (want_cls == 3)
		t = DXIL::ResourceType::UAV;
	else if (want_cls == 0)
		t = DXIL::ResourceType::SRV;
	else if (want_cls == 2)
	{
		// Words read with the scalar buffer load (s_buffer_load), the instruction the compiler uses for a block of
		// constants: it only reads, so the view is read only. The program writes its constant blocks' descriptions
		// into the second half of a heap place itself, and the graphics library keeps a constant block's and a raw
		// buffer's description there alike (packed_raw_buffer_offset), the same bytes: a read-only raw buffer view at
		// that place reads them, whichever of the two the program put there (ExCorvus, 2026-12-01: "let's go").
		t = DXIL::ResourceType::SRV;
		kind = DXIL::ResourceKind::RawBuffer;
	}
	else
	{
		// A plain read of a view taken from the heap by number, with nothing else the shader does to it: the door
		// does not sort the heap's places into read-only and writable ones (ExCorvus, 2026-12-03: "you are sorting
		// heaps"; "remove them"). A read needs no more than a read-only view, so that is what the card's shader
		// names; the place holds whatever the program put there. Taken to be so, not measured: that the card reads
		// a place the program filled with a writable view through a read-only name the same way.
		t = DXIL::ResourceType::SRV;
	}
	Value *place = read_shadow(first_reg);
	Value *from_heap = dx(DXIL::Op::CreateHandleFromHeap, t_handle(), nullptr, { place, cb(false), cb(false) });
	// The view's properties as the shader language packs them: the kind in the low byte, bit 12 for a writable
	// view; then the component type for a picture or a typed buffer.
	const bool raw = kind == DXIL::ResourceKind::RawBuffer || kind == DXIL::ResourceKind::StructuredBuffer;
	const uint32_t type = (uint32_t(kind) & 0xff) | (t == DXIL::ResourceType::UAV ? (1u << 12) : 0u);
	const uint32_t params = raw ? 0u : (uint32_t(comp) & 0xff);
	auto *props_type = StructType::get(ctx, { t_i32(), t_i32() }, "dx.types.ResourceProperties");
	auto *props = ctx.construct<ConstantAggregate>(props_type, Vector<Value *>{ c32(type), c32(params) });
	*h = dx(DXIL::Op::AnnotateHandle, t_handle(), nullptr, { from_heap, props });
	*cls_out = t;
	return true;
}

// A sampler the shader builds itself: the values of its four registers at the sample are known from the
// instructions before it (constants moved and put together in the sample's block or in the blocks every way to it
// runs through, the same value on every way). The four words are
// then the sampler, as the card's sampler words describe one (AMD's published instruction set reference for this
// generation, "Image Sampler": word 0 the three address modes, the anisotropy ratio, the compare function and the
// filter mode; word 1 the smallest and largest level; word 2 the level bias and the four filters; word 3 the
// border colour). The door writes the sample with a sampler of exactly that kind: a sampler range of one in a space
// the program's root signatures do not use (bit 30 set, bit 31 clear), whose space and register number carry what
// the words say, packed; the graphics library builds that sampler into the shader (vkd3d-xbox, the door's
// samplers). Both numbers stay below 2^31: the SPIR-V writer leaves out a descriptor set or binding at or above it.
// ExCorvus, 2026-12-03: "we need to translate these things"; "Yes, build it".
//
// The packing (61 bits; the space's low 30 bits are bits 31..60, the register number bits 0..30):
//   0..8 the address modes u, v, w (3 bits each, the card's numbering); 9..11 the anisotropy ratio (0 = 1x .. 4 =
//   16x); 12..14 the compare function (the card's numbering, the same order as Vulkan's); 15 the sample compares;
//   16..17 the filter mode (0 blend, 1 minimum, 2 maximum); 18..19 the magnifying filter, 20..21 the minifying filter
//   (0 point, 1 bilinear, 2 anisotropic point, 3 anisotropic bilinear); 22..23 the level filter (0 none, 1 point, 2
//   linear); 24..25 the border colour (0 transparent black, 1 opaque black, 2 opaque white); 26..37 the smallest level
//   and 38..49 the largest (unsigned, 8 fraction bits); 50..60 the level bias (signed, 5 fraction bits: the card's
//   bias has 8, and a sampler whose three lowest bias bits are not 0 is not written yet).

// One instruction's effect on the scalar registers whose value is a constant: plain moves of 32 and 64 bits, the
// 16-bit move (s_movk_i32), and the two-source scalar operations on 32 bits whose sources are known. Any other
// write makes a register unknown.
void Door::const_step(const MInst &c, Consts &s) const
{
	auto &known = s.known;
	auto &val = s.val;
	auto source = [&](const xbox_door::Operand &o, uint32_t &v) -> bool {
		if (o.kind == xbox_door::OperandKind::kSgpr && o.index < 128 && known[o.index])
		{
			v = val[o.index];
			return true;
		}
		if ((o.kind == xbox_door::OperandKind::kInline || o.kind == xbox_door::OperandKind::kLiteral) && o.value_known)
		{
			v = o.value;
			return true;
		}
		return false;
	};
	{
		std::array<bool, 128> rs{}, ws{};
		std::array<bool, 256> rv{}, wv{};
		register_use(c, rs, ws, rv, wv);
		uint32_t a = 0, b = 0, out = 0;
		bool have = false, wide = false;
		uint64_t out64 = 0;
		if (c.format == WalkFormat::kSop1 && c.opcode == 3 && c.source_count >= 1)
			have = source(c.src[0], out);
		else if (c.format == WalkFormat::kSop1 && c.opcode == 4 && c.source_count >= 1)
		{
			// A 64-bit move: from a known pair, an integer inline constant (sign-extended to 64 bits), or a literal
			// word whose top bit is clear (the word is the lower half, the upper half is 0: zero and sign filling
			// agree). A literal with its top bit set, or a floating-point inline constant, takes another form on 64
			// bits: not followed yet.
			const auto &o = c.src[0];
			if (o.kind == xbox_door::OperandKind::kSgpr && o.index + 1 < 128 && known[o.index] && known[o.index + 1])
			{
				out64 = uint64_t(val[o.index]) | (uint64_t(val[o.index + 1]) << 32);
				have = wide = true;
			}
			else if (o.kind == xbox_door::OperandKind::kInline && o.value_known && o.index >= 128 && o.index <= 208)
			{
				out64 = uint64_t(int64_t(int32_t(o.value)));
				have = wide = true;
			}
			else if (o.kind == xbox_door::OperandKind::kLiteral && o.value_known && !(o.value & 0x80000000u))
			{
				out64 = uint64_t(o.value);
				have = wide = true;
			}
		}
		else if (c.format == WalkFormat::kSopk && c.opcode == 0 && c.has_immediate)
		{
			out = uint32_t(int32_t(int16_t(uint16_t(c.immediate))));
			have = true;
		}
		else if (c.format == WalkFormat::kSop2 && c.source_count >= 2 && source(c.src[0], a) && source(c.src[1], b))
		{
			have = true;
			switch (c.opcode)
			{
			case 0: case 2: out = a + b; break;         // s_add_u32, s_add_i32
			case 1: case 3: out = a - b; break;         // s_sub_u32, s_sub_i32
			case 14: out = a & b; break;                // s_and_b32
			case 16: out = a | b; break;                // s_or_b32
			case 18: out = a ^ b; break;                // s_xor_b32
			case 20: out = a & ~b; break;               // s_andn2_b32
			case 22: out = a | ~b; break;               // s_orn2_b32
			case 30: out = a << (b & 31); break;        // s_lshl_b32
			case 32: out = a >> (b & 31); break;        // s_lshr_b32
			case 34: out = uint32_t(int32_t(a) >> (b & 31)); break;  // s_ashr_i32
			case 36: out = (((a & 31) ? ((1u << (a & 31)) - 1u) : 0u) << (b & 31)); break;  // s_bfm_b32: a mask of a bits at b
			case 38: out = a * b; break;                // s_mul_i32
			case 39:                                    // s_bfe_u32: offset b[4:0], width b[22:16]
			{
				const uint32_t off = b & 31, width = (b >> 16) & 0x7f;
				out = width == 0 ? 0u : width >= 32 ? (a >> off) : ((a >> off) & ((1u << width) - 1u));
				break;
			}
			default: have = false; break;
			}
		}
		for (unsigned r = 0; r < 128; r++)
			if (ws[r])
				known[r] = false;
		if (have && c.has_destination && c.dst.kind == xbox_door::OperandKind::kSgpr && c.dst.index < 128)
		{
			if (wide)
			{
				if (c.dst.index + 1 < 128)
				{
					val[c.dst.index] = uint32_t(out64);
					val[c.dst.index + 1] = uint32_t(out64 >> 32);
					known[c.dst.index] = known[c.dst.index + 1] = true;
				}
			}
			else
			{
				val[c.dst.index] = out;
				known[c.dst.index] = true;
			}
		}
	}
}

// The constants at the start of each block, carried along the ways the program can take. A block's start knows a
// register only when every way into it that has been worked out brings it known and with the same value; at the
// program's start nothing is known. Repeated until nothing changes (a register only ever goes from known to unknown).
bool Door::run_consts()
{
	if (consts_done)
		return consts_ok;
	consts_done = true;
	const auto &all = code();
	const_in.assign(blocks.size(), Consts{});
	std::vector<Consts> out(blocks.size());
	std::vector<bool> out_known(blocks.size(), false);
	bool changed = true;
	unsigned rounds = 0;
	while (changed)
	{
		if (++rounds > 1000)
			return consts_ok = false;
		changed = false;
		for (size_t bi = 0; bi < blocks.size(); bi++)
		{
			auto &b = blocks[bi];
			Consts in_c;
			bool reached = bi == 0;
			bool first = bi != 0;
			for (int p : b.pred)
			{
				if (!out_known[p])
					continue;
				reached = true;
				if (first)
				{
					in_c = out[p];
					first = false;
					continue;
				}
				for (unsigned r = 0; r < 128; r++)
					if (in_c.known[r] && (!out[p].known[r] || out[p].val[r] != in_c.val[r]))
						in_c.known[r] = false;
			}
			if (bi == 0)
				in_c.known.fill(false);  // the program's start: what it is given is not a constant of its code
			if (!reached)
				continue;
			const_in[bi] = in_c;
			Consts s = in_c;
			for (size_t i = b.first; i <= b.last; i++)
				const_step(all[i], s);
			bool differs = !out_known[bi];
			for (unsigned r = 0; r < 128 && !differs; r++)
				differs = s.known[r] != out[bi].known[r] || (s.known[r] && s.val[r] != out[bi].val[r]);
			if (differs)
			{
				out[bi] = s;
				out_known[bi] = true;
				changed = true;
			}
		}
	}
	return consts_ok = true;
}

bool Door::fixed_sampler_handle(const MInst &ins, unsigned first_reg, bool compare, Value **h)
{
	// The four words' values at the sample: the constants the ways into the sample's block bring (run_consts), then
	// the block's own instructions before the sample, in order. A word that differs between the ways is not known.
	const auto &all = code();
	const size_t at = size_t(&ins - all.data());
	size_t from = 0, bi_at = 0;
	for (size_t bi = 0; bi < blocks.size(); bi++)
		if (blocks[bi].first <= at && at <= blocks[bi].last)
		{
			from = blocks[bi].first;
			bi_at = bi;
		}
	Consts s;
	if (run_consts() && bi_at < const_in.size())
		s = const_in[bi_at];
	for (size_t k = from; k < at; k++)
		const_step(all[k], s);
	uint32_t w[4] = {};
	for (unsigned i = 0; i < 4; i++)
	{
		if (first_reg + i >= 128 || !s.known[first_reg + i])
			return false;
		w[i] = s.val[first_reg + i];
	}
	const uint32_t clamp_x = w[0] & 7, clamp_y = (w[0] >> 3) & 7, clamp_z = (w[0] >> 6) & 7;
	const uint32_t aniso = (w[0] >> 9) & 7, func = (w[0] >> 12) & 7, unnormalized = (w[0] >> 15) & 1;
	const uint32_t degamma = (w[0] >> 20) & 1, filter_mode = (w[0] >> 29) & 3;
	const uint32_t min_lod = w[1] & 0xfff, max_lod = (w[1] >> 12) & 0xfff;
	const uint32_t bias = w[2] & 0x3fff, mag = (w[2] >> 20) & 3, min = (w[2] >> 22) & 3, mip = (w[2] >> 26) & 3;
	const uint32_t border = (w[3] >> 30) & 3;
	for (uint32_t c : { clamp_x, clamp_y, clamp_z })
		if (c == 5 || c == 7)
			return refuse_at(ins, "a sampler built in the code that mirrors once up to a border: not yet");
	if (unnormalized)
		return refuse_at(ins, "a sampler built in the code with coordinates in texels");
	if (degamma)
		return refuse_at(ins, "a sampler built in the code that turns sRGB into linear itself: not yet");
	if (border == 3)
		return refuse_at(ins, "a sampler built in the code with its border colour from a table: not yet");
	if (filter_mode == 3 || mip == 3 || aniso > 4)
		return refuse_at(ins, "a sampler built in the code with a filter number the reference does not name");
	if (bias & 7)
		return refuse_at(ins, "a sampler built in the code with a level bias finer than a 32nd: not yet");
	uint64_t p = 0;
	p |= uint64_t(clamp_x) | (uint64_t(clamp_y) << 3) | (uint64_t(clamp_z) << 6);
	p |= uint64_t(aniso) << 9;
	p |= uint64_t(func) << 12;
	p |= uint64_t(compare ? 1 : 0) << 15;
	p |= uint64_t(filter_mode) << 16;
	p |= uint64_t(mag) << 18;
	p |= uint64_t(min) << 20;
	p |= uint64_t(mip) << 22;
	p |= uint64_t(border) << 24;
	p |= uint64_t(min_lod) << 26;
	p |= uint64_t(max_lod) << 38;
	p |= uint64_t(bias >> 3) << 50;
	const uint32_t space = 0x40000000u | uint32_t(p >> 31);
	const uint32_t reg = uint32_t(p) & 0x7fffffffu;
	uint32_t r = range(DXIL::ResourceType::Sampler, DXIL::ResourceKind::Sampler, space, reg, 1);
	*h = handle(DXIL::ResourceType::Sampler, r, c32(reg));
	return true;
}

bool Door::sampler_handle(const MInst &ins, unsigned first_reg, Value **h, bool compare)
{
	if (first_reg + 3 > kLastSgpr)
		return refuse_at(ins, "a sampler in registers past the ordinary ones");
	const Fact &f0 = facts[first_reg];
	if (f0.kind != FactKind::SamplerDesc || f0.word != 0)
	{
		if (f0.kind == FactKind::Conflict)
			return refuse_at(ins, "a sampler that differs on the paths that reach its use");
		if (f0.kind == FactKind::None)
		{
			const bool before = why.empty();
			if (fixed_sampler_handle(ins, first_reg, compare, h))
				return true;
			if (!before || !why.empty())
				return false;  // fixed_sampler_handle refused with its own reason
		}
		// Said with the reason, as a state: what the door holds about each of the sampler's four registers here, and
		// the instruction before this one in the code that last writes each (for a scalar load: through which pair,
		// at which byte, and what the door holds about that pair).
		const bool first_reason = why.empty();
		const bool answer = refuse_at(ins, "a sampler that comes from no sampler table (built in the code, or fixed)");
		if (first_reason)
		{
			auto kind_name = [](FactKind k) {
				switch (k)
				{
				case FactKind::None: return "nothing known";
				case FactKind::Table: case FactKind::TableHi: return "a table's address";
				case FactKind::SamplerTable: case FactKind::SamplerTableHi: return "a sampler table's address";
				case FactKind::RootBuffer: case FactKind::RootBufferHi: return "a root buffer's address";
				case FactKind::Heap: return "the resource heap's address";
				case FactKind::Desc: return "a word of a description";
				case FactKind::SamplerDesc: return "a word of a sampler";
				default: return "different on different paths";
				}
			};
			std::string detail;
			unsigned last_pc = ~0u;
			for (unsigned i = 0; i < 4; i++)
			{
				const unsigned r = first_reg + i;
				char one[224];
				snprintf(one, sizeof(one), "%ss%u holds %s", i ? "; " : "", r, kind_name(facts[r].kind));
				detail += one;
				const MInst *writer = nullptr;
				for (auto &c : code())
				{
					if (c.pc >= ins.pc)
						break;
					std::array<bool, 128> rs{}, ws{};
					std::array<bool, 256> rv{}, wv{};
					register_use(c, rs, ws, rv, wv);
					if (ws[r])
						writer = &c;
				}
				if (!writer)
				{
					detail += ", written by no instruction before the sample";
					continue;
				}
				if (unsigned(writer->pc) == last_pc)
				{
					detail += ", written by the same instruction";
					continue;
				}
				last_pc = unsigned(writer->pc);
				if (writer->format == WalkFormat::kSmem)
				{
					const unsigned base = writer->smem.sbase * 2;
					snprintf(one, sizeof(one), ", last written by %s at 0x%x through s[%u:%u] at byte %u (s%u holds %s)",
					         writer->name ? writer->name : "a scalar load", unsigned(writer->pc), base, base + 1,
					         unsigned(writer->smem.offset), base, base <= kLastSgpr ? kind_name(facts[base].kind) : "?");
				}
				else
					snprintf(one, sizeof(one), ", last written by %s at 0x%x",
					         writer->name ? writer->name : isa_format_name(writer->format), unsigned(writer->pc));
				detail += one;
			}
			why_detail = detail;
		}
		return answer;
	}
	uint32_t r = range(DXIL::ResourceType::Sampler, DXIL::ResourceKind::Sampler, f0.space, 0, ~0u);
	*h = handle(DXIL::ResourceType::Sampler, r, read_shadow(first_reg));
	return true;
}

// ---------------------------------------------------------------------------------------------------- analysis

static int32_t sext16(uint32_t v) { return int32_t(int16_t(uint16_t(v))); }

static bool is_branch(const MInst &ins)
{
	return ins.format == WalkFormat::kSopp && (ins.opcode == 2 || (ins.opcode >= 4 && ins.opcode <= 9));
}

static bool is_end(const MInst &ins)
{
	return ins.format == WalkFormat::kSopp && (ins.opcode == 1 || ins.opcode == 27 || ins.opcode == 30);
}

// Whether source i of the vector compare k (VOPC numbering) is 64 bits wide: the double and the 64-bit integer
// compares. The class test of a double takes its mask as 32 bits; the 16-bit compares between them are narrow.
static bool vopc_source_is_64(unsigned k, unsigned i)
{
	unsigned b = k & ~0x10u;
	if (b == 0xa8)
		return i == 0;
	return (b >= 0x20 && b <= 0x2f) || (b >= 0xa0 && b <= 0xa7) || (b >= 0xe0 && b <= 0xe7);
}

// Which operands of a two-source scalar operation are 64-bit pairs: bit 0 the first source, bit 1 the second, bit 2
// the destination.
static unsigned sop2_wide_mask(unsigned op)
{
	switch (op)
	{
	case 11: case 15: case 17: case 19: case 21: case 23: case 25: case 27: case 29:
		return 7;  // cselect, and the logic operations, on 64 bits
	case 31: case 33: case 35: case 41: case 42:
		return 5;  // the 64-bit shifts and bit-field extracts: a 64-bit value and a 32-bit amount
	case 37:
		return 4;  // s_bfm_b64: a 64-bit mask from two 32-bit numbers
	default:
		return 0;
	}
}

// Whether the source of a one-source scalar operation is a 64-bit pair.
static bool sop1_source_wide(unsigned op)
{
	if (op == 28 || op == 30)
		return false;  // s_bitset0_b64 / s_bitset1_b64 take a 32-bit bit number
	return (op % 2 == 0 && op >= 4 && op <= 30) || (op >= 36 && op <= 47 && op != 44 && op != 46) ||
	       (op >= 55 && op <= 58) || op == 45 || op == 47 || op == 49;
}

// How many registers a group-memory instruction takes from data0 and data1 and writes from vdst. An instruction the
// door does not read counts as using none; it is refused, by its name, when it is emitted.
static void ds_data_use(unsigned op, unsigned *d0, unsigned *d1, unsigned *out)
{
	*d0 = *d1 = *out = 0;
	switch (op)
	{
	case 0x36: case 0x39: case 0x3a: case 0x3b: case 0x3c: *out = 1; return;  // reads
	case 0x76: case 0x37: case 0x38: *out = 2; return;
	case 0xfe: *out = 3; return;
	case 0xff: case 0x77: case 0x78: *out = 4; return;
	case 0x0d: case 0x1e: case 0x1f: *d0 = 1; return;  // writes
	case 0x4d: *d0 = 2; return;
	case 0xde: *d0 = 3; return;
	case 0xdf: *d0 = 4; return;
	case 0x0e: case 0x0f: *d0 = 1; *d1 = 1; return;
	case 0x4e: case 0x4f: *d0 = 2; *d1 = 2; return;
	case 0x35: case 0xb2: case 0xb3: *d0 = 1; *out = 1; return;  // lane exchanges
	default: break;
	}
	if (op <= 0x13 || op == 0x15)
	{
		// atomics without a result; mskor and the compare-stores take two values
		*d0 = op == 0x14 ? 0 : 1;
		*d1 = (op == 0x0c || op == 0x10 || op == 0x11) ? 1 : 0;
		return;
	}
	if (op >= 0x20 && op <= 0x34)
	{
		// atomics with a result
		*d0 = 1;
		*d1 = (op == 0x2c || op == 0x2e || op == 0x2f || op == 0x30 || op == 0x31) ? 1 : 0;
		*out = (op == 0x2e || op == 0x2f) ? 2 : 1;
	}
}

// How many registers of vdata a buffer instruction uses: -1 it writes them (a load), 1 it reads them (a store), 0 it
// reads them and may give back the value before (an atomic).
static int buffer_data_use(bool mtbuf, unsigned op, unsigned *n)
{
	*n = 0;
	if (mtbuf)
	{
		*n = (op & 3) + 1;
		return (op & 4) ? 1 : -1;
	}
	if (op <= 7 || (op >= 0x80 && op <= 0x87))
	{
		*n = (op & 3) + 1;
		return (op & 4) ? 1 : -1;
	}
	switch (op)
	{
	case 0x08: case 0x09: case 0x0a: case 0x0b: case 0x0c: *n = 1; return -1;
	case 0x0d: *n = 2; return -1;
	case 0x0e: *n = 4; return -1;
	case 0x0f: *n = 3; return -1;
	case 0x18: case 0x19: case 0x1a: case 0x1b: case 0x1c: *n = 1; return 1;
	case 0x1d: *n = 2; return 1;
	case 0x1e: *n = 4; return 1;
	case 0x1f: *n = 3; return 1;
	case 0x27: *n = 1; return 1;
	default: break;
	}
	if (op >= 0x20 && op <= 0x26)
	{
		*n = 1;
		return -1;
	}
	if (op >= 0x30 && op <= 0x40)
	{
		*n = (op == 0x31 || op == 0x3e) ? 2 : 1;
		return 0;
	}
	if (op >= 0x50 && op <= 0x60)
	{
		*n = (op == 0x51 || op == 0x5e) ? 4 : 2;
		return 0;
	}
	return -1;
}

// The image kinds by the instruction's dim field: 1D, 2D, 3D, cube, 1D array, 2D array, 2D multisampled, 2D
// multisampled array. How many address registers the place takes (coordinates, then the layer, then the sample),
// and how many each derivative takes.
static const unsigned kImageCoords[8] = { 1, 2, 3, 3, 2, 3, 3, 4 };
static const unsigned kImageGradients[8] = { 1, 2, 3, 3, 1, 2, 2, 2 };

static bool mimg_takes_sampler(unsigned op)
{
	return (op >= 0x20 && op <= 0x6f) || (op >= 0xa0 && op <= 0xef && op != 0xe6 && op != 0xe7);
}

// The address values of an image instruction in the hardware's order, [offset][bias][z-compare][derivatives][place]
// [level, clamp or sample], and the address register and half each one lies in. With 16-bit addresses (a16) every
// value except the offset and the z-compare is 16 bits wide, and two share a register: each derivative's values are
// packed together, the place is packed together with what follows it, and each group is padded to whole registers
// (AMD's RDNA2 instruction set, image instructions, "A16"; LLVM's AMDGPU backend, packImage16bitOpsToDwords). The
// bias takes a register of its own either way.
struct ImageAddress
{
	unsigned word;  // which address register: 0 the first (vaddr), then in order
	int half;       // with a16: 0 the low half, 1 the high half; -1 the whole register
};

static bool mimg_address_layout(const MInst &ins, std::vector<ImageAddress> &out)
{
	const unsigned op = ins.opcode, dim = ins.mimg.dim & 7;
	const bool a16 = ins.mimg.a16;
	unsigned word = 0;
	out.clear();
	auto whole = [&](unsigned n) {
		for (unsigned i = 0; i < n; i++)
			out.push_back({ word++, -1 });
	};
	auto group = [&](unsigned n) {
		if (!a16)
			return whole(n);
		for (unsigned i = 0; i < n; i++)
			out.push_back({ word + i / 2, int(i % 2) });
		word += (n + 1) / 2;
	};
	const unsigned place = kImageCoords[dim];
	if (op <= 0x1f)
	{
		if (op == 0x0e)
		{
			group(1);  // the level whose size is asked
			return true;
		}
		const bool level = op == 0x01 || op == 0x04 || op == 0x05 || op == 0x09 || op == 0x0b;
		group(place + (level ? 1u : 0u));
		return true;
	}
	if (op >= 0x20 && op <= 0x5f)
	{
		const unsigned form = op & 7;
		if (op & 0x10)
			whole(1);  // the offset
		if (form == 5 || form == 6)
			group(1);  // the bias
		if (op & 8)
			whole(1);  // the z-compare
		if (op <= 0x3f && (form == 2 || form == 3))
		{
			group(kImageGradients[dim]);
			group(kImageGradients[dim]);
		}
		const bool after = form == 1 || form == 3 || form == 4 || form == 6;
		group(place + (after ? 1u : 0u));
		return true;
	}
	if (op == 0x60 || op == 0x80)
	{
		group(place);
		return true;
	}
	if (op >= 0x68 && op <= 0x6f)
	{
		if ((op >> 2) & 1)
			whole(1);  // the offset
		if ((op >> 1) & 1)
			whole(1);  // the z-compare
		group(kImageGradients[dim]);
		group(kImageGradients[dim]);
		group(place + (op & 1));  // the clamp
		return true;
	}
	return false;
}

// How many address registers an image instruction reads. 0 for an instruction the door does not read (refused at
// emission).
static unsigned mimg_address_count(const MInst &ins)
{
	std::vector<ImageAddress> layout;
	if (!mimg_address_layout(ins, layout) || layout.empty())
		return 0;
	return layout.back().word + 1;
}

bool Door::build_blocks()
{
	auto &c = code();
	if (c.empty())
		return refuse("the program has no instructions");
	std::map<uint32_t, size_t> at;
	for (size_t i = 0; i < c.size(); i++)
		at[c[i].pc] = i;
	std::vector<bool> leader(c.size(), false);
	leader[0] = true;
	std::vector<int> target(c.size(), -1);
	for (size_t i = 0; i < c.size(); i++)
	{
		auto &ins = c[i];
		if (vertex_fetch_call(ins))
			continue;  // the call to the input stage: it comes back to the next instruction
		if (ins.format == WalkFormat::kSop1 && (ins.opcode == 32 || ins.opcode == 33 || ins.opcode == 34))
			return refuse_at(ins, "a jump to an address held in registers");
		if (ins.format == WalkFormat::kSopk && ins.opcode == 22)
			return refuse_at(ins, "a call");
		if (ins.format == WalkFormat::kSopp && ins.opcode >= 23 && ins.opcode <= 26)
			return refuse_at(ins, "a debugger branch");
		if (is_branch(ins))
		{
			int64_t dest = int64_t(ins.pc) + 4 + int64_t(sext16(ins.immediate)) * 4;
			auto it = at.find(uint32_t(dest));
			if (dest < 0 || it == at.end())
				return refuse_at(ins, "a branch to a place that is no instruction of the program");
			target[i] = int(it->second);
			leader[it->second] = true;
			if (i + 1 < c.size())
				leader[i + 1] = true;
		}
		else if (is_end(ins) && i + 1 < c.size())
			leader[i + 1] = true;
	}
	block_of.assign(c.size(), -1);
	for (size_t i = 0; i < c.size(); i++)
	{
		if (leader[i])
		{
			Block b;
			b.first = i;
			blocks.push_back(b);
		}
		blocks.back().last = i;
		block_of[i] = int(blocks.size() - 1);
	}
	for (size_t bi = 0; bi < blocks.size(); bi++)
	{
		auto &b = blocks[bi];
		auto &ins = c[b.last];
		bool fall = true;
		if (is_branch(ins))
		{
			b.succ.push_back(block_of[target[b.last]]);
			fall = ins.opcode != 2;
		}
		else if (is_end(ins))
			fall = false;
		if (fall)
		{
			if (bi + 1 >= blocks.size())
				return refuse("the program runs past its last instruction");
			b.succ.push_back(int(bi + 1));
		}
	}
	for (size_t bi = 0; bi < blocks.size(); bi++)
		for (int s : blocks[bi].succ)
			blocks[s].pred.push_back(int(bi));
	return true;
}

// Which registers an instruction reads and writes. Only the scalar side has to be exact (it decides which values
// the program expects at its start); for the vector side v0..v2 matter.
void Door::register_use(const MInst &ins, std::array<bool, 128> &rsr, std::array<bool, 128> &wsr,
                        std::array<bool, 256> &rvr, std::array<bool, 256> &wvr) const
{
	auto r_s = [&](unsigned code, unsigned n) {
		for (unsigned i = 0; i < n; i++)
			if (code + i < 128)
				rsr[code + i] = true;
	};
	auto w_s = [&](unsigned code, unsigned n) {
		for (unsigned i = 0; i < n; i++)
			if (code + i < 128)
				wsr[code + i] = true;
	};
	auto r_v = [&](unsigned idx, unsigned n) {
		for (unsigned i = 0; i < n; i++)
			if (idx + i < 256)
				rvr[idx + i] = true;
	};
	auto w_v = [&](unsigned idx, unsigned n) {
		for (unsigned i = 0; i < n; i++)
			if (idx + i < 256)
				wvr[idx + i] = true;
	};
	auto r_op = [&](const Operand &o, unsigned n) {
		if (o.kind == OperandKind::kSgpr || o.kind == OperandKind::kSpecialRegister)
			r_s(o.index, n);
		else if (o.kind == OperandKind::kVgpr)
			r_v(o.index, n);
	};
	const unsigned mask_regs = wave == 32 ? 1 : 2;
	switch (ins.format)
	{
	case WalkFormat::kSop2:
	{
		static const std::array<uint8_t, 55> wide = [] {
			std::array<uint8_t, 55> w{};
			for (int o : { 11, 15, 17, 19, 21, 23, 25, 27, 29 })
				w[o] = 3;  // dst, src0, src1 64-bit
			for (int o : { 31, 33, 35, 41, 42 })
				w[o] = 1 | 4;  // dst and src0 64-bit
			w[37] = 4;  // dst 64-bit
			return w;
		}();
		uint8_t m = ins.opcode < wide.size() ? wide[ins.opcode] : 0;
		bool d64 = (m & 4) || (m == 3);
		r_op(ins.src[0], (m & 1) ? 2 : 1);
		r_op(ins.src[1], (m & 2) ? 2 : 1);
		w_s(ins.dst.index, d64 ? 2 : 1);
		break;
	}
	case WalkFormat::kSop1:
	{
		unsigned op = ins.opcode;
		bool s64 = (op % 2 == 0 && op >= 4 && op <= 30) || (op >= 36 && op <= 47 && op != 44 && op != 46) ||
		           (op >= 55 && op <= 58) || op == 45 || op == 47 || op == 49;
		bool d64 = s64 && !(op == 14 || op == 16 || op == 18 || op == 20 || op == 22 || op == 24);
		if (op == 59)
			d64 = true;
		if (op == 31)
		{
			w_s(ins.dst.index, 2);  // s_getpc_b64 reads nothing
			break;
		}
		if (vertex_fetch_call(ins))
		{
			// Reads the pair it calls through, writes the pair for the way back and the input elements' registers.
			r_op(ins.src[0], 2);
			w_s(ins.dst.index, 2);
			for (auto &e : in.inputs.elements)
				if (e.system_value == 0 && e.shader_register <= 62)
					w_v(4 + 4 * e.shader_register, 4);
			break;
		}
		if (op == 28 || op == 30)
		{
			r_s(ins.dst.index, 2);
			r_op(ins.src[0], 1);
			w_s(ins.dst.index, 2);
			break;
		}
		if (op == 27 || op == 29)
		{
			r_s(ins.dst.index, 1);
			r_op(ins.src[0], 1);
			w_s(ins.dst.index, 1);
			break;
		}
		r_op(ins.src[0], s64 ? 2 : 1);
		if ((op >= 36 && op <= 43) || (op >= 55 && op <= 58))
		{
			r_s(kExecLo, 2);
			w_s(kExecLo, 2);
		}
		if (op >= 60 && op <= 71)
		{
			r_s(kExecLo, 1);
			w_s(kExecLo, 1);
		}
		w_s(ins.dst.index, d64 ? 2 : 1);
		break;
	}
	case WalkFormat::kVintrp:
		// The weights the two steps take are the chip's own and are not read as numbers here; the first step's
		// half-way value in the destination is read by the second.
		if (ins.opcode == 1)
			r_v(ins.vintrp.vdst, 1);
		w_v(ins.vintrp.vdst, 1);
		break;
	case WalkFormat::kSopc:
	{
		unsigned op = ins.opcode;
		r_op(ins.src[0], (op == 14 || op == 15 || op == 18 || op == 19) ? 2 : 1);
		r_op(ins.src[1], (op == 18 || op == 19) ? 2 : 1);
		break;
	}
	case WalkFormat::kSopk:
		if ((ins.opcode >= 3 && ins.opcode <= 16))
			r_s(ins.dst.index, 1);
		if (ins.opcode == 0 || ins.opcode == 2 || ins.opcode == 15 || ins.opcode == 16 || ins.opcode == 18)
			w_s(ins.dst.index, 1);
		break;
	case WalkFormat::kSopp:
		if (ins.opcode == 6 || ins.opcode == 7)
			r_s(kVccLo, mask_regs);
		if (ins.opcode == 8 || ins.opcode == 9)
			r_s(kExecLo, mask_regs);
		break;
	case WalkFormat::kSmem:
	{
		unsigned op = ins.opcode;
		unsigned n = 0;
		bool buffer = op >= 8 && op <= 12;
		if (op <= 4)
			n = 1u << op;
		else if (buffer)
			n = 1u << (op - 8);
		r_s(ins.smem.sbase * 2, buffer ? 4 : 2);
		if (ins.smem.soffset != kNull)
			r_s(ins.smem.soffset, 1);
		w_s(ins.smem.sdst, n);
		break;
	}
	case WalkFormat::kVop1:
	case WalkFormat::kVop2:
	case WalkFormat::kVopc:
	case WalkFormat::kVop3:
	case WalkFormat::kVop3p:
	{
		for (unsigned i = 0; i < ins.source_count; i++)
		{
			const Operand &o = ins.src[i];
			// 64-bit sources: the double, 64-bit integer and 64-bit shift instructions.
			unsigned n = 1;
			unsigned op3 = ins.format == WalkFormat::kVop1 ? 0x180 + ins.opcode :
			               ins.format == WalkFormat::kVop2 ? 0x100 + ins.opcode :
			                                                 ins.opcode;
			if (ins.format == WalkFormat::kVopc || (ins.format == WalkFormat::kVop3 && op3 < 0x100))
			{
				unsigned k = op3 & 0xff;
				if (vopc_source_is_64(k, i))
					n = 2;
			}
			if (ins.format == WalkFormat::kVop3 && (op3 == 0x2ff || op3 == 0x300 || op3 == 0x301) && i == 1)
				n = 2;
			if (ins.format == WalkFormat::kVop3 && (op3 == 0x176 || op3 == 0x177) && i == 2)
				n = 2;
			if (ins.format == WalkFormat::kVop3 && (op3 == 0x101 || (op3 >= 0x128 && op3 <= 0x12a)) && i == 2)
				n = mask_regs;
			r_op(o, n);
		}
		if (ins.format == WalkFormat::kVop2 && (ins.opcode == 1 || (ins.opcode >= 0x28 && ins.opcode <= 0x2a)))
			r_s(kVccLo, mask_regs);
		if (ins.format == WalkFormat::kVop2 && ins.opcode >= 0x28 && ins.opcode <= 0x2a)
			w_s(kVccLo, mask_regs);
		if (ins.format == WalkFormat::kVopc)
		{
			if ((ins.opcode & 0x10) != 0)
				w_s(kExecLo, mask_regs);
			else
				w_s(kVccLo, mask_regs);
		}
		if (ins.format == WalkFormat::kVop3 && ins.opcode < 0x100)
		{
			if ((ins.opcode & 0x10) != 0)
				w_s(kExecLo, mask_regs);
			else
				w_s(ins.dst.index, mask_regs);
		}
		else if (ins.has_destination)
		{
			if (ins.dst.kind == OperandKind::kSgpr || ins.dst.kind == OperandKind::kSpecialRegister)
				w_s(ins.dst.index, 1);
			else
				w_v(ins.dst.index, 1);
		}
		if (ins.format == WalkFormat::kVop3 && ins.vop3.has_scalar_result)
			w_s(ins.vop3.scalar_result, mask_regs);
		// Instructions whose first or second source field is followed by a DPP or SDWA word read src0 from it.
		if ((ins.format == WalkFormat::kVop1 || ins.format == WalkFormat::kVop2 || ins.format == WalkFormat::kVopc) &&
		    ins.src[0].kind == OperandKind::kInline && ins.has_constant_word)
		{
			unsigned code0 = ins.src[0].index;
			if (code0 == kDpp16 || code0 == kDpp8 || code0 == kDpp8Fi)
				r_v(ins.constant_word & 0xff, 1);
			else if (code0 == kSdwa)
			{
				if ((ins.constant_word >> 23) & 1)
					r_s(ins.constant_word & 0xff, 1);
				else
					r_v(ins.constant_word & 0xff, 1);
			}
		}
		break;
	}
	case WalkFormat::kDs:
	{
		unsigned d0 = 0, d1 = 0, out = 0;
		ds_data_use(ins.opcode, &d0, &d1, &out);
		if (ins.opcode != 0x35)
			r_v(ins.ds.addr, 1);  // the swizzle has no address
		r_v(ins.ds.data0, d0);
		r_v(ins.ds.data1, d1);
		w_v(ins.ds.vdst, out);
		break;
	}
	case WalkFormat::kMubuf:
	case WalkFormat::kMtbuf:
	{
		const bool mt = ins.format == WalkFormat::kMtbuf;
		const unsigned srsrc = mt ? ins.mtbuf.srsrc : ins.mubuf.srsrc;
		const unsigned soffset = mt ? ins.mtbuf.soffset : ins.mubuf.soffset;
		const bool offen = mt ? ins.mtbuf.offen : ins.mubuf.offen;
		const bool idxen = mt ? ins.mtbuf.idxen : ins.mubuf.idxen;
		const bool glc = mt ? ins.mtbuf.glc : ins.mubuf.glc;
		const unsigned vaddr = mt ? ins.mtbuf.vaddr : ins.mubuf.vaddr;
		const unsigned vdata = mt ? ins.mtbuf.vdata : ins.mubuf.vdata;
		if (!mt && (ins.opcode == 0x71 || ins.opcode == 0x72))
			break;  // cache invalidations
		r_s(srsrc * 4, 4);
		if (soffset != kNull && soffset < 128)
			r_s(soffset, 1);
		r_v(vaddr, (offen ? 1u : 0u) + (idxen ? 1u : 0u));
		unsigned n = 0;
		int dir = buffer_data_use(mt, ins.opcode, &n);
		if (dir < 0)
			w_v(vdata, n);
		else if (dir > 0)
			r_v(vdata, n);
		else
		{
			r_v(vdata, n);  // an atomic: its data, and the value before when glc asks for it
			if (glc)
				w_v(vdata, 1);
		}
		break;
	}
	case WalkFormat::kMimg:
	{
		const unsigned op = ins.opcode;
		r_s(ins.mimg.srsrc * 4, ins.mimg.r128 ? 4 : 8);
		if (mimg_takes_sampler(op))
			r_s(ins.mimg.ssamp * 4, 4);
		const unsigned na = mimg_address_count(ins);
		for (unsigned k = 0; k < na; k++)
		{
			if (ins.mimg.nsa == 0 || k == 0)
				r_v(ins.mimg.vaddr + k, 1);
			else if ((k - 1) / 4 < ins.address_word_count)
				r_v((ins.address_words[(k - 1) / 4] >> (8 * ((k - 1) % 4))) & 0xff, 1);
		}
		unsigned components = 0;
		for (unsigned c = 0; c < 4; c++)
			components += (ins.mimg.dmask >> c) & 1;
		if (op >= 0x40 && op <= 0x5f)
			components = 4;  // a gather returns four values whatever the mask
		if (ins.mimg.d16 && op != 0x0e && !(op >= 0x0f && op <= 0x1f))
			components = (components + 1) / 2;  // 16-bit data: two values to a register
		if (op >= 0x08 && op <= 0x0b)
			r_v(ins.mimg.vdata, components);
		else if (op >= 0x0f && op <= 0x1f)
		{
			r_v(ins.mimg.vdata, op == 0x10 || op == 0x1d ? 2 : 1);
			if (ins.mimg.glc)
				w_v(ins.mimg.vdata, 1);
		}
		else
			w_v(ins.mimg.vdata, components);
		break;
	}
	case WalkFormat::kFlat:
		r_v(ins.flat.vaddr, 2);
		if (ins.flat.saddr != kNull && ins.flat.saddr < 128 && ins.flat.saddr != 0x7f)
			r_s(ins.flat.saddr, 2);
		r_v(ins.flat.vdata, 4);
		w_v(ins.flat.vdst, 4);
		break;
	default:
		break;
	}
}

// The program's own evidence of the wave size it was made for: the forms of its lane-mask instructions. The
// save-exec instructions and the writes of EXEC exist in a 32-lane and a 64-lane form; a 64-bit scalar operation
// that reads EXEC or VCC as a pair, and any write of exec_hi, belong to 64 lanes. A use of vcc_hi is no sign: a
// program made for 32 lanes may keep anything in it (FINDINGS 2026-12-01 "the door's first start").
void Door::wave_evidence(unsigned *w32, unsigned *w64, bool *lane_level, std::string *which) const
{
	*w32 = 0;
	*w64 = 0;
	*lane_level = false;
	auto is_reg = [](const Operand &o, unsigned code) {
		return (o.kind == OperandKind::kSpecialRegister || o.kind == OperandKind::kSgpr) && o.index == code;
	};
	unsigned noted = 0;
	const MInst *current = nullptr;
	// Each count also names its instruction (for the readings), up to sixteen.
	auto count = [&](unsigned *counter, unsigned lanes) {
		(*counter)++;
		if (!which || !current || noted >= 16)
			return;
		char one[96];
		snprintf(one, sizeof(one), "%s%s at 0x%x (%u)", which->empty() ? "" : ", ",
		         current->name ? current->name : isa_format_name(current->format), unsigned(current->pc), lanes);
		*which += one;
		noted++;
	};
	for (auto &ins : code())
	{
		current = &ins;
		const unsigned op = ins.opcode;
		const bool scalar = ins.format == WalkFormat::kSop1 || ins.format == WalkFormat::kSop2 ||
		                    ins.format == WalkFormat::kSopk;
		const bool dst_exec = scalar && ins.has_destination && is_reg(ins.dst, kExecLo);
		if (ins.format == WalkFormat::kSop1)
		{
			if ((op >= 36 && op <= 43) || (op >= 55 && op <= 58))
				count(w64, 64);
			if (op >= 60 && op <= 71)
				count(w32, 32);
			if (dst_exec && (op == 4 || op == 6 || op == 8))
				count(w64, 64);
			if (dst_exec && (op == 3 || op == 5 || op == 7))
				count(w32, 32);
		}
		if (ins.format == WalkFormat::kSop2 && dst_exec)
		{
			if (op == 11 || (op % 2 == 1 && op >= 15 && op <= 29))
				count(w64, 64);
			else if (op == 10 || (op % 2 == 0 && op >= 14 && op <= 28))
				count(w32, 32);
		}
		if (scalar && ins.has_destination && is_reg(ins.dst, kExecHi))
			count(w64, 64);
		if (ins.format == WalkFormat::kSop1 || ins.format == WalkFormat::kSop2 || ins.format == WalkFormat::kSopc)
		{
			for (unsigned i = 0; i < ins.source_count && i < 2; i++)
			{
				const Operand &o = ins.src[i];
				if (!is_reg(o, kExecLo) && !is_reg(o, kVccLo))
					continue;
				bool wide = false;
				if (ins.format == WalkFormat::kSop1)
					wide = sop1_source_wide(op);
				else if (ins.format == WalkFormat::kSop2)
					wide = (sop2_wide_mask(op) >> i) & 1;
				else
					wide = i == 0 ? (op == 14 || op == 15 || op == 18 || op == 19) : (op == 18 || op == 19);
				if (wide)
					count(w64, 64);
			}
		}
		if (ins.format == WalkFormat::kVop3 && (op == 0x360 || op == 0x361 || op == 0x365 || op == 0x366 ||
		                                        op == 0x377 || op == 0x378))
			*lane_level = true;
		if (ins.format == WalkFormat::kDs && (op == 0x35 || op == 0xb2 || op == 0xb3))
			*lane_level = true;
		if (ins.has_constant_word && ins.src[0].kind == OperandKind::kInline &&
		    (ins.src[0].index == kDpp16 || ins.src[0].index == kDpp8 || ins.src[0].index == kDpp8Fi))
			*lane_level = true;
		if (ins.format == WalkFormat::kVopc || (ins.format == WalkFormat::kVop3 && op < 0x100))
			*lane_level = true;
		if (ins.format == WalkFormat::kVop1 && op == 2)
			*lane_level = true;
		if (ins.format == WalkFormat::kSop1 && op >= 36 && op <= 71)
			*lane_level = true;
	}
}

// The kind of lane work the code shows: 0 none, 1 only 32-lane forms, 2 only 64-lane forms, 3 both, 4 lane work
// without either form (the readings keep up to sixteen shaders of each kind).
int Door::lane_category() const
{
	unsigned w32 = 0, w64 = 0;
	bool lane_level = false;
	wave_evidence(&w32, &w64, &lane_level);
	if (w32 && w64)
		return 3;
	if (w32)
		return 1;
	if (w64)
		return 2;
	return lane_level ? 4 : 0;
}

// The lane form of the vendor (ExCorvus, 2026-12-01: "it works in 2 lane forms because the nvidia implementation is
// already in the game. woven in by the devs"; "if the laneforms aren't adaptabley we have to introduce a switch between
// amd and nvidia, on the console that happens by default"). AMD's is 64 lanes, NVIDIA's 32. The default is AMD; the file
// %LOCALAPPDATA%\whiwhi\lanes-nvidia switches to NVIDIA. Looked at once.
static unsigned vendor_lanes()
{
	static const unsigned lanes = [] {
		const char *base = getenv("LOCALAPPDATA");
		bool nvidia = false;
		if (base)
		{
			const std::string file = std::string(base) + "\\whiwhi\\lanes-nvidia";
			if (FILE *f = fopen(file.c_str(), "rb"))
			{
				nvidia = true;
				fclose(f);
			}
		}
		LOGE("xbox door: the vendor's lane form: %s (%u lanes)%s\n", nvidia ? "NVIDIA" : "AMD", nvidia ? 32u : 64u,
		     nvidia ? " - the file lanes-nvidia is there" : " - the default; the file lanes-nvidia switches to NVIDIA");
		return nvidia ? 32u : 64u;
	}();
	return lanes;
}

bool Door::decide_wave()
{
	unsigned w32 = 0, w64 = 0;
	bool lane_level = false;
	wave_evidence(&w32, &w64, &lane_level);
	char counts[64];
	snprintf(counts, sizeof(counts), "32-lane forms %u, 64-lane forms %u", w32, w64);
	const bool declared = in.wave_lanes_min == in.wave_lanes_max && (in.wave_lanes_min == 32 || in.wave_lanes_min == 64);
	if (w32 && w64)
		// Both vendors' forms are woven in: the one the shader declares, else the vendor's (the switch).
		wave = declared ? in.wave_lanes_min : vendor_lanes();
	else if (w64)
		wave = 64;
	else if (w32)
		wave = 32;
	else if (declared)
		wave = in.wave_lanes_min;
	else if (lane_level)
		wave = vendor_lanes();
	else
		wave = 0;
	if (wave && in.wave_lanes_min && in.wave_lanes_max && (wave < in.wave_lanes_min || wave > in.wave_lanes_max))
		return refuse("the program's lane masks and its declared wave size disagree", counts);
	return true;
}

bool Door::find_inputs()
{
	// A forward pass: the scalar registers written on every path to each block. A register read before that is
	// a value the program expects at its start.
	for (auto &b : blocks)
	{
		b.written_known = false;
		b.written_in.fill(false);
	}
	blocks[0].written_known = true;
	bool changed = true;
	std::vector<std::array<bool, 128>> out(blocks.size());
	for (auto &o : out)
		o.fill(true);
	while (changed)
	{
		changed = false;
		for (size_t bi = 0; bi < blocks.size(); bi++)
		{
			auto &b = blocks[bi];
			std::array<bool, 128> w{};
			if (bi == 0)
				w.fill(false);
			else
			{
				bool any = false;
				w.fill(true);
				for (int p : b.pred)
				{
					any = true;
					for (int r = 0; r < 128; r++)
						w[r] = w[r] && out[p][r];
				}
				if (!any)
					w.fill(false);
			}
			b.written_in = w;
			for (size_t i = b.first; i <= b.last; i++)
			{
				std::array<bool, 128> rs{}, ws{};
				std::array<bool, 256> rv{}, wvv{};
				register_use(code()[i], rs, ws, rv, wvv);
				for (int r = 0; r < 128; r++)
					if (ws[r])
						w[r] = true;
			}
			if (w != out[bi])
			{
				out[bi] = w;
				changed = true;
			}
		}
	}
	// The scalar registers written on SOME path to each block's end. ExCorvus, 2026-12-01: "it needs to 'filter' it
	// by 'layers'". Each way through the code is such a layer: a register read where no layer has written it holds
	// what the program was given at its start (strong_s); one written in some layers and not in others is no value
	// the program expects at its start - its compiler leaves no read of a value it never set on a way that runs (for
	// example two divergent regions under the same lanes, the second skipped exactly when the first was), so on the
	// other ways it is never really used, and it starts at zero there, as every register does.
	for (auto &b : blocks)
		b.may_out.fill(false);
	std::vector<std::array<bool, 128>> may_in(blocks.size());
	changed = true;
	while (changed)
	{
		changed = false;
		for (size_t bi = 0; bi < blocks.size(); bi++)
		{
			auto &b = blocks[bi];
			std::array<bool, 128> w{};
			for (int p : b.pred)
				for (int r = 0; r < 128; r++)
					w[r] = w[r] || blocks[p].may_out[r];
			may_in[bi] = w;
			for (size_t i = b.first; i <= b.last; i++)
			{
				std::array<bool, 128> rs{}, ws{};
				std::array<bool, 256> rv{}, wvv{};
				register_use(code()[i], rs, ws, rv, wvv);
				for (int r = 0; r < 128; r++)
					if (ws[r])
						w[r] = true;
			}
			if (w != b.may_out)
			{
				b.may_out = w;
				changed = true;
			}
		}
	}
	input_s.fill(false);
	input_v.fill(false);
	strong_s.fill(false);
	strong_v.fill(false);
	start_read_not_m0.fill(false);
	// The vector registers by layers too (ExCorvus, 2026-12-03: "i feel like all of those have the same reason"): the
	// filter above was built for the scalar side only, and a vector register written in some layers and read where
	// the layers meet was still taken as a value the program expects at its start. For v0 to v2 that read as "a
	// thread number its setup words do not give it", the door's largest reason (1,051 of 4,096, port start of
	// 2026-12-02 23:51). The vector registers written on SOME path to each block's end:
	std::vector<std::array<bool, 256>> vmay_out(blocks.size()), vmay_in(blocks.size());
	for (auto &o : vmay_out)
		o.fill(false);
	changed = true;
	while (changed)
	{
		changed = false;
		for (size_t bi = 0; bi < blocks.size(); bi++)
		{
			auto &b = blocks[bi];
			std::array<bool, 256> w{};
			for (int p : b.pred)
				for (int r = 0; r < 256; r++)
					w[r] = w[r] || vmay_out[p][r];
			vmay_in[bi] = w;
			for (size_t i = b.first; i <= b.last; i++)
			{
				std::array<bool, 128> rs{}, ws{};
				std::array<bool, 256> rv{}, wvv{};
				register_use(code()[i], rs, ws, rv, wvv);
				for (int r = 0; r < 256; r++)
					if (wvv[r])
						w[r] = true;
			}
			if (w != vmay_out[bi])
			{
				vmay_out[bi] = w;
				changed = true;
			}
		}
	}
	std::vector<std::array<bool, 256>> vout(blocks.size());
	// The vector side, the same way.
	for (auto &o : vout)
		o.fill(true);
	changed = true;
	std::vector<std::array<bool, 256>> vin(blocks.size());
	while (changed)
	{
		changed = false;
		for (size_t bi = 0; bi < blocks.size(); bi++)
		{
			auto &b = blocks[bi];
			std::array<bool, 256> w{};
			if (bi != 0)
			{
				bool any = false;
				w.fill(true);
				for (int p : b.pred)
				{
					any = true;
					for (int r = 0; r < 256; r++)
						w[r] = w[r] && vout[p][r];
				}
				if (!any)
					w.fill(false);
			}
			vin[bi] = w;
			for (size_t i = b.first; i <= b.last; i++)
			{
				std::array<bool, 128> rs{}, ws{};
				std::array<bool, 256> rv{}, wvv{};
				register_use(code()[i], rs, ws, rv, wvv);
				for (int r = 0; r < 256; r++)
					if (wvv[r])
						w[r] = true;
			}
			if (w != vout[bi])
			{
				vout[bi] = w;
				changed = true;
			}
		}
	}
	// A plain move of a scalar register into M0 (s_mov_b32 m0, sN).
	auto move_into_m0 = [](const auto &ins) {
		return ins.format == WalkFormat::kSop1 && ins.opcode == 3 && ins.dst.index == kM0;
	};
	// A plain copy of a scalar register into another (s_mov_b32 sY, sN) whose value goes only into M0: the value goes
	// into M0 as with the direct move. The program's pixel shaders save the register after their table's last this
	// way before they use its place (s11 copied into s2 at 0x1c and written anew at 0x20; s2 itself is used again
	// later for something else, also in a later block; ExCorvus, 2026-12-03: "Yes, build it", twice). The copy's
	// value lasts until the copy is written anew: on every way from the copy, through the blocks that follow, each
	// read of it before that must move it into M0.
	auto into_m0_through_copy = [&](size_t i, size_t block) {
		const auto &ins = code()[i];
		if (ins.format != WalkFormat::kSop1 || ins.opcode != 3 || ins.dst.kind != OperandKind::kSgpr ||
		    ins.src[0].kind != OperandKind::kSgpr || ins.dst.index > kLastSgpr)
			return false;
		const unsigned copy = ins.dst.index;
		// -1: read other than into M0; 0: written anew (the value ends here); 1: the end of the range is reached.
		auto scan = [&](size_t from, size_t to) {
			for (size_t j = from; j <= to; j++)
			{
				std::array<bool, 128> ors{}, ows{};
				std::array<bool, 256> orv{}, owv{};
				register_use(code()[j], ors, ows, orv, owv);
				if (ors[copy] && !move_into_m0(code()[j]))
					return -1;
				if (ows[copy])
					return 0;
			}
			return 1;
		};
		int reached = scan(i + 1, blocks[block].last);
		if (reached <= 0)
			return reached == 0;
		std::vector<bool> seen(blocks.size(), false);
		std::vector<int> todo(blocks[block].succ.begin(), blocks[block].succ.end());
		while (!todo.empty())
		{
			const int s = todo.back();
			todo.pop_back();
			if (s < 0 || size_t(s) >= blocks.size() || seen[size_t(s)])
				continue;
			seen[size_t(s)] = true;
			reached = scan(blocks[size_t(s)].first, blocks[size_t(s)].last);
			if (reached < 0)
				return false;
			if (reached == 1)
				todo.insert(todo.end(), blocks[size_t(s)].succ.begin(), blocks[size_t(s)].succ.end());
		}
		return true;
	};
	for (size_t bi = 0; bi < blocks.size(); bi++)
	{
		auto &b = blocks[bi];
		std::array<bool, 128> w = b.written_in;
		std::array<bool, 128> may = may_in[bi];
		std::array<bool, 256> wv = vin[bi];
		std::array<bool, 256> mayv = vmay_in[bi];
		for (size_t i = b.first; i <= b.last; i++)
		{
			std::array<bool, 128> rs{}, ws{};
			std::array<bool, 256> rv{}, wvv{};
			register_use(code()[i], rs, ws, rv, wvv);
			const bool into_m0 = move_into_m0(code()[i]) || vertex_fetch_call(code()[i]) ||
			                     into_m0_through_copy(i, bi);
			for (int r = 0; r < 128; r++)
			{
				if (rs[r] && !w[r] && !into_m0)
					start_read_not_m0[r] = true;
				if (rs[r] && !w[r])
					input_s[r] = true;
				if (rs[r] && !may[r])
					strong_s[r] = true;
			}
			for (int r = 0; r < 256; r++)
			{
				if (rv[r] && !wv[r])
					input_v[r] = true;
				if (rv[r] && !mayv[r])
					strong_v[r] = true;
			}
			for (int r = 0; r < 128; r++)
				if (ws[r])
					w[r] = may[r] = true;
			for (int r = 0; r < 256; r++)
				if (wvv[r])
					wv[r] = mayv[r] = true;
		}
	}
	return true;
}

// The registers the program reads before it writes them are what it expects at its start. The module's first table
// names the registers the root parameters arrive in; the shader's setup words name the rest (read_setup_words).
bool Door::named_by_table(unsigned reg) const
{
	for (auto &e : in.tables.layout)
	{
		// A fixed sampler (kind 4) arrives through the table of fixed samplers whose address is in the pair at its
		// register (fixed_sampler_table); until 2026-12-01 taken to arrive in no register.
		const unsigned n = e.kind == 0 ? e.count : (e.kind == 1 || e.kind == 4) ? 2u : 1u;
		if (reg >= e.scalar_register && reg < unsigned(e.scalar_register) + n)
			return true;
	}
	return false;
}

// The chip's setup words, which the program's compiler keeps right after the record and an eight-byte place, before
// the code (FINDINGS 2026-12-01 "the shader's setup words"): COMPUTE_PGM_RSRC2 in AMD's public layout, then the thread
// counts X, Y and Z. Used only when the thread counts equal the ones 'PSV0' declares, the number of user registers
// equals the record's own (+0x14, upper half), and the group memory they reserve agrees with the record's (+0x4C).
// RSRC2: bit 0 the scratch offset, bits 1-5 the user registers, bits 7-9 the group number's x, y and z, bit 10 the
// group's wave count and place, bits 11-12 how many thread numbers beyond x, bits 15-23 the group memory in 512-byte
// steps. The hardware fills its registers in that order after the user registers: x, y, z, wave count, scratch.
bool Door::read_setup_words()
{
	const auto &m = in.module;
	auto word = [&](size_t at) -> uint32_t {
		if (at + 4 > m.size())
			return 0;
		return uint32_t(m[at]) | (uint32_t(m[at + 1]) << 8) | (uint32_t(m[at + 2]) << 16) | (uint32_t(m[at + 3]) << 24);
	};
	const size_t record = in.program.record_offset;
	const size_t at = record + 0x78;
	if (at + 16 > in.program.code_offset || at + 16 > m.size())
		return refuse("the shader's setup words are not where its compiler keeps them");
	const uint32_t r2 = word(at), tx = word(at + 4), ty = word(at + 8), tz = word(at + 12);
	const uint32_t record_user = word(record + 0x14) >> 16;
	const uint32_t record_lds = word(record + 0x4C);
	const uint32_t user = (r2 >> 1) & 0x1f;
	const uint32_t lds = ((r2 >> 15) & 0x1ff) * 512;
	char detail[192];
	snprintf(detail, sizeof(detail),
	         "setup words %08x, threads %u x %u x %u; the record: %u user registers, %u bytes of group memory", r2, tx,
	         ty, tz, record_user, record_lds);
	if (tx != threads[0] || ty != threads[1] || tz != threads[2] || user != record_user ||
	    (lds == 0) != (record_lds == 0) || lds < record_lds)
		return refuse("the shader's setup words do not hold up against the shader itself", detail);
	rsrc2 = r2;
	user_sgprs = user;
	unsigned next = user;
	for (int i = 0; i < 3; i++)
		tgid_reg[i] = (r2 >> (7 + i)) & 1 ? int(next++) : -1;
	tg_size_reg = (r2 >> 10) & 1 ? int(next++) : -1;
	scratch_reg = (r2 & 1) ? int(next++) : -1;
	thread_id_vgprs = 1 + ((r2 >> 11) & 3);
	lds_bytes = lds;
	return true;
}

bool Door::check_inputs()
{
	for (auto &e : in.tables.layout)
	{
		if (e.kind == 4)
			continue;
		const unsigned n = e.kind == 0 ? e.count : e.kind == 1 ? 2u : 1u;
		if (unsigned(e.scalar_register) + n > user_sgprs)
			return refuse("the module's table names a register past the shader's user registers",
			              "s" + std::to_string(e.scalar_register));
	}
	if (drawing && in.stage == 0)
	{
		// The register after the last one the module's first table names, and not below 8 (the weave's translator,
		// measured on the program's pixel shaders 2026-11-28; taken to be so here).
		unsigned end = 8;
		for (auto &e : in.tables.layout)
			if (e.kind != 4)
				end = std::max(end, unsigned(e.scalar_register) + (e.kind == 0 ? e.count : e.kind == 1 ? 2u : 1u));
		interpolation_reg = end <= kLastSgpr ? int(end) : -1;
	}
	std::string unnamed_user, other;
	for (unsigned r = 0; r <= kLastSgpr; r++)
	{
		if (!input_s[r] || named_by_table(r))
			continue;
		if (int(r) == tgid_reg[0] || int(r) == tgid_reg[1] || int(r) == tgid_reg[2])
			continue;
		if (int(r) == tg_size_reg)
		{
			reads_tg_size = true;
			continue;
		}
		if (int(r) == scratch_reg)
			return refuse("the program reads its scratch offset (it keeps registers in memory)");
		if (drawing && in.stage == 0 && int(r) == interpolation_reg && !start_read_not_m0[r])
			continue;  // only moved into M0: the chip's interpolation reads it there, the PC interpolates itself
		if (drawing && in.stage == 1 && !start_read_not_m0[r])
			continue;  // only the address of the input stage's code, which the call goes through
		if (drawing && r >= user_sgprs && strong_s[r])
		{
			other += other.empty() ? "s" : " s";
			other += std::to_string(r);
			continue;
		}
		// Written on some ways to the read and not on others: not a value the program expects at its start
		// (find_inputs, the layers); it starts at zero.
		if (!strong_s[r])
			continue;
		std::string &list = r < user_sgprs ? unnamed_user : other;
		list += list.empty() ? "s" : " s";
		list += std::to_string(r);
	}
	if (!unnamed_user.empty())
	{
		// What the program does with them (said with the reason): the first instruction that reads each, and the
		// scalar loads through a pair of them as an address, with the place in bytes each reads and how many words.
		std::string uses;
		for (unsigned r = 0; r < user_sgprs && r <= kLastSgpr; r++)
		{
			if (!input_s[r] || named_by_table(r) || !strong_s[r])
				continue;
			for (auto &ins : code())
			{
				std::array<bool, 128> rs{}, ws{};
				std::array<bool, 256> rv{}, wv{};
				register_use(ins, rs, ws, rv, wv);
				if (!rs[r])
					continue;
				char one[96];
				snprintf(one, sizeof(one), "; s%u first read by %s at 0x%x", r,
				         ins.name ? ins.name : isa_format_name(ins.format), unsigned(ins.pc));
				uses += one;
				break;
			}
		}
		std::set<std::pair<unsigned, uint32_t>> loads;
		for (auto &ins : code())
			if (ins.format == WalkFormat::kSmem && ins.smem.sbase * 2 < user_sgprs && !named_by_table(ins.smem.sbase * 2) &&
			    loads.size() < 12)
				loads.insert({ ins.smem.sbase * 2, ins.smem.offset });
		for (auto &l : loads)
		{
			unsigned words = 0;
			const char *name = "";
			for (auto &ins : code())
				if (ins.format == WalkFormat::kSmem && ins.smem.sbase * 2 == l.first && ins.smem.offset == l.second)
				{
					name = ins.name ? ins.name : "a scalar load";
					words = ins.opcode <= 4 ? (1u << ins.opcode) : 0;
					break;
				}
			char one[112];
			snprintf(one, sizeof(one), "; %s through s[%u:%u] at byte %u (%u words)", name, l.first, l.first + 1,
			         unsigned(l.second), words);
			uses += one;
		}
		return refuse("the program reads a user register its table does not name", unnamed_user + uses);
	}
	if (!other.empty())
	{
		// Said with the reason, as a state: the first instruction that reads each of them (up to eight), and for a
		// pixel shader which register the door takes as the one after the table's last.
		std::string uses;
		unsigned said = 0;
		for (unsigned r = 0; r <= kLastSgpr && said < 8; r++)
		{
			if (other.find("s" + std::to_string(r)) == std::string::npos)
				continue;
			const std::string exact = " " + other + " ";
			if (exact.find(" s" + std::to_string(r) + " ") == std::string::npos)
				continue;
			for (auto &ins : code())
			{
				std::array<bool, 128> rs{}, ws{};
				std::array<bool, 256> rv{}, wv{};
				register_use(ins, rs, ws, rv, wv);
				if (!rs[r])
					continue;
				char one[128];
				snprintf(one, sizeof(one), "; s%u first read by %s at 0x%x", r,
				         ins.name ? ins.name : isa_format_name(ins.format), unsigned(ins.pc));
				uses += one;
				// A plain copy into another scalar register: where it goes, and the instructions that write or read
				// that register, in the code's order (up to eight; each with where it is and, for a branch or the end
				// of a block, so marked).
				if (ins.format == WalkFormat::kSop1 && ins.opcode == 3 && ins.dst.kind == OperandKind::kSgpr &&
				    ins.dst.index <= kLastSgpr)
				{
					const unsigned copy = ins.dst.index;
					std::string seen;
					unsigned listed = 0;
					for (auto &other : code())
					{
						std::array<bool, 128> ors{}, ows{};
						std::array<bool, 256> orv{}, owv{};
						register_use(other, ors, ows, orv, owv);
						if (!ors[copy] && !ows[copy])
							continue;
						if (listed++ == 8)
						{
							seen += ", ...";
							break;
						}
						const bool m0 = other.format == WalkFormat::kSop1 && other.opcode == 3 && other.dst.index == kM0;
						char at[112];
						snprintf(at, sizeof(at), "%s%s %s at 0x%x", seen.empty() ? "" : ", ",
						         ors[copy] ? (m0 ? "moved into M0 by" : "read by") : "written by",
						         other.name ? other.name : isa_format_name(other.format), unsigned(other.pc));
						seen += at;
					}
					for (size_t bi = 0; bi < blocks.size(); bi++)
						if (code()[blocks[bi].first].pc <= ins.pc && ins.pc <= code()[blocks[bi].last].pc)
						{
							char end[64];
							snprintf(end, sizeof(end), "; its block ends at 0x%x", unsigned(code()[blocks[bi].last].pc));
							seen += end;
							break;
						}
					uses += " into s" + std::to_string(copy) + " (s" + std::to_string(copy) + ": " + seen + ")";
				}
				said++;
				break;
			}
			// Whether any instruction of the program writes it, as the door counts writes: the first in the code's
			// order, or none at all.
			bool written = false;
			for (auto &ins : code())
			{
				std::array<bool, 128> rs{}, ws{};
				std::array<bool, 256> rv{}, wv{};
				register_use(ins, rs, ws, rv, wv);
				if (!ws[r])
					continue;
				char one[128];
				snprintf(one, sizeof(one), ", first written by %s at 0x%x", ins.name ? ins.name : isa_format_name(ins.format),
				         unsigned(ins.pc));
				uses += one;
				written = true;
				break;
			}
			if (!written)
				uses += ", written by no instruction of the program";
		}
		if (!drawing)
		{
			char one[160];
			snprintf(one, sizeof(one),
			         "; setup word %08x: %u user registers, group number in s%d s%d s%d, wave count in s%d, scratch in s%d "
			         "(-1: not given)",
			         unsigned(rsrc2), unsigned(user_sgprs), tgid_reg[0], tgid_reg[1], tgid_reg[2], tg_size_reg, scratch_reg);
			uses += one;
		}
		if (drawing && in.stage == 0)
		{
			char one[96];
			snprintf(one, sizeof(one), "; the register after the table's last is s%d; %u user registers",
			         interpolation_reg, unsigned(user_sgprs));
			uses += one;
		}
		return refuse(drawing ? "a drawing shader reads a scalar register at its start beyond its user registers: not yet"
		                      : "the program reads a register at its start that its setup words do not give it",
		              other + uses);
	}
	if (drawing)
	{
		// What a vertex or pixel shader finds in its vector registers at its start. Known, and given:
		// - a vertex shader's v0 is the vertex's number, when its input list names one (system value 6; the weave's
		//   translator read it on one of the program's vertex shaders);
		// - a pixel shader's v2 and v3 are the x and y of its position, when its input list has one position whose
		//   x and y, and only those, the shader reads, and the shader reads no vector register past v3 at its start
		//   (the weave's translator, measured on the program's pixel shaders: 68 of 146 read exactly v2 and v3, the
		//   others none; the order is the public driver's for a pixel shader's start registers).
		// A register written on some ways to its read and not on others is not a start value (find_inputs); it
		// starts at zero. Everything else is said by name: not yet.
		const auto &els = in.inputs.elements;
		std::string read, inputs;
		bool past_v3 = false;
		for (unsigned v = 4; v < 256; v++)
			past_v3 = past_v3 || (input_v[v] && strong_v[v]);
		for (unsigned v = 0; v < 256; v++)
		{
			if (!input_v[v] || !strong_v[v])
				continue;
			if (in.stage == 1 && v == 0)
			{
				for (size_t i = 0; i < els.size() && vertex_number_element < 0; i++)
					if (els[i].system_value == 6)
						vertex_number_element = int(i);
				if (vertex_number_element >= 0)
					continue;
				return refuse("a vertex shader reads v0 at its start and its input list names no vertex number: not yet");
			}
			if (in.stage == 0 && (v == 2 || v == 3) && !past_v3)
			{
				if (position_element < 0)
				{
					int found = -1, count = 0;
					for (size_t i = 0; i < els.size(); i++)
						if (els[i].system_value == 1)
						{
							found = int(i);
							count++;
						}
					if (count == 1 && (els[found].use_mask & 0xf) == 0x3 && (els[found].mask & 0x3) == 0x3 &&
					    els[found].component_type == 3)
						position_element = found;
				}
				if (position_element >= 0)
					continue;
				return refuse("a pixel shader reads v2 or v3 at its start and its input list does not say that it reads "
				              "exactly the x and y of one position: not yet");
			}
			if (in.stage == 0 && v <= 1)
				return refuse("a pixel shader reads an interpolation weight (v0, v1) as a number: not yet");
			if (in.stage == 1 && v >= 4)
			{
				bool named = false;
				for (auto &e : els)
					named = named || (e.system_value == 0 && e.shader_register == (v - 4) / 4);
				if (named)
					vertex_inputs_at_start = true;
				else
					inputs += (inputs.empty() ? "v" : " v") + std::to_string(v);
			}
			else
				read += (read.empty() ? "v" : " v") + std::to_string(v);
		}
		if (!read.empty())
			return refuse(in.stage == 1 ? "a vertex shader reads a start register nothing is known to give it (the "
			                              "instance number and the rest of its start values): not yet"
			                            : "a pixel shader reads a start register nothing is known to give it (past its "
			                              "weights and the x and y of its position): not yet",
			              read);
		if (!inputs.empty())
			return refuse("a vertex shader reads an input register at its start that no element of its input list "
			              "stands for", inputs);
		if (uses_lds)
			return refuse("a drawing shader uses group memory: not yet");
		return check_pixel_inputs();
	}
	if (reads_tg_size && !wave)
		return refuse("the program reads its group's wave count and place, and nothing says how many lanes its wave has");
	for (unsigned v = thread_id_vgprs; v < 3; v++)
		if (input_v[v] && strong_v[v])
			return refuse("the program reads a thread number its setup words do not give it");
	if (uses_lds && !lds_bytes)
		return refuse("the program uses the memory its group shares, which its setup words do not reserve");
	return true;
}

// ------------------------------------------------------------------------------------------------- front doors

// Loops the program can enter at more than one place. The structurizer that turns the door's blocks into SPIR-V's
// structured loops expects every loop to have one way in, as every loop of a program compiled from HLSL has; the
// Windows console chip's code can also jump into the middle of a loop (found 2026-12-01: such a loop made the
// structurizer fail in ExCorvus's start of 02:22, at the same place as the door's test "door_shape_jump_into_loop";
// ExCorvus: "hunt the tetromino"). Each such loop gets one front door: every way into the loop, from outside it and
// from inside it, passes through one block of its own after noting which way it came, and the front door goes on
// there. The loop is then entered at one place, its front door; the blocks, their order of work and the values in the
// registers stay the program's. The loops inside a loop are looked at again, inside it (ExCorvus: "filter it by
// layers").
bool Door::find_front_doors()
{
	std::vector<std::vector<int>> succ(blocks.size());
	std::vector<int> nodes;
	for (size_t b = 0; b < blocks.size(); b++)
	{
		if (!blocks[b].facts_known)
			continue;
		nodes.push_back(int(b));
		for (int s : blocks[b].succ)
			if (blocks[s].facts_known)
				succ[b].push_back(s);
	}
	front_doors_in(nodes, succ, 0);
	return true;
}

void Door::front_doors_in(const std::vector<int> &nodes, std::vector<std::vector<int>> &succ, int depth)
{
	if (depth > 64 || nodes.empty())
		return;
	// The region's strongly connected parts (Tarjan): each part with a way back into itself is a loop.
	const int total = int(succ.size());
	std::vector<char> in_region(total, 0);
	for (int n : nodes)
		in_region[n] = 1;
	std::vector<int> index(total, -1), low(total, 0), stack;
	std::vector<char> on_stack(total, 0);
	std::vector<std::vector<int>> parts;
	int counter = 0;
	std::function<void(int)> visit = [&](int v) {
		index[v] = low[v] = counter++;
		stack.push_back(v);
		on_stack[v] = 1;
		for (int w : succ[v])
		{
			if (w < 0 || w >= total || !in_region[w])
				continue;
			if (index[w] < 0)
			{
				visit(w);
				low[v] = std::min(low[v], low[w]);
			}
			else if (on_stack[w])
				low[v] = std::min(low[v], index[w]);
		}
		if (low[v] == index[v])
		{
			std::vector<int> part;
			int w;
			do
			{
				w = stack.back();
				stack.pop_back();
				on_stack[w] = 0;
				part.push_back(w);
			} while (w != v);
			parts.push_back(std::move(part));
		}
	};
	for (int n : nodes)
		if (index[n] < 0)
			visit(n);

	for (auto &part : parts)
	{
		const int first = part[0];
		const bool loop = part.size() > 1 || std::find(succ[first].begin(), succ[first].end(), first) != succ[first].end();
		if (!loop)
			continue;
		const int now = int(succ.size());
		std::vector<char> in_part(now, 0);
		for (int n : part)
			in_part[n] = 1;
		// Its ways in: the nodes of it with a way to them from a node outside it, and block 0 for the program's start.
		std::vector<int> ways;
		for (int u = 0; u < now; u++)
		{
			if (in_part[u])
				continue;
			for (int w : succ[u])
				if (w >= 0 && w < now && in_part[w] && std::find(ways.begin(), ways.end(), w) == ways.end())
					ways.push_back(w);
		}
		if (in_part[0] && std::find(ways.begin(), ways.end(), 0) == ways.end())
			ways.push_back(0);
		std::sort(ways.begin(), ways.end());
		if (ways.size() <= 1)
		{
			// One way in: the loop's head. The loops inside it are those that do not pass through the head.
			const int head = ways.empty() ? first : ways[0];
			std::vector<int> inner;
			for (int n : part)
				if (n != head)
					inner.push_back(n);
			front_doors_in(inner, succ, depth + 1);
			continue;
		}
		// More than one way in: a front door. Every way into one of the ways in, from anywhere, goes through it.
		const int d = int(front_doors.size());
		const int door = now;
		FrontDoor fd;
		fd.ways = ways;
		front_doors.push_back(fd);
		for (int u = 0; u < now; u++)
			for (int &w : succ[u])
			{
				const auto it = std::find(ways.begin(), ways.end(), w);
				if (it == ways.end())
					continue;
				through_door[{ u, w }] = { d, int(it - ways.begin()) };
				w = door;
			}
		const auto start = std::find(ways.begin(), ways.end(), 0);
		if (start != ways.end())
			through_door[{ -1, 0 }] = { d, int(start - ways.begin()) };
		succ.push_back(ways);
		// Inside it: every way back to a way in now passes through the front door, which is not in the part.
		front_doors_in(part, succ, depth + 1);
	}
}

// The block a branch from `from` to `to` goes to: the block itself, or, when that way passes through a front door, a
// block of its own that notes which way it is and goes to the front door.
BasicBlock *Door::edge_target(int from, int to)
{
	const auto it = through_door.find({ from, to });
	if (it == through_door.end())
		return to < int(blocks.size()) ? blocks[to].bb : front_doors[to - int(blocks.size())].bb;
	auto &fd = front_doors[it->second.first];
	auto *way = ctx.construct<BasicBlock>(ctx);
	all_bbs.push_back(way);
	BasicBlock *was = cur;
	cur = way;
	emit(ctx.construct<StoreInst>(fd.which, c32(uint32_t(it->second.second))));
	cur->add_successor(fd.bb);
	emit(ctx.construct<BranchInst>(fd.bb));
	cur = was;
	return way;
}

// Each front door: the way noted, and on to it.
void Door::emit_front_doors()
{
	const int count = int(blocks.size());
	for (size_t d = 0; d < front_doors.size(); d++)
	{
		auto &fd = front_doors[d];
		cur = fd.bb;
		active_cache = nullptr;
		Value *which = emit(ctx.construct<LoadInst>(t_i32(), fd.which));
		const int node = count + int(d);
		for (size_t i = 0; i + 1 < fd.ways.size(); i++)
		{
			BasicBlock *there = edge_target(node, fd.ways[i]);
			BasicBlock *rest = nullptr;
			if (i + 2 < fd.ways.size())
			{
				rest = ctx.construct<BasicBlock>(ctx);
				all_bbs.push_back(rest);
			}
			else
				rest = edge_target(node, fd.ways[i + 1]);
			Value *is = icmp(Instruction::ICMP_EQ, which, c32(uint32_t(i)));
			cur->add_successor(there);
			cur->add_successor(rest);
			emit(ctx.construct<BranchInst>(there, rest, is));
			if (i + 2 < fd.ways.size())
				cur = rest;
		}
	}
}

// A register the program is given at its start: named by the module's first table, filled by the hardware (the
// group's number, its wave count and place, the scratch offset), or one of the special registers past the ordinary
// ones (EXEC and the rest), which keep their own handling.
bool Door::given_at_start(unsigned reg) const
{
	return reg > kLastSgpr || named_by_table(reg) || int(reg) == tgid_reg[0] || int(reg) == tgid_reg[1] ||
	       int(reg) == tgid_reg[2] || int(reg) == tg_size_reg || int(reg) == scratch_reg;
}

// The table of the root signature's fixed samplers. The module's own first table says it: each fixed sampler (kind 4)
// arrives through the pair of registers in the low byte of its last word (s0:s1 in every shader seen), at the place its
// second byte numbers, which is its number in the root signature's list (16 bytes a sampler; FINDINGS 2026-12-01 "the
// console system's own table in s0:s1"). On the PC the driver gives the fixed samplers from the root signature itself;
// the weave declares fixed sampler number k as register k of space kFixedSamplerSpace (d3d12_xs.cpp,
// program_layout_signature). Taken as such a table only when all fixed samplers name the same pair and every load
// through it takes one whole sampler (16 bytes at a 16-byte place), and the pair is read for nothing else; otherwise its
// loads stay untraced and are refused by name. Returns the pair's first register, or -1.
static constexpr uint16_t kFixedSamplerSpace = 1024;

int Door::fixed_sampler_table() const
{
	int base = -1;
	for (auto &e : in.tables.layout)
	{
		if (e.kind != 4)
			continue;
		if (base >= 0 && unsigned(base) != e.scalar_register)
			return -1;
		base = int(e.scalar_register);
	}
	if (base < 0 || base + 1 > int(kLastSgpr) || (base & 1))
		return -1;
	for (auto &ins : code())
	{
		const bool through = ins.format == WalkFormat::kSmem && ins.smem.sbase * 2 == unsigned(base);
		if (through)
		{
			if (ins.opcode != 2 || (ins.smem.offset & 15) != 0 || ins.smem.soffset != kNull)
				return -1;
			continue;
		}
		std::array<bool, 128> rs{}, ws{};
		std::array<bool, 256> rv{}, wv{};
		register_use(ins, rs, ws, rv, wv);
		if (rs[base] || rs[base + 1])
			return -1;
	}
	return base;
}

Facts Door::entry_facts() const
{
	Facts f;
	const int fixed = fixed_sampler_table();
	if (fixed >= 0)
	{
		Fact x;
		x.space = kFixedSamplerSpace;
		x.root_reg = uint16_t(fixed);
		x.kind = FactKind::SamplerTable;
		f[fixed] = x;
		x.kind = FactKind::SamplerTableHi;
		f[fixed + 1] = x;
	}
	for (auto &e : in.tables.layout)
	{
		unsigned r = e.scalar_register;
		if (r > kLastSgpr)
			continue;
		Fact x;
		x.space = e.fixed_index;
		x.root_reg = uint16_t(r);
		switch (e.kind)
		{
		case 1:
			x.kind = FactKind::RootBuffer;
			x.stride = element_size(r, 0, 1);
			f[r] = x;
			if (r + 1 <= kLastSgpr)
			{
				x.kind = FactKind::RootBufferHi;
				f[r + 1] = x;
			}
			break;
		case 3:
			x.kind = FactKind::Table;
			f[r] = x;
			break;
		case 5:
			// The resource heap itself, taken by number (heap_handle).
			x.kind = FactKind::Heap;
			f[r] = x;
			break;
		case 6:
			x.kind = FactKind::SamplerTable;
			f[r] = x;
			break;
		default:
			break;
		}
	}
	return f;
}

// How an instruction changes what the scalar registers hold. Mirrors the emission; anything not listed makes the
// written registers plain values.
void Door::transfer(const MInst &ins, Facts &f) const
{
	auto fact_of = [&](const Operand &o) -> Fact {
		if (o.kind == OperandKind::kSgpr && o.index <= kLastSgpr)
			return f[o.index];
		return Fact();
	};
	auto is_addr = [](FactKind k) {
		return k == FactKind::Table || k == FactKind::SamplerTable || k == FactKind::RootBuffer || k == FactKind::Heap;
	};
	auto is_hi = [](FactKind k) {
		return k == FactKind::TableHi || k == FactKind::SamplerTableHi || k == FactKind::RootBufferHi;
	};
	auto set = [&](unsigned code, const Fact &x) {
		if (code <= kLastSgpr)
			f[code] = x;
	};
	std::array<bool, 128> rs{}, ws{};
	std::array<bool, 256> rv{}, wv{};
	register_use(ins, rs, ws, rv, wv);

	if (ins.format == WalkFormat::kSop1 && (ins.opcode == 3 || ins.opcode == 4))
	{
		unsigned n = ins.opcode == 4 ? 2 : 1;
		for (unsigned i = 0; i < n; i++)
		{
			Operand o = ins.src[0];
			if (o.kind == OperandKind::kSgpr)
				o.index += i;
			set(ins.dst.index + i, fact_of(o));
		}
		return;
	}
	if (ins.format == WalkFormat::kSop2)
	{
		Fact a = fact_of(ins.src[0]), b = fact_of(ins.src[1]);
		unsigned op = ins.opcode;
		Fact out;
		if ((op == 0 || op == 2) && is_addr(a.kind) && b.kind == FactKind::None)
			out = a;
		else if ((op == 0 || op == 2) && is_addr(b.kind) && a.kind == FactKind::None)
			out = b;
		else if ((op == 1 || op == 3) && is_addr(a.kind) && b.kind == FactKind::None)
			out = a;
		else if ((op == 4 || op == 5) && is_hi(a.kind) && b.kind == FactKind::None)
			out = a;
		else if (op == 4 && is_hi(b.kind) && a.kind == FactKind::None)
			out = b;
		else if ((op == 14 || op == 16 || op == 39) && is_hi(a.kind) && b.kind == FactKind::None)
			out = a;  // masking or extending the upper half keeps it the address's upper half
		else if (op == 10 && a == b)
			out = a;
		else if (op == 10)
			out.kind = (a.kind == FactKind::None && b.kind == FactKind::None) ? FactKind::None : FactKind::Conflict;
		for (unsigned r = 0; r < 128; r++)
			if (ws[r])
				set(r, Fact());
		set(ins.dst.index, out);
		return;
	}
	if (ins.format == WalkFormat::kSmem)
	{
		unsigned op = ins.opcode;
		unsigned n = op <= 4 ? (1u << op) : (op >= 8 && op <= 12) ? (1u << (op - 8)) : 0;
		Fact base = f[ins.smem.sbase * 2 <= kLastSgpr ? ins.smem.sbase * 2 : 0];
		for (unsigned i = 0; i < n; i++)
		{
			Fact x;
			if (op <= 4 && base.kind == FactKind::Table)
			{
				uint32_t imm = ins.smem.offset & 0x1fffff;
				uint8_t dwords = 0;
				x.kind = FactKind::Desc;
				x.space = base.space;
				x.root_reg = base.root_reg;
				x.word = uint8_t(((imm & 31) / 4) + i);
				x.cls = table_class(base.root_reg, imm & ~31u, &dwords);
				x.dwords = dwords;
				x.stride = element_size(base.root_reg, (imm & ~31u) / 4, 3);
				// A load of more than one descriptor: the words of the next place restart at 0.
				if (x.word >= 8)
				{
					const uint32_t place = (imm & ~31u) + 32 * (((imm & 31) / 4 + i) / 8);
					x.word = uint8_t(x.word & 7);
					x.cls = table_class(base.root_reg, place, &dwords);
					x.dwords = dwords;
					x.stride = element_size(base.root_reg, place / 4, 3);
				}
			}
			else if (op <= 4 && base.kind == FactKind::Heap)
			{
				// From the resource heap: the word within its 32-byte place; no table says its class or size.
				uint32_t imm = ins.smem.offset & 0x1fffff;
				x.kind = FactKind::Desc;
				x.heap = true;
				x.space = base.space;
				x.root_reg = base.root_reg;
				x.word = uint8_t((((imm & 31) / 4) + i) & 7);
			}
			else if (op <= 4 && base.kind == FactKind::SamplerTable)
			{
				uint32_t imm = ins.smem.offset & 0x1fffff;
				x.kind = FactKind::SamplerDesc;
				x.space = base.space;
				x.root_reg = base.root_reg;
				x.word = uint8_t((((imm & 15) / 4) + i) & 3);
			}
			set(ins.smem.sdst + i, x);
		}
		return;
	}
	if (ins.format == WalkFormat::kSop1 && (ins.opcode == 5 || ins.opcode == 6))
	{
		// s_cmov: the register keeps one of two values.
		unsigned n = ins.opcode == 6 ? 2 : 1;
		for (unsigned i = 0; i < n; i++)
		{
			Operand o = ins.src[0];
			if (o.kind == OperandKind::kSgpr)
				o.index += i;
			Fact a = fact_of(o);
			if (ins.dst.index + i <= kLastSgpr && a != f[ins.dst.index + i])
			{
				Fact c;
				c.kind = (a.kind == FactKind::None && f[ins.dst.index + i].kind == FactKind::None) ? FactKind::None :
				                                                                                       FactKind::Conflict;
				set(ins.dst.index + i, c);
			}
		}
		return;
	}
	for (unsigned r = 0; r < 128; r++)
		if (ws[r])
			set(r, Fact());
}

bool Door::run_facts()
{
	for (auto &b : blocks)
		b.facts_known = false;
	blocks[0].in_facts = entry_facts();
	blocks[0].facts_known = true;
	std::vector<Facts> out(blocks.size());
	std::vector<bool> out_known(blocks.size(), false);
	bool changed = true;
	unsigned rounds = 0;
	while (changed)
	{
		if (++rounds > 1000)
			return refuse("the facts about the scalar registers do not settle");
		changed = false;
		for (size_t bi = 0; bi < blocks.size(); bi++)
		{
			auto &b = blocks[bi];
			Facts in_f;
			bool known = false;
			// Which registers some way has brought a fact for. A register the program is not given at its start
			// takes nothing from a way on which it was never written (the layers, find_inputs): there it is never
			// really used, so it does not make the register differ between the ways.
			std::array<bool, 128> have{};
			if (bi == 0)
			{
				in_f = entry_facts();
				known = true;
				for (unsigned r = 0; r < 128; r++)
					have[r] = given_at_start(r);
			}
			for (int p : b.pred)
			{
				if (!out_known[p])
					continue;
				known = true;
				for (unsigned r = 0; r < 128; r++)
				{
					if (!given_at_start(r) && !blocks[p].may_out[r])
						continue;
					if (!have[r])
					{
						in_f[r] = out[p][r];
						have[r] = true;
					}
					else if (in_f[r] != out[p][r])
					{
						Fact c;
						c.kind = FactKind::Conflict;
						in_f[r] = c;
					}
				}
			}
			if (!known)
				continue;
			for (unsigned r = 0; r < 128; r++)
				if (!have[r])
					in_f[r] = Fact{};
			b.in_facts = in_f;
			b.facts_known = true;
			Facts f = in_f;
			for (size_t i = b.first; i <= b.last; i++)
				transfer(code()[i], f);
			bool differs = !out_known[bi];
			if (!differs)
				for (int r = 0; r < 128 && !differs; r++)
					differs = f[r] != out[bi][r];
			if (differs)
			{
				out[bi] = f;
				out_known[bi] = true;
				changed = true;
			}
		}
	}
	return true;
}

// ---------------------------------------------------------------------------------------------------- emission

bool Door::emit_prologue()
{
	cur = entry;
	// The registers.
	auto make = [&]() {
		auto *a = ctx.construct<AllocaInst>(PointerType::get(t_i32(), uint32_t(DXIL::AddressSpace::Thread)), t_i32(), c32(1));
		emit(a);
		return a;
	};
	for (unsigned r = 0; r <= kLastSgpr; r++)
	{
		sreg[r] = make();
		shadow[r] = make();
	}
	for (unsigned r : { kVccLo, kVccHi, kM0, kExecLo, kExecHi })
		sreg[r] = make();
	scc = make();
	for (unsigned v = 0; v <= max_vgpr && v < 256; v++)
		vreg[v] = make();
	for (auto &fd : front_doors)
	{
		fd.which = make();
		emit(ctx.construct<StoreInst>(fd.which, c32(0)));
	}

	if (uses_lds)
	{
		// The share as the program reserves it, and one spare word behind it when that still fits the PC's limit
		// of 64 KiB: an access outside the share lands there (see lds_pointer).
		auto *array = ArrayType::get(t_i32(), lds_words + (lds_spare ? 1 : 0));
		lds = ctx.construct<GlobalVariable>(PointerType::get(array, uint32_t(DXIL::AddressSpace::GroupShared)),
		                                    GlobalVariable::LinkageTypes::InternalLinkage, false);
		mod.add_global_variable(lds);
	}

	lane = xbox("xbox.GetLaneID", t_i32(), {});

	// Everything starts at zero, as the PC wants every variable written before it is read.
	for (unsigned r = 0; r <= kLastSgpr; r++)
	{
		emit(ctx.construct<StoreInst>(sreg[r], c32(0)));
		emit(ctx.construct<StoreInst>(shadow[r], c32(0)));
	}
	for (unsigned r : { kVccLo, kVccHi, kM0 })
		emit(ctx.construct<StoreInst>(sreg[r], c32(0)));
	emit(ctx.construct<StoreInst>(scc, c32(0)));
	for (unsigned v = 0; v <= max_vgpr && v < 256; v++)
		emit(ctx.construct<StoreInst>(vreg[v], c32(0)));

	// EXEC: the lanes the subgroup has.
	{
		Value *b = xbox("xbox.Ballot64", t_v2(t_i32()), { c32(1) });
		emit(ctx.construct<StoreInst>(sreg[kExecLo], extract(b, 0, t_i32())));
		emit(ctx.construct<StoreInst>(sreg[kExecHi], wave == 32 ? (Value *)c32(0) : extract(b, 1, t_i32())));
	}

	// The root parameters, as the module's first table places them.
	for (auto &e : in.tables.layout)
	{
		unsigned r = e.scalar_register;
		if (e.kind == 0)
		{
			uint32_t ri = range(DXIL::ResourceType::CBV, DXIL::ResourceKind::CBuffer, e.fixed_index, 0, 1);
			Value *h = handle(DXIL::ResourceType::CBV, ri, c32(0));
			for (unsigned i = 0; i < e.count && r + i <= kLastSgpr; i++)
				emit(ctx.construct<StoreInst>(sreg[r + i], cbuffer_word(h, c32(4 * i))));
		}
		// Tables and root buffers: their registers hold offsets, which start at 0.
	}

	// The thread group's number and each thread's number in it.
	for (int i = 0; i < 3; i++)
		if (tgid_reg[i] >= 0 && tgid_reg[i] <= int(kLastSgpr))
			emit(ctx.construct<StoreInst>(sreg[tgid_reg[i]], dx(DXIL::Op::GroupId, t_i32(), nullptr, { c32(uint32_t(i)) })));
	// The group's wave count (bits 0-5) and this wave's place in the group (bits 6-11): the hardware forms the waves
	// from the group's threads in their order, x first.
	if (reads_tg_size && tg_size_reg >= 0 && tg_size_reg <= int(kLastSgpr) && wave)
	{
		const uint32_t total = threads[0] * threads[1] * threads[2];
		const uint32_t count = (total + wave - 1) / wave;
		Value *x = dx(DXIL::Op::ThreadIdInGroup, t_i32(), nullptr, { c32(0) });
		Value *y = dx(DXIL::Op::ThreadIdInGroup, t_i32(), nullptr, { c32(1) });
		Value *z = dx(DXIL::Op::ThreadIdInGroup, t_i32(), nullptr, { c32(2) });
		Value *flat = add(x, mul(c32(threads[0]), add(y, mul(c32(threads[1]), z))));
		Value *place = lshr(flat, c32(wave == 32 ? 5 : 6));
		emit(ctx.construct<StoreInst>(sreg[tg_size_reg], bor(c32(count & 0x3f), shl(place, c32(6)))));
	}
	for (unsigned i = 0; i < thread_id_vgprs && i < 3 && i <= max_vgpr; i++)
		emit(ctx.construct<StoreInst>(vreg[i], dx(DXIL::Op::ThreadIdInGroup, t_i32(), nullptr, { c32(i) })));
	// A drawing stage's start values (check_inputs): the vertex's number in v0; the x and y of the pixel's position
	// in v2 and v3, as the float's bits.
	if (drawing && vertex_number_element >= 0)
		emit(ctx.construct<StoreInst>(vreg[0], dx(DXIL::Op::LoadInput, t_i32(), t_i32(),
		                                          { c32(uint32_t(vertex_number_element)), c32(0), c32(0),
		                                            UndefValue::get(t_i32()) })));
	if (drawing && vertex_inputs_at_start)
		emit_vertex_inputs(true);
	if (drawing && position_element >= 0)
		for (unsigned c = 0; c < 2 && 2 + c <= max_vgpr; c++)
			emit(ctx.construct<StoreInst>(vreg[2 + c],
			                              as_i(dx(DXIL::Op::LoadInput, t_f32(), t_f32(),
			                                      { c32(uint32_t(position_element)), c32(0), c32(c),
			                                        UndefValue::get(t_i32()) }))));
	return true;
}

bool Door::emit_block(Block &b)
{
	cur = b.bb;
	active_cache = nullptr;
	facts = b.in_facts;
	auto &c = code();
	for (size_t i = b.first; i <= b.last; i++)
	{
		auto &ins = c[i];
		if (!emit_instruction(ins, i))
			return false;
		transfer(ins, facts);
	}
	// The block's end.
	auto &last = c[b.last];
	if (is_end(last))
	{
		emit(ctx.construct<ReturnInst>(nullptr));
		return true;
	}
	// The ways out, through a front door where they lead into a loop the program can enter at more than one place.
	const int node = int(&b - blocks.data());
	if (is_branch(last))
	{
		if (last.opcode == 2 || b.succ[1] == b.succ[0])
		{
			// An unconditional branch, or a branch to the very next instruction: both ways lead to the same place.
			BasicBlock *target = edge_target(node, b.succ[0]);
			cur->add_successor(target);
			emit(ctx.construct<BranchInst>(target));
			return true;
		}
		BasicBlock *target = edge_target(node, b.succ[0]);
		BasicBlock *next = edge_target(node, b.succ[1]);
		Value *cond = nullptr;
		switch (last.opcode)
		{
		case 4: cond = b_not(get_scc()); break;
		case 5: cond = get_scc(); break;
		case 6:
		case 7:
		{
			Value *v = wave == 32 ? rs(kVccLo) : bor(rs(kVccLo), rs(kVccHi));
			cond = icmp(last.opcode == 6 ? Instruction::ICMP_EQ : Instruction::ICMP_NE, v, c32(0));
			break;
		}
		case 8:
		case 9:
		{
			Value *v = wave == 32 ? rs(kExecLo) : bor(rs(kExecLo), rs(kExecHi));
			cond = icmp(last.opcode == 8 ? Instruction::ICMP_EQ : Instruction::ICMP_NE, v, c32(0));
			break;
		}
		default:
			return refuse_at(last, "a branch this door does not read");
		}
		cur->add_successor(target);
		cur->add_successor(next);
		emit(ctx.construct<BranchInst>(target, next, cond));
		return true;
	}
	BasicBlock *next = edge_target(node, b.succ[0]);
	cur->add_successor(next);
	emit(ctx.construct<BranchInst>(next));
	return true;
}

bool Door::emit_instruction(const MInst &ins, size_t)
{
	switch (ins.format)
	{
	case WalkFormat::kSop2: return emit_sop2(ins);
	case WalkFormat::kSop1: return emit_sop1(ins);
	case WalkFormat::kSopc: return emit_sopc(ins);
	case WalkFormat::kSopk: return emit_sopk(ins);
	case WalkFormat::kSopp: return emit_sopp(ins);
	case WalkFormat::kSmem: return emit_smem(ins);
	case WalkFormat::kVop1:
	case WalkFormat::kVop2:
	case WalkFormat::kVopc:
	case WalkFormat::kVop3:
	case WalkFormat::kVop3p: return emit_vop(ins);
	case WalkFormat::kDs: return emit_ds(ins);
	case WalkFormat::kMubuf: return emit_mubuf(ins, ins.opcode <= 7 || (ins.opcode >= 0x80 && ins.opcode <= 0x87), 0);
	case WalkFormat::kMtbuf: return emit_mubuf(ins, true, ins.mtbuf.format);
	case WalkFormat::kMimg: return emit_mimg(ins);
	case WalkFormat::kFlat: return refuse_at(ins, "a memory access by address (flat, global or scratch)");
	case WalkFormat::kExp:
		if (!drawing)
			return refuse_at(ins, "an export (a drawing shader's output)");
		return emit_exp(ins);
	case WalkFormat::kVintrp:
		if (!drawing || in.stage != 0)
			return refuse_at(ins, "an attribute interpolation outside a pixel shader");
		return emit_vintrp(ins);
	default: return refuse_at(ins, "an instruction of a format this door does not read");
	}
}

// ------------------------------------------------------------------------------------------------- drawing stages

// What a drawing stage's setup gives it at its start. The chip's setup words for these stages
// (SPI_SHADER_PGM_RSRC2_VS / _PS in AMD's public register list) are not found yet in the program's modules; what
// is known is the record's own count of user registers (+0x14, upper half), which the calculating shaders' setup
// words were checked against (read_setup_words). Every other register a drawing stage reads at its start is said by
// name in check_inputs ("not yet").
bool Door::read_drawing_setup()
{
	const auto &m = in.module;
	const size_t at = in.program.record_offset + 0x14;
	if (at + 4 > m.size())
		return refuse("the shader's record is shorter than its compiler writes it");
	const uint32_t word = uint32_t(m[at]) | (uint32_t(m[at + 1]) << 8) | (uint32_t(m[at + 2]) << 16) |
	                      (uint32_t(m[at + 3]) << 24);
	user_sgprs = word >> 16;
	thread_id_vgprs = 0;
	return true;
}

// The input element an interpolation reads: attribute n is the n-th register of the elements without a system value,
// the channel a component of it.
bool Door::input_element(const MInst &ins, unsigned *id, unsigned *col, bool *is_float) const
{
	if (ins.vintrp.attr >= input_registers.size())
		return false;
	const auto &els = in.inputs.elements;
	for (size_t i = 0; i < els.size(); i++)
	{
		const SignatureElement &e = els[i];
		if (e.system_value != 0 || e.shader_register != input_registers[ins.vintrp.attr] ||
		    !(e.mask & (1u << ins.vintrp.attrchan)))
			continue;
		unsigned first = 0;
		while (first < 4 && !(e.mask & (1u << first)))
			first++;
		*id = unsigned(i);
		*col = ins.vintrp.attrchan - first;
		*is_float = e.component_type == 3;
		return true;
	}
	return false;
}

// Every interpolation of the shader, read once in the order of its code before anything is written: each second
// step follows a first step of the same attribute, channel and register; each names a component the input list
// has; which elements are read interpolated and which flat.
bool Door::check_pixel_inputs()
{
	std::map<unsigned, std::pair<unsigned, unsigned>> waiting;
	for (auto &ins : code())
	{
		if (ins.format != WalkFormat::kVintrp)
			continue;
		if (in.stage != 0)
			return refuse_at(ins, "an attribute interpolation outside a pixel shader");
		const auto &f = ins.vintrp;
		if (ins.opcode == 0)
		{
			waiting[f.vdst] = { f.attr, f.attrchan };
			continue;
		}
		if (ins.opcode != 1 && ins.opcode != 2)
			return refuse_at(ins, "an attribute interpolation of a form this door does not read");
		if (ins.opcode == 2 && f.vsrc != 2)
			return refuse_at(ins, "an interpolation move that does not take the first vertex's value");
		if (ins.opcode == 1)
		{
			auto it = waiting.find(f.vdst);
			if (it == waiting.end() || it->second.first != f.attr || it->second.second != f.attrchan)
				return refuse_at(ins, "a second interpolation step without its first");
			waiting.erase(it);
		}
		unsigned id = 0, col = 0;
		bool is_float = false;
		if (f.attr >= input_registers.size())
			return refuse_at(ins, "an interpolation of an attribute the program's input list does not have");
		if (!input_element(ins, &id, &col, &is_float))
			return refuse_at(ins, "an interpolation of a component the input elements at that register do not have");
		(ins.opcode == 2 ? flat_inputs : interpolated_inputs).insert(id);
	}
	for (unsigned id : flat_inputs)
		if (interpolated_inputs.count(id))
			return refuse("a pixel shader reads one input both flat and interpolated", in.inputs.elements[id].name);
	return true;
}

// An interpolation written: the first step writes nothing (the PC interpolates in one), the second step and the
// move read the input element's component into the destination register, a float as its bits.
bool Door::emit_vintrp(const MInst &ins)
{
	if (ins.opcode == 0)
		return true;
	unsigned id = 0, col = 0;
	bool is_float = false;
	if (!input_element(ins, &id, &col, &is_float))
		return refuse_at(ins, "an interpolation of a component the input elements at that register do not have");
	Value *v = dx(DXIL::Op::LoadInput, is_float ? t_f32() : t_i32(), is_float ? t_f32() : t_i32(),
	              { c32(id), c32(0), c32(col), UndefValue::get(t_i32()) });
	wv(ins.vintrp.vdst, is_float ? as_i(v) : v);
	return true;
}

// A vertex shader's inputs put into their registers: element r's components into v[4 + 4r .. 7 + 4r], a float as its
// bits; a component the element does not have reads 0, or 1.0 for the fourth (the weave's translator: taken to be
// so). At the shader's start every lane gets them; at the call to the input stage, the lanes that are live.
void Door::emit_vertex_inputs(bool at_start)
{
	const auto &els = in.inputs.elements;
	for (size_t i = 0; i < els.size(); i++)
	{
		const SignatureElement &e = els[i];
		if (e.system_value != 0 || e.shader_register > 62)
			continue;
		unsigned first = 0;
		while (first < 4 && !(e.mask & (1u << first)))
			first++;
		for (unsigned c = 0; c < 4; c++)
		{
			const unsigned reg = 4 + 4 * e.shader_register + c;
			if (reg > max_vgpr || reg >= 256 || !vreg[reg])
				continue;
			Value *v;
			if (e.mask & (1u << c))
			{
				const bool is_float = e.component_type == 3;
				v = dx(DXIL::Op::LoadInput, is_float ? t_f32() : t_i32(), is_float ? t_f32() : t_i32(),
				       { c32(uint32_t(i)), c32(0), c32(c - first), UndefValue::get(t_i32()) });
				if (is_float)
					v = as_i(v);
			}
			else
				v = c32(c == 3 ? 0x3f800000u : 0u);
			if (at_start)
				wv_raw(reg, v);
			else
				wv(reg, v);
		}
	}
}

// The output element an export writes for one of its four channels, by AMD's public export targets: 0 to 7 the
// colour targets (the element with system value 64, "a render target", and that index), 12 the position (system
// value 1), 32 and up the parameters (the k-th register of the elements that are not the position). The channel is
// a component of the element's register; false when no element at that register names it in its mask.
bool Door::output_element(const MInst &ins, unsigned channel, unsigned *id, unsigned *col, bool *is_float)
{
	const uint32_t tgt = ins.exp.tgt;
	const auto &els = in.outputs.elements;
	for (size_t i = 0; i < els.size(); i++)
	{
		const SignatureElement &e = els[i];
		bool match = false;
		if (in.stage == 0 && tgt <= 7)
			match = e.system_value == 64 && e.index == tgt;
		else if (in.stage == 0 && tgt == 8)
			match = channel == 0 && (e.system_value == 65 || e.system_value == 67 || e.system_value == 68);
		else if (in.stage == 1 && tgt == 12)
			match = e.system_value == 1;
		else if (in.stage == 1 && tgt >= 32 && tgt - 32 < param_registers.size())
			match = e.system_value != 1 && e.shader_register == param_registers[tgt - 32];
		if (!match || !(e.mask & (1u << channel)))
			continue;
		unsigned first = 0;
		while (first < 4 && !(e.mask & (1u << first)))
			first++;
		*id = unsigned(i);
		*col = channel - first;
		*is_float = e.component_type == 3;
		return true;
	}
	return false;
}

// An export: each enabled channel's register stored into the output element it names (dx.op.storeOutput), in the
// lanes that are live. A channel no element of the target names is left out: the program's shaders export whole
// registers to outputs of fewer components. A parameter of a vertex shader whose list has nothing but the position
// is left out whole: no output receives it and no pixel shader's list can name it (both the weave's translator's
// readings of the program's shaders). Not made, by name: a parameter past the list's registers when the list has
// some; the further position slots (13 to 15: which of them carries the clip and cull distances, the point size,
// the layer or the viewport is the chip's setup, and nothing read so far says it); the primitive export (20).
// A pixel shader's export (D7): a colour in the compressed form carries two 16-bit floats in each register,
// components 0 and 1 in the first, 2 and 3 in the second (the weave's translator); the depth export's (target 8)
// first channel is the depth, stored into the list's depth element; an export that names the valid mask throws the
// pixel away where its lane is not live (dx.op.discard, which the graphics library turns into a pixel that stays
// for its neighbours' sake; the weave's translator did the same). Not yet, by name: the depth export's other
// channels (stencil, sample mask, coverage), its compressed form, a colour output that is not float (the colour
// format setting is not known on this road), the compressed form outside a pixel shader's colours.
bool Door::emit_exp(const MInst &ins)
{
	const uint32_t tgt = ins.exp.tgt;
	if (tgt == 9)
		return true;  // the null target: the export writes nothing
	if (ins.exp.compr && !(in.stage == 0 && tgt <= 7))
		return refuse_at(ins, "a compressed export (two 16-bit values in a register) that is not a pixel shader's "
		                      "colour: not yet");
	if (in.stage == 0 && tgt == 8 && (ins.exp.en & 0xe))
		return refuse_at(ins, "an export of stencil, sample mask or coverage beside the depth: not yet");
	if (in.stage == 1 && tgt >= 13 && tgt <= 15)
		return refuse_at(ins, "an export to a further position slot (clip or cull distances, point size, layer or "
		                      "viewport: which slot carries which is not known): not yet");
	if (in.stage == 1 && tgt == 20)
		return refuse_at(ins, "a primitive export: not yet");
	if (in.stage == 1 && tgt >= 32 && tgt - 32 >= param_registers.size())
	{
		if (param_registers.empty())
			return true;  // nothing but the position is declared: no output receives the parameter
		return refuse_at(ins, "an export of a parameter the program's output list has no register for");
	}
	const bool known = (in.stage == 0 && tgt <= 8) || (in.stage == 1 && (tgt == 12 || tgt >= 32));
	if (!known)
		return refuse_at(ins, "an export to a target of a kind this door does not read");
	struct Store
	{
		unsigned id, col;
		Value *v;
	};
	// The target must stand for an element at all; a single channel it does not name is another matter.
	{
		bool any = false;
		for (auto &e : in.outputs.elements)
			any = any || (in.stage == 0 && tgt == 8 ? (e.system_value == 65 || e.system_value == 67 || e.system_value == 68)
			              : in.stage == 0 ? (e.system_value == 64 && e.index == tgt)
			              : tgt == 12 ? e.system_value == 1
			                          : (e.system_value != 1 && e.shader_register == param_registers[tgt - 32]));
		if (!any)
			return refuse_at(ins, in.stage == 0 && tgt == 8 ? "an export of a depth the program's output list does not have"
			                      : in.stage == 0 ? "an export of a colour the program's output list does not have"
			                                      : "an export of a position the program's output list does not have");
	}
	std::vector<Store> stores;
	for (unsigned c = 0; c < 4; c++)
	{
		if (!(ins.exp.en & (1u << c)))
			continue;
		unsigned id = 0, col = 0;
		bool is_float = false;
		if (!output_element(ins, c, &id, &col, &is_float))
			continue;
		if (in.stage == 0 && !is_float)
			return refuse_at(ins, "an export to a colour or depth output that is not float: not yet");
		if (ins.exp.compr)
		{
			Value *packed = rv(ins.exp.src[c / 2]);
			Value *half = (c & 1) ? lshr(packed, c32(16)) : band(packed, c32(0xffff));
			stores.push_back({ id, col, dx(DXIL::Op::LegacyF16ToF32, t_f32(), nullptr, { half }) });
			continue;
		}
		Value *v = rv(ins.exp.src[c]);
		stores.push_back({ id, col, is_float ? as_f(v) : v });
	}
	BasicBlock *cont = nullptr;
	guard_begin(&cont);
	for (auto &s : stores)
		dx(DXIL::Op::StoreOutput, t_void(), s.v->getType(), { c32(s.id), c32(0), c32(s.col), s.v });
	guard_end(cont);
	// The export names the live pixels: a pixel whose lane is not live here is thrown away.
	if (in.stage == 0 && ins.exp.vm && exec_dynamic)
		dx(DXIL::Op::Discard, t_void(), nullptr, { icmp(Instruction::ICMP_EQ, zext(active()), c32(0)) });
	return true;
}

// ---------------------------------------------------------------------------------------------------- scalar ALU

bool Door::emit_sop2(const MInst &ins)
{
	unsigned op = ins.opcode;
	unsigned d = ins.dst.index;
	bool wide_logic = op == 11 || (op >= 15 && op <= 29 && op % 2 == 1);
	if (wide_logic)
	{
		Value *a = src64(ins.src[0]);
		Value *b = src64(ins.src[1]);
		if (!a || !b)
			return false;
		Value *r = nullptr;
		switch (op)
		{
		case 11: ws64(d, sel(get_scc(), a, b)); return true;
		case 15: r = band(a, b); break;
		case 17: r = bor(a, b); break;
		case 19: r = bxor(a, b); break;
		case 21: r = band(a, bnot(b)); break;
		case 23: r = bor(a, bnot(b)); break;
		case 25: r = bnot(band(a, b)); break;
		case 27: r = bnot(bor(a, b)); break;
		case 29: r = bnot(bxor(a, b)); break;
		default: return refuse_at(ins, "a scalar 64-bit operation this door does not read");
		}
		ws64(d, r);
		set_scc(nz(r));
		return true;
	}
	if (op == 31 || op == 33 || op == 35 || op == 41 || op == 42 || op == 37)
	{
		if (op == 37)
		{
			Value *a = src(ins.src[0]);
			Value *b = src(ins.src[1]);
			if (!a || !b)
				return false;
			Value *ones = sub(shl(c64(1), zext64(band(a, c32(63)))), c64(1));
			ws64(d, shl(ones, zext64(band(b, c32(63)))));
			return true;
		}
		Value *a = src64(ins.src[0]);
		Value *b = src(ins.src[1]);
		if (!a || !b)
			return false;
		Value *r = nullptr;
		if (op == 31)
			r = shl(a, zext64(band(b, c32(63))));
		else if (op == 33)
			r = lshr(a, zext64(band(b, c32(63))));
		else if (op == 35)
			r = ashr(a, zext64(band(b, c32(63))));
		else
		{
			Value *off = zext64(band(b, c32(63)));
			Value *width = zext64(band(lshr(b, c32(16)), c32(0x7f)));
			Value *shifted = lshr(a, off);
			Value *wide_enough = icmp(Instruction::ICMP_UGE, width, c64(64));
			Value *mask = sel(wide_enough, c64(~0ull), sub(shl(c64(1), band(width, c64(63))), c64(1)));
			r = band(shifted, mask);
			if (op == 42)
			{
				Value *sh = sub(c64(64), band(width, c64(127)));
				Value *small = icmp(Instruction::ICMP_ULT, width, c64(64));
				Value *signed_r = ashr(shl(r, band(sh, c64(63))), band(sh, c64(63)));
				r = sel(small, signed_r, r);
			}
			r = sel(icmp(Instruction::ICMP_EQ, width, c64(0)), c64(0), r);
		}
		ws64(d, r);
		set_scc(nz(r));
		return true;
	}

	Value *a = src(ins.src[0]);
	Value *b = src(ins.src[1]);
	if (!a || !b)
		return false;
	Value *r = nullptr;
	switch (op)
	{
	case 0:
		r = add(a, b);
		set_scc(icmp(Instruction::ICMP_ULT, r, a));
		break;
	case 1:
		r = sub(a, b);
		set_scc(icmp(Instruction::ICMP_ULT, a, b));
		break;
	case 2:
	case 3:
	{
		r = op == 2 ? add(a, b) : sub(a, b);
		// Signed overflow: the operands' signs agree (add) or differ (sub) and the result's sign differs from a.
		Value *sa = lshr(a, c32(31)), *sb = lshr(b, c32(31)), *sr = lshr(r, c32(31));
		Value *same = icmp(op == 2 ? Instruction::ICMP_EQ : Instruction::ICMP_NE, sa, sb);
		set_scc(b_and(same, icmp(Instruction::ICMP_NE, sa, sr)));
		break;
	}
	case 4:
	{
		Value *carry = zext(get_scc());
		Value *wide = add(add(zext64(a), zext64(b)), zext64(carry));
		r = lo32(wide);
		set_scc(nz(hi32(wide)));
		break;
	}
	case 5:
	{
		Value *borrow = zext(get_scc());
		Value *wide = sub(sub(zext64(a), zext64(b)), zext64(borrow));
		r = lo32(wide);
		set_scc(nz(hi32(wide)));
		break;
	}
	case 6: { Value *c = icmp(Instruction::ICMP_SLT, a, b); r = sel(c, a, b); set_scc(c); break; }
	case 7: { Value *c = icmp(Instruction::ICMP_ULT, a, b); r = sel(c, a, b); set_scc(c); break; }
	case 8: { Value *c = icmp(Instruction::ICMP_SGT, a, b); r = sel(c, a, b); set_scc(c); break; }
	case 9: { Value *c = icmp(Instruction::ICMP_UGT, a, b); r = sel(c, a, b); set_scc(c); break; }
	case 10:
		r = sel(get_scc(), a, b);
		if (d <= kLastSgpr && ins.src[0].kind == OperandKind::kSgpr && ins.src[1].kind == OperandKind::kSgpr &&
		    ins.src[0].index <= kLastSgpr && ins.src[1].index <= kLastSgpr)
		{
			Value *s0 = read_shadow(ins.src[0].index), *s1 = read_shadow(ins.src[1].index);
			Value *sh = sel(get_scc(), s0, s1);
			ws(d, r);
			write_shadow(d, sh);
			return true;
		}
		break;
	case 14: r = band(a, b); set_scc(nz(r)); break;
	case 16: r = bor(a, b); set_scc(nz(r)); break;
	case 18: r = bxor(a, b); set_scc(nz(r)); break;
	case 20: r = band(a, bnot(b)); set_scc(nz(r)); break;
	case 22: r = bor(a, bnot(b)); set_scc(nz(r)); break;
	case 24: r = bnot(band(a, b)); set_scc(nz(r)); break;
	case 26: r = bnot(bor(a, b)); set_scc(nz(r)); break;
	case 28: r = bnot(bxor(a, b)); set_scc(nz(r)); break;
	case 30: r = shl(a, band(b, c32(31))); set_scc(nz(r)); break;
	case 32: r = lshr(a, band(b, c32(31))); set_scc(nz(r)); break;
	case 34: r = ashr(a, band(b, c32(31))); set_scc(nz(r)); break;
	case 36: r = shl(sub(shl(c32(1), band(a, c32(31))), c32(1)), band(b, c32(31))); break;
	case 38: r = mul(a, b); break;
	case 39:
	case 40:
	{
		Value *off = band(b, c32(31));
		Value *width = band(lshr(b, c32(16)), c32(0x7f));
		Value *full = icmp(Instruction::ICMP_UGE, width, c32(32));
		Value *mask = sel(full, c32(~0u), sub(shl(c32(1), band(width, c32(31))), c32(1)));
		r = band(lshr(a, off), mask);
		if (op == 40)
		{
			Value *sh = band(sub(c32(32), width), c32(31));
			r = sel(full, r, ashr(shl(r, sh), sh));
		}
		r = sel(icmp(Instruction::ICMP_EQ, width, c32(0)), c32(0), r);
		set_scc(nz(r));
		break;
	}
	case 44:
	{
		Value *diff = sub(a, b);
		Value *neg = icmp(Instruction::ICMP_SLT, diff, c32(0));
		r = sel(neg, sub(c32(0), diff), diff);
		set_scc(nz(r));
		break;
	}
	case 46: case 47: case 48: case 49:
	{
		unsigned n = op - 45;
		Value *wide = add(shl(zext64(a), c64(n)), zext64(b));
		r = lo32(wide);
		set_scc(nz(hi32(wide)));
		break;
	}
	case 50: r = bor(band(a, c32(0xffff)), shl(b, c32(16))); break;
	case 51: r = bor(band(a, c32(0xffff)), band(b, c32(0xffff0000u))); break;
	case 52: r = bor(lshr(a, c32(16)), band(b, c32(0xffff0000u))); break;
	case 53: r = hi32(mul(zext64(a), zext64(b))); break;
	case 54: r = hi32(mul(sext64(a), sext64(b))); break;
	default:
		return refuse_at(ins, "a scalar operation this door does not read");
	}
	ws(d, r);
	return true;
}

bool Door::emit_sop1(const MInst &ins)
{
	unsigned op = ins.opcode;
	unsigned d = ins.dst.index;
	auto copy_shadow = [&](unsigned n) {
		for (unsigned i = 0; i < n; i++)
			if (ins.src[0].kind == OperandKind::kSgpr && ins.src[0].index + i <= kLastSgpr && d + i <= kLastSgpr)
				write_shadow(d + i, read_shadow(ins.src[0].index + i));
	};
	if (vertex_fetch_call(ins))
	{
		// The call to the input stage: nothing of it is carried out but what it comes back with.
		emit_vertex_inputs(false);
		return true;
	}
	switch (op)
	{
	case 3:
	{
		Value *a = src(ins.src[0]);
		if (!a)
			return false;
		ws(d, a);
		copy_shadow(1);
		return true;
	}
	case 4:
	{
		Value *a = src64(ins.src[0]);
		if (!a)
			return false;
		ws64(d, a);
		copy_shadow(2);
		return true;
	}
	case 5:
	case 6:
	{
		unsigned n = op == 6 ? 2 : 1;
		Value *c = get_scc();
		for (unsigned i = 0; i < n; i++)
		{
			Operand o = ins.src[0];
			if (o.kind == OperandKind::kSgpr || o.kind == OperandKind::kSpecialRegister)
				o.index += i;
			Value *a = (n == 2 && o.kind != OperandKind::kSgpr && o.kind != OperandKind::kSpecialRegister) ?
			               (i == 0 ? lo32(src64(ins.src[0])) : hi32(src64(ins.src[0]))) :
			               src(o);
			if (!a)
				return false;
			ws(d + i, sel(c, a, rs(d + i)));
		}
		return true;
	}
	case 7: { Value *a = src(ins.src[0]); if (!a) return false; Value *r = bnot(a); ws(d, r); set_scc(nz(r)); return true; }
	case 8: { Value *a = src64(ins.src[0]); if (!a) return false; Value *r = bnot(a); ws64(d, r); set_scc(nz(r)); return true; }
	case 9:
	case 10:
	{
		// Whole quad mode: a group of four lanes is all on when any of them is.
		Value *a = op == 10 ? src64(ins.src[0]) : src(ins.src[0]);
		if (!a)
			return false;
		bool w = op == 10;
		auto K = [&](uint64_t v) -> Value * { return w ? (Value *)c64(v) : (Value *)c32(uint32_t(v)); };
		Value *x = bor(a, lshr(a, K(1)));
		x = bor(x, lshr(x, K(2)));
		x = band(x, K(0x1111111111111111ull));
		x = bor(x, shl(x, K(1)));
		x = bor(x, shl(x, K(2)));
		if (w)
			ws64(d, x);
		else
			ws(d, x);
		set_scc(nz(x));
		return true;
	}
	case 11: { Value *a = src(ins.src[0]); if (!a) return false; ws(d, dx(DXIL::Op::Bfrev, t_i32(), t_i32(), { a })); return true; }
	case 12:
	{
		Value *a = src64(ins.src[0]);
		if (!a)
			return false;
		Value *lo = dx(DXIL::Op::Bfrev, t_i32(), t_i32(), { lo32(a) });
		Value *hi = dx(DXIL::Op::Bfrev, t_i32(), t_i32(), { hi32(a) });
		ws(d, hi);
		ws(d + 1, lo);
		return true;
	}
	case 13:
	case 15:
	{
		Value *a = src(ins.src[0]);
		if (!a)
			return false;
		Value *r = dx(DXIL::Op::Countbits, t_i32(), t_i32(), { op == 13 ? bnot(a) : a });
		ws(d, r);
		set_scc(nz(r));
		return true;
	}
	case 14:
	case 16:
	{
		Value *a = src64(ins.src[0]);
		if (!a)
			return false;
		if (op == 14)
			a = bnot(a);
		Value *r = add(dx(DXIL::Op::Countbits, t_i32(), t_i32(), { lo32(a) }),
		               dx(DXIL::Op::Countbits, t_i32(), t_i32(), { hi32(a) }));
		ws(d, r);
		set_scc(nz(r));
		return true;
	}
	case 17:
	case 19:
	{
		Value *a = src(ins.src[0]);
		if (!a)
			return false;
		ws(d, dx(DXIL::Op::FirstbitLo, t_i32(), t_i32(), { op == 17 ? bnot(a) : a }));
		return true;
	}
	case 18:
	case 20:
	{
		Value *a = src64(ins.src[0]);
		if (!a)
			return false;
		if (op == 18)
			a = bnot(a);
		Value *l = dx(DXIL::Op::FirstbitLo, t_i32(), t_i32(), { lo32(a) });
		Value *h = dx(DXIL::Op::FirstbitLo, t_i32(), t_i32(), { hi32(a) });
		Value *hv = sel(icmp(Instruction::ICMP_EQ, h, c32(~0u)), c32(~0u), add(h, c32(32)));
		ws(d, sel(icmp(Instruction::ICMP_EQ, l, c32(~0u)), hv, l));
		return true;
	}
	case 21:
	{
		// The first one from the top, counted from bit 31 (-1 for zero): DXIL's FirstbitHi counts the same way.
		Value *a = src(ins.src[0]);
		if (!a)
			return false;
		ws(d, dx(DXIL::Op::FirstbitHi, t_i32(), t_i32(), { a }));
		return true;
	}
	case 23:
	{
		Value *a = src(ins.src[0]);
		if (!a)
			return false;
		ws(d, dx(DXIL::Op::FirstbitSHi, t_i32(), t_i32(), { a }));
		return true;
	}
	case 25: { Value *a = src(ins.src[0]); if (!a) return false; ws(d, ashr(shl(a, c32(24)), c32(24))); return true; }
	case 26: { Value *a = src(ins.src[0]); if (!a) return false; ws(d, ashr(shl(a, c32(16)), c32(16))); return true; }
	case 27:
	case 29:
	{
		Value *a = src(ins.src[0]);
		if (!a)
			return false;
		Value *bit = shl(c32(1), band(a, c32(31)));
		Value *old = rs(d);
		ws(d, op == 27 ? band(old, bnot(bit)) : bor(old, bit));
		return true;
	}
	case 28:
	case 30:
	{
		Value *a = src(ins.src[0]);
		if (!a)
			return false;
		Value *bit = shl(c64(1), zext64(band(a, c32(63))));
		Value *old = rs64(d);
		ws64(d, op == 28 ? band(old, bnot(bit)) : bor(old, bit));
		return true;
	}
	case 52:
	{
		Value *a = src(ins.src[0]);
		if (!a)
			return false;
		Value *r = sel(icmp(Instruction::ICMP_SLT, a, c32(0)), sub(c32(0), a), a);
		ws(d, r);
		set_scc(nz(r));
		return true;
	}
	case 36: case 37: case 38: case 39: case 40: case 41: case 42: case 43:
	case 55: case 56: case 57: case 58:
	case 60: case 61: case 62: case 63: case 64: case 65: case 66: case 67:
	case 68: case 69: case 70: case 71:
	{
		bool b32 = op >= 60;
		unsigned kind = b32 ? (op <= 67 ? op - 60 : op - 68 + 8) : (op <= 43 ? op - 36 : op - 55 + 8);
		Value *a = b32 ? src(ins.src[0]) : src64(ins.src[0]);
		if (!a)
			return false;
		Value *exec = b32 ? rs(kExecLo) : rs64(kExecLo);
		Value *ne;
		bool wr = false;
		switch (kind)
		{
		case 0: ne = band(a, exec); break;
		case 1: ne = bor(a, exec); break;
		case 2: ne = bxor(a, exec); break;
		case 3: ne = band(a, bnot(exec)); break;
		case 4: ne = bor(a, bnot(exec)); break;
		case 5: ne = bnot(band(a, exec)); break;
		case 6: ne = bnot(bor(a, exec)); break;
		case 7: ne = bnot(bxor(a, exec)); break;
		case 8: ne = band(bnot(a), exec); break;
		case 9: ne = bor(bnot(a), exec); break;
		case 10: ne = band(bnot(a), exec); wr = true; break;
		case 11: ne = band(a, bnot(exec)); wr = true; break;
		default: return refuse_at(ins, "an EXEC operation this door does not read");
		}
		if (b32)
		{
			ws(d, wr ? ne : exec);
			ws(kExecLo, ne);
		}
		else
		{
			ws64(d, wr ? ne : exec);
			ws64(kExecLo, ne);
		}
		set_scc(nz(ne));
		return true;
	}
	case 44:
	case 45:
	{
		// Each group of four mask bits becomes one bit.
		bool w = op == 45;
		Value *a = w ? src64(ins.src[0]) : src(ins.src[0]);
		if (!a)
			return false;
		Value *r = w ? (Value *)c64(0) : (Value *)c32(0);
		unsigned groups = w ? 16 : 8;
		for (unsigned g = 0; g < groups; g++)
		{
			Value *nib = w ? band(lshr(a, c64(4 * g)), c64(0xf)) : band(lshr(a, c32(4 * g)), c32(0xf));
			Value *bit = w ? zext64(nz(nib)) : zext(nz(nib));
			r = bor(r, w ? shl(bit, c64(g)) : shl(bit, c32(g)));
		}
		if (w)
			ws64(d, r);
		else
			ws(d, r);
		set_scc(nz(r));
		return true;
	}
	case 59:
	{
		Value *a = src(ins.src[0]);
		if (!a)
			return false;
		Value *r = c64(0);
		Value *wa = zext64(a);
		for (unsigned i = 0; i < 32; i++)
		{
			Value *bit = band(lshr(wa, c64(i)), c64(1));
			r = bor(r, shl(bit, c64(2 * i)));
			r = bor(r, shl(bit, c64(2 * i + 1)));
		}
		ws64(d, r);
		return true;
	}
	case 31:
		// s_getpc_b64: the address of the program's own code. Compilers take it for the upper half of the
		// addresses they form from the 32-bit table registers; the door turns those addresses into handles and never
		// reads their upper half. The lower half here is the place in the program; a load from an address made from
		// it alone reaches no table and is refused at that load.
		ws(d, c32(ins.pc + 4));
		ws(d + 1, c32(0));
		return true;
	case 46: case 47: case 48: case 49: case 73:
		return refuse_at(ins, "a scalar move through M0 (registers chosen at run time)");
	default:
		return refuse_at(ins, "a scalar operation this door does not read");
	}
}

bool Door::emit_sopc(const MInst &ins)
{
	unsigned op = ins.opcode;
	if (op == 14 || op == 15)
	{
		Value *a = src64(ins.src[0]);
		Value *b = src(ins.src[1]);
		if (!a || !b)
			return false;
		Value *bit = band(lshr(a, zext64(band(b, c32(63)))), c64(1));
		set_scc(icmp(op == 14 ? Instruction::ICMP_EQ : Instruction::ICMP_NE, bit, c64(0)));
		return true;
	}
	if (op == 18 || op == 19)
	{
		Value *a = src64(ins.src[0]);
		Value *b = src64(ins.src[1]);
		if (!a || !b)
			return false;
		set_scc(icmp(op == 18 ? Instruction::ICMP_EQ : Instruction::ICMP_NE, a, b));
		return true;
	}
	Value *a = src(ins.src[0]);
	Value *b = src(ins.src[1]);
	if (!a || !b)
		return false;
	static const Instruction::Predicate preds[12] = {
		Instruction::ICMP_EQ, Instruction::ICMP_NE, Instruction::ICMP_SGT, Instruction::ICMP_SGE,
		Instruction::ICMP_SLT, Instruction::ICMP_SLE, Instruction::ICMP_EQ, Instruction::ICMP_NE,
		Instruction::ICMP_UGT, Instruction::ICMP_UGE, Instruction::ICMP_ULT, Instruction::ICMP_ULE
	};
	if (op < 12)
	{
		set_scc(icmp(preds[op], a, b));
		return true;
	}
	if (op == 12 || op == 13)
	{
		Value *bit = band(lshr(a, band(b, c32(31))), c32(1));
		set_scc(icmp(op == 12 ? Instruction::ICMP_EQ : Instruction::ICMP_NE, bit, c32(0)));
		return true;
	}
	return refuse_at(ins, "a scalar compare this door does not read");
}

bool Door::emit_sopk(const MInst &ins)
{
	unsigned op = ins.opcode;
	unsigned d = ins.dst.index;
	uint32_t simm = uint32_t(sext16(ins.immediate));
	uint32_t uimm = ins.immediate & 0xffff;
	static const Instruction::Predicate preds[12] = {
		Instruction::ICMP_EQ, Instruction::ICMP_NE, Instruction::ICMP_SGT, Instruction::ICMP_SGE,
		Instruction::ICMP_SLT, Instruction::ICMP_SLE, Instruction::ICMP_EQ, Instruction::ICMP_NE,
		Instruction::ICMP_UGT, Instruction::ICMP_UGE, Instruction::ICMP_ULT, Instruction::ICMP_ULE
	};
	switch (op)
	{
	case 0: ws(d, c32(simm)); return true;
	case 1: return true;  // s_version: no effect
	case 2: ws(d, sel(get_scc(), c32(simm), rs(d))); return true;
	case 3: case 4: case 5: case 6: case 7: case 8:
		set_scc(icmp(preds[op - 3], rs(d), c32(simm)));
		return true;
	case 9: case 10: case 11: case 12: case 13: case 14:
		set_scc(icmp(preds[op - 3], rs(d), c32(uimm)));
		return true;
	case 15:
	{
		Value *a = rs(d);
		Value *r = add(a, c32(simm));
		Value *sa = lshr(a, c32(31)), *sr = lshr(r, c32(31));
		Value *same = icmp(Instruction::ICMP_EQ, sa, c32(simm >> 31));
		set_scc(b_and(same, icmp(Instruction::ICMP_NE, sa, sr)));
		ws(d, r);
		return true;
	}
	case 16: ws(d, mul(rs(d), c32(simm))); return true;
	case 23: case 24: case 25: case 26: return true;  // waits
	case 19: case 21:
	{
		// Writing a hardware register: the floating-point mode (register 1) changes rounding and denormals only.
		// The flat-scratch base (registers 20 and 21, FLAT_SCR_LO / HI in AMD's public register list for RDNA 2):
		// where the shader's private scratch memory starts. On the PC the graphics driver gives each shader its
		// scratch memory and sets its place itself, so the PC shader carries nothing for it - the answer the weave's
		// drawing translator gives since 2026-12-01 (its store: every drawing shader that writes a hardware register
		// sets register 20 to 0). ExCorvus, 2026-12-01: "yes, i agree". A read or write of scratch memory is its own
		// instruction. Any other register is refused, named.
		unsigned hwreg = ins.immediate & 0x3f;
		if (hwreg == 1 || hwreg == 20 || hwreg == 21)
			return true;
		char text[96];
		snprintf(text, sizeof(text), "a write to hardware register %u (not the floating-point mode or the flat-scratch base)",
		         hwreg);
		return refuse_at(ins, text);
	}
	case 18: return refuse_at(ins, "a read of a hardware register");
	default: return refuse_at(ins, "a scalar operation with a constant this door does not read");
	}
}

bool Door::emit_sopp(const MInst &ins)
{
	switch (ins.opcode)
	{
	case 0: case 3: case 12: case 14: case 15: case 19: case 20: case 21: case 22: case 32: case 33: case 34: case 35:
	case 36: case 37: case 40:
		return true;  // waits, hints, priorities and modes: nothing to do on the PC
	case 1: case 27: case 30: case 2: case 4: case 5: case 6: case 7: case 8: case 9:
		return true;  // the block's end does it
	case 31:
		return true;
	case 10:
		// s_barrier: every wave of the group waits here. On the hardware the program's own waits before it make
		// its writes visible; here the barrier itself orders the group's shared memory and the buffers and images.
		dx(DXIL::Op::Barrier, t_void(), nullptr,
		   { c32(DXIL::SyncThreadGroup | DXIL::AccessGroupShared | DXIL::AccessUAVGlobal) });
		return true;
	case 16: case 17: return refuse_at(ins, "a message to the hardware (s_sendmsg)");
	case 11: case 13: case 18: return refuse_at(ins, "a stop of the wave (kill, halt or trap)");
	default: return refuse_at(ins, "a program-flow instruction this door does not read");
	}
}

// ---------------------------------------------------------------------------------------------------- scalar memory

bool Door::emit_smem(const MInst &ins)
{
	unsigned op = ins.opcode;
	bool buffer = op >= 8 && op <= 12;
	if (!(op <= 4 || buffer))
	{
		if (op == 0x28 || op == 0x29 || op == 0x26 || op == 0x27)
			return true;  // cache hints
		return refuse_at(ins, "a scalar memory operation other than a load");
	}
	unsigned n = buffer ? (1u << (op - 8)) : (1u << op);
	unsigned base = ins.smem.sbase * 2;
	int32_t imm = int32_t(ins.smem.offset << 11) >> 11;  // 21-bit signed
	Value *soff = ins.smem.soffset == kNull ? (Value *)c32(0) : rs(ins.smem.soffset);
	unsigned d = ins.smem.sdst;
	if (d + n - 1 > kLastSgpr && !(d == kVccLo && n <= 2))
		return refuse_at(ins, "a scalar load into registers past the ordinary ones");

	if (buffer)
	{
		Value *h = nullptr;
		Value *base_off = nullptr;
		DXIL::ResourceType cls;
		if (!descriptor_handle(ins, base, 4, 2, DXIL::ResourceKind::CBuffer, &h, &cls, &base_off))
			return false;
		Value *at = add(add(base_off, c32(uint32_t(imm))), soff);
		at = band(at, c32(~3u));
		for (unsigned i = 0; i < n; i++)
		{
			Value *word;
			Value *byte = add(at, c32(4 * i));
			if (cls == DXIL::ResourceType::CBV)
				word = cbuffer_word(h, byte);
			else
			{
				Value *v = dx(DXIL::Op::BufferLoad, t_v4(t_i32()), t_v4(t_i32()), { h, byte, UndefValue::get(t_i32()) });
				word = extract(v, 0, t_i32());
			}
			ws(d + i, word);
		}
		return true;
	}

	const Fact &f = facts[base <= kLastSgpr ? base : 0];
	if (base > kLastSgpr)
		return refuse_at(ins, "a scalar load from an address in special registers");
	Value *at = add(add(rs(base), c32(uint32_t(imm))), soff);
	if (f.kind == FactKind::Table || f.kind == FactKind::Heap)
	{
		// Descriptors: each register gets the place it came from (32 bytes to a place), in a table or in the
		// resource heap.
		for (unsigned i = 0; i < n; i++)
		{
			Value *place = lshr(add(at, c32(4 * i)), c32(5));
			ws(d + i, c32(0));
			write_shadow(d + i, place);
		}
		return true;
	}
	if (f.kind == FactKind::SamplerTable)
	{
		for (unsigned i = 0; i < n; i++)
		{
			Value *place = lshr(add(at, c32(4 * i)), c32(4));
			ws(d + i, c32(0));
			write_shadow(d + i, place);
		}
		return true;
	}
	if (f.kind == FactKind::RootBuffer)
	{
		auto *entry = second_table_entry(f.root_reg, 0, 1);
		if (!entry)
			return refuse_at(ins, "a scalar load from a root buffer whose class the shader's table does not say");
		uint8_t cls = entry->resource_class;
		DXIL::ResourceType t = cls == 2 ? DXIL::ResourceType::CBV : cls == 3 ? DXIL::ResourceType::UAV :
		                                                                       DXIL::ResourceType::SRV;
		DXIL::ResourceKind k = t == DXIL::ResourceType::CBV ? DXIL::ResourceKind::CBuffer : DXIL::ResourceKind::RawBuffer;
		uint32_t r = range(t, k, f.space, 0, 1);
		Value *h = handle(t, r, c32(0));
		at = band(at, c32(~3u));
		for (unsigned i = 0; i < n; i++)
		{
			Value *byte = add(at, c32(4 * i));
			Value *word;
			if (t == DXIL::ResourceType::CBV)
				word = cbuffer_word(h, byte);
			else
				word = extract(dx(DXIL::Op::BufferLoad, t_v4(t_i32()), t_v4(t_i32()), { h, byte, UndefValue::get(t_i32()) }), 0,
				               t_i32());
			ws(d + i, word);
		}
		return true;
	}
	if (f.kind == FactKind::Conflict)
		return refuse_at(ins, "a scalar load from an address that differs by path");
	return refuse_at(ins, "a scalar load from an address the door cannot trace to a root parameter");
}

// ---------------------------------------------------------------------------------------------------- vector ALU

// DPP: which lane src0 is read from, and whether this lane writes at all.
struct DppRead
{
	Value *src_lane = nullptr;
	Value *valid = nullptr;  // the source lane is inside the row
};

bool Door::emit_vop(const MInst &ins)
{
	if (ins.format == WalkFormat::kVop3p)
	{
		// The three mix multiply-adds (LLVM's public description of this generation, VOP3PInstructions.td:
		// 0x20 v_fma_mix_f32, 0x21 v_fma_mixlo_f16, 0x22 v_fma_mixhi_f16): a * b + c in 32-bit float, each source
		// either a 32-bit float or, when its op_sel_hi bit is set, a 16-bit float taken from the low half or (its
		// op_sel bit) the high half and widened. In these instructions neg_hi is "absolute" and neg_lo "negate",
		// the negate applied last. The result is a 32-bit float (0x20), or narrowed to 16 bits into the low
		// (0x21) or the high (0x22) half of the destination, whose other half is kept.
		if (ins.opcode < 0x20 || ins.opcode > 0x22)
			return refuse_at(ins, "a packed 16-bit vector operation");
		const unsigned sel = ins.vop3.op_sel & 7u;
		const unsigned sel_hi = (ins.vop3.omod_or_opsel_hi & 3u) | ((ins.vop3.op_sel & 8u) ? 4u : 0u);
		Value *f[3];
		for (unsigned i = 0; i < 3; i++)
		{
			Value *w = src(ins.src[i]);
			if (!w)
				return false;
			Value *v;
			if (sel_hi & (1u << i))
				v = dx(DXIL::Op::LegacyF16ToF32, t_f32(), nullptr,
				       { (sel & (1u << i)) ? lshr(w, c32(16)) : band(w, c32(0xffff)) });
			else
				v = as_f(w);
			if (ins.vop3.abs_or_neg_hi & (1u << i))
				v = dx(DXIL::Op::FAbs, t_f32(), t_f32(), { v });
			if (ins.vop3.neg & (1u << i))
				v = emit(ctx.construct<UnaryOperator>(UnaryOperator::UnaryOps::FNeg, v));
			f[i] = v;
		}
		Value *r = dx(DXIL::Op::Fma, t_f32(), t_f32(), { f[0], f[1], f[2] });
		if (ins.vop3.clamp)
			r = dx(DXIL::Op::Saturate, t_f32(), t_f32(), { r });
		const unsigned d = ins.dst.index;
		if (ins.opcode == 0x20)
		{
			wv(d, as_i(r));
			return true;
		}
		Value *h = band(dx(DXIL::Op::LegacyF32ToF16, t_i32(), nullptr, { r }), c32(0xffff));
		Value *old = rv(d);
		wv(d, ins.opcode == 0x22 ? bor(band(old, c32(0xffff)), shl(h, c32(16))) : bor(band(old, c32(0xffff0000u)), h));
		return true;
	}

	unsigned op3 = ins.format == WalkFormat::kVop1 ? 0x180 + ins.opcode :
	               ins.format == WalkFormat::kVop2 ? 0x100 + ins.opcode :
	                                                 ins.opcode;
	bool vop3 = ins.format == WalkFormat::kVop3;
	Operand ops[3] = { ins.src[0], ins.src[1], ins.src[2] };

	// DPP and SDWA: the second word carries src0 and how it is taken.
	bool dpp16 = false, dpp8 = false, sdwa = false;
	uint32_t ext = 0;
	if (!vop3 && ins.src[0].kind == OperandKind::kInline && ins.has_constant_word)
	{
		unsigned code0 = ins.src[0].index;
		ext = ins.constant_word;
		if (code0 == kDpp16)
			dpp16 = true;
		else if (code0 == kDpp8 || code0 == kDpp8Fi)
			dpp8 = true;
		else if (code0 == kSdwa)
			sdwa = true;
		if (dpp16 || dpp8)
		{
			ops[0].kind = OperandKind::kVgpr;
			ops[0].index = ext & 0xff;
		}
		if (sdwa)
		{
			ops[0].kind = ((ext >> 23) & 1) ? OperandKind::kSgpr : OperandKind::kVgpr;
			ops[0].index = ext & 0xff;
			if (ops[0].kind == OperandKind::kSgpr && ops[0].index > kLastSgpr)
				ops[0].kind = OperandKind::kSpecialRegister;
		}
	}

	Value *s[3] = { nullptr, nullptr, nullptr };
	unsigned count = ins.source_count;
	// The VOP2 forms with an implicit third value.
	for (unsigned i = 0; i < count && i < 3; i++)
	{
		bool wide = false;
		unsigned k = op3 & 0xff;
		if (op3 < 0x100 && vopc_source_is_64(k, i))
			wide = true;
		if ((op3 == 0x2ff || op3 == 0x300 || op3 == 0x301) && i == 1)
			wide = true;
		if ((op3 == 0x176 || op3 == 0x177) && i == 2)
			wide = true;
		if ((op3 == 0x101 || (op3 >= 0x128 && op3 <= 0x12a)) && i == 2)
			continue;  // a lane mask, read by its user
		if (wide)
		{
			s[i] = src64(ops[i]);
			if (!s[i])
				return false;
			continue;
		}
		s[i] = src(ops[i]);
		if (!s[i])
			return false;
	}

	if (dpp16 || dpp8)
	{
		// src0 comes from another lane of the subgroup.
		Value *src_lane = nullptr;
		Value *valid = cb(true);
		Value *in_row = band(lane, c32(15));
		Value *row_base = band(lane, c32(~15u));
		bool bound_ctrl = false, fi = false;
		uint32_t row_mask = 0xf, bank_mask = 0xf;
		if (dpp8)
		{
			Value *idx = band(lane, c32(7));
			Value *selv = band(lshr(c32(ext >> 8), mul(idx, c32(3))), c32(7));
			src_lane = bor(band(lane, c32(~7u)), selv);
			fi = ins.src[0].index == kDpp8Fi;
		}
		else
		{
			unsigned ctrl = (ext >> 8) & 0x1ff;
			fi = (ext >> 18) & 1;
			bound_ctrl = (ext >> 19) & 1;
			bank_mask = (ext >> 24) & 0xf;
			row_mask = (ext >> 28) & 0xf;
			if (ctrl <= 0xff)
			{
				Value *q = band(lane, c32(3));
				Value *selv = band(lshr(c32(ctrl), mul(q, c32(2))), c32(3));
				src_lane = bor(band(lane, c32(~3u)), selv);
			}
			else if (ctrl >= 0x101 && ctrl <= 0x10f)
			{
				unsigned nsh = ctrl - 0x100;
				Value *pos = add(in_row, c32(nsh));
				valid = icmp(Instruction::ICMP_ULT, pos, c32(16));
				src_lane = add(row_base, band(pos, c32(15)));
			}
			else if (ctrl >= 0x111 && ctrl <= 0x11f)
			{
				unsigned nsh = ctrl - 0x110;
				valid = icmp(Instruction::ICMP_UGE, in_row, c32(nsh));
				src_lane = add(row_base, band(sub(in_row, c32(nsh)), c32(15)));
			}
			else if (ctrl >= 0x121 && ctrl <= 0x12f)
			{
				unsigned nsh = ctrl - 0x120;
				src_lane = add(row_base, band(sub(in_row, c32(nsh)), c32(15)));
			}
			else if (ctrl == 0x140)
				src_lane = add(row_base, sub(c32(15), in_row));
			else if (ctrl == 0x141)
				src_lane = add(band(lane, c32(~7u)), sub(c32(7), band(lane, c32(7))));
			else if (ctrl >= 0x150 && ctrl <= 0x15f)
				src_lane = add(row_base, c32(ctrl - 0x150));
			else if (ctrl >= 0x160 && ctrl <= 0x16f)
				src_lane = add(row_base, bxor(in_row, c32(ctrl - 0x160)));
			else
				return refuse_at(ins, "a DPP lane pattern this door does not read");
		}
		Value *fetched = xbox("xbox.ReadLane.i32", t_i32(), { s[0], src_lane });
		// A source lane whose bit is clear gives nothing (EXEC also holds a wave that is not full from the start).
		if (!fi)
		{
			Value *src_active = nz(band(lshr(sel(icmp(Instruction::ICMP_ULT, src_lane, c32(32)), rs(kExecLo), rs(kExecHi)),
			                                 band(src_lane, c32(31))),
			                            c32(1)));
			valid = b_and(valid, src_active);
		}
		Value *write_lane = cb(true);
		if (row_mask != 0xf || bank_mask != 0xf)
		{
			Value *row = band(lshr(lane, c32(4)), c32(3));
			Value *bank = band(lshr(lane, c32(2)), c32(3));
			Value *row_on = nz(band(lshr(c32(row_mask), row), c32(1)));
			Value *bank_on = nz(band(lshr(c32(bank_mask), bank), c32(1)));
			write_lane = b_and(row_on, bank_on);
		}
		if (bound_ctrl)
			s[0] = sel(valid, fetched, c32(0));
		else
		{
			s[0] = fetched;
			write_lane = b_and(write_lane, valid);
		}
		// The DPP word's own modifiers on src0 and src1 (floats).
		bool neg0 = dpp16 && ((ext >> 20) & 1), abs0 = dpp16 && ((ext >> 21) & 1);
		bool neg1 = dpp16 && ((ext >> 22) & 1), abs1 = dpp16 && ((ext >> 23) & 1);
		if (abs0)
			s[0] = band(s[0], c32(0x7fffffff));
		if (neg0)
			s[0] = bxor(s[0], c32(0x80000000u));
		if (s[1] && abs1)
			s[1] = band(s[1], c32(0x7fffffff));
		if (s[1] && neg1)
			s[1] = bxor(s[1], c32(0x80000000u));
		// A lane that does not write keeps its destination: a select on the destination's old value.
		if (ins.format == WalkFormat::kVopc)
			return refuse_at(ins, "a compare taking its operand from another lane");
		unsigned dst = ins.dst.index;
		Value *old = rv(dst);
		// Run the operation with the lane's own exec, then keep the old value where the lane does not write.
		if (!valu(ins, op3, s, ops, dst, false, 0, false))
			return false;
		if (!(isa<ConstantInt>(write_lane) && cast<ConstantInt>(write_lane)->getUniqueInteger().getZExtValue() == 1))
		{
			Value *now = rv(dst);
			wv_raw(dst, sel(write_lane, now, old));
		}
		return true;
	}

	if (sdwa)
	{
		// Byte or word selection of the sources, and of the part of the destination written.
		auto pick = [&](Value *v, unsigned selv, bool sx) -> Value * {
			if (selv <= 3)
			{
				Value *x = band(lshr(v, c32(8 * selv)), c32(0xff));
				return sx ? ashr(shl(x, c32(24)), c32(24)) : x;
			}
			if (selv <= 5)
			{
				Value *x = band(lshr(v, c32(16 * (selv - 4))), c32(0xffff));
				return sx ? ashr(shl(x, c32(16)), c32(16)) : x;
			}
			return v;
		};
		unsigned sel0 = (ext >> 16) & 7, sel1 = (ext >> 24) & 7;
		bool sx0 = (ext >> 19) & 1, sx1 = (ext >> 27) & 1;
		bool neg0 = (ext >> 20) & 1, abs0 = (ext >> 21) & 1, neg1 = (ext >> 28) & 1, abs1 = (ext >> 29) & 1;
		if (ins.format == WalkFormat::kVop2 && ((ext >> 31) & 1))
		{
			ops[1].kind = OperandKind::kSgpr;
			s[1] = src(ops[1]);
			if (!s[1])
				return false;
		}
		s[0] = pick(s[0], sel0, sx0);
		if (s[1])
			s[1] = pick(s[1], sel1, sx1);
		if (abs0)
			s[0] = band(s[0], c32(0x7fffffff));
		if (neg0)
			s[0] = bxor(s[0], c32(0x80000000u));
		if (s[1] && abs1)
			s[1] = band(s[1], c32(0x7fffffff));
		if (s[1] && neg1)
			s[1] = bxor(s[1], c32(0x80000000u));
		if (ins.format == WalkFormat::kVopc)
		{
			unsigned sdst = (ext >> 15) & 1 ? ((ext >> 8) & 0x7f) : kVccLo;
			return valu(ins, op3, s, ops, 0, true, sdst, false);
		}
		unsigned dst_sel = (ext >> 8) & 7, dst_unused = (ext >> 11) & 3;
		if (((ext >> 13) & 1) || ((ext >> 14) & 3))
			return refuse_at(ins, "an SDWA clamp or output modifier");
		unsigned dst = ins.dst.index;
		Value *old = rv(dst);
		if (!valu(ins, op3, s, ops, dst, false, 0, false))
			return false;
		if (dst_sel != 6)
		{
			Value *now = rv(dst);
			unsigned shift = dst_sel <= 3 ? 8 * dst_sel : 16 * (dst_sel - 4);
			uint32_t field = dst_sel <= 3 ? 0xffu : 0xffffu;
			Value *part = shl(band(now, c32(field)), c32(shift));
			Value *rest;
			if (dst_unused == 2)
				rest = band(old, c32(~(field << shift)));
			else if (dst_unused == 1)
			{
				// Sign of the written part fills the bits above it; below it, zeros.
				unsigned top = shift + (dst_sel <= 3 ? 8 : 16);
				Value *sign = band(lshr(now, c32(dst_sel <= 3 ? 7 : 15)), c32(1));
				uint32_t above = top >= 32 ? 0 : (~0u << top);
				rest = sel(nz(sign), c32(above), c32(0));
			}
			else
				rest = c32(0);
			wv_raw(dst, bor(part, rest));
		}
		return true;
	}

	unsigned dst = ins.has_destination ? ins.dst.index : 0;
	bool sdst_valid = false;
	unsigned sdst = 0;
	if (ins.format == WalkFormat::kVopc)
	{
		sdst_valid = true;
		sdst = kVccLo;
	}
	else if (vop3 && op3 < 0x100)
	{
		sdst_valid = true;
		sdst = ins.dst.index;
	}
	return valu(ins, op3, s, ops, dst, sdst_valid, sdst, vop3);
}

// One vector operation in the VOP3 numbering. s[] holds the sources (32-bit words, or 64-bit values for the
// wide operands); the lane mask operands are read here.
bool Door::valu(const MInst &ins, unsigned op3, Value *s[3], const Operand ops[3], unsigned dst, bool sdst_valid,
                unsigned sdst, bool vop3)
{
	uint8_t absm = vop3 ? ins.vop3.abs_or_neg_hi : 0;
	uint8_t negm = vop3 ? ins.vop3.neg : 0;
	bool clamp = vop3 && ins.vop3.clamp;
	uint8_t omod = vop3 ? ins.vop3.omod_or_opsel_hi : 0;
	uint8_t opsel = vop3 ? ins.vop3.op_sel : 0;

	auto fsrc = [&](int i) -> Value * {
		Value *v = as_f(s[i]);
		if (absm & (1 << i))
			v = dx(DXIL::Op::FAbs, t_f32(), t_f32(), { v });
		if (negm & (1 << i))
			v = emit(ctx.construct<UnaryOperator>(UnaryOperator::UnaryOps::FNeg, v));
		return v;
	};
	auto fout = [&](Value *f) -> Value * {
		if (omod == 1)
			f = emit(ctx.construct<BinaryOperator>(f, cf(2.0f), Instruction::FMul));
		else if (omod == 2)
			f = emit(ctx.construct<BinaryOperator>(f, cf(4.0f), Instruction::FMul));
		else if (omod == 3)
			f = emit(ctx.construct<BinaryOperator>(f, cf(0.5f), Instruction::FMul));
		if (clamp)
			f = dx(DXIL::Op::Saturate, t_f32(), t_f32(), { f });
		return as_i(f);
	};
	auto fbin = [&](Instruction::BinaryOps o, Value *a, Value *b) { return emit(ctx.construct<BinaryOperator>(a, b, o)); };
	auto d1 = [&](DXIL::Op o, Value *a) { return dx(o, t_f32(), t_f32(), { a }); };
	auto d2 = [&](DXIL::Op o, Value *a, Value *b) { return dx(o, t_f32(), t_f32(), { a, b }); };
	auto i2 = [&](DXIL::Op o, Value *a, Value *b) { return dx(o, t_i32(), t_i32(), { a, b }); };
	auto put = [&](Value *v) { wv(dst, v); return true; };
	auto half_lo = [&](Value *v, int i) -> Value * {
		// The 16-bit operand: the high half when op_sel says so.
		if (opsel & (1 << i))
			return lshr(v, c32(16));
		return band(v, c32(0xffff));
	};
	auto h2f = [&](Value *v16) { return dx(DXIL::Op::LegacyF16ToF32, t_f32(), nullptr, { v16 }); };
	auto f2h = [&](Value *f) { return dx(DXIL::Op::LegacyF32ToF16, t_i32(), nullptr, { f }); };
	auto put16 = [&](Value *v16) {
		// GFX10: a 16-bit result goes into one half; the other half is kept.
		Value *old = rv(dst);
		Value *r;
		if (opsel & 8)
			r = bor(band(old, c32(0xffff)), shl(band(v16, c32(0xffff)), c32(16)));
		else
			r = bor(band(old, c32(0xffff0000u)), band(v16, c32(0xffff)));
		wv(dst, r);
		return true;
	};
	auto fsrc16 = [&](int i) -> Value * {
		Value *v = h2f(half_lo(s[i], i));
		if (absm & (1 << i))
			v = dx(DXIL::Op::FAbs, t_f32(), t_f32(), { v });
		if (negm & (1 << i))
			v = emit(ctx.construct<UnaryOperator>(UnaryOperator::UnaryOps::FNeg, v));
		return v;
	};
	auto fout16 = [&](Value *f) -> Value * {
		if (omod == 1)
			f = fbin(Instruction::FMul, f, cf(2.0f));
		else if (omod == 2)
			f = fbin(Instruction::FMul, f, cf(4.0f));
		else if (omod == 3)
			f = fbin(Instruction::FMul, f, cf(0.5f));
		if (clamp)
			f = dx(DXIL::Op::Saturate, t_f32(), t_f32(), { f });
		return f2h(f);
	};
	auto mask_operand = [&]() -> Operand {
		if (vop3)
			return ops[2];
		Operand vcc;
		vcc.kind = OperandKind::kSpecialRegister;
		vcc.index = kVccLo;
		return vcc;
	};
	auto carry_out_reg = [&]() -> unsigned { return vop3 ? ins.vop3.scalar_result : kVccLo; };

	// ---- compares
	if (op3 < 0x100)
	{
		unsigned k = op3;
		bool cmpx = (k & 0x10) != 0;
		unsigned base = k & ~0x10u;
		Value *cond = nullptr;
		auto fcmp_by = [&](unsigned c, Value *a, Value *b) -> Value * {
			// F, LT, EQ, LE, GT, LG, GE, O, U, NGE, NLG, NGT, NLE, NEQ, NLT, TRU
			static const Instruction::Predicate p[16] = {
				Instruction::FCMP_FALSE, Instruction::FCMP_OLT, Instruction::FCMP_OEQ, Instruction::FCMP_OLE,
				Instruction::FCMP_OGT, Instruction::FCMP_ONE, Instruction::FCMP_OGE, Instruction::FCMP_ORD,
				Instruction::FCMP_UNO, Instruction::FCMP_ULT, Instruction::FCMP_UEQ, Instruction::FCMP_ULE,
				Instruction::FCMP_UGT, Instruction::FCMP_UNE, Instruction::FCMP_UGE, Instruction::FCMP_TRUE
			};
			if (c == 0)
				return cb(false);
			if (c == 15)
				return cb(true);
			if (c == 7)
				return b_and(fcmp(Instruction::FCMP_OEQ, a, a), fcmp(Instruction::FCMP_OEQ, b, b));
			if (c == 8)
				return b_or(fcmp(Instruction::FCMP_UNE, a, a), fcmp(Instruction::FCMP_UNE, b, b));
			return fcmp(p[c], a, b);
		};
		auto icmp_by = [&](unsigned c, Value *a, Value *b, bool is_signed) -> Value * {
			// F, LT, EQ, LE, GT, NE, GE, T
			switch (c)
			{
			case 0: return cb(false);
			case 1: return icmp(is_signed ? Instruction::ICMP_SLT : Instruction::ICMP_ULT, a, b);
			case 2: return icmp(Instruction::ICMP_EQ, a, b);
			case 3: return icmp(is_signed ? Instruction::ICMP_SLE : Instruction::ICMP_ULE, a, b);
			case 4: return icmp(is_signed ? Instruction::ICMP_SGT : Instruction::ICMP_UGT, a, b);
			case 5: return icmp(Instruction::ICMP_NE, a, b);
			case 6: return icmp(is_signed ? Instruction::ICMP_SGE : Instruction::ICMP_UGE, a, b);
			default: return cb(true);
			}
		};
		if (base <= 0x0f)
			cond = fcmp_by(base, fsrc(0), fsrc(1));
		else if (base >= 0x80 && base <= 0x87)
			cond = icmp_by(base - 0x80, s[0], s[1], true);
		else if (base >= 0xc0 && base <= 0xc7)
			cond = icmp_by(base - 0xc0, s[0], s[1], false);
		else if (base >= 0xa0 && base <= 0xa7)
			cond = icmp_by(base - 0xa0, s[0], s[1], true);
		else if (base >= 0xe0 && base <= 0xe7)
			cond = icmp_by(base - 0xe0, s[0], s[1], false);
		else if (base == 0x88)
		{
			// v_cmp_class_f32: which kinds of float the value is, by the mask in src1.
			Value *x = fsrc(0);
			Value *bits = as_i(x);
			Value *m = s[1];
			Value *is_nan = fcmp(Instruction::FCMP_UNO, x, x);
			Value *quiet = nz(band(bits, c32(0x00400000)));
			Value *neg = nz(band(bits, c32(0x80000000u)));
			Value *expo = band(lshr(bits, c32(23)), c32(0xff));
			Value *mant = band(bits, c32(0x7fffff));
			Value *is_inf = b_and(icmp(Instruction::ICMP_EQ, expo, c32(0xff)), icmp(Instruction::ICMP_EQ, mant, c32(0)));
			Value *is_zero = icmp(Instruction::ICMP_EQ, band(bits, c32(0x7fffffff)), c32(0));
			Value *is_den = b_and(icmp(Instruction::ICMP_EQ, expo, c32(0)), icmp(Instruction::ICMP_NE, mant, c32(0)));
			Value *is_norm = b_and(icmp(Instruction::ICMP_NE, expo, c32(0)), icmp(Instruction::ICMP_NE, expo, c32(0xff)));
			Value *pos = b_not(neg);
			Value *kinds[10] = {
				b_and(is_nan, b_not(quiet)), b_and(is_nan, quiet), b_and(is_inf, neg), b_and(is_norm, neg),
				b_and(is_den, neg), b_and(is_zero, neg), b_and(is_zero, pos), b_and(is_den, pos),
				b_and(is_norm, pos), b_and(is_inf, pos)
			};
			cond = cb(false);
			for (unsigned i = 0; i < 10; i++)
				cond = b_or(cond, b_and(kinds[i], nz(band(m, c32(1u << i)))));
		}
		else if (base == 0x8f)
		{
			// v_cmp_class_f16 (and v_cmpx_class_f16, 0x9f), as LLVM's public AMDGPU description numbers them for GFX10
			// (VOPCInstructions.td): the same ten kinds as v_cmp_class_f32, read from the 16-bit value's own bits (the
			// half op_sel names), so that a 16-bit denormal stays one: sign 0x8000, 5 exponent bits, quiet bit 0x200,
			// 10 mantissa bits. Its abs and neg modifiers act on the sign bit.
			Value *bits = half_lo(s[0], 0);
			if (absm & 1)
				bits = band(bits, c32(0x7fff));
			if (negm & 1)
				bits = bxor(bits, c32(0x8000));
			Value *m = s[1];
			Value *neg = nz(band(bits, c32(0x8000)));
			Value *expo = band(lshr(bits, c32(10)), c32(0x1f));
			Value *mant = band(bits, c32(0x3ff));
			Value *exp_max = icmp(Instruction::ICMP_EQ, expo, c32(0x1f));
			Value *mant_zero = icmp(Instruction::ICMP_EQ, mant, c32(0));
			Value *is_nan = b_and(exp_max, b_not(mant_zero));
			Value *quiet = nz(band(bits, c32(0x200)));
			Value *is_inf = b_and(exp_max, mant_zero);
			Value *exp_zero = icmp(Instruction::ICMP_EQ, expo, c32(0));
			Value *is_zero = b_and(exp_zero, mant_zero);
			Value *is_den = b_and(exp_zero, b_not(mant_zero));
			Value *is_norm = b_and(b_not(exp_zero), b_not(exp_max));
			Value *pos = b_not(neg);
			Value *kinds[10] = {
				b_and(is_nan, b_not(quiet)), b_and(is_nan, quiet), b_and(is_inf, neg), b_and(is_norm, neg),
				b_and(is_den, neg), b_and(is_zero, neg), b_and(is_zero, pos), b_and(is_den, pos),
				b_and(is_norm, pos), b_and(is_inf, pos)
			};
			cond = cb(false);
			for (unsigned i = 0; i < 10; i++)
				cond = b_or(cond, b_and(kinds[i], nz(band(m, c32(1u << i)))));
		}
		else if ((base >= 0x89 && base <= 0x8e) || (base >= 0xa9 && base <= 0xae))
		{
			bool sgn = base < 0xa0;
			unsigned c = (base & 7);  // 1 LT, 2 EQ, 3 LE, 4 GT, 5 NE, 6 GE
			auto h = [&](int i) {
				Value *x = half_lo(s[i], i);
				return sgn ? ashr(shl(x, c32(16)), c32(16)) : x;
			};
			cond = icmp_by(c, h(0), h(1), sgn);
		}
		else if ((base >= 0xc8 && base <= 0xcf) || (base >= 0xe8 && base <= 0xef))
		{
			unsigned c = base >= 0xe8 ? base - 0xe8 + 8 : base - 0xc8;
			cond = fcmp_by(c, fsrc16(0), fsrc16(1));
		}
		else
			return refuse_at(ins, "a vector compare this door does not read");
		if (cmpx)
		{
			write_mask(kExecLo, cond);
			return true;
		}
		write_mask(sdst_valid ? sdst : kVccLo, cond);
		return true;
	}

	switch (op3)
	{
	// ---- VOP2 (0x100 + n)
	case 0x101:
	{
		Value *bit = mask_bit(mask_operand());
		if (vop3)
		{
			// The VOP3 form takes float modifiers on its two values.
			Value *a = (absm | negm) ? as_i(fsrc(0)) : s[0];
			Value *b = (absm | negm) ? as_i(fsrc(1)) : s[1];
			return put(sel(bit, b, a));
		}
		return put(sel(bit, s[1], s[0]));
	}
	case 0x103: return put(fout(fbin(Instruction::FAdd, fsrc(0), fsrc(1))));
	case 0x104: return put(fout(fbin(Instruction::FSub, fsrc(0), fsrc(1))));
	case 0x105: return put(fout(fbin(Instruction::FSub, fsrc(1), fsrc(0))));
	case 0x107:
	{
		// Legacy multiply: 0 times anything is 0.
		Value *a = fsrc(0), *b = fsrc(1);
		Value *zero = b_or(fcmp(Instruction::FCMP_OEQ, a, cf(0.0f)), fcmp(Instruction::FCMP_OEQ, b, cf(0.0f)));
		return put(fout(sel(zero, cf(0.0f), fbin(Instruction::FMul, a, b))));
	}
	case 0x108: return put(fout(fbin(Instruction::FMul, fsrc(0), fsrc(1))));
	case 0x109:
	case 0x10a:
	case 0x10b:
	case 0x10c:
	{
		bool sgn = op3 == 0x109 || op3 == 0x10a;
		auto ext24 = [&](Value *v) {
			return sgn ? sext64(ashr(shl(v, c32(8)), c32(8))) : zext64(band(v, c32(0xffffff)));
		};
		Value *p = mul(ext24(s[0]), ext24(s[1]));
		return put(op3 == 0x109 || op3 == 0x10b ? lo32(p) : hi32(p));
	}
	case 0x10f: return put(fout(d2(DXIL::Op::FMin, fsrc(0), fsrc(1))));
	case 0x110: return put(fout(d2(DXIL::Op::FMax, fsrc(0), fsrc(1))));
	case 0x111: return put(i2(DXIL::Op::IMin, s[0], s[1]));
	case 0x112: return put(i2(DXIL::Op::IMax, s[0], s[1]));
	case 0x113: return put(i2(DXIL::Op::UMin, s[0], s[1]));
	case 0x114: return put(i2(DXIL::Op::UMax, s[0], s[1]));
	case 0x116: return put(lshr(s[1], band(s[0], c32(31))));
	case 0x118: return put(ashr(s[1], band(s[0], c32(31))));
	case 0x11a: return put(shl(s[1], band(s[0], c32(31))));
	case 0x11b: return put(band(s[0], s[1]));
	case 0x11c: return put(bor(s[0], s[1]));
	case 0x11d: return put(bxor(s[0], s[1]));
	case 0x11e: return put(bnot(bxor(s[0], s[1])));
	case 0x11f:
	case 0x12b:
	{
		// mac / fmac: the destination is the third value.
		Value *acc = as_f(rv(dst));
		if (op3 == 0x12b)
			return put(fout(dx(DXIL::Op::Fma, t_f32(), t_f32(), { fsrc(0), fsrc(1), acc })));
		return put(fout(fbin(Instruction::FAdd, fbin(Instruction::FMul, fsrc(0), fsrc(1)), acc)));
	}
	case 0x120:
	case 0x12c:
	{
		// madmk / fmamk: src0 * K + src1, K the constant word.
		Value *K = as_f(c32(ins.constant_word));
		if (op3 == 0x12c)
			return put(fout(dx(DXIL::Op::Fma, t_f32(), t_f32(), { fsrc(0), K, fsrc(1) })));
		return put(fout(fbin(Instruction::FAdd, fbin(Instruction::FMul, fsrc(0), K), fsrc(1))));
	}
	case 0x121:
	case 0x12d:
	{
		Value *K = as_f(c32(ins.constant_word));
		if (op3 == 0x12d)
			return put(fout(dx(DXIL::Op::Fma, t_f32(), t_f32(), { fsrc(0), fsrc(1), K })));
		return put(fout(fbin(Instruction::FAdd, fbin(Instruction::FMul, fsrc(0), fsrc(1)), K)));
	}
	case 0x125: return put(add(s[0], s[1]));
	case 0x126: return put(sub(s[0], s[1]));
	case 0x127: return put(sub(s[1], s[0]));
	case 0x128:
	case 0x129:
	case 0x12a:
	{
		Value *cin = zext64(zext(mask_bit(mask_operand())));
		Value *a = zext64(s[0]), *b = zext64(s[1]);
		Value *wide;
		if (op3 == 0x128)
			wide = add(add(a, b), cin);
		else if (op3 == 0x129)
			wide = sub(sub(a, b), cin);
		else
			wide = sub(sub(b, a), cin);
		Value *carry = nz(hi32(wide));
		put(lo32(wide));
		write_mask(carry_out_reg(), carry);
		return true;
	}
	case 0x12f:
	{
		// Two floats into two halves (round toward zero on the hardware; rounded to nearest here).
		Value *lo = f2h(fsrc(0)), *hi = f2h(fsrc(1));
		return put(bor(band(lo, c32(0xffff)), shl(hi, c32(16))));
	}
	case 0x132: return put16(fout16(fbin(Instruction::FAdd, fsrc16(0), fsrc16(1))));
	case 0x133: return put16(fout16(fbin(Instruction::FSub, fsrc16(0), fsrc16(1))));
	case 0x134: return put16(fout16(fbin(Instruction::FSub, fsrc16(1), fsrc16(0))));
	case 0x135: return put16(fout16(fbin(Instruction::FMul, fsrc16(0), fsrc16(1))));
	case 0x136:
	{
		Value *acc = h2f(band(rv(dst), c32(0xffff)));
		return put16(fout16(dx(DXIL::Op::Fma, t_f32(), t_f32(), { fsrc16(0), fsrc16(1), acc })));
	}
	case 0x139: return put16(fout16(d2(DXIL::Op::FMax, fsrc16(0), fsrc16(1))));
	case 0x13a: return put16(fout16(d2(DXIL::Op::FMin, fsrc16(0), fsrc16(1))));

	// ---- VOP1 (0x180 + n)
	case 0x180: return true;
	case 0x181:
		if (vop3 && (absm | negm))
			return put(fout(fsrc(0)));
		return put(s[0]);
	case 0x182:
	{
		// The value of the first active lane, into a scalar register.
		Value *exec_lo = rs(kExecLo);
		Value *first = dx(DXIL::Op::FirstbitLo, t_i32(), t_i32(), { exec_lo });
		if (wave != 32)
		{
			Value *hi_first = add(dx(DXIL::Op::FirstbitLo, t_i32(), t_i32(), { rs(kExecHi) }), c32(32));
			first = sel(icmp(Instruction::ICMP_EQ, exec_lo, c32(0)), hi_first, first);
		}
		first = sel(icmp(Instruction::ICMP_SGE, first, c32(0)), first, c32(0));
		Value *v = xbox("xbox.ReadLane.i32", t_i32(), { s[0], first });
		ws(ins.dst.index, v);
		return true;
	}
	case 0x185: return put(fout(conv(Instruction::SIToFP, t_f32(), s[0])));
	case 0x186: return put(fout(conv(Instruction::UIToFP, t_f32(), s[0])));
	case 0x187:
	case 0x188:
	{
		// Float to integer: the hardware clamps to the integer's range and turns NaN into 0.
		Value *x = fsrc(0);
		bool sgn = op3 == 0x188;
		Value *lo = cf(sgn ? -2147483648.0f : 0.0f);
		Value *hi = cf(sgn ? 2147483520.0f : 4294967040.0f);
		Value *c = d2(DXIL::Op::FMin, d2(DXIL::Op::FMax, x, lo), hi);
		Value *v = conv(sgn ? Instruction::FPToSI : Instruction::FPToUI, t_i32(), c);
		Value *over = fcmp(Instruction::FCMP_OGE, x, cf(sgn ? 2147483648.0f : 4294967296.0f));
		v = sel(over, c32(sgn ? 0x7fffffffu : 0xffffffffu), v);
		v = sel(fcmp(Instruction::FCMP_UNO, x, x), c32(0), v);
		return put(v);
	}
	case 0x18a: return put(bor(band(rv(dst), c32(0xffff0000u)), band(f2h(fsrc(0)), c32(0xffff))));
	case 0x18b:
	{
		Value *v = h2f(half_lo(s[0], 0));
		if (absm & 1)
			v = dx(DXIL::Op::FAbs, t_f32(), t_f32(), { v });
		if (negm & 1)
			v = emit(ctx.construct<UnaryOperator>(UnaryOperator::UnaryOps::FNeg, v));
		return put(fout(v));
	}
	case 0x18c:
	{
		Value *f = d1(DXIL::Op::Round_ni, fbin(Instruction::FAdd, fsrc(0), cf(0.5f)));
		return put(conv(Instruction::FPToSI, t_i32(), f));
	}
	case 0x18d: return put(conv(Instruction::FPToSI, t_i32(), d1(DXIL::Op::Round_ni, fsrc(0))));
	case 0x191: case 0x192: case 0x193: case 0x194:
	{
		unsigned byte = op3 - 0x191;
		return put(fout(conv(Instruction::UIToFP, t_f32(), band(lshr(s[0], c32(8 * byte)), c32(0xff)))));
	}
	case 0x1a0: return put(fout(d1(DXIL::Op::Frc, fsrc(0))));
	case 0x1a1: return put(fout(d1(DXIL::Op::Round_z, fsrc(0))));
	case 0x1a2: return put(fout(d1(DXIL::Op::Round_pi, fsrc(0))));
	case 0x1a3: return put(fout(d1(DXIL::Op::Round_ne, fsrc(0))));
	case 0x1a4: return put(fout(d1(DXIL::Op::Round_ni, fsrc(0))));
	case 0x1a5: return put(fout(d1(DXIL::Op::Exp, fsrc(0))));
	case 0x1a7: return put(fout(d1(DXIL::Op::Log, fsrc(0))));
	case 0x1aa:
	case 0x1ab: return put(fout(fbin(Instruction::FDiv, cf(1.0f), fsrc(0))));
	case 0x1ae: return put(fout(d1(DXIL::Op::Rsqrt, fsrc(0))));
	case 0x1b3: return put(fout(d1(DXIL::Op::Sqrt, fsrc(0))));
	case 0x1b5:
	case 0x1b6:
	{
		// The hardware's sine and cosine take turns, not radians.
		Value *x = fbin(Instruction::FMul, fsrc(0), cf(6.28318530717958647692f));
		return put(fout(d1(op3 == 0x1b5 ? DXIL::Op::Sin : DXIL::Op::Cos, x)));
	}
	case 0x1b7: return put(bnot(s[0]));
	case 0x1b8: return put(dx(DXIL::Op::Bfrev, t_i32(), t_i32(), { s[0] }));
	case 0x1b9: return put(dx(DXIL::Op::FirstbitHi, t_i32(), t_i32(), { s[0] }));
	case 0x1ba: return put(dx(DXIL::Op::FirstbitLo, t_i32(), t_i32(), { s[0] }));
	case 0x1bb: return put(dx(DXIL::Op::FirstbitSHi, t_i32(), t_i32(), { s[0] }));
	case 0x1bf:
	{
		// frexp exponent.
		Value *x = fsrc(0);
		Value *bits = as_i(x);
		Value *e = band(lshr(bits, c32(23)), c32(0xff));
		Value *special = b_or(icmp(Instruction::ICMP_EQ, e, c32(0xff)), fcmp(Instruction::FCMP_OEQ, x, cf(0.0f)));
		Value *v = sub(e, c32(126));
		return put(sel(special, c32(0), v));
	}
	case 0x1c0:
	{
		Value *x = fsrc(0);
		Value *bits = as_i(x);
		Value *e = band(lshr(bits, c32(23)), c32(0xff));
		Value *special = b_or(icmp(Instruction::ICMP_EQ, e, c32(0xff)), fcmp(Instruction::FCMP_OEQ, x, cf(0.0f)));
		Value *m = bor(band(bits, c32(0x807fffffu)), c32(126u << 23));
		return put(fout(sel(special, x, as_f(m))));
	}
	case 0x1d0: return put16(f2h(conv(Instruction::UIToFP, t_f32(), half_lo(s[0], 0))));
	case 0x1d1: return put16(f2h(conv(Instruction::SIToFP, t_f32(), ashr(shl(half_lo(s[0], 0), c32(16)), c32(16)))));
	case 0x1d2: return put16(conv(Instruction::FPToUI, t_i32(), d2(DXIL::Op::FMax, fsrc16(0), cf(0.0f))));
	case 0x1d3: return put16(conv(Instruction::FPToSI, t_i32(), fsrc16(0)));
	case 0x1d4: return put16(fout16(fbin(Instruction::FDiv, cf(1.0f), fsrc16(0))));
	case 0x1d5: return put16(fout16(d1(DXIL::Op::Sqrt, fsrc16(0))));
	case 0x1d6: return put16(fout16(d1(DXIL::Op::Rsqrt, fsrc16(0))));
	case 0x1d7: return put16(fout16(d1(DXIL::Op::Log, fsrc16(0))));
	case 0x1d8: return put16(fout16(d1(DXIL::Op::Exp, fsrc16(0))));
	case 0x1db: return put16(fout16(d1(DXIL::Op::Round_ni, fsrc16(0))));
	case 0x1dc: return put16(fout16(d1(DXIL::Op::Round_pi, fsrc16(0))));
	case 0x1dd: return put16(fout16(d1(DXIL::Op::Round_z, fsrc16(0))));
	case 0x1de: return put16(fout16(d1(DXIL::Op::Round_ne, fsrc16(0))));
	case 0x1df: return put16(fout16(d1(DXIL::Op::Frc, fsrc16(0))));
	case 0x1e5:
	{
		// v_swap_b32: the two registers trade values.
		if (ops[0].kind != OperandKind::kVgpr)
			return refuse_at(ins, "v_swap with a source that is not a vector register");
		Value *a = rv(ops[0].index), *b = rv(dst);
		wv(dst, a);
		wv(ops[0].index, b);
		return true;
	}

	// ---- VOP3 only
	case 0x141: return put(fout(fbin(Instruction::FAdd, fbin(Instruction::FMul, fsrc(0), fsrc(1)), fsrc(2))));
	case 0x140: case 0x14b: return put(fout(dx(DXIL::Op::Fma, t_f32(), t_f32(), { fsrc(0), fsrc(1), fsrc(2) })));
	case 0x142:
	case 0x143:
	{
		bool sgn = op3 == 0x142;
		auto ext24 = [&](Value *v) { return sgn ? ashr(shl(v, c32(8)), c32(8)) : band(v, c32(0xffffff)); };
		return put(add(mul(ext24(s[0]), ext24(s[1])), s[2]));
	}
	case 0x148:
	case 0x149:
	{
		Value *off = band(s[1], c32(31)), *width = band(s[2], c32(31));
		Value *r = band(lshr(s[0], off), sub(shl(c32(1), width), c32(1)));
		if (op3 == 0x149)
		{
			Value *sh = band(sub(c32(32), width), c32(31));
			r = ashr(shl(r, sh), sh);
		}
		return put(sel(icmp(Instruction::ICMP_EQ, width, c32(0)), c32(0), r));
	}
	case 0x14a: return put(bor(band(s[0], s[1]), band(bnot(s[0]), s[2])));
	case 0x14e:
	{
		Value *w = pair64(s[1], s[0]);
		return put(lo32(lshr(w, zext64(band(s[2], c32(31))))));
	}
	case 0x14f: return put(lo32(lshr(pair64(s[1], s[0]), zext64(mul(band(s[2], c32(3)), c32(8))))));
	case 0x151: return put(fout(xbox("xbox.Min3_F32", t_f32(), { fsrc(0), fsrc(1), fsrc(2) })));
	case 0x154: return put(fout(xbox("xbox.Max3_F32", t_f32(), { fsrc(0), fsrc(1), fsrc(2) })));
	case 0x157: return put(fout(xbox("xbox.Med3_F32", t_f32(), { fsrc(0), fsrc(1), fsrc(2) })));
	case 0x153: return put(xbox("xbox.Min3_U32", t_i32(), { s[0], s[1], s[2] }));
	case 0x156: return put(xbox("xbox.Max3_U32", t_i32(), { s[0], s[1], s[2] }));
	case 0x159: return put(xbox("xbox.Med3_U32", t_i32(), { s[0], s[1], s[2] }));
	case 0x152: return put(i2(DXIL::Op::IMin, i2(DXIL::Op::IMin, s[0], s[1]), s[2]));
	case 0x155: return put(i2(DXIL::Op::IMax, i2(DXIL::Op::IMax, s[0], s[1]), s[2]));
	case 0x158:
	{
		Value *lo = i2(DXIL::Op::IMin, s[0], s[1]), *hi = i2(DXIL::Op::IMax, s[0], s[1]);
		return put(i2(DXIL::Op::IMax, lo, i2(DXIL::Op::IMin, hi, s[2])));
	}
	case 0x15d:
	{
		Value *d = sub(s[0], s[1]);
		Value *ad = sel(icmp(Instruction::ICMP_UGE, s[0], s[1]), d, sub(s[1], s[0]));
		return put(add(ad, s[2]));
	}
	case 0x15f: return put(fout(fbin(Instruction::FDiv, fsrc(2), fsrc(1))));  // div_fixup: the exact quotient
	case 0x16d:
	{
		// div_scale: the hardware scales only far outside the normal range; the quotient is taken exactly at the
		// fixup, so the value passes as it is and no scaling is flagged.
		put(as_i(fsrc(0)));
		write_mask(ins.vop3.scalar_result, cb(false));
		return true;
	}
	case 0x16f: return put(fout(dx(DXIL::Op::Fma, t_f32(), t_f32(), { fsrc(0), fsrc(1), fsrc(2) })));
	case 0x169: return put(mul(s[0], s[1]));
	case 0x16a: return put(hi32(mul(zext64(s[0]), zext64(s[1]))));
	case 0x16b: return put(mul(s[0], s[1]));
	case 0x16c: return put(hi32(mul(sext64(s[0]), sext64(s[1]))));
	case 0x176:
	case 0x177:
	{
		bool sgn = op3 == 0x177;
		Value *p = mul(sgn ? sext64(s[0]) : zext64(s[0]), sgn ? sext64(s[1]) : zext64(s[1]));
		Value *r = add(p, s[2]);
		Value *carry;
		if (sgn)
			carry = cb(false);
		else
			carry = icmp(Instruction::ICMP_ULT, r, s[2]);
		wv(dst, lo32(r));
		wv(dst + 1, hi32(r));
		write_mask(ins.vop3.scalar_result, carry);
		return true;
	}
	case 0x178: return put(bxor(bxor(s[0], s[1]), s[2]));
	case 0x2ff:
	case 0x300:
	case 0x301:
	{
		// v_lshlrev_b64 / v_lshrrev_b64 / v_ashrrev_i64: the 64-bit value in src1, shifted by src0.
		Value *amount = zext64(band(s[0], c32(63)));
		Value *r = op3 == 0x2ff ? shl(s[1], amount) : op3 == 0x300 ? lshr(s[1], amount) : ashr(s[1], amount);
		wv(dst, lo32(r));
		wv(dst + 1, hi32(r));
		return true;
	}
	case 0x30f:
	case 0x310:
	case 0x319:
	{
		Value *a = zext64(s[0]), *b = zext64(s[1]);
		Value *wide = op3 == 0x30f ? add(a, b) : op3 == 0x310 ? sub(a, b) : sub(b, a);
		put(lo32(wide));
		write_mask(ins.vop3.scalar_result, nz(hi32(wide)));
		return true;
	}
	case 0x311:
	{
		Value *lo = half_lo(s[0], 0), *hi = half_lo(s[1], 1);
		return put(bor(lo, shl(hi, c32(16))));
	}
	case 0x344:
	{
		// v_perm_b32: each result byte picked from the eight bytes of src0:src1, or a constant.
		Value *data = pair64(s[1], s[0]);
		Value *r = c32(0);
		for (unsigned i = 0; i < 4; i++)
		{
			Value *selb = band(lshr(s[2], c32(8 * i)), c32(0xff));
			Value *byte = band(lo32(lshr(data, zext64(mul(band(selb, c32(7)), c32(8))))), c32(0xff));
			// Selectors 8..11: the sign bit of bytes 1, 3, 5 and 7, repeated; 12: zero; 13 and above: 0xff.
			Value *s8 = mul(band(lo32(lshr(data, c64(15))), c32(1)), c32(0xff));
			Value *s9 = mul(band(lo32(lshr(data, c64(31))), c32(1)), c32(0xff));
			Value *s10 = mul(band(lo32(lshr(data, c64(47))), c32(1)), c32(0xff));
			Value *s11 = mul(band(lo32(lshr(data, c64(63))), c32(1)), c32(0xff));
			Value *v = byte;
			v = sel(icmp(Instruction::ICMP_EQ, selb, c32(8)), s8, v);
			v = sel(icmp(Instruction::ICMP_EQ, selb, c32(9)), s9, v);
			v = sel(icmp(Instruction::ICMP_EQ, selb, c32(10)), s10, v);
			v = sel(icmp(Instruction::ICMP_EQ, selb, c32(11)), s11, v);
			v = sel(icmp(Instruction::ICMP_EQ, selb, c32(12)), c32(0), v);
			v = sel(icmp(Instruction::ICMP_UGE, selb, c32(13)), c32(0xff), v);
			r = bor(r, shl(v, c32(8 * i)));
		}
		return put(r);
	}
	case 0x345: return put(add(bxor(s[0], s[1]), s[2]));
	case 0x346: return put(add(shl(s[0], band(s[1], c32(31))), s[2]));
	case 0x347: return put(shl(add(s[0], s[1]), band(s[2], c32(31))));
	case 0x34b:
		return put16(fout16(dx(DXIL::Op::Fma, t_f32(), t_f32(), { fsrc16(0), fsrc16(1), fsrc16(2) })));
	case 0x360:
	{
		// v_readlane_b32: one lane's value into a scalar register.
		Value *l = band(s[1], c32(wave == 32 ? 31 : 63));
		ws(ins.dst.index, xbox("xbox.ReadLane.i32", t_i32(), { s[0], l }));
		return true;
	}
	case 0x361:
	{
		// v_writelane_b32: one lane gets the value, whatever EXEC says.
		Value *l = band(s[1], c32(wave == 32 ? 31 : 63));
		Value *old = rv(dst);
		wv_raw(dst, sel(icmp(Instruction::ICMP_EQ, lane, l), s[0], old));
		return true;
	}
	case 0x362:
	{
		// ldexp: x * 2^n, in two steps so that large exponents stay exact.
		Value *x = fsrc(0);
		Value *n = i2(DXIL::Op::IMax, i2(DXIL::Op::IMin, s[1], c32(300)), c32(uint32_t(-300)));
		Value *h = ashr(n, c32(1));
		Value *r = sub(n, h);
		auto pow2 = [&](Value *e) {
			Value *ec = i2(DXIL::Op::IMax, i2(DXIL::Op::IMin, e, c32(127)), c32(uint32_t(-126)));
			return as_f(shl(add(ec, c32(127)), c32(23)));
		};
		return put(fout(fbin(Instruction::FMul, fbin(Instruction::FMul, x, pow2(h)), pow2(r))));
	}
	case 0x363: return put(shl(sub(shl(c32(1), band(s[0], c32(31))), c32(1)), band(s[1], c32(31))));
	case 0x364: return put(add(dx(DXIL::Op::Countbits, t_i32(), t_i32(), { s[0] }), s[1]));
	case 0x365:
	case 0x366:
	{
		// v_mbcnt: the number of mask bits below this lane, in the low or high half of the wave.
		Value *below;
		if (op3 == 0x365)
		{
			Value *l = i2(DXIL::Op::UMin, lane, c32(32));
			Value *m = sel(icmp(Instruction::ICMP_UGE, l, c32(32)), c32(~0u), sub(shl(c32(1), band(l, c32(31))), c32(1)));
			below = band(s[0], m);
		}
		else
		{
			Value *l = sel(icmp(Instruction::ICMP_UGE, lane, c32(32)), sub(lane, c32(32)), c32(0));
			Value *m = sub(shl(c32(1), band(l, c32(31))), c32(1));
			below = band(s[0], m);
		}
		return put(add(dx(DXIL::Op::Countbits, t_i32(), t_i32(), { below }), s[1]));
	}
	case 0x368:
	case 0x369:
	{
		bool sgn = op3 == 0x368;
		auto norm = [&](Value *f) -> Value * {
			Value *c = sgn ? d2(DXIL::Op::FMin, d2(DXIL::Op::FMax, f, cf(-1.0f)), cf(1.0f)) : dx(DXIL::Op::Saturate, t_f32(), t_f32(), { f });
			Value *scaled = fbin(Instruction::FMul, c, cf(sgn ? 32767.0f : 65535.0f));
			Value *rounded = d1(DXIL::Op::Round_ne, scaled);
			return band(conv(sgn ? Instruction::FPToSI : Instruction::FPToUI, t_i32(), rounded), c32(0xffff));
		};
		return put(bor(norm(fsrc(0)), shl(norm(fsrc(1)), c32(16))));
	}
	case 0x36a: return put(bor(band(i2(DXIL::Op::UMin, s[0], c32(0xffff)), c32(0xffff)), shl(i2(DXIL::Op::UMin, s[1], c32(0xffff)), c32(16))));
	case 0x36b:
	{
		auto c16 = [&](Value *v) {
			return band(i2(DXIL::Op::IMax, i2(DXIL::Op::IMin, v, c32(32767)), c32(uint32_t(-32768))), c32(0xffff));
		};
		return put(bor(c16(s[0]), shl(c16(s[1]), c32(16))));
	}
	case 0x36d: return put(add(add(s[0], s[1]), s[2]));
	case 0x36f: return put(bor(shl(s[0], band(s[1], c32(31))), s[2]));
	case 0x371: return put(bor(band(s[0], s[1]), s[2]));
	case 0x372: return put(bor(bor(s[0], s[1]), s[2]));
	case 0x373: return put(add(mul(band(s[0], c32(0xffff)), band(s[1], c32(0xffff))), s[2]));
	case 0x375: return put(add(mul(ashr(shl(s[0], c32(16)), c32(16)), ashr(shl(s[1], c32(16)), c32(16))), s[2]));
	case 0x376: return put(sub(s[0], s[1]));
	case 0x37f: return put(add(s[0], s[1]));
	case 0x303: return put16(add(half_lo(s[0], 0), half_lo(s[1], 1)));
	case 0x304: return put16(sub(half_lo(s[0], 0), half_lo(s[1], 1)));
	case 0x305: return put16(mul(half_lo(s[0], 0), half_lo(s[1], 1)));
	case 0x307: return put16(lshr(half_lo(s[1], 1), band(half_lo(s[0], 0), c32(15))));
	case 0x308: return put16(ashr(ashr(shl(half_lo(s[1], 1), c32(16)), c32(16)), band(half_lo(s[0], 0), c32(15))));
	case 0x314: return put16(shl(half_lo(s[1], 1), band(half_lo(s[0], 0), c32(15))));
	case 0x309: return put16(i2(DXIL::Op::UMax, half_lo(s[0], 0), half_lo(s[1], 1)));
	case 0x30b: return put16(i2(DXIL::Op::UMin, half_lo(s[0], 0), half_lo(s[1], 1)));
	case 0x30a:
	case 0x30c:
	{
		Value *a = ashr(shl(half_lo(s[0], 0), c32(16)), c32(16)), *b = ashr(shl(half_lo(s[1], 1), c32(16)), c32(16));
		return put16(i2(op3 == 0x30a ? DXIL::Op::IMax : DXIL::Op::IMin, a, b));
	}
	case 0x30d: return put16(add(half_lo(s[0], 0), half_lo(s[1], 1)));
	case 0x30e: return put16(sub(half_lo(s[0], 0), half_lo(s[1], 1)));
	case 0x340: return put16(add(mul(half_lo(s[0], 0), half_lo(s[1], 1)), half_lo(s[2], 2)));
	case 0x351: return put16(fout16(xbox("xbox.Min3_F32", t_f32(), { fsrc16(0), fsrc16(1), fsrc16(2) })));
	case 0x354: return put16(fout16(xbox("xbox.Max3_F32", t_f32(), { fsrc16(0), fsrc16(1), fsrc16(2) })));
	case 0x357: return put16(fout16(xbox("xbox.Med3_F32", t_f32(), { fsrc16(0), fsrc16(1), fsrc16(2) })));
	case 0x377:
	case 0x378:
	{
		// v_permlane16_b32 / v_permlanex16_b32, as LLVM's public AMDGPU description has them (VOP3Instructions.td,
		// AMDGPUInstCombineIntrinsic.cpp): lane J of each group of 16 takes src0 from the lane named by bits
		// [4J+3:4J] of the 64-bit src2:src1 (src1 the low word), inside its own 16 lanes (permlane16) or the other 16
		// of its 32 (permlanex16). op_sel bit 0 is "fetch inactive", bit 1 "bound control", the two bits the DPP word
		// carries, read as there: a source lane whose EXEC bit is clear gives nothing unless fetch inactive is set;
		// then bound control writes 0, else the destination keeps its old value.
		Value *j = band(lane, c32(15));
		Value *word = sel(icmp(Instruction::ICMP_ULT, j, c32(8)), s[1], s[2]);
		Value *selv = band(lshr(word, mul(band(j, c32(7)), c32(4))), c32(15));
		Value *base = band(lane, c32(~15u));
		if (op3 == 0x378)
			base = bxor(base, c32(16));
		Value *src_lane = bor(base, selv);
		Value *fetched = xbox("xbox.ReadLane.i32", t_i32(), { s[0], src_lane });
		bool fi = opsel & 1, bound_ctrl = (opsel >> 1) & 1;
		if (fi)
			return put(fetched);
		Value *src_active = nz(band(lshr(sel(icmp(Instruction::ICMP_ULT, src_lane, c32(32)), rs(kExecLo), rs(kExecHi)),
		                                 band(src_lane, c32(31))),
		                            c32(1)));
		return put(sel(src_active, fetched, bound_ctrl ? c32(0) : rv(dst)));
	}
	case 0x15e:
	{
		// v_cvt_pk_u8_f32: one float to one byte at a byte place of src2.
		Value *byte_index = band(s[1], c32(3));
		Value *v = band(conv(Instruction::FPToUI, t_i32(), d2(DXIL::Op::FMin, d2(DXIL::Op::FMax, d1(DXIL::Op::Round_ne, fsrc(0)), cf(0.0f)), cf(255.0f))), c32(0xff));
		Value *shift = mul(byte_index, c32(8));
		Value *keep = band(s[2], bnot(shl(c32(0xff), shift)));
		return put(bor(keep, shl(v, shift)));
	}
	case 0x150: case 0x144: case 0x145: case 0x146: case 0x147:
		return refuse_at(ins, "a cube-map coordinate instruction");
	default:
		break;
	}
	return refuse_at(ins, "a vector operation this door does not read");
}

// ---------------------------------------------------------------------------------------------------- the group's memory

// A word of the memory the thread group shares, by byte address. The hardware drops a write outside the share and
// reads 0 there. An address outside lands on the spare word behind the share (when the share fills the PC's whole
// 64 KiB there is none, and it lands on the share's last word), and a read there gives 0.
Value *Door::lds_pointer(Value *byte, Value **inside)
{
	Value *word = lshr(byte, c32(2));
	Value *in_share = icmp(Instruction::ICMP_ULT, word, c32(lds_words));
	if (inside)
		*inside = in_share;
	Value *index = sel(in_share, word, c32(lds_spare ? lds_words : lds_words - 1));
	return emit(ctx.construct<GetElementPtrInst>(PointerType::get(t_i32(), uint32_t(DXIL::AddressSpace::GroupShared)),
	                                             Vector<Value *>{ lds, c32(0), index }, true));
}

Value *Door::lds_load(Value *byte)
{
	Value *inside = nullptr;
	Value *p = lds_pointer(byte, &inside);
	Value *v = emit(ctx.construct<LoadInst>(t_i32(), p));
	return sel(inside, v, c32(0));
}

void Door::lds_store(Value *byte, Value *v)
{
	emit(ctx.construct<StoreInst>(lds_pointer(byte, nullptr), v));
}

bool Door::emit_ds(const MInst &ins)
{
	const DsFields &d = ins.ds;
	const unsigned op = ins.opcode;
	if (d.gds)
		return refuse_at(ins, "an access to the global data share");
	if (op == 0x14)
		return true;  // ds_nop
	const uint32_t off16 = d.offset0 | (d.offset1 << 8);

	if (op == 0x35 || op == 0xb3)
	{
		// Lanes trading values through the share's crossbar; no memory is touched. A source lane whose bit is
		// clear gives 0.
		Value *src_lane = nullptr;
		if (op == 0x35)
		{
			if (off16 >= 0xc000)
				return refuse_at(ins, "a swizzle in its rotate or FFT mode");
			if (off16 & 0x8000)
			{
				// Each lane of a group of four takes the lane its two bits name.
				Value *pick = band(lshr(c32(off16 & 0xff), shl(band(lane, c32(3)), c32(1))), c32(3));
				src_lane = bor(band(lane, c32(~3u)), pick);
			}
			else
			{
				// Within each 32 lanes: ((lane & and) | or) ^ xor.
				uint32_t and_mask = off16 & 0x1f, or_mask = (off16 >> 5) & 0x1f, xor_mask = (off16 >> 10) & 0x1f;
				Value *j = bxor(bor(band(lane, c32(and_mask)), c32(or_mask)), c32(xor_mask));
				src_lane = bor(band(lane, c32(~31u)), j);
			}
		}
		else
			src_lane = band(lshr(add(rv(d.addr), c32(off16)), c32(2)), c32(wave == 32 ? 31 : 63));
		Value *v = xbox("xbox.ReadLane.i32", t_i32(), { rv(d.data0), src_lane });
		Value *mask = wave == 32 ? rs(kExecLo) :
		                           sel(icmp(Instruction::ICMP_ULT, src_lane, c32(32)), rs(kExecLo), rs(kExecHi));
		Value *on = nz(band(lshr(mask, band(src_lane, c32(31))), c32(1)));
		wv(d.vdst, sel(on, v, c32(0)));
		return true;
	}

	if (!lds)
		return refuse_at(ins, "an access to the memory the group shares, which the program does not reserve");
	Value *base = rv(d.addr);
	auto plus = [&](Value *a, uint32_t bytes) -> Value * { return bytes ? add(a, c32(bytes)) : a; };

	switch (op)
	{
	case 0x36:
	case 0x76:
	case 0xfe:
	case 0xff:
	{
		const unsigned n = op == 0x36 ? 1 : op == 0x76 ? 2 : op == 0xfe ? 3 : 4;
		Value *a = plus(base, off16);
		Value *v[4];
		for (unsigned i = 0; i < n; i++)
			v[i] = lds_load(plus(a, 4 * i));
		for (unsigned i = 0; i < n; i++)
			wv(d.vdst + i, v[i]);
		return true;
	}
	case 0x37:
	case 0x38:
	case 0x77:
	case 0x78:
	{
		// Two places, each at its own offset in units of the size read (64 times that for the st64 forms).
		const bool wide = op == 0x77 || op == 0x78;
		const uint32_t unit = (wide ? 8u : 4u) * (op == 0x38 || op == 0x78 ? 64u : 1u);
		const unsigned n = wide ? 2 : 1;
		Value *v[4];
		for (unsigned k = 0; k < 2; k++)
		{
			Value *a = plus(base, (k ? d.offset1 : d.offset0) * unit);
			for (unsigned i = 0; i < n; i++)
				v[k * n + i] = lds_load(plus(a, 4 * i));
		}
		for (unsigned i = 0; i < 2 * n; i++)
			wv(d.vdst + i, v[i]);
		return true;
	}
	case 0x39:
	case 0x3a:
	case 0x3b:
	case 0x3c:
	{
		Value *a = plus(base, off16);
		Value *w = lds_load(band(a, c32(~3u)));
		Value *v = lshr(w, shl(band(a, c32(3)), c32(3)));
		if (op == 0x39)
			v = ashr(shl(v, c32(24)), c32(24));
		else if (op == 0x3a)
			v = band(v, c32(0xff));
		else if (op == 0x3b)
			v = ashr(shl(v, c32(16)), c32(16));
		else
			v = band(v, c32(0xffff));
		wv(d.vdst, v);
		return true;
	}
	default:
		break;
	}

	// Writes and atomics: only the lanes whose bit is set.
	struct Write
	{
		Value *byte;
		Value *value;
	};
	Write w[8];
	unsigned nw = 0;
	switch (op)
	{
	case 0x0d:
	case 0x4d:
	case 0xde:
	case 0xdf:
	{
		const unsigned n = op == 0x0d ? 1 : op == 0x4d ? 2 : op == 0xde ? 3 : 4;
		Value *a = plus(base, off16);
		for (unsigned i = 0; i < n; i++)
			w[nw++] = { plus(a, 4 * i), rv(d.data0 + i) };
		break;
	}
	case 0x0e:
	case 0x0f:
	case 0x4e:
	case 0x4f:
	{
		const bool wide = op == 0x4e || op == 0x4f;
		const uint32_t unit = (wide ? 8u : 4u) * (op == 0x0f || op == 0x4f ? 64u : 1u);
		const unsigned n = wide ? 2 : 1;
		for (unsigned k = 0; k < 2; k++)
		{
			Value *a = plus(base, (k ? d.offset1 : d.offset0) * unit);
			const unsigned src = k ? d.data1 : d.data0;
			for (unsigned i = 0; i < n; i++)
				w[nw++] = { plus(a, 4 * i), rv(src + i) };
		}
		break;
	}
	default:
		break;
	}
	if (nw)
	{
		BasicBlock *cont = nullptr;
		guard_begin(&cont);
		for (unsigned i = 0; i < nw; i++)
			lds_store(w[i].byte, w[i].value);
		guard_end(cont);
		return true;
	}

	if (op == 0x1e || op == 0x1f)
	{
		// One byte or one half of a word: cleared, then set, each in one indivisible step, so that what other
		// lanes write into the rest of the same word stays.
		Value *a = plus(base, off16);
		Value *shift = shl(band(a, c32(3)), c32(3));
		const uint32_t field = op == 0x1e ? 0xffu : 0xffffu;
		Value *keep = bnot(shl(c32(field), shift));
		Value *bits = shl(band(rv(d.data0), c32(field)), shift);
		BasicBlock *cont = nullptr;
		guard_begin(&cont);
		Value *p = lds_pointer(band(a, c32(~3u)), nullptr);
		emit(ctx.construct<AtomicRMWInst>(t_i32(), p, keep, AtomicRMWInst::BinOp::And));
		emit(ctx.construct<AtomicRMWInst>(t_i32(), p, bits, AtomicRMWInst::BinOp::Or));
		guard_end(cont);
		return true;
	}

	AtomicRMWInst::BinOp bop = AtomicRMWInst::BinOp::Invalid;
	bool cmpst = false;
	switch (op)
	{
	case 0x00: case 0x20: bop = AtomicRMWInst::BinOp::Add; break;
	case 0x01: case 0x21: bop = AtomicRMWInst::BinOp::Sub; break;
	case 0x05: case 0x25: bop = AtomicRMWInst::BinOp::Min; break;
	case 0x06: case 0x26: bop = AtomicRMWInst::BinOp::Max; break;
	case 0x07: case 0x27: bop = AtomicRMWInst::BinOp::UMin; break;
	case 0x08: case 0x28: bop = AtomicRMWInst::BinOp::UMax; break;
	case 0x09: case 0x29: bop = AtomicRMWInst::BinOp::And; break;
	case 0x0a: case 0x2a: bop = AtomicRMWInst::BinOp::Or; break;
	case 0x0b: case 0x2b: bop = AtomicRMWInst::BinOp::Xor; break;
	case 0x2d: bop = AtomicRMWInst::BinOp::Xchg; break;
	case 0x10: case 0x30: cmpst = true; break;
	default:
		return refuse_at(ins, "an operation on the group's memory this door does not read");
	}
	const bool returns = op >= 0x20;
	Value *a = plus(base, off16);
	Value *data = rv(d.data0);
	// ds_cmpst: DATA is the value compared, DATA2 the value stored (the reverse of the buffer compare-swap).
	Value *data2 = cmpst ? rv(d.data1) : nullptr;
	BasicBlock *cont = nullptr;
	guard_begin(&cont);
	Value *inside = nullptr;
	Value *p = lds_pointer(a, &inside);
	Value *old;
	if (cmpst)
		old = emit(ctx.construct<AtomicCmpXchgInst>(p, data, data2, t_i32()));
	else
		old = emit(ctx.construct<AtomicRMWInst>(t_i32(), p, data, bop));
	if (returns)
		wv_raw(d.vdst, sel(inside, old, c32(0)));
	guard_end(cont);
	return true;
}

// ---------------------------------------------------------------------------------------------------- buffers

bool Door::emit_mubuf(const MInst &ins, bool typed_format, uint32_t)
{
	const bool mtbuf = ins.format == WalkFormat::kMtbuf;
	const unsigned op = ins.opcode;
	uint32_t inst_offset, vaddr, vdata, srsrc, soffset_code;
	bool offen, idxen, glc, tfe, to_lds = false;
	if (mtbuf)
	{
		const MtbufFields &m = ins.mtbuf;
		inst_offset = m.offset;
		offen = m.offen;
		idxen = m.idxen;
		glc = m.glc;
		tfe = m.tfe;
		vaddr = m.vaddr;
		vdata = m.vdata;
		srsrc = m.srsrc;
		soffset_code = m.soffset;
	}
	else
	{
		const MubufFields &m = ins.mubuf;
		if (op == 0x71 || op == 0x72)
			return true;  // buffer_gl0_inv / buffer_gl1_inv: cache invalidations; the PC orders memory at its barriers
		inst_offset = m.offset;
		offen = m.offen;
		idxen = m.idxen;
		glc = m.glc;
		tfe = m.tfe;
		vaddr = m.vaddr;
		vdata = m.vdata;
		srsrc = m.srsrc;
		soffset_code = m.soffset;
		to_lds = m.lds;
	}
	if (tfe)
		return refuse_at(ins, "a buffer access that also returns a fault flag");
	if (to_lds)
		return refuse_at(ins, "a buffer load straight into the memory the group shares");
	if (mtbuf ? op >= 8 : ((op >= 0x80 && op <= 0x87) || op == 0x19 || op == 0x1b || (op >= 0x20 && op <= 0x27)))
		return refuse_at(ins, "a buffer access with 16-bit data");

	// The scalar offset: a register, the null register, or a constant.
	Value *soff;
	if (soffset_code == kNull)
		soff = c32(0);
	else if (soffset_code < 128)
		soff = rs(soffset_code);
	else
	{
		uint32_t v = 0;
		if (!inline_constant(soffset_code, &v))
			return refuse_at(ins, "a buffer offset given as a constant this door does not name");
		soff = c32(v);
	}

	const bool is_store = typed_format ? (op >= 4 && op <= 7) : (op >= 0x18 && op <= 0x1f);
	const bool is_atomic = !mtbuf && op >= 0x30 && op <= 0x60;
	const unsigned first_reg = srsrc * 4;
	Value *h = nullptr, *base = nullptr;
	DXIL::ResourceType cls = DXIL::ResourceType::SRV;
	if (!descriptor_handle(ins, first_reg, 4, (is_store || is_atomic) ? 3 : -1,
	                       typed_format ? DXIL::ResourceKind::TypedBuffer : DXIL::ResourceKind::RawBuffer, &h, &cls,
	                       &base))
		return false;
	auto is_zero = [](Value *v) {
		auto *k = dyn_cast<ConstantInt>(v);
		return k && k->getUniqueInteger().getZExtValue() == 0;
	};
	Value *undef_i = UndefValue::get(t_i32());

	if (typed_format)
	{
		// A typed view: its format converts, as the descriptor's format does on the hardware. Read by element
		// number only, which is the same element on both sides.
		if (cls == DXIL::ResourceType::CBV || facts[first_reg].kind == FactKind::RootBuffer)
			return refuse_at(ins, "a typed buffer access through a descriptor that is no typed view");
		if (!idxen || offen || inst_offset != 0 || !is_zero(soff))
			return refuse_at(ins, "a typed buffer access by byte address (only element numbers are read)");
		const unsigned n = (op & 3) + 1;
		Value *index = rv(vaddr);
		if (!is_store)
		{
			Value *v = dx(DXIL::Op::BufferLoad, t_v4(t_f32()), t_v4(t_f32()), { h, index, undef_i });
			Value *got[4];
			for (unsigned i = 0; i < n; i++)
				got[i] = as_i(extract(v, i, t_f32()));
			for (unsigned i = 0; i < n; i++)
				wv(vdata + i, got[i]);
			return true;
		}
		Value *vals[4];
		for (unsigned i = 0; i < 4; i++)
			vals[i] = i < n ? as_f(rv(vdata + i)) : cf(0.0f);
		BasicBlock *cont = nullptr;
		guard_begin(&cont);
		// The mask names all four values: a typed store is written as one vector of four, and the writer of the
		// card's shader takes as many values as the mask names but builds the vector from four. With fewer named,
		// the rest were never set and the shader named values that do not exist (port start of 2026-12-02 22:49: the
		// graphics driver's compiler fell over such a shader). The values the instruction does not carry are 0.
		dx(DXIL::Op::BufferStore, t_void(), t_f32(),
		   { h, index, undef_i, vals[0], vals[1], vals[2], vals[3], c32(0xf) });
		guard_end(cont);
		return true;
	}

	// By element number (idxen): the hardware's place is the element number times the element size its description
	// holds, plus the offsets. That size is the one the shader's own second table gives for the place the description
	// came from (element_size); the program made the description from the same declaration. With idxen and offen both,
	// the element number is in vaddr and the offset in the register after it.
	Value *byte = add(base, soff);
	if (inst_offset)
		byte = add(byte, c32(inst_offset));
	if (idxen)
	{
		uint32_t stride = facts[first_reg].stride;
		// A constant buffer by element number: the shader's table gives no element size for a constant buffer. Its
		// element is taken to be 16 bytes, the row the PC's own read of a constant buffer at a computed place counts
		// in. Inferred, not measured on the Windows console: the program names no element size when it makes a
		// constant-buffer view, and its shaders load four words for each number. The weave's own translator read
		// these loads the same way until 2026-12-03 (whiwhi weave/shader_pc.cpp, indexed_constant_load), and the
		// picture ExCorvus saw then was drawn by shaders read so.
		if (!stride && cls == DXIL::ResourceType::CBV)
			stride = 16;
		if (!stride || (stride & 3))
		{
			const char *kind = cls == DXIL::ResourceType::CBV ? "a constant buffer"
			                   : cls == DXIL::ResourceType::UAV ? "a writable buffer" : "a read-only buffer";
			char why[200];
			snprintf(why, sizeof(why),
			         "a buffer access by element number whose element size the shader's table does not give in whole "
			         "words (%u, %s%s)", unsigned(stride), kind,
			         facts[first_reg].kind == FactKind::RootBuffer ? ", a root buffer" : "");
			return refuse_at(ins, why);
		}
		byte = add(byte, mul(rv(vaddr), c32(stride)));
		if (offen)
			byte = add(byte, rv(vaddr + 1));
	}
	else if (offen)
		byte = add(byte, rv(vaddr));
	const bool constants = cls == DXIL::ResourceType::CBV;
	auto load_words = [&](Value *at, unsigned n, Value **out) {
		if (constants)
		{
			for (unsigned i = 0; i < n; i++)
				out[i] = cbuffer_word(h, i ? add(at, c32(4 * i)) : at);
			return;
		}
		Value *v = dx(DXIL::Op::BufferLoad, t_v4(t_i32()), t_v4(t_i32()), { h, at, undef_i });
		for (unsigned i = 0; i < n; i++)
			out[i] = extract(v, i, t_i32());
	};

	if (!is_store && !is_atomic)
	{
		if (op >= 0x08 && op <= 0x0b)
		{
			Value *word = nullptr;
			load_words(band(byte, c32(~3u)), 1, &word);
			Value *v = lshr(word, shl(band(byte, c32(3)), c32(3)));
			if (op == 0x08)
				v = band(v, c32(0xff));
			else if (op == 0x09)
				v = ashr(shl(v, c32(24)), c32(24));
			else if (op == 0x0a)
				v = band(v, c32(0xffff));
			else
				v = ashr(shl(v, c32(16)), c32(16));
			wv(vdata, v);
			return true;
		}
		const unsigned n = op == 0x0c ? 1 : op == 0x0d ? 2 : op == 0x0e ? 4 : op == 0x0f ? 3 : 0;
		if (!n)
			return refuse_at(ins, "a buffer load this door does not read");
		Value *got[4];
		load_words(byte, n, got);
		for (unsigned i = 0; i < n; i++)
			wv(vdata + i, got[i]);
		return true;
	}
	if (constants)
		return refuse_at(ins, "a write through a constant buffer's descriptor");
	if (is_store)
	{
		const unsigned n = op == 0x1c ? 1 : op == 0x1d ? 2 : op == 0x1e ? 4 : op == 0x1f ? 3 : 0;
		if (!n)
			return refuse_at(ins, "a buffer store of a byte or of a 16-bit value");
		Value *vals[4];
		for (unsigned i = 0; i < 4; i++)
			vals[i] = i < n ? rv(vdata + i) : undef_i;
		BasicBlock *cont = nullptr;
		guard_begin(&cont);
		dx(DXIL::Op::BufferStore, t_void(), t_i32(),
		   { h, byte, undef_i, vals[0], vals[1], vals[2], vals[3], c32((1u << n) - 1) });
		guard_end(cont);
		return true;
	}

	DXIL::AtomicBinOp bop = DXIL::AtomicBinOp::Invalid;
	bool cmpswap = false;
	switch (op)
	{
	case 0x30: bop = DXIL::AtomicBinOp::Exchange; break;
	case 0x31: cmpswap = true; break;
	case 0x32: bop = DXIL::AtomicBinOp::IAdd; break;
	case 0x33: bop = DXIL::AtomicBinOp::Sub; break;
	case 0x35: bop = DXIL::AtomicBinOp::IMin; break;
	case 0x36: bop = DXIL::AtomicBinOp::UMin; break;
	case 0x37: bop = DXIL::AtomicBinOp::IMax; break;
	case 0x38: bop = DXIL::AtomicBinOp::UMax; break;
	case 0x39: bop = DXIL::AtomicBinOp::And; break;
	case 0x3a: bop = DXIL::AtomicBinOp::Or; break;
	case 0x3b: bop = DXIL::AtomicBinOp::Xor; break;
	default:
		return refuse_at(ins, "a buffer atomic this door does not read");
	}
	// The compare-swap's data: the value stored first, the value compared after it.
	Value *data = rv(vdata);
	Value *cmp = cmpswap ? rv(vdata + 1) : nullptr;
	BasicBlock *cont = nullptr;
	guard_begin(&cont);
	Value *old;
	if (cmpswap)
		old = dx(DXIL::Op::AtomicCompareExchange, t_i32(), t_i32(), { h, byte, undef_i, undef_i, cmp, data });
	else
		old = dx(DXIL::Op::AtomicBinOp, t_i32(), t_i32(), { h, c32(uint32_t(bop)), byte, undef_i, undef_i, data });
	if (glc)
		wv_raw(vdata, old);
	guard_end(cont);
	return true;
}

// ---------------------------------------------------------------------------------------------------- images

bool Door::emit_mimg(const MInst &ins)
{
	const MimgFields &m = ins.mimg;
	const unsigned op = ins.opcode;
	if (m.d16 && (op == 0x0e || (op >= 0x0f && op <= 0x1f)))
		return refuse_at(ins, "an image size query or atomic with 16-bit data");
	if (m.tfe || m.lwe)
		return refuse_at(ins, "an image access that also returns a fault flag");
	if (m.r128)
		return refuse_at(ins, "an image access through a 128-bit descriptor");

	static const DXIL::ResourceKind kinds[8] = {
		DXIL::ResourceKind::Texture1D,      DXIL::ResourceKind::Texture2D,      DXIL::ResourceKind::Texture3D,
		DXIL::ResourceKind::TextureCube,    DXIL::ResourceKind::Texture1DArray, DXIL::ResourceKind::Texture2DArray,
		DXIL::ResourceKind::Texture2DMS,    DXIL::ResourceKind::Texture2DMSArray
	};
	const unsigned *coords_of = kImageCoords;
	const unsigned dim = m.dim & 7;
	const DXIL::ResourceKind kind = kinds[dim];
	const bool msaa = dim >= 6;

	// The address registers in order: the first in vaddr; with nsa, each further one a byte of the extra words
	// (Mesa ACO, aco_assembler.cpp: one register number per byte, after the instruction's two words). Which value
	// lies in which register, and in which half of it with 16-bit addresses: mimg_address_layout.
	std::vector<ImageAddress> layout;
	if (!mimg_address_layout(ins, layout) && op <= 0x80)
		return refuse_at(ins, "an image instruction this door does not read");
	unsigned next = 0;
	bool short_of_registers = false;
	auto h2f = [&](Value *v16) { return dx(DXIL::Op::LegacyF16ToF32, t_f32(), nullptr, { v16 }); };
	auto f2h = [&](Value *f) { return band(dx(DXIL::Op::LegacyF32ToF16, t_i32(), nullptr, { f }), c32(0xffff)); };
	auto address_word = [&](const ImageAddress &a) -> Value * {
		const unsigned k = a.word;
		if (m.nsa == 0 || k == 0)
			return rv(m.vaddr + k);
		const unsigned i = k - 1;
		if (i / 4 >= ins.address_word_count)
		{
			short_of_registers = true;
			return c32(0);
		}
		return rv((ins.address_words[i / 4] >> (8 * (i % 4))) & 0xff);
	};
	// The next address value as a whole number: a 16-bit one zero-extended (whole-number places are unsigned).
	auto address = [&]() -> Value * {
		const unsigned k = next++;
		if (k >= layout.size())
		{
			short_of_registers = true;
			return c32(0);
		}
		Value *w = address_word(layout[k]);
		if (layout[k].half < 0)
			return w;
		return layout[k].half ? lshr(w, c32(16)) : band(w, c32(0xffff));
	};
	// The next address value as a floating-point number: a 16-bit one is a half.
	auto faddress = [&]() -> Value * {
		const bool half = next < layout.size() && layout[next].half >= 0;
		Value *v = address();
		return half ? h2f(v) : as_f(v);
	};
	// The registers the results go into: one value to a register, or with 16-bit data (d16) two to a register, the
	// first in the low half, as halves (a last single one leaves the high half zero).
	auto put_values = [&](Value *const *values, unsigned k) {
		if (!m.d16)
		{
			for (unsigned i = 0; i < k; i++)
				wv(m.vdata + i, values[i]);
			return;
		}
		for (unsigned i = 0; i < k; i += 2)
		{
			Value *lo = f2h(as_f(values[i]));
			Value *hi = i + 1 < k ? f2h(as_f(values[i + 1])) : c32(0);
			wv(m.vdata + i / 2, bor(lo, shl(hi, c32(16))));
		}
	};
	// The components the mask names, in order.
	auto put_components = [&](Value *v4, Type *elem) {
		Value *got[4];
		unsigned k = 0;
		for (unsigned c = 0; c < 4; c++)
			if (m.dmask & (1u << c))
			{
				Value *x = extract(v4, c, elem);
				got[k++] = elem == t_f32() ? as_i(x) : x;
			}
		put_values(got, k);
	};
	const unsigned first_reg = m.srsrc * 4;
	if (first_reg <= kLastSgpr && facts[first_reg].kind == FactKind::RootBuffer)
		return refuse_at(ins, "an image descriptor built from a root buffer's address");
	Value *undef_i = UndefValue::get(t_i32());
	Value *undef_f = UndefValue::get(t_f32());
	Value *h = nullptr, *base = nullptr;
	DXIL::ResourceType cls = DXIL::ResourceType::SRV;

	// ---- loads, stores, size queries and atomics: whole-number coordinates. The view's format decides how the
	// data is converted, as the descriptor's format does on the hardware; the bits pass through unchanged.
	if (op <= 0x1f)
	{
		const bool load = op == 0x00 || op == 0x01;
		const bool store = op == 0x08;
		const bool resinfo = op == 0x0e;
		const bool atomic = op >= 0x0f;
		if (!load && !store && !resinfo && !atomic)
			return refuse_at(ins, "an image load or store this door does not read (packed, or a store to a chosen level)");
		if (!resinfo && dim == 3)
			return refuse_at(ins, "a load, store or atomic on a cube image");
		if ((store || atomic) && msaa)
			return refuse_at(ins, "a write into a multisampled image");
		if (op == 0x01 && msaa)
			return refuse_at(ins, "a level of detail on a multisampled image");
		DXIL::AtomicBinOp bop = DXIL::AtomicBinOp::Invalid;
		bool cmpswap = false;
		if (atomic)
		{
			switch (op)
			{
			case 0x0f: bop = DXIL::AtomicBinOp::Exchange; break;
			case 0x10: cmpswap = true; break;
			case 0x11: bop = DXIL::AtomicBinOp::IAdd; break;
			case 0x12: bop = DXIL::AtomicBinOp::Sub; break;
			case 0x14: bop = DXIL::AtomicBinOp::IMin; break;
			case 0x15: bop = DXIL::AtomicBinOp::UMin; break;
			case 0x16: bop = DXIL::AtomicBinOp::IMax; break;
			case 0x17: bop = DXIL::AtomicBinOp::UMax; break;
			case 0x18: bop = DXIL::AtomicBinOp::And; break;
			case 0x19: bop = DXIL::AtomicBinOp::Or; break;
			case 0x1a: bop = DXIL::AtomicBinOp::Xor; break;
			default:
				return refuse_at(ins, "an image atomic this door does not read");
			}
		}
		if (!descriptor_handle(ins, first_reg, 8, (store || atomic) ? 3 : -1, kind, &h, &cls, &base,
		                       atomic ? DXIL::ComponentType::U32 : DXIL::ComponentType::F32))
			return false;
		if (cls == DXIL::ResourceType::CBV)
			return refuse_at(ins, "an image access through a constant buffer's descriptor");
		if (resinfo)
		{
			Value *mip = address();
			if (short_of_registers)
				return refuse_at(ins, "an image address with more registers than its extra words name");
			Value *v = dx(DXIL::Op::GetDimensions, t_v4(t_i32()), t_v4(t_i32()),
			              { h, cls == DXIL::ResourceType::SRV ? mip : undef_i });
			put_components(v, t_i32());
			return true;
		}
		const unsigned n = coords_of[dim] - (msaa ? 1 : 0);
		Value *c[3] = { undef_i, undef_i, undef_i };
		for (unsigned i = 0; i < n; i++)
			c[i] = address();
		Value *sample_or_mip = undef_i;
		if (msaa || op == 0x01)
			sample_or_mip = address();
		else if (load && cls == DXIL::ResourceType::SRV)
			sample_or_mip = c32(0);
		if (short_of_registers)
			return refuse_at(ins, "an image address with more registers than its extra words name");
		if (load)
		{
			Value *v = dx(DXIL::Op::TextureLoad, t_v4(t_f32()), t_v4(t_f32()),
			              { h, sample_or_mip, c[0], c[1], c[2], undef_i, undef_i, undef_i });
			put_components(v, t_f32());
			return true;
		}
		if (store)
		{
			// The values the mask names, in order: one to a register, or with 16-bit data two to a register as
			// halves, the first in the low half.
			Value *vals[4];
			unsigned k = 0;
			for (unsigned i = 0; i < 4; i++)
			{
				if (!(m.dmask & (1u << i)))
				{
					vals[i] = cf(0.0f);
					continue;
				}
				if (m.d16)
				{
					Value *w = rv(m.vdata + k / 2);
					vals[i] = h2f(k % 2 ? lshr(w, c32(16)) : band(w, c32(0xffff)));
				}
				else
					vals[i] = as_f(rv(m.vdata + k));
				k++;
			}
			BasicBlock *cont = nullptr;
			guard_begin(&cont);
			dx(DXIL::Op::TextureStore, t_void(), t_f32(),
			   { h, c[0], c[1], c[2], vals[0], vals[1], vals[2], vals[3], c32(0xf) });
			guard_end(cont);
			return true;
		}
		// The compare-swap's data: the value stored first, the value compared after it.
		Value *data = rv(m.vdata);
		Value *cmp = cmpswap ? rv(m.vdata + 1) : nullptr;
		BasicBlock *cont = nullptr;
		guard_begin(&cont);
		Value *old;
		if (cmpswap)
			old = dx(DXIL::Op::AtomicCompareExchange, t_i32(), t_i32(), { h, c[0], c[1], c[2], cmp, data });
		else
			old = dx(DXIL::Op::AtomicBinOp, t_i32(), t_i32(), { h, c32(uint32_t(bop)), c[0], c[1], c[2], data });
		if (m.glc)
			wv_raw(m.vdata, old);
		guard_end(cont);
		return true;
	}

	// ---- samples: the address holds [bias][z-compare][derivatives][coordinates][level or clamp] (the offset forms
	// are not read here). A sample whose level of detail the card works out from the neighbouring pixels (the plain,
	// clamped and biased forms) is written in a pixel shader, as the PC's own such sample: the door's branches are
	// the wave's own, so the pixels of a quad take them together. Outside a pixel shader it stays unread.
	if (op >= 0x20 && op <= 0x3f)
	{
		const unsigned form = op & 7;  // 0 -, 1 _CL, 2 _D, 3 _D_CL, 4 _L, 5 _B, 6 _B_CL, 7 _LZ
		const bool compare = (op & 8) != 0;
		if (op & 0x10)
			return refuse_at(ins, "a sample with an offset register");
		const bool implicit = form == 0 || form == 1 || form == 5 || form == 6;
		const bool biased = form == 5 || form == 6;
		if (implicit && !(drawing && in.stage == 0))
			return refuse_at(ins, "a sample whose level of detail comes from neighbouring lanes");
		if (biased && compare)
			return refuse_at(ins, "a comparing sample with a bias: not yet");
		if (dim == 3)
			return refuse_at(ins, "a sample from a cube image (the program's coordinates are already on a face)");
		if (msaa)
			return refuse_at(ins, "a sample from a multisampled image");
		if (m.unorm)
			return refuse_at(ins, "a sample with coordinates in texels");
		if (!descriptor_handle(ins, first_reg, 8, 0, kind, &h, &cls, &base))
			return false;
		if (cls != DXIL::ResourceType::SRV)
			return refuse_at(ins, "a sample from an image that is no read-only view");
		Value *s = nullptr;
		if (!sampler_handle(ins, m.ssamp * 4, &s, compare))
			return false;
		Value *bias = biased ? faddress() : nullptr;
		Value *dref = compare ? faddress() : nullptr;
		const unsigned grads = kImageGradients[dim];
		Value *ddx[3] = { undef_f, undef_f, undef_f }, *ddy[3] = { undef_f, undef_f, undef_f };
		if (form == 2 || form == 3)
		{
			for (unsigned i = 0; i < grads; i++)
				ddx[i] = faddress();
			for (unsigned i = 0; i < grads; i++)
				ddy[i] = faddress();
		}
		Value *c[4] = { undef_f, undef_f, undef_f, undef_f };
		for (unsigned i = 0; i < coords_of[dim]; i++)
			c[i] = faddress();
		Value *lod = form == 4 ? faddress() : cf(0.0f);
		Value *clamp = (form == 3 || form == 1 || form == 6) ? faddress() : undef_f;
		if (short_of_registers)
			return refuse_at(ins, "an image address with more registers than its extra words name");
		Vector<Value *> args = { h, s, c[0], c[1], c[2], c[3], undef_i, undef_i, undef_i };
		DXIL::Op opx;
		if (implicit)
		{
			opx = biased ? DXIL::Op::SampleBias : compare ? DXIL::Op::SampleCmp : DXIL::Op::Sample;
			if (biased)
				args.push_back(bias);
			if (compare)
				args.push_back(dref);
			args.push_back(clamp);
		}
		else if (form == 4 || form == 7)
		{
			opx = compare ? DXIL::Op::SampleCmpLevel : DXIL::Op::SampleLevel;
			if (compare)
				args.push_back(dref);
			args.push_back(lod);
		}
		else
		{
			opx = compare ? DXIL::Op::SampleCmpGrad : DXIL::Op::SampleGrad;
			if (compare)
				args.push_back(dref);
			for (auto *g : ddx)
				args.push_back(g);
			for (auto *g : ddy)
				args.push_back(g);
			args.push_back(clamp);
		}
		Value *v = dx(opx, t_v4(t_f32()), t_v4(t_f32()), std::move(args));
		if (compare)
		{
			// The comparison gives one value; it goes into each place the mask names.
			Value *r = as_i(extract(v, 0, t_f32()));
			Value *same[4];
			unsigned k = 0;
			for (unsigned i = 0; i < 4; i++)
				if (m.dmask & (1u << i))
					same[k++] = r;
			put_values(same, k);
		}
		else
			put_components(v, t_f32());
		return true;
	}

	// ---- gathers: one component of the four texels around the place, from the top level.
	if (op >= 0x40 && op <= 0x5f)
	{
		const unsigned form = op & 7;
		const bool compare = (op & 8) != 0;
		if (op & 0x10)
			return refuse_at(ins, "a gather with an offset register");
		if (form != 7)
			return refuse_at(ins, "a gather from a level other than the top one");
		if (dim != 1 && dim != 5)
			return refuse_at(ins, "a gather from an image that is not two-dimensional");
		if (m.unorm)
			return refuse_at(ins, "a gather with coordinates in texels");
		unsigned channel = 0;
		switch (m.dmask)
		{
		case 1: channel = 0; break;
		case 2: channel = 1; break;
		case 4: channel = 2; break;
		case 8: channel = 3; break;
		default:
			return refuse_at(ins, "a gather whose mask names more than one component");
		}
		if (!descriptor_handle(ins, first_reg, 8, 0, kind, &h, &cls, &base))
			return false;
		if (cls != DXIL::ResourceType::SRV)
			return refuse_at(ins, "a gather from an image that is no read-only view");
		Value *s = nullptr;
		if (!sampler_handle(ins, m.ssamp * 4, &s, compare))
			return false;
		Value *dref = compare ? faddress() : nullptr;
		Value *c[4] = { undef_f, undef_f, undef_f, undef_f };
		for (unsigned i = 0; i < coords_of[dim]; i++)
			c[i] = faddress();
		if (short_of_registers)
			return refuse_at(ins, "an image address with more registers than its extra words name");
		Vector<Value *> args = { h, s, c[0], c[1], c[2], c[3], undef_i, undef_i, c32(channel) };
		if (compare)
			args.push_back(dref);
		Value *v = dx(compare ? DXIL::Op::TextureGatherCmp : DXIL::Op::TextureGather, t_v4(t_f32()), t_v4(t_f32()),
		              std::move(args));
		Value *got[4];
		for (unsigned i = 0; i < 4; i++)
			got[i] = as_i(extract(v, i, t_f32()));
		put_values(got, 4);
		return true;
	}

	switch (op)
	{
	case 0x60: return refuse_at(ins, "a level-of-detail query");
	case 0x80: return refuse_at(ins, "a load of one sample of each fragment (msaa_load)");
	case 0xe6:
	case 0xe7: return refuse_at(ins, "a ray intersection test");
	default: return refuse_at(ins, "an image instruction this door does not read");
	}
}

// ---------------------------------------------------------------------------------------------------- readings

// What the door reads of the shader where it may state its settings (the module's header, its record and what lies
// between the record and the code, the directory entry of kind 0x12, 'PSV0'), side by side with what its own
// instructions show it expects. Words of the module's description, never of its code.
std::string Door::reading() const
{
	std::string s;
	char line[320];
	const auto &m = in.module;
	auto word_at = [&](size_t at) -> uint32_t {
		if (at + 4 > m.size())
			return 0;
		return uint32_t(m[at]) | (uint32_t(m[at + 1]) << 8) | (uint32_t(m[at + 2]) << 16) | (uint32_t(m[at + 3]) << 24);
	};
	auto words = [&](const char *title, size_t from, size_t to) {
		snprintf(line, sizeof(line), "  %s (+0x%zx to +0x%zx):", title, from, to);
		s += line;
		size_t n = 0;
		for (size_t at = from; at + 4 <= to; at += 4, n++)
		{
			if (n % 8 == 0)
			{
				snprintf(line, sizeof(line), "\n    +0x%04zx", at);
				s += line;
			}
			snprintf(line, sizeof(line), " %08x", word_at(at));
			s += line;
		}
		s += "\n";
	};

	snprintf(line, sizeof(line),
	         "  'PSV0': %s, %u bytes of runtime information, stage %u, lanes %u to %u, threads %u x %u x %u\n",
	         in.has_psv ? "present" : "absent", in.psv_info_bytes, in.stage, in.wave_lanes_min, in.wave_lanes_max,
	         in.threads[0], in.threads[1], in.threads[2]);
	s += line;
	s += "  directory:";
	for (auto &e : in.entries)
	{
		snprintf(line, sizeof(line), " {kind 0x%x, %u bytes}", e.kind, e.size);
		s += line;
	}
	s += "\n  entry of kind 0x12:";
	for (uint32_t w : in.words_12)
	{
		snprintf(line, sizeof(line), " %08x", w);
		s += line;
	}
	s += "\n";
	const size_t record = in.program.record_offset, code_at = in.program.code_offset;
	snprintf(line, sizeof(line),
	         "  module: %zu bytes; the number at header place +0x%x; record at +0x%zx; code at +0x%zx, %u bytes "
	         "(program %u bytes, %u instructions)\n",
	         m.size(), in.program.header_place, record, code_at, unsigned(in.program.code_bytes),
	         unsigned(in.program.program_bytes), unsigned(in.program.instructions));
	s += line;
	words("header", 0, std::min<size_t>(0x78, m.size()));
	if (record > 0x78)
		words("between the header and the record", 0x78, std::min<size_t>(record, 0x78 + 0x100));
	if (code_at > record)
		words("the record, and what follows it up to the code", record, std::min<size_t>(code_at, record + 0x200));
	{
		// What follows the program inside the module (where a shader's own data would travel with its code), up to
		// 2 KiB and a little more (the loads through s0:s1 reach byte 1928).
		const size_t after = code_at + in.program.program_bytes;
		if (after < m.size())
			words("after the program, to the module's end or 2112 bytes", after, std::min<size_t>(m.size(), after + 0x840));
	}
	s += "  first table {kind, offset, count, register, last}:";
	for (auto &e : in.tables.layout)
	{
		snprintf(line, sizeof(line), " {%u, %u, %u, %u, %08x}", e.kind, e.offset_words, e.count, e.shader_register,
		         e.last);
		s += line;
	}
	s += "\n  second table {first, offset, register, word 3, last}:";
	for (auto &e : in.tables.resources)
	{
		snprintf(line, sizeof(line), " {%08x, %u, %u, %08x, %08x}", e.first, e.offset_words, e.shader_register,
		         e.word3, e.last);
		s += line;
	}
	s += "\n";

	// What the code shows, in its order (a register counts as read at the start when no earlier instruction wrote it).
	{
		const size_t at = record + 0x78;
		if (at + 16 <= m.size())
		{
			const uint32_t r2 = word_at(at);
			snprintf(line, sizeof(line),
			         "  setup words: RSRC2 %08x (user registers %u, group number x%s y%s z%s, wave count and place %s, "
			         "scratch %s, thread numbers %u, group memory %u bytes), threads %u x %u x %u; the record: %u user "
			         "registers, %u bytes of group memory\n",
			         r2, (r2 >> 1) & 31, (r2 >> 7) & 1 ? "+" : "-", (r2 >> 8) & 1 ? "+" : "-", (r2 >> 9) & 1 ? "+" : "-",
			         (r2 >> 10) & 1 ? "yes" : "no", (r2 & 1) ? "yes" : "no", 1 + ((r2 >> 11) & 3), ((r2 >> 15) & 0x1ff) * 512,
			         word_at(at + 4), word_at(at + 8), word_at(at + 12), word_at(record + 0x14) >> 16, word_at(record + 0x4c));
			s += line;
		}
	}
	unsigned w32 = 0, w64 = 0;
	bool lane_level = false;
	std::string which;
	wave_evidence(&w32, &w64, &lane_level, &which);
	if (!which.empty())
		s += "  lane forms: " + which + "\n";
	std::array<bool, 128> s_written{}, s_listed{};
	std::array<bool, 256> v_written{};
	std::array<bool, 3> v_listed{};
	std::string reads, thread_numbers;
	unsigned top_v = 0, group_memory = 0, getpc = 0, setpc = 0, exec_writes = 0;
	for (auto &ins : code())
	{
		std::array<bool, 128> rs{}, wsr{};
		std::array<bool, 256> rvr{}, wvr{};
		register_use(ins, rs, wsr, rvr, wvr);
		for (unsigned r = 0; r < 128; r++)
		{
			if (!rs[r] || s_written[r] || s_listed[r])
				continue;
			s_listed[r] = true;
			const char *special = r == kVccLo ? "vcc_lo" : r == kVccHi ? "vcc_hi" : r == kM0 ? "m0" :
			                      r == kExecLo ? "exec_lo" : r == kExecHi ? "exec_hi" : nullptr;
			reads += reads.empty() ? "" : " ";
			reads += special ? std::string(special) : "s" + std::to_string(r);
			reads += named_by_table(r) ? "(table)" : "";
		}
		for (unsigned v = 0; v < 3; v++)
			if (rvr[v] && !v_written[v] && !v_listed[v])
			{
				v_listed[v] = true;
				thread_numbers += thread_numbers.empty() ? "" : " ";
				thread_numbers += "v" + std::to_string(v);
			}
		for (unsigned r = 0; r < 128; r++)
			if (wsr[r])
				s_written[r] = true;
		for (unsigned v = 0; v < 256; v++)
			if (wvr[v] || rvr[v])
			{
				if (wvr[v])
					v_written[v] = true;
				top_v = std::max(top_v, v);
			}
		if (wsr[kExecLo] || wsr[kExecHi])
			exec_writes++;
		if (ins.format == WalkFormat::kDs && ins.opcode != 0x14 && ins.opcode != 0x35 && ins.opcode != 0xb2 &&
		    ins.opcode != 0xb3)
			group_memory++;
		if (ins.format == WalkFormat::kSop1 && ins.opcode == 31)
			getpc++;
		if (ins.format == WalkFormat::kSop1 && (ins.opcode == 32 || ins.opcode == 33))
			setpc++;
	}
	snprintf(line, sizeof(line),
	         "  the code shows: 32-lane forms %u, 64-lane forms %u, lane by lane %s; EXEC written %u times; group "
	         "memory used %u times; s_getpc %u, s_setpc/s_swappc %u; highest vector register v%u\n",
	         w32, w64, lane_level ? "yes" : "no", exec_writes, group_memory, getpc, setpc, top_v);
	s += line;
	s += "  read at its start: " + (reads.empty() ? std::string("nothing") : reads) + "; thread numbers: " +
	     (thread_numbers.empty() ? std::string("none") : thread_numbers) + "\n";
	return s;
}

// ---------------------------------------------------------------------------------------------------- analysis

// What the shader's code does, counted, for every shader of the program's (ExCorvus, 2026-12-01: "analyze the code of
// these shaders what they really do, instead of thinking about them as shaders"): what it reads and writes, what kind
// of work it does, its loops, and how it uses what the four registers s0..s3 hold at its start where its table does not
// name them. Counts and roles only, never the code itself.
std::string Door::analysis() const
{
	unsigned n_instr = 0, branches = 0, loops = 0, ends = 0, barriers = 0, scalar = 0, getpc = 0, setpc = 0, messages = 0;
	unsigned s_load = 0, s_buffer_load = 0, s_other = 0;
	unsigned buf_load = 0, buf_store = 0, buf_atomic = 0;
	unsigned img_load = 0, img_store = 0, img_atomic = 0, img_size = 0, sample = 0, sample_level = 0, sample_grad = 0,
	         sample_implicit = 0, sample_compare = 0, gather = 0, ray = 0, img_other = 0;
	unsigned lds_read = 0, lds_write = 0, lds_atomic = 0, lane_exchange = 0;
	unsigned glob_load = 0, glob_store = 0, glob_atomic = 0, scratch_access = 0;
	unsigned f32 = 0, transcendental = 0, conversion = 0, f16 = 0, packed = 0, integer = 0, compares = 0, moves = 0,
	         lane = 0, dpp = 0, other_valu = 0, exports = 0;
	std::string four;
	unsigned four_noted = 0;
	std::array<bool, 4> four_written{};

	for (auto &ins : code())
	{
		n_instr++;
		const unsigned op = ins.opcode;
		// How what the four registers s0..s3 hold at the start is used: as what, by which instruction. Only reads of a
		// register the door found read before it is written (input_s) and not yet written in the code's order; a read
		// after the shader filled the register itself says nothing about what it was given.
		{
			std::array<bool, 128> rsr{}, wsr{};
			std::array<bool, 256> rvr{}, wvr{};
			register_use(ins, rsr, wsr, rvr, wvr);
			bool reads_four = false;
			for (unsigned r = 0; r < 4; r++)
				reads_four = reads_four || (rsr[r] && input_s[r] && !four_written[r] && !named_by_table(r));
			for (unsigned r = 0; r < 4; r++)
				four_written[r] = four_written[r] || wsr[r];
			if (reads_four && four_noted < 8)
			{
				const char *role = "a value";
				if (ins.format == WalkFormat::kSmem && ins.smem.sbase * 2 <= 3)
					role = op >= 8 && op <= 12 ? "the descriptor of a scalar buffer load" : "the address of a scalar load";
				else if (ins.format == WalkFormat::kMubuf && ins.mubuf.srsrc == 0)
					role = "the descriptor of a buffer access";
				else if (ins.format == WalkFormat::kMtbuf && ins.mtbuf.srsrc == 0)
					role = "the descriptor of a typed buffer access";
				else if (ins.format == WalkFormat::kMimg && ins.mimg.srsrc == 0)
					role = "the descriptor of an image access";
				else if (ins.format == WalkFormat::kMimg && ins.mimg.ssamp == 0)
					role = "the sampler of an image access";
				else if (ins.format == WalkFormat::kFlat && ins.flat.saddr <= 3)
					role = "the address of a global memory access";
				char one[160];
				snprintf(one, sizeof(one), "%s%s %u at 0x%x as %s", four.empty() ? "" : "; ", isa_format_name(ins.format),
				         op, unsigned(ins.pc), role);
				four += one;
				four_noted++;
			}
		}
		switch (ins.format)
		{
		case WalkFormat::kSopp:
			if (is_branch(ins))
			{
				branches++;
				if (sext16(ins.immediate) < 0)
					loops++;
			}
			else if (is_end(ins))
				ends++;
			else if (op == 10)
				barriers++;
			else if (op == 16 || op == 17)
				messages++;
			else
				scalar++;
			break;
		case WalkFormat::kSop1:
			if (op == 31)
				getpc++;
			else if (op == 32 || op == 33)
				setpc++;
			scalar++;
			break;
		case WalkFormat::kSop2:
		case WalkFormat::kSopc:
		case WalkFormat::kSopk:
			scalar++;
			break;
		case WalkFormat::kSmem:
			if (op <= 4)
				s_load++;
			else if (op >= 8 && op <= 12)
				s_buffer_load++;
			else
				s_other++;
			break;
		case WalkFormat::kMubuf:
		case WalkFormat::kMtbuf:
		{
			unsigned words = 0;
			const int dir = buffer_data_use(ins.format == WalkFormat::kMtbuf, op, &words);
			if (ins.format == WalkFormat::kMubuf && (op == 0x71 || op == 0x72))
				break;
			if (dir < 0)
				buf_load++;
			else if (dir > 0)
				buf_store++;
			else
				buf_atomic++;
			break;
		}
		case WalkFormat::kMimg:
			if (op == 0x00 || op == 0x01 || (op >= 0x02 && op <= 0x05))
				img_load++;
			else if (op >= 0x08 && op <= 0x0b)
				img_store++;
			else if (op == 0x0e)
				img_size++;
			else if (op >= 0x0f && op <= 0x1f)
				img_atomic++;
			else if ((op >= 0x20 && op <= 0x3f) || (op >= 0x68 && op <= 0x6f) || (op >= 0xa0 && op <= 0xbb) ||
			         (op >= 0xe8 && op <= 0xef))
			{
				sample++;
				const unsigned form = op & 7;
				if (op & 8)
					sample_compare++;
				if (op <= 0x3f && (form == 4 || form == 7))
					sample_level++;
				else if (op <= 0x3f && (form == 2 || form == 3))
					sample_grad++;
				else if (op <= 0x3f)
					sample_implicit++;
				else
					sample_grad++;
			}
			else if (op >= 0x40 && op <= 0x61)
				gather++;
			else if (op == 0xe6 || op == 0xe7)
				ray++;
			else
				img_other++;
			break;
		case WalkFormat::kDs:
		{
			unsigned d0 = 0, d1 = 0, out = 0;
			ds_data_use(op, &d0, &d1, &out);
			if (op == 0x35 || op == 0xb2 || op == 0xb3)
				lane_exchange++;
			else if ((op <= 0x13 || op == 0x15 || (op >= 0x20 && op <= 0x34)) && op != 0x0d && op != 0x0e && op != 0x0f &&
			         op != 0x14)
				lds_atomic++;
			else if (out)
				lds_read++;
			else if (d0)
				lds_write++;
			break;
		}
		case WalkFormat::kFlat:
			if (ins.flat.seg == 1)
				scratch_access++;
			else if (op >= 0x08 && op <= 0x0f)
				glob_load++;
			else if (op >= 0x18 && op <= 0x1f)
				glob_store++;
			else if (op >= 0x30)
				glob_atomic++;
			else
				glob_load++;
			break;
		case WalkFormat::kExp:
			exports++;
			break;
		case WalkFormat::kVop3p:
			packed++;
			break;
		case WalkFormat::kVop1:
		case WalkFormat::kVop2:
		case WalkFormat::kVopc:
		case WalkFormat::kVop3:
		{
			const unsigned op3 = ins.format == WalkFormat::kVop1 ? 0x180 + op : ins.format == WalkFormat::kVop2 ? 0x100 + op : op;
			if (ins.has_constant_word && ins.src[0].kind == OperandKind::kInline &&
			    (ins.src[0].index == kDpp16 || ins.src[0].index == kDpp8 || ins.src[0].index == kDpp8Fi))
				dpp++;
			if (op3 < 0x100)
				compares++;
			else if (op3 == 0x182 || op3 == 0x360 || op3 == 0x361 || op3 == 0x365 || op3 == 0x366 || op3 == 0x377 ||
			         op3 == 0x378)
				lane++;
			else if (op3 == 0x181 || op3 == 0x101 || op3 == 0x1e5)
				moves++;
			else if ((op3 >= 0x1a5 && op3 <= 0x1b6) || op3 == 0x1a0)
				transcendental++;
			else if ((op3 >= 0x185 && op3 <= 0x194) || op3 == 0x12f || op3 == 0x15e || op3 == 0x368 || op3 == 0x369 ||
			         op3 == 0x36a || op3 == 0x36b || (op3 >= 0x1d0 && op3 <= 0x1d3))
				conversion++;
			else if ((op3 >= 0x132 && op3 <= 0x13a) || (op3 >= 0x1d4 && op3 <= 0x1df) || op3 == 0x34b ||
			         (op3 >= 0x351 && op3 <= 0x357 && op3 != 0x352 && op3 != 0x353 && op3 != 0x355 && op3 != 0x356))
				f16++;
			else if ((op3 >= 0x103 && op3 <= 0x108) || op3 == 0x10f || op3 == 0x110 || (op3 >= 0x11f && op3 <= 0x121) ||
			         (op3 >= 0x12b && op3 <= 0x12d) || op3 == 0x140 || op3 == 0x141 || op3 == 0x14b || op3 == 0x151 ||
			         op3 == 0x154 || op3 == 0x157 || op3 == 0x15f || op3 == 0x16d || op3 == 0x16f || op3 == 0x362 ||
			         op3 == 0x1bf || op3 == 0x1c0)
				f32++;
			else if ((op3 >= 0x109 && op3 <= 0x11e) || (op3 >= 0x125 && op3 <= 0x12a) || (op3 >= 0x142 && op3 <= 0x14f) ||
			         (op3 >= 0x152 && op3 <= 0x15d) || (op3 >= 0x169 && op3 <= 0x16c) || op3 == 0x176 || op3 == 0x177 ||
			         op3 == 0x178 || (op3 >= 0x2ff && op3 <= 0x319) || (op3 >= 0x340 && op3 <= 0x347) || op3 == 0x363 ||
			         op3 == 0x364 || (op3 >= 0x36d && op3 <= 0x37f) || (op3 >= 0x1b7 && op3 <= 0x1bb))
				integer++;
			else
				other_valu++;
			break;
		}
		default:
			break;
		}
	}

	unsigned srv = 0, uav = 0, cbv = 0, samplers = 0;
	for (auto &e : in.tables.resources)
	{
		if (e.resource_class == 0)
			srv++;
		else if (e.resource_class == 3)
			uav++;
		else if (e.resource_class == 2)
			cbv++;
		else if (e.resource_class == 1)
			samplers++;
	}
	unsigned tables = 0, constants = 0, addresses = 0, fixed = 0, heaps = 0, sampler_tables = 0;
	for (auto &e : in.tables.layout)
	{
		if (e.kind == 3)
			tables++;
		else if (e.kind == 0)
			constants++;
		else if (e.kind == 1)
			addresses++;
		else if (e.kind == 4)
			fixed++;
		else if (e.kind == 5)
			heaps++;
		else if (e.kind == 6)
			sampler_tables++;
	}

	std::string s;
	char line[400];
	snprintf(line, sizeof(line),
	         "  shape: %u instructions, %u branches (%u back to an earlier place), %u ends, %u barriers; threads %u x %u "
	         "x %u; scalar work %u; scalar loads by address %u, from buffers %u, other %u%s%s%s\n",
	         n_instr, branches, loops, ends, barriers, in.threads[0], in.threads[1], in.threads[2], scalar, s_load,
	         s_buffer_load, s_other, getpc ? ", reads its own code address" : "", setpc ? ", jumps to an address" : "",
	         messages ? ", messages to the hardware" : "");
	s += line;
	snprintf(line, sizeof(line),
	         "  reads: buffers %u, pictures %u, samples %u (at a level %u, with derivatives %u, by neighbouring lanes %u, "
	         "compared %u), gathers %u, picture sizes %u, ray tests %u, group memory %u, global memory %u\n",
	         buf_load, img_load, sample, sample_level, sample_grad, sample_implicit, sample_compare, gather, img_size, ray,
	         lds_read, glob_load);
	s += line;
	snprintf(line, sizeof(line),
	         "  writes: buffers %u, pictures %u, group memory %u, global memory %u, scratch %u, exports %u; atomics: "
	         "buffers %u, pictures %u, group memory %u, global memory %u\n",
	         buf_store, img_store, lds_write, glob_store, scratch_access, exports, buf_atomic, img_atomic, lds_atomic,
	         glob_atomic);
	s += line;
	snprintf(line, sizeof(line),
	         "  vector work: float %u, transcendental %u, conversions %u, 16-bit float %u, packed 16-bit %u, integer and "
	         "bits %u, compares %u, moves and selects %u, lane functions %u, lane exchanges %u, DPP %u, other %u\n",
	         f32, transcendental, conversion, f16, packed, integer, compares, moves, lane, lane_exchange, dpp, other_valu);
	s += line;
	snprintf(line, sizeof(line),
	         "  declared: %u read-only, %u writable, %u constant buffers, %u samplers; root parameters: %u table places, "
	         "%u constants, %u addresses, %u fixed samplers, %u heaps, %u sampler tables\n",
	         srv, uav, cbv, samplers, tables, constants, addresses, fixed, heaps, sampler_tables);
	s += line;
	if (!four.empty())
		s += "  s0..s3 as given at the start: " + four + "\n";
	const std::string turn = colour_turn();
	if (!turn.empty())
		s += "  brightness and colour to red, green and blue: " + turn + "\n";
	return s;
}

// The numbers of the turn from a brightness layer and two colour layers to red, green and blue, as the public
// standards give them (ITU-R BT.601, BT.709 and BT.2020, full range and the studio range of 16 to 235), sought among
// the constant words of the shader's code (a literal operand, or the constant of a multiply-add). A shader that
// puts a video's layers together carries them, unless it takes them from a constant buffer. Two or more of them make
// the shader one to name (ExCorvus, 2026-12-01, looking for the shader that puts the intro video's layers together).
std::string Door::colour_turn() const
{
	struct Number
	{
		float value;
		const char *name;
	};
	static const Number kNumbers[] = {
		{ 1.402f, "1.402 (BT.601 red from colour)" },        { 0.344136f, "0.344 (BT.601 green from blue colour)" },
		{ 0.714136f, "0.714 (BT.601 green from red colour)" }, { 1.772f, "1.772 (BT.601 blue from colour)" },
		{ 1.164383f, "1.164 (studio range brightness)" },    { 1.596027f, "1.596 (BT.601 studio red)" },
		{ 0.391762f, "0.392 (BT.601 studio green from blue)" }, { 0.812968f, "0.813 (BT.601 studio green from red)" },
		{ 2.017232f, "2.017 (BT.601 studio blue)" },          { 1.5748f, "1.575 (BT.709 red from colour)" },
		{ 0.187324f, "0.187 (BT.709 green from blue colour)" }, { 0.468124f, "0.468 (BT.709 green from red colour)" },
		{ 1.8556f, "1.856 (BT.709 blue from colour)" },       { 1.792741f, "1.793 (BT.709 studio red)" },
		{ 0.213249f, "0.213 (BT.709 studio green from blue)" }, { 0.532909f, "0.533 (BT.709 studio green from red)" },
		{ 2.112402f, "2.112 (BT.709 studio blue)" },          { 1.4746f, "1.475 (BT.2020 red from colour)" },
		{ 0.164553f, "0.165 (BT.2020 green from blue colour)" }, { 0.571353f, "0.571 (BT.2020 green from red colour)" },
		{ 1.8814f, "1.881 (BT.2020 blue from colour)" },
	};
	constexpr size_t kCount = sizeof(kNumbers) / sizeof(kNumbers[0]);
	std::array<bool, kCount> found{};
	unsigned pictures_read = 0, pictures_written = 0;
	for (auto &ins : code())
	{
		if (ins.format == WalkFormat::kMimg)
		{
			const unsigned op = ins.opcode;
			if (op <= 0x05 || (op >= 0x20 && op <= 0x3f) || (op >= 0x40 && op <= 0x61) || (op >= 0x68 && op <= 0x6f) ||
			    (op >= 0xa0 && op <= 0xbb) || (op >= 0xe8 && op <= 0xef))
				pictures_read++;
			else if (op >= 0x08 && op <= 0x0b)
				pictures_written++;
		}
		if (!ins.has_constant_word)
			continue;
		float v = 0.0f;
		memcpy(&v, &ins.constant_word, sizeof(v));
		const float a = v < 0.0f ? -v : v;
		for (size_t i = 0; i < kCount; i++)
			if (a > kNumbers[i].value - 0.0012f && a < kNumbers[i].value + 0.0012f)
				found[i] = true;
	}
	std::string names;
	unsigned n = 0;
	for (size_t i = 0; i < kCount; i++)
		if (found[i])
		{
			names += n ? ", " : "";
			names += kNumbers[i].name;
			n++;
		}
	if (n < 2)
		return std::string();
	char tail[96];
	snprintf(tail, sizeof(tail), "; it reads pictures %u times and writes pictures %u times", pictures_read,
	         pictures_written);
	return std::to_string(n) + " of the numbers (" + names + ")" + tail;
}

// ---------------------------------------------------------------------------------------------------- the shader

// What the PC needs to know about the shader besides its code: the entry point with its thread-group size and
// wave size, the shader model, and the resource ranges the handles name.
bool Door::emit_metadata()
{
	auto meta_u = [&](uint32_t v) -> MDOperand * { return ctx.construct<ConstantAsMetadata>(&mod, c32(v)); };
	auto meta_null = [&]() -> MDOperand * { return ctx.construct<MDOperand>(&mod, MetadataKind::None); };
	auto meta_s = [&](const char *s) -> MDOperand * { return ctx.construct<MDString>(&mod, String(s)); };
	auto node = [&](Vector<MDOperand *> ops) -> MDNode * {
		auto *n = ctx.construct<MDNode>(&mod, std::move(ops));
		n->set_tween_id(++md_tween);
		mod.add_unnamed_metadata(n);
		return n;
	};
	auto named = [&](const char *name, MDNode *n) {
		auto *nm = ctx.construct<NamedMDNode>(&mod, String(name), Vector<MDNode *>{ n });
		mod.add_named_metadata(String(name), nm);
	};
	auto list = [&](Vector<MDOperand *> &nodes) -> MDOperand * { return nodes.empty() ? meta_null() : node(nodes); };

	Vector<MDOperand *> props;
	props.push_back(meta_u(uint32_t(DXIL::ShaderPropertyTag::ShaderFlags)));
	props.push_back(ctx.construct<ConstantAsMetadata>(&mod, c64(0)));
	if (!drawing)
	{
		props.push_back(meta_u(uint32_t(DXIL::ShaderPropertyTag::NumThreads)));
		props.push_back(node({ meta_u(threads[0]), meta_u(threads[1]), meta_u(threads[2]) }));
	}
	if (wave)
	{
		// The wave size the program was made for: its lane masks and lane functions count on it.
		props.push_back(meta_u(uint32_t(DXIL::ShaderPropertyTag::WaveSize)));
		props.push_back(node({ meta_u(wave) }));
	}

	// A drawing stage's signatures: each element of the program's own lists, its name, index, system value and
	// component type unchanged (the graphics library links one stage's outputs to the next stage's inputs by name),
	// one row at the element's register, its columns from its mask. A pixel input's interpolation mode is the one
	// 'PSV0' gives for it; where 'PSV0' gives none, linear at the centre for an ordinary input and linear without
	// perspective for the position (the weave's measured reading of the program's pixel shaders, 2026-11-28).
	Vector<MDOperand *> signatures[2];
	if (drawing)
	{
		for (int output = 0; output < 2; output++)
		{
			const auto &els = output ? in.outputs.elements : in.inputs.elements;
			const auto &psv = output ? in.psv_outputs : in.psv_inputs;
			for (size_t i = 0; i < els.size(); i++)
			{
				const SignatureElement &e = els[i];
				DXIL::Semantic semantic = DXIL::Semantic::User;
				switch (e.system_value)
				{
				case 0: semantic = DXIL::Semantic::User; break;
				case 1: semantic = DXIL::Semantic::Position; break;
				case 2: semantic = DXIL::Semantic::ClipDistance; break;
				case 3: semantic = DXIL::Semantic::CullDistance; break;
				case 4: semantic = DXIL::Semantic::RenderTargetArrayIndex; break;
				case 5: semantic = DXIL::Semantic::ViewPortArrayIndex; break;
				case 6: semantic = DXIL::Semantic::VertexID; break;
				case 7: semantic = DXIL::Semantic::PrimitiveID; break;
				case 8: semantic = DXIL::Semantic::InstanceID; break;
				case 9: semantic = DXIL::Semantic::IsFrontFace; break;
				case 10: semantic = DXIL::Semantic::SampleIndex; break;
				case 64: semantic = DXIL::Semantic::Target; break;
				case 65: semantic = DXIL::Semantic::Depth; break;
				case 66: semantic = DXIL::Semantic::Coverage; break;
				case 67: semantic = DXIL::Semantic::DepthGreaterEqual; break;
				case 68: semantic = DXIL::Semantic::DepthLessEqual; break;
				case 69: semantic = DXIL::Semantic::StencilRef; break;
				default:
					return refuse("a drawing shader's list names a system value this door does not carry",
					              e.name + " (" + std::to_string(e.system_value) + ")");
				}
				DXIL::ComponentType type;
				switch (e.component_type)
				{
				case 1: type = DXIL::ComponentType::U32; break;
				case 2: type = DXIL::ComponentType::I32; break;
				case 3: type = DXIL::ComponentType::F32; break;
				default:
					return refuse("a drawing shader's list names a component type this door does not carry",
					              e.name + " (" + std::to_string(e.component_type) + ")");
				}
				unsigned first = 0, count = 0;
				while (first < 4 && !(e.mask & (1u << first)))
					first++;
				while (first + count < 4 && (e.mask & (1u << (first + count))))
					count++;
				if (!count)
					return refuse("a drawing shader's list has an element with no component", e.name);
				DXIL::InterpolationMode mode = DXIL::InterpolationMode::Undefined;
				if (in.stage == 0 && !output)
				{
					mode = e.system_value == 1 ? DXIL::InterpolationMode::LinearNoperspective
					       : type == DXIL::ComponentType::F32 ? DXIL::InterpolationMode::Linear
					                                          : DXIL::InterpolationMode::Constant;
					for (auto &p : psv)
						if (p.name == e.name && !p.indexes.empty() && p.indexes[0] == e.index && p.interpolation &&
						    p.interpolation < uint8_t(DXIL::InterpolationMode::Invalid))
							mode = DXIL::InterpolationMode(p.interpolation);
					// Read with the interpolation move: the first vertex's value, a constant input.
					if (flat_inputs.count(unsigned(i)))
						mode = DXIL::InterpolationMode::Constant;
				}
				signatures[output].push_back(node({ meta_u(uint32_t(i)), meta_s(e.name.c_str()),
				                                    meta_u(uint32_t(type)), meta_u(uint32_t(semantic)),
				                                    e.index ? (MDOperand *)node({ meta_u(e.index) }) : meta_null(),
				                                    meta_u(uint32_t(mode)), meta_u(1), meta_u(count),
				                                    meta_u(e.shader_register), meta_u(first), meta_null() }));
			}
		}
	}
	named("dx.entryPoints", node({ ctx.construct<ConstantAsMetadata>(&mod, func), meta_s("main"),
	                               node({ list(signatures[0]), list(signatures[1]), meta_null() }), meta_null(),
	                               node(props) }));
	named("llvm.ident", node({ meta_s("xbox door") }));
	named("dx.shaderModel", node({ meta_s(!drawing ? "cs" : in.stage == 1 ? "vs" : "ps"), meta_u(6), meta_u(0) }));
	named("dx.resources", node({ list(srv_nodes), list(uav_nodes), list(cbv_nodes), list(sampler_nodes) }));
	return true;
}

bool Door::translate()
{
	drawing = in.has_stage && (in.stage == 0 || in.stage == 1);
	if (drawing)
	{
		// A drawing stage: its lists of inputs and outputs, as the program wrote them, are its signatures.
		std::string lists = std::to_string(in.inputs.elements.size()) + " input(s), " +
		                    std::to_string(in.outputs.elements.size()) + " output(s)";
		if (in.has_psv_elements)
			lists += "; 'PSV0' names " + std::to_string(in.psv_inputs.size()) + " and " +
			         std::to_string(in.psv_outputs.size());
		if (!in.signature_reason.empty())
			lists += "; " + in.signature_reason;
		if (!in.has_inputs || !in.has_outputs)
			return refuse("a drawing shader whose lists of inputs and outputs could not be read", lists);
		for (auto &e : in.outputs.elements)
			if (e.system_value != 1 &&
			    std::find(param_registers.begin(), param_registers.end(), e.shader_register) == param_registers.end())
				param_registers.push_back(e.shader_register);
		std::sort(param_registers.begin(), param_registers.end());
		for (auto &e : in.inputs.elements)
			if (e.system_value == 0 &&
			    std::find(input_registers.begin(), input_registers.end(), e.shader_register) == input_registers.end())
				input_registers.push_back(e.shader_register);
		std::sort(input_registers.begin(), input_registers.end());
	}
	else
	{
		if (!in.has_stage || in.stage != 5)
			return refuse("not a calculating shader");
		if (!in.has_threads || !in.threads[0] || !in.threads[1] || !in.threads[2])
			return refuse("the shader does not declare the size of its thread group");
		threads[0] = in.threads[0];
		threads[1] = in.threads[1];
		threads[2] = in.threads[2];
	}
	if (!build_blocks() || !decide_wave())
		return false;
	if (drawing && wave && in.stage == 1 && wave != vendor_lanes())
	{
		// The lane count a drawing shader's masks count on is handed on with the shader (its wave size), and the
		// graphics library asks the driver for it. The PC's drivers take such a wish for a pixel shader; for a
		// vertex shader they take none (AMD's and the public list of stages, 2026-12-03), and it runs with the
		// vendor's ordinary count. A vertex shader made for another count waits.
		char counts[96];
		snprintf(counts, sizeof(counts), "the shader's %u, the vendor's ordinary %u", wave, vendor_lanes());
		return refuse("a vertex shader whose lane masks count on a lane count the PC cannot be asked for in a vertex "
		              "stage: not yet", counts);
	}

	// What the program does as a whole: whether it writes its lane mask, whether it uses the group's memory, and
	// which vector registers it touches (the next one too: the second half of a 64-bit value).
	unsigned top_vgpr = 0;
	auto touch = [&](unsigned r, unsigned n) {
		if (r + n > top_vgpr)
			top_vgpr = r + n;
	};
	for (auto &ins : code())
	{
		std::array<bool, 128> rsr{}, wsr{};
		std::array<bool, 256> rvr{}, wvr{};
		register_use(ins, rsr, wsr, rvr, wvr);
		if (wsr[kExecLo] || wsr[kExecHi])
			exec_dynamic = true;
		for (unsigned r = 0; r < 256; r++)
			if (rvr[r] || wvr[r])
				touch(r, 2);
		if (ins.format == WalkFormat::kMimg)
		{
			touch(ins.mimg.vdata, 5);
			touch(ins.mimg.vaddr, 4);
			for (unsigned i = 0; i < 4u * ins.address_word_count; i++)
				touch((ins.address_words[i / 4] >> (8 * (i % 4))) & 0xff, 1);
		}
		if (ins.format == WalkFormat::kDs && ins.opcode != 0x14 && ins.opcode != 0x35 && ins.opcode != 0xb2 &&
		    ins.opcode != 0xb3)
			uses_lds = true;
	}
	max_vgpr = top_vgpr ? std::min(top_vgpr, 256u) - 1 : 0;

	if (!find_inputs() || !(drawing ? read_drawing_setup() : read_setup_words()) || !check_inputs())
		return false;
	if (uses_lds)
	{
		const uint32_t bytes = std::min<uint32_t>(lds_bytes, 65536);
		lds_words = bytes / 4;
		lds_spare = bytes + 4 <= 65536;
	}
	if (!run_facts())
		return false;
	if (!find_front_doors())
		return false;

	// The function: the entry block with the registers, then the program's own blocks that can be reached, then the
	// front doors of the loops it can enter at more than one place.
	auto *ft = ctx.construct<FunctionType>(ctx, t_void(), Vector<Type *>{});
	func = ctx.construct<Function>(ft, ++tween, mod);
	mod.add_value_name(tween, "main");
	entry = ctx.construct<BasicBlock>(ctx);
	all_bbs.push_back(entry);
	for (auto &b : blocks)
		if (b.facts_known)
		{
			b.bb = ctx.construct<BasicBlock>(ctx);
			all_bbs.push_back(b.bb);
		}
	if (!blocks[0].bb)
		return refuse("the program's first block cannot be reached");
	for (auto &fd : front_doors)
	{
		fd.bb = ctx.construct<BasicBlock>(ctx);
		all_bbs.push_back(fd.bb);
	}

	if (!emit_prologue())
		return false;
	BasicBlock *first = edge_target(-1, 0);
	cur->add_successor(first);
	emit(ctx.construct<BranchInst>(first));
	for (auto &b : blocks)
		if (b.bb && !emit_block(b))
			return false;
	emit_front_doors();
	if (!emit_metadata())
		return false;
	func->set_basic_blocks(std::move(all_bbs));
	mod.add_function_implementation(func);
	return true;
}

}  // namespace

// The door's way in: a container whose DXIL part carries the GPU's own machine code. Returns the module dxil-spirv
// converts, or null with the reason in the log (the caller then keeps the shader where it was).
Module *parseXboxMachineCode(LLVMContext &context, const void *data, size_t size)
{
	const auto *bytes = static_cast<const uint8_t *>(data);
	// Named by a fingerprint of its bytes, never by anything in it.
	uint64_t print = 1469598103934665603ull;
	for (size_t i = 0; i < size; i++)
		print = (print ^ bytes[i]) * 1099511628211ull;
	char label[64];
	snprintf(label, sizeof(label), "%016llx, %llu bytes", static_cast<unsigned long long>(print),
	         static_cast<unsigned long long>(size));

	DoorInput in = read_door_input(bytes, size);
	if (!in.ok)
	{
		note_door_result(false, "the container could not be read: " + in.reason, label);
		return nullptr;
	}
	auto *module = context.construct<Module>(context);
	Door door(context, *module, in);
	const bool made = door.translate();
	const std::string detail = door.detail().empty() ? std::string() : "; " + door.detail();
	if (made)
		note_door_result(true, std::string(), std::string(label) + ": " + door.summary());
	else
		note_door_result(false, door.reason(), std::string(label) + door.where() + detail);
	// The notes about a shader (what its code does, counted; the colour turn; the readings) are a measurement: each
	// is put together and written to a file on this PC while the program's pipeline request waits, under the lock all
	// shaders share. They are made only in a measuring run (WHIWHI_MEASURE=1, the weave's own switch). Outside one the
	// door reads the shader, writes the card's shader, and counts made and not made in the log, nothing more.
	if (door_notes_wanted())
	{
		const int category = door.lane_category();
		const std::string outcome =
		    made ? "made (" + door.summary() + ")" : "not made: " + door.reason() + door.where() + detail;
		note_analysis(label, kLaneCategories[category], outcome, door.analysis());
		const std::string turn = door.colour_turn();
		if (!turn.empty())
			note_colour_turn(label, outcome, turn);
		if (g_readings_left[category].load() > 0)
			note_reading(category, label, outcome, door.reading());
	}
	return made ? module : nullptr;
}

}  // namespace LLVMBC
