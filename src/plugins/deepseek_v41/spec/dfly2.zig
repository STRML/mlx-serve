//! DeepSeek-V4.1-Flash DFly2 block-parallel speculative drafter (`DFlyDeepseekV41DraftModel`).
//!
//! Reads the target's already-cached sliding-window latents (`st.layers[L_i].win`),
//! shared KV-source global compressed latents (`st.layers[kv_src].comp`), per-layer
//! target indexer top-k picks (`st.dfly_topk[i]`, two-segment layout: not deduplicated
//! against the window), and post-norm final hidden (`st.dfly_last_hidden`).
//! Shares the target's `embed_tokens` and `lm_head` with zero drafter KV cache.
//!
//! Reference: AngelSlim/DS-V4.1-Flash-DFly2-B6 / Tencent/AngelSpec (arXiv:2611.34776).

const std = @import("std");
const builtin = @import("builtin");
const mlx = @import("../../../mlx/ffi.zig");
const env = @import("../../../env.zig");
const log = @import("../../../sdk/util/log.zig");
const dsv41 = @import("../deepseek_v41.zig");

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const Scope = dsv41.Scope;
const Lin = dsv41.Lin;
const Bank = dsv41.Bank;
const Layer = dsv41.Layer;
const Hc = dsv41.Hc;
const Rope = dsv41.Rope;
const Dsv41Model = dsv41.Dsv41Model;
const State = dsv41.State;
const none: A = .{ .ctx = null };

pub const MAX_LAYERS: usize = 8;
pub const MAX_BLOCK_SLOTS: usize = 16;

const crt = struct {
    extern "c" fn open(path: [*:0]const u8, oflag: c_int, ...) c_int;
    extern "c" fn close(fd: c_int) c_int;
    extern "c" fn pread(fd: c_int, buf: [*]u8, count: usize, offset: i64) isize;
};

fn preadExact(fd: c_int, buf: []u8, offset: u64) !void {
    var done: usize = 0;
    while (done < buf.len) {
        const rc = crt.pread(fd, buf.ptr + done, buf.len - done, @intCast(offset + done));
        if (rc <= 0) return error.Dfly2ReadFailed;
        done += @intCast(rc);
    }
}

fn dim(x: A, axis: isize) usize {
    const sh = mlx.getShape(x);
    const ax: usize = if (axis < 0) @intCast(@as(isize, @intCast(sh.len)) + axis) else @intCast(axis);
    return @intCast(sh[ax]);
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// True when `dir/config.json` names a DFly2 drafter (`dfly_config` or `DFlyDeepseekV41DraftModel`).
pub fn probeIsDfly2(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8) bool {
    if (dir_path.len == 0) return false;
    var dir = std.Io.Dir.openDirAbsolute(io, dir_path, .{}) catch return false;
    defer dir.close(io);
    const raw = dir.readFileAlloc(io, "config.json", allocator, .limited(2 << 20)) catch return false;
    defer allocator.free(raw);
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    if (parsed.value.object.get("dfly_config")) |dc| {
        if (dc == .object) return true;
    }
    if (parsed.value.object.get("architectures")) |archs| {
        if (archs == .array) {
            for (archs.array.items) |it| {
                if (it == .string and std.mem.eql(u8, it.string, "DFlyDeepseekV41DraftModel")) return true;
            }
        }
    }
    return false;
}

pub const DflyConfig = struct {
    block_size: usize = 6,
    causal_block: bool = false,
    mask_token_id: u32 = 128799,
    n_layers: usize = 3,
    target_kv_layers: [MAX_LAYERS]usize = @splat(0),
    target_index_layers: [MAX_LAYERS]usize = @splat(0),
    index_topk: usize = 512,
    sliding_window: usize = 128,

    hidden_size: usize = 5120,
    num_heads: usize = 64,
    head_dim: usize = 512,
    rope_head_dim: usize = 64,
    q_lora_rank: usize = 1280,
    o_lora_rank: usize = 1024,
    o_groups: usize = 8,
    moe_intermediate_size: usize = 2304,
    top_k: usize = 3,
    hc_mult: usize = 4,
    hc_sinkhorn_iters: usize = 20,
    hc_eps: f32 = 1e-6,
    rms_norm_eps: f32 = 1e-20,
    swiglu_limit: f32 = 10.0,
    routed_scaling_factor: f32 = 1.5,

    rope_theta: f64 = 160000.0,
    rope_orig_seq_len: u32 = 65536,
    rope_factor: f64 = 16.0,
    rope_beta_fast: f64 = 32.0,
    rope_beta_slow: f64 = 1.0,

    mtp_fusion_slot0: bool = true,
    hc_intermediate_size: usize = 5120,
    ac_source_layer: usize = 2,
    ac_block_keys: bool = true,
    ac_block_gated: bool = true,
    ac_block_kv_in_embed: bool = true,
    ac_max_block_slots: usize = 16,
};

fn jsonUsize(obj: std.json.ObjectMap, key: []const u8, def: usize) usize {
    const v = obj.get(key) orelse return def;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else def,
        else => def,
    };
}

fn jsonF64(obj: std.json.ObjectMap, key: []const u8, def: f64) f64 {
    const v = obj.get(key) orelse return def;
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => def,
    };
}

fn jsonBool(obj: std.json.ObjectMap, key: []const u8, def: bool) bool {
    const v = obj.get(key) orelse return def;
    return if (v == .bool) v.bool else def;
}

pub fn parseConfig(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8) !DflyConfig {
    var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{});
    defer dir.close(io);
    const raw = try dir.readFileAlloc(io, "config.json", allocator, .limited(2 << 20));
    defer allocator.free(raw);
    return parseConfigJson(allocator, raw);
}

pub fn parseConfigJson(allocator: std.mem.Allocator, raw: []const u8) !DflyConfig {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.Dfly2ConfigInvalid;
    const root = parsed.value.object;
    const tc = if (root.get("text_config")) |v| (if (v == .object) v.object else root) else root;
    const dc_val = root.get("dfly_config") orelse return error.Dfly2ConfigInvalid;
    if (dc_val != .object) return error.Dfly2ConfigInvalid;
    const dc = dc_val.object;

    // DFly2's 128-expert draft MoE uses top_k=3 (AngelSpec dfly2_dsv41_flash_draft_config.json,
    // paper §5.1 ~1.1B active params, matching target dspark_num_experts_per_tok=3); HF's exported
    // text_config copies the 384-expert target's num_experts_per_tok=6 verbatim, so never read it.
    const top_k = jsonUsize(dc, "num_experts_per_tok", jsonUsize(tc, "dspark_num_experts_per_tok", 3));

    var cfg: DflyConfig = .{
        .block_size = jsonUsize(dc, "block_size", 6),
        .causal_block = jsonBool(dc, "causal_block", false),
        .mask_token_id = @intCast(jsonUsize(dc, "mask_token_id", 128799)),
        .index_topk = jsonUsize(dc, "index_topk", jsonUsize(tc, "index_topk", 512)),
        .sliding_window = jsonUsize(tc, "sliding_window", 128),
        .hidden_size = jsonUsize(tc, "hidden_size", 5120),
        .num_heads = jsonUsize(tc, "num_attention_heads", 64),
        .head_dim = jsonUsize(tc, "head_dim", 512),
        .rope_head_dim = jsonUsize(tc, "qk_rope_head_dim", 64),
        .q_lora_rank = jsonUsize(tc, "q_lora_rank", 1280),
        .o_lora_rank = jsonUsize(tc, "o_lora_rank", 1024),
        .o_groups = jsonUsize(tc, "o_groups", 8),
        .moe_intermediate_size = jsonUsize(tc, "moe_intermediate_size", 2304),
        .top_k = top_k,
        .hc_mult = jsonUsize(tc, "hc_mult", 4),
        .hc_sinkhorn_iters = jsonUsize(tc, "hc_sinkhorn_iters", 20),
        .hc_eps = @floatCast(jsonF64(tc, "hc_eps", 1e-6)),
        .rms_norm_eps = @floatCast(jsonF64(tc, "rms_norm_eps", 1e-20)),
        .swiglu_limit = @floatCast(jsonF64(tc, "swiglu_limit", 10.0)),
        .routed_scaling_factor = @floatCast(jsonF64(tc, "routed_scaling_factor", 1.5)),
    };
    if (cfg.block_size < 2 or cfg.block_size > MAX_BLOCK_SLOTS) return error.Dfly2ConfigInvalid;

    if (dc.get("target_kv_layers")) |arr| {
        if (arr != .array or arr.array.items.len == 0 or arr.array.items.len > MAX_LAYERS) return error.Dfly2ConfigInvalid;
        cfg.n_layers = arr.array.items.len;
        for (arr.array.items, 0..) |it, i| {
            if (it != .integer or it.integer < 0) return error.Dfly2ConfigInvalid;
            cfg.target_kv_layers[i] = @intCast(it.integer);
            cfg.target_index_layers[i] = @intCast(it.integer);
        }
    }
    if (dc.get("target_index_layers")) |arr| {
        if (arr != .array or arr.array.items.len != cfg.n_layers) return error.Dfly2ConfigInvalid;
        for (arr.array.items, 0..) |it, i| {
            if (it != .integer or it.integer < 0) return error.Dfly2ConfigInvalid;
            cfg.target_index_layers[i] = @intCast(it.integer);
        }
    }
    if (dc.get("rope")) |rv| if (rv == .object) {
        const r = rv.object;
        cfg.rope_theta = jsonF64(r, "theta", cfg.rope_theta);
        cfg.rope_orig_seq_len = @intCast(jsonUsize(r, "original_seq_len", cfg.rope_orig_seq_len));
        cfg.rope_factor = jsonF64(r, "factor", cfg.rope_factor);
        cfg.rope_beta_fast = jsonF64(r, "beta_fast", cfg.rope_beta_fast);
        cfg.rope_beta_slow = jsonF64(r, "beta_slow", cfg.rope_beta_slow);
    };
    if (dc.get("mtp_fusion")) |mv| {
        cfg.mtp_fusion_slot0 = mv == .string and std.mem.eql(u8, mv.string, "slot0");
    }
    if (dc.get("hidden_correction")) |hv| if (hv == .object) {
        cfg.hc_intermediate_size = jsonUsize(hv.object, "intermediate_size", cfg.hidden_size);
    };
    if (dc.get("attentive_correction")) |av| if (av == .object) {
        const a = av.object;
        const raw_src: i64 = if (a.get("source_layer")) |sv| (if (sv == .integer) sv.integer else -1) else -1;
        const nl: i64 = @intCast(cfg.n_layers);
        const resolved = @mod(raw_src, nl);
        cfg.ac_source_layer = @intCast(resolved);
        cfg.ac_block_keys = jsonBool(a, "block_keys", true);
        if (a.get("block_mode")) |bm| cfg.ac_block_gated = bm == .string and std.mem.eql(u8, bm.string, "gated");
        if (a.get("block_kv_in")) |bk| cfg.ac_block_kv_in_embed = bk == .string and std.mem.eql(u8, bk.string, "hidden_embed");
        cfg.ac_max_block_slots = jsonUsize(a, "max_block_slots", MAX_BLOCK_SLOTS);
    };
    return cfg;
}

pub const MtpFusion = struct {
    enorm: A, // [D] act
    hnorm: A, // [D] act
    eh_proj: Lin, // [D, 2*D]
    gate: A, // [1, D] act
};

pub const AttentiveCorr = struct {
    q_in: Lin, // [q_rank, 2*D]
    q_norm: A, // [q_rank] act
    wq_b: Lin, // [H*hd, q_rank]
    kv_in: Lin, // [hd, 2*D]
    kv_norm: A, // [hd] act
    attn_sink: A, // [1, H, 1] f32
    block_sink: A, // [1, H, 1] f32
    /// Pre-sliced `[1, H, slot + 1]` f32 for each slot `1..block_size-1`, ordered `back = [slot, slot-1, ..., 0]`.
    block_rel_bias: [MAX_BLOCK_SLOTS]A = @splat(none),
    block_gate: Lin, // [H, 2*D]
    /// Pre-sliced `[1, H]` f32 for each slot `1..block_size-1`.
    block_gate_bias: [MAX_BLOCK_SLOTS]A = @splat(none),
    /// Minimal Layer wrapper holding `wo_a` (`[og, ol, in]`) and `wo_b` (`[D, og*ol]`) for `dsv41.attnOutRoped`.
    out_layer: Layer,
};

pub const HiddenCorrection = struct {
    hidden_norm: A, // [D] act
    embed_norm: A, // [D] act
    gate_proj: Lin, // [inter, 2*D]
    up_proj: Lin, // [inter, 2*D]
    down_proj: Lin, // [D, inter]
    attn: AttentiveCorr,
};

pub const Dfly2 = struct {
    gpa: std.mem.Allocator,
    s: S,
    act: mlx.mlx_dtype,
    cfg: DflyConfig,
    rope_yarn: Rope,
    mtp_fusion: ?MtpFusion,
    layers: []Layer,
    final_norm: A,
    hc: HiddenCorrection,
    /// Top-K candidate count for hybrid lm_head scoring (0 = full vocab per slot).
    topk_head: usize = 0,
    owned: std.ArrayList(A) = .empty,

    pub fn deinit(self: *Dfly2) void {
        for (self.owned.items) |x| _ = mlx.mlx_array_free(x);
        self.owned.deinit(self.gpa);
        self.gpa.free(self.layers);
        self.gpa.destroy(self);
    }

    fn own(self: *Dfly2, x: A) !A {
        self.owned.append(self.gpa, x) catch |e| {
            _ = mlx.mlx_array_free(x);
            return e;
        };
        return x;
    }

    fn ownCast(self: *Dfly2, x: A, dt: mlx.mlx_dtype) !A {
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&o, x, dt, self.s));
        _ = try self.own(o);
        try mlx.check(mlx.mlx_array_eval(o));
        return o;
    }

    fn ownReshape(self: *Dfly2, x: A, shape: []const c_int) !A {
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&o, x, shape.ptr, shape.len, self.s));
        _ = try self.own(o);
        try mlx.check(mlx.mlx_array_eval(o));
        return o;
    }

    /// Which draft layer slot (0..n_layers-1) pairs with target index layer `li`, or null.
    pub fn targetIndexSlot(self: *const Dfly2, li: usize) ?usize {
        for (0..self.cfg.n_layers) |i| {
            if (self.cfg.target_index_layers[i] == li) return i;
        }
        return null;
    }
};

// ── Direct safetensors shard reader (supports F32, BF16, F16, I32, I8, F8_E8M0) ──

const TensorMeta = struct {
    shard_idx: usize,
    dtype: enum { f32, bf16, f16, i32, i8, f8_e8m0, u8 },
    shape: [4]usize = @splat(0),
    ndim: usize = 0,
    abs_offset: u64,
    byte_len: usize,
};

const ShardReader = struct {
    arena: std.heap.ArenaAllocator,
    fds: std.ArrayList(c_int) = .empty,
    tensors: std.StringHashMapUnmanaged(TensorMeta) = .empty,

    fn openDir(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8) !ShardReader {
        var sr: ShardReader = .{ .arena = std.heap.ArenaAllocator.init(gpa) };
        errdefer sr.deinit();
        const a = sr.arena.allocator();

        var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{ .iterate = true });
        defer dir.close(io);

        var shard_names: std.StringArrayHashMapUnmanaged(void) = .empty;
        if (dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(64 << 20))) |raw| {
            const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{});
            if (parsed == .object) {
                if (parsed.object.get("weight_map")) |wm| if (wm == .object) {
                    for (wm.object.values()) |v| if (v == .string) try shard_names.put(a, v.string, {});
                };
            }
        } else |_| {
            try shard_names.put(a, "model.safetensors", {});
        }
        if (shard_names.count() == 0) return error.Dfly2NoShards;

        for (shard_names.keys()) |name| {
            const full = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir_path, name }, 0);
            try sr.addFile(full);
        }
        return sr;
    }

    fn openSingleFile(gpa: std.mem.Allocator, abs_path: []const u8) !ShardReader {
        var sr: ShardReader = .{ .arena = std.heap.ArenaAllocator.init(gpa) };
        errdefer sr.deinit();
        const full = try sr.arena.allocator().dupeSentinel(u8, abs_path, 0);
        try sr.addFile(full);
        return sr;
    }

    fn addFile(self: *ShardReader, path: [*:0]const u8) !void {
        const a = self.arena.allocator();
        const fd = crt.open(path, 0); // O_RDONLY
        if (fd < 0) return error.Dfly2OpenFailed;
        const shard_idx = self.fds.items.len;
        self.fds.append(a, fd) catch |e| {
            _ = crt.close(fd);
            return e;
        };
        var hl: [8]u8 = undefined;
        try preadExact(fd, &hl, 0);
        const hlen = std.mem.readInt(u64, &hl, .little);
        if (hlen > 64 << 20) return error.Dfly2HeaderInvalid;
        const hbuf = try a.alloc(u8, @intCast(hlen));
        try preadExact(fd, hbuf, 8);
        const hdr = try std.json.parseFromSliceLeaky(std.json.Value, a, hbuf, .{});
        if (hdr != .object) return error.Dfly2HeaderInvalid;
        const base: u64 = 8 + hlen;

        var it = hdr.object.iterator();
        while (it.next()) |e| {
            if (std.mem.eql(u8, e.key_ptr.*, "__metadata__")) continue;
            if (e.value_ptr.* != .object) continue;
            const obj = e.value_ptr.object;
            const dt_v = obj.get("dtype") orelse continue;
            if (dt_v != .string) continue;
            const dt: @FieldType(TensorMeta, "dtype") = if (std.mem.eql(u8, dt_v.string, "F32"))
                .f32
            else if (std.mem.eql(u8, dt_v.string, "BF16"))
                .bf16
            else if (std.mem.eql(u8, dt_v.string, "F16"))
                .f16
            else if (std.mem.eql(u8, dt_v.string, "I32"))
                .i32
            else if (std.mem.eql(u8, dt_v.string, "I8"))
                .i8
            else if (std.mem.eql(u8, dt_v.string, "F8_E8M0"))
                .f8_e8m0
            else if (std.mem.eql(u8, dt_v.string, "U8"))
                .u8
            else
                continue;
            const sh_v = obj.get("shape") orelse continue;
            if (sh_v != .array or sh_v.array.items.len > 4) continue;
            var meta: TensorMeta = .{ .shard_idx = shard_idx, .dtype = dt, .abs_offset = 0, .byte_len = 0 };
            meta.ndim = sh_v.array.items.len;
            for (sh_v.array.items, 0..) |sv, k| {
                if (sv != .integer or sv.integer < 0) return error.Dfly2HeaderInvalid;
                meta.shape[k] = @intCast(sv.integer);
            }
            const off_v = obj.get("data_offsets") orelse continue;
            if (off_v != .array or off_v.array.items.len != 2) continue;
            const s0: u64 = @intCast(off_v.array.items[0].integer);
            const s1: u64 = @intCast(off_v.array.items[1].integer);
            meta.abs_offset = base + s0;
            meta.byte_len = @intCast(s1 - s0);
            try self.tensors.put(a, e.key_ptr.*, meta);
        }
    }

    fn deinit(self: *ShardReader) void {
        for (self.fds.items) |fd| _ = crt.close(fd);
        self.arena.deinit();
    }

    fn get(self: *const ShardReader, comptime fmt: []const u8, args: anytype) ?TensorMeta {
        var buf: [256]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, fmt, args) catch return null;
        return self.tensors.get(name);
    }

    /// Read one non-packed tensor into a fresh MLX array (caller owns / passes to `dfly.own`).
    fn readArray(self: *const ShardReader, gpa: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !A {
        const meta = self.get(fmt, args) orelse {
            var buf: [256]u8 = undefined;
            log.err("dfly2: missing tensor {s}\n", .{std.fmt.bufPrint(&buf, fmt, args) catch fmt});
            return error.MissingWeight;
        };
        const bytes = try gpa.alloc(u8, meta.byte_len);
        defer gpa.free(bytes);
        try preadExact(self.fds.items[meta.shard_idx], bytes, meta.abs_offset);
        var sh: [4]c_int = undefined;
        for (0..meta.ndim) |i| sh[i] = @intCast(meta.shape[i]);
        const mlx_dt: mlx.mlx_dtype = switch (meta.dtype) {
            .f32 => .float32,
            .bf16 => .bfloat16,
            .f16 => .float16,
            .i32 => .int32,
            .u8, .f8_e8m0 => .uint8,
            .i8 => .int8,
        };
        const arr = mlx.mlx_array_new_data(bytes.ptr, &sh, @intCast(meta.ndim), mlx_dt);
        if (arr.ctx == null) return error.Dfly2ArrayAlloc;
        try mlx.check(mlx.mlx_array_eval(arr));
        return arr;
    }
};

fn denseBitsFromEnv() u32 {
    const raw = env.get(.MLX_SERVE_DFLY2_DENSE_BITS) orelse return 0;
    const s = std.mem.trim(u8, std.mem.span(raw), " ");
    if (s.len == 0 or std.mem.eql(u8, s, "0")) return 0;
    if (std.mem.eql(u8, s, "8")) return 8;
    if (std.mem.eql(u8, s, "4")) return 4;
    log.warn("dfly2: ignoring unsupported MLX_SERVE_DFLY2_DENSE_BITS='{s}' (expected 0, 4, or 8)\n", .{s});
    return 0;
}

/// Load a 2D linear `[out, in]`: optionally affine-quantizes at load (`dense_bits` in {4, 8}, group_size=64)
/// when `act != .float32` and `in % 64 == 0`.
fn loadLin(dfly: *Dfly2, sr: *const ShardReader, dense_bits: u32, comptime fmt: []const u8, args: anytype) !Lin {
    const raw = try sr.readArray(dfly.gpa, fmt, args);
    if (dense_bits != 0 and dfly.act != .float32 and mlx.mlx_array_ndim(raw) == 2 and dim(raw, 1) % 64 == 0) {
        defer _ = mlx.mlx_array_free(raw);
        var src = raw;
        var cast_tmp = none;
        defer if (cast_tmp.ctx != null) {
            _ = mlx.mlx_array_free(cast_tmp);
        };
        if (mlx.mlx_array_dtype(raw) != dfly.act) {
            try mlx.check(mlx.mlx_astype(&cast_tmp, raw, dfly.act, dfly.s));
            src = cast_tmp;
        }
        var qv = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(qv);
        try mlx.check(mlx.mlx_quantize(&qv, src, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(@intCast(dense_bits)), "affine", none, dfly.s));
        var t: [3]A = undefined;
        for (&t, 0..) |*slot, i| {
            var o = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&o, qv, i));
            slot.* = try dfly.own(o);
        }
        try dsv41.evalAll(&t);
        return .{ .w = t[0], .s = t[1], .b = t[2], .qp = .{ .bits = dense_bits, .group_size = 64, .mode = .affine } };
    }
    if (mlx.mlx_array_dtype(raw) != dfly.act) {
        defer _ = mlx.mlx_array_free(raw);
        return .{ .w = try dfly.ownCast(raw, dfly.act) };
    }
    return .{ .w = try dfly.own(raw) };
}

fn loadNorm(dfly: *Dfly2, sr: *const ShardReader, comptime fmt: []const u8, args: anytype) !A {
    const raw = try sr.readArray(dfly.gpa, fmt, args);
    defer _ = mlx.mlx_array_free(raw);
    return dfly.ownCast(raw, dfly.act);
}

fn loadHc(dfly: *Dfly2, sr: *const ShardReader, li: usize, comptime which: []const u8) !Hc {
    const hc = dfly.cfg.hc_mult;
    const scale_raw = try sr.readArray(dfly.gpa, "model.layers.{d}.hc_" ++ which ++ "_scale", .{li});
    defer _ = mlx.mlx_array_free(scale_raw);
    const scale = try dfly.ownCast(scale_raw, .float32);
    var ids: [64]i32 = undefined;
    const mix = (2 + hc) * hc;
    for (0..mix) |k| ids[k] = if (k < hc) 0 else if (k < 2 * hc) 1 else 2;
    const idx = mlx.mlx_array_new_data(&ids, &[_]c_int{ci(mix)}, 1, .int32);
    defer _ = mlx.mlx_array_free(idx);
    var sv = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_take_axis(&sv, scale, idx, 0, dfly.s));
    _ = try dfly.own(sv);
    try mlx.check(mlx.mlx_array_eval(sv));

    const fn_raw = try sr.readArray(dfly.gpa, "model.layers.{d}.hc_" ++ which ++ "_fn", .{li});
    defer _ = mlx.mlx_array_free(fn_raw);
    const base_raw = try sr.readArray(dfly.gpa, "model.layers.{d}.hc_" ++ which ++ "_base", .{li});
    defer _ = mlx.mlx_array_free(base_raw);
    return .{
        .fn_w = try dfly.ownCast(fn_raw, .float32),
        .scale = sv,
        .base = try dfly.ownCast(base_raw, .float32),
    };
}

/// Fuse two same-format affine linears along axis 0 (`shared_experts.w1` + `w3`).
fn fuseSharedGu(dfly: *Dfly2, a: Lin, b: Lin) !?Lin {
    if (a.s.ctx == null or b.s.ctx == null or a.qp.bits != b.qp.bits or a.qp.group_size != b.qp.group_size or a.qp.mode != b.qp.mode or (a.b.ctx == null) != (b.b.ctx == null)) return null;
    var out: Lin = .{ .w = none, .qp = a.qp };
    inline for (.{ "w", "s", "b" }) |f| {
        const x = @field(a, f);
        if (x.ctx != null) {
            const vec = mlx.mlx_vector_array_new_data(&[_]A{ x, @field(b, f) }, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            var o = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 0, dfly.s));
            @field(out, f) = try dfly.own(o);
            try mlx.check(mlx.mlx_array_eval(o));
        }
    }
    return out;
}

/// Load a layer's routed experts directly into stacked MLX banks:
/// - MXFP4 (`I8` `.weight` `[out, in/2]` + `F8_E8M0` `.scale` `[out, in/32]`):
///   `pread` directly into one contiguous fused `gu` `[E, 2*inter, d/8]` u32 + scales `[E, 2*inter, d/32]` u8,
///   and one `down` `[E, d, inter/8]` u32 + scales `[E, d, inter/32]` u8! Zero double-buffering!
/// - Dense (`F32` / `BF16`, e.g. Phase 0 oracle): stack into `[E, out, in]` `dfly.act` banks.
fn loadExperts(dfly: *Dfly2, sr: *const ShardReader, li: usize, n_experts: usize) !dsv41.Experts {
    const gpa = dfly.gpa;
    const d = dfly.cfg.hidden_size;
    const inter = dfly.cfg.moe_intermediate_size;
    const w1_0 = sr.get("model.layers.{d}.ffn.experts.0.w1.weight", .{li}) orelse return error.MissingWeight;

    if (w1_0.dtype == .i8) {
        // MXFP4 packed: I8 [out, in/2] bytes == little-endian uint32 [out, in/8], scales F8_E8M0 [out, in/32] == uint8.
        const gu_w_bytes_per_half = inter * (d / 2);
        const gu_s_bytes_per_half = inter * (d / 32);
        const gu_w_buf = try gpa.alignedAlloc(u8, .@"4", n_experts * 2 * gu_w_bytes_per_half);
        defer gpa.free(gu_w_buf);
        const gu_s_buf = try gpa.alloc(u8, n_experts * 2 * gu_s_bytes_per_half);
        defer gpa.free(gu_s_buf);

        for (0..n_experts) |e| {
            const mw1 = sr.get("model.layers.{d}.ffn.experts.{d}.w1.weight", .{ li, e }) orelse return error.MissingWeight;
            const ms1 = sr.get("model.layers.{d}.ffn.experts.{d}.w1.scale", .{ li, e }) orelse return error.MissingWeight;
            const mw3 = sr.get("model.layers.{d}.ffn.experts.{d}.w3.weight", .{ li, e }) orelse return error.MissingWeight;
            const ms3 = sr.get("model.layers.{d}.ffn.experts.{d}.w3.scale", .{ li, e }) orelse return error.MissingWeight;
            if (mw1.byte_len != gu_w_bytes_per_half or mw3.byte_len != gu_w_bytes_per_half) return error.Dfly2ExpertGeometry;
            if (ms1.byte_len != gu_s_bytes_per_half or ms3.byte_len != gu_s_bytes_per_half) return error.Dfly2ExpertGeometry;
            const base_w = e * 2 * gu_w_bytes_per_half;
            const base_s = e * 2 * gu_s_bytes_per_half;
            try preadExact(sr.fds.items[mw1.shard_idx], gu_w_buf[base_w .. base_w + gu_w_bytes_per_half], mw1.abs_offset);
            try preadExact(sr.fds.items[mw3.shard_idx], gu_w_buf[base_w + gu_w_bytes_per_half .. base_w + 2 * gu_w_bytes_per_half], mw3.abs_offset);
            try preadExact(sr.fds.items[ms1.shard_idx], gu_s_buf[base_s .. base_s + gu_s_bytes_per_half], ms1.abs_offset);
            try preadExact(sr.fds.items[ms3.shard_idx], gu_s_buf[base_s + gu_s_bytes_per_half .. base_s + 2 * gu_s_bytes_per_half], ms3.abs_offset);
        }
        const gu_w_arr = try dfly.own(mlx.mlx_array_new_data(gu_w_buf.ptr, &[_]c_int{ ci(n_experts), ci(2 * inter), ci(d / 8) }, 3, .uint32));
        const gu_s_arr = try dfly.own(mlx.mlx_array_new_data(gu_s_buf.ptr, &[_]c_int{ ci(n_experts), ci(2 * inter), ci(d / 32) }, 3, .uint8));
        try dsv41.evalAll(&.{ gu_w_arr, gu_s_arr });

        const dn_w_bytes = d * (inter / 2);
        const dn_s_bytes = d * (inter / 32);
        const dn_w_buf = try gpa.alignedAlloc(u8, .@"4", n_experts * dn_w_bytes);
        defer gpa.free(dn_w_buf);
        const dn_s_buf = try gpa.alloc(u8, n_experts * dn_s_bytes);
        defer gpa.free(dn_s_buf);
        for (0..n_experts) |e| {
            const mw2 = sr.get("model.layers.{d}.ffn.experts.{d}.w2.weight", .{ li, e }) orelse return error.MissingWeight;
            const ms2 = sr.get("model.layers.{d}.ffn.experts.{d}.w2.scale", .{ li, e }) orelse return error.MissingWeight;
            if (mw2.byte_len != dn_w_bytes or ms2.byte_len != dn_s_bytes) return error.Dfly2ExpertGeometry;
            try preadExact(sr.fds.items[mw2.shard_idx], dn_w_buf[e * dn_w_bytes .. (e + 1) * dn_w_bytes], mw2.abs_offset);
            try preadExact(sr.fds.items[ms2.shard_idx], dn_s_buf[e * dn_s_bytes .. (e + 1) * dn_s_bytes], ms2.abs_offset);
        }
        const dn_w_arr = try dfly.own(mlx.mlx_array_new_data(dn_w_buf.ptr, &[_]c_int{ ci(n_experts), ci(d), ci(inter / 8) }, 3, .uint32));
        const dn_s_arr = try dfly.own(mlx.mlx_array_new_data(dn_s_buf.ptr, &[_]c_int{ ci(n_experts), ci(d), ci(inter / 32) }, 3, .uint8));
        try dsv41.evalAll(&.{ dn_w_arr, dn_s_arr });

        const qp: dsv41.QuantParams = .{ .bits = 4, .group_size = 32, .mode = .mxfp4 };
        return .{
            .gate = .{ .w = none },
            .up = .{ .w = none },
            .down = .{ .w = dn_w_arr, .s = dn_s_arr, .qp = qp },
            .gu = .{ .w = gu_w_arr, .s = gu_s_arr, .qp = qp },
        };
    }

    // Dense experts (Phase 0 oracle / BF16 fallback)
    var banks: [3]Bank = undefined;
    inline for (.{ "w1", "w3", "w2" }, 0..) |proj, k| {
        const out_d = if (k == 2) d else inter;
        const in_d = if (k == 2) inter else d;
        const elem_bytes: usize = switch (w1_0.dtype) {
            .f32 => 4,
            .bf16, .f16 => 2,
            else => return error.Dfly2ExpertGeometry,
        };
        const mlx_dt: mlx.mlx_dtype = switch (w1_0.dtype) {
            .f32 => .float32,
            .bf16 => .bfloat16,
            .f16 => .float16,
            else => unreachable,
        };
        const per_e = out_d * in_d * elem_bytes;
        const buf = try gpa.alignedAlloc(u8, .@"4", n_experts * per_e);
        defer gpa.free(buf);
        for (0..n_experts) |e| {
            const mw = sr.get("model.layers.{d}.ffn.experts.{d}." ++ proj ++ ".weight", .{ li, e }) orelse return error.MissingWeight;
            if (mw.byte_len != per_e) return error.Dfly2ExpertGeometry;
            try preadExact(sr.fds.items[mw.shard_idx], buf[e * per_e .. (e + 1) * per_e], mw.abs_offset);
        }
        const raw = mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ ci(n_experts), ci(out_d), ci(in_d) }, 3, mlx_dt);
        if (mlx_dt != dfly.act) {
            defer _ = mlx.mlx_array_free(raw);
            banks[k] = .{ .w = try dfly.ownCast(raw, dfly.act) };
        } else {
            banks[k] = .{ .w = try dfly.own(raw) };
            try mlx.check(mlx.mlx_array_eval(banks[k].w));
        }
    }
    return .{ .gate = banks[0], .up = banks[1], .down = banks[2] };
}

fn buildRope(dfly: *Dfly2, rd: usize, base: f64, orig: u32, factor: f64, beta_fast: f64, beta_slow: f64) !Rope {
    var fwd: [256]f32 = undefined;
    var inv: [256]f32 = undefined;
    const dimf: f64 = @floatFromInt(rd);
    var low: f64 = 0;
    var high: f64 = 0;
    if (orig > 0) {
        const corr = struct {
            fn f(rot: f64, dd: f64, b: f64, o: f64) f64 {
                return dd * @log(o / (rot * 2.0 * std.math.pi)) / (2.0 * @log(b));
            }
        }.f;
        const o: f64 = @floatFromInt(orig);
        low = @max(@floor(corr(beta_fast, dimf, base, o)), 0);
        high = @min(@ceil(corr(beta_slow, dimf, base, o)), dimf - 1);
    }
    for (0..rd / 2) |k| {
        const e: f32 = @as(f32, @floatFromInt(2 * k)) / @as(f32, @floatFromInt(rd));
        var fr: f32 = 1.0 / std.math.pow(f32, @floatCast(base), e);
        if (orig > 0) {
            const ramp: f32 = @floatCast(std.math.clamp((@as(f64, @floatFromInt(k)) - low) / @max(high - low, 1e-3), 0, 1));
            const smooth = 1.0 - ramp;
            fr = fr / @as(f32, @floatCast(factor)) * (1.0 - smooth) + fr * smooth;
        }
        fwd[k] = 1.0 / fr;
        inv[k] = -fwd[k];
    }
    const shape = [_]c_int{ci(rd / 2)};
    const fwd_a = try dfly.own(mlx.mlx_array_new_data(&fwd, &shape, 1, .float32));
    const inv_a = try dfly.own(mlx.mlx_array_new_data(&inv, &shape, 1, .float32));
    try dsv41.evalAll(&.{ fwd_a, inv_a });
    return .{ .fwd = fwd_a, .inv = inv_a };
}

fn reshapeWoA(dfly: *Dfly2, l: Lin, og: usize, ol: usize) !Lin {
    var out = l;
    inline for (.{ "w", "s", "b" }) |field| {
        const x = @field(out, field);
        if (x.ctx != null) @field(out, field) = try dfly.ownReshape(x, &.{ ci(og), ci(ol), @intCast(dim(x, -1)) });
    }
    return out;
}

fn topkHeadFromEnv() usize {
    const raw = env.get(.MLX_SERVE_DFLY2_TOPK_HEAD) orelse return 0;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return std.fmt.parseInt(usize, s, 10) catch 0;
}

pub fn loadDir(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8, s: S, act: mlx.mlx_dtype) !*Dfly2 {
    const cfg = try parseConfig(gpa, io, dir_path);
    var sr = try ShardReader.openDir(gpa, io, dir_path);
    defer sr.deinit();
    const dense_bits = denseBitsFromEnv();
    const dfly = try loadFromReader(gpa, &cfg, &sr, s, act, dense_bits);
    dfly.topk_head = topkHeadFromEnv();
    log.info("deepseek_v41: DFly2 drafter loaded from {s} (block={d}, layers={d}, top_k={d}, kv={any}, dense_bits={d}, topk_head={d})\n", .{
        dir_path,
        cfg.block_size,
        cfg.n_layers,
        cfg.top_k,
        cfg.target_kv_layers[0..cfg.n_layers],
        dense_bits,
        dfly.topk_head,
    });
    return dfly;
}

fn loadFromReader(gpa: std.mem.Allocator, cfg: *const DflyConfig, sr: *const ShardReader, s: S, act: mlx.mlx_dtype, dense_bits: u32) !*Dfly2 {
    const dfly = try gpa.create(Dfly2);
    errdefer gpa.destroy(dfly);
    dfly.* = .{
        .gpa = gpa,
        .s = s,
        .act = act,
        .cfg = cfg.*,
        .rope_yarn = undefined,
        .mtp_fusion = null,
        .layers = try gpa.alloc(Layer, cfg.n_layers),
        .final_norm = none,
        .hc = undefined,
    };
    errdefer {
        for (dfly.owned.items) |x| _ = mlx.mlx_array_free(x);
        dfly.owned.deinit(gpa);
        gpa.free(dfly.layers);
    }

    dfly.rope_yarn = try buildRope(dfly, cfg.rope_head_dim, cfg.rope_theta, cfg.rope_orig_seq_len, cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow);

    // MTP fusion (optional, slot0)
    if (cfg.mtp_fusion_slot0 and sr.get("model.mtp_fusion.eh_proj.weight", .{}) != null) {
        const gate_raw = try sr.readArray(gpa, "model.mtp_fusion.gate", .{});
        defer _ = mlx.mlx_array_free(gate_raw);
        const gate_act = try dfly.ownCast(gate_raw, act);
        dfly.mtp_fusion = .{
            .enorm = try loadNorm(dfly, sr, "model.mtp_fusion.enorm.weight", .{}),
            .hnorm = try loadNorm(dfly, sr, "model.mtp_fusion.hnorm.weight", .{}),
            .eh_proj = try loadLin(dfly, sr, dense_bits, "model.mtp_fusion.eh_proj.weight", .{}),
            .gate = try dfly.ownReshape(gate_act, &.{ 1, ci(cfg.hidden_size) }),
        };
    }

    // 3 draft layers
    for (0..cfg.n_layers) |li| {
        const gate_w_raw = try sr.readArray(gpa, "model.layers.{d}.ffn.gate.weight", .{li});
        const gate_w = if (mlx.mlx_array_dtype(gate_w_raw) != act) blk: {
            defer _ = mlx.mlx_array_free(gate_w_raw);
            break :blk try dfly.ownCast(gate_w_raw, act);
        } else try dfly.own(gate_w_raw);
        const n_experts = dim(gate_w, 0);

        const bias_raw = try sr.readArray(gpa, "model.layers.{d}.ffn.gate.bias", .{li});
        defer _ = mlx.mlx_array_free(bias_raw);
        const gate_bias = try dfly.ownReshape(try dfly.ownCast(bias_raw, .float32), &.{ 1, ci(n_experts) });

        const sink_raw = try sr.readArray(gpa, "model.layers.{d}.attn.attn_sink", .{li});
        defer _ = mlx.mlx_array_free(sink_raw);
        const sink = try dfly.ownReshape(try dfly.ownCast(sink_raw, .float32), &.{ 1, ci(cfg.num_heads), 1 });

        const wo_a = try reshapeWoA(dfly, try loadLin(dfly, sr, dense_bits, "model.layers.{d}.attn.wo_a.weight", .{li}), cfg.o_groups, cfg.o_lora_rank);
        const sh_w1 = try loadLin(dfly, sr, dense_bits, "model.layers.{d}.ffn.shared_experts.w1.weight", .{li});
        const sh_w3 = try loadLin(dfly, sr, dense_bits, "model.layers.{d}.ffn.shared_experts.w3.weight", .{li});
        const sh_w2 = try loadLin(dfly, sr, dense_bits, "model.layers.{d}.ffn.shared_experts.w2.weight", .{li});
        const sh_gu = try fuseSharedGu(dfly, sh_w1, sh_w3);

        dfly.layers[li] = .{
            .attn_norm = try loadNorm(dfly, sr, "model.layers.{d}.attn_norm.weight", .{li}),
            .ffn_norm = try loadNorm(dfly, sr, "model.layers.{d}.ffn_norm.weight", .{li}),
            .q_norm = try loadNorm(dfly, sr, "model.layers.{d}.attn.q_norm.weight", .{li}),
            .kv_norm = try loadNorm(dfly, sr, "model.layers.{d}.attn.kv_norm.weight", .{li}),
            .hc_attn = try loadHc(dfly, sr, li, "attn"),
            .hc_ffn = try loadHc(dfly, sr, li, "ffn"),
            .wq_a = try loadLin(dfly, sr, dense_bits, "model.layers.{d}.attn.wq_a.weight", .{li}),
            .wq_b = try loadLin(dfly, sr, dense_bits, "model.layers.{d}.attn.wq_b.weight", .{li}),
            .wkv = try loadLin(dfly, sr, dense_bits, "model.layers.{d}.attn.wkv.weight", .{li}),
            .wo_a = wo_a,
            .wo_b = try loadLin(dfly, sr, dense_bits, "model.layers.{d}.attn.wo_b.weight", .{li}),
            .sink = sink,
            .ratio = 0,
            .comp = null,
            .idx = null,
            .gate_w = gate_w,
            .gate_bias = gate_bias,
            .top_k = cfg.top_k,
            .shared = .{ sh_w1, sh_w3, sh_w2 },
            .shared_gu = sh_gu,
            .experts = try loadExperts(dfly, sr, li, n_experts),
        };
    }

    dfly.final_norm = try loadNorm(dfly, sr, "model.final_norm.weight", .{});

    // Hidden correction + DSV41AttentiveCorrection
    const ac_sink_raw = try sr.readArray(gpa, "model.hidden_correction.attention.attn_sink", .{});
    defer _ = mlx.mlx_array_free(ac_sink_raw);
    const ac_bsink_raw = try sr.readArray(gpa, "model.hidden_correction.attention.block_sink", .{});
    defer _ = mlx.mlx_array_free(ac_bsink_raw);

    const rel_raw = try sr.readArray(gpa, "model.hidden_correction.attention.block_rel_bias", .{});
    defer _ = mlx.mlx_array_free(rel_raw);
    var rel_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rel_f32);
    try mlx.check(mlx.mlx_astype(&rel_f32, rel_raw, .float32, s));
    try mlx.check(mlx.mlx_array_eval(rel_f32));

    const gbias_raw = try sr.readArray(gpa, "model.hidden_correction.attention.block_gate_bias", .{});
    defer _ = mlx.mlx_array_free(gbias_raw);
    var gbias_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gbias_f32);
    try mlx.check(mlx.mlx_astype(&gbias_f32, gbias_raw, .float32, s));
    try mlx.check(mlx.mlx_array_eval(gbias_f32));

    var rel_slots: [MAX_BLOCK_SLOTS]A = @splat(none);
    var gbias_slots: [MAX_BLOCK_SLOTS]A = @splat(none);
    for (1..cfg.block_size) |slot| {
        // back = [slot, slot-1, ..., 0]
        var back_ids: [MAX_BLOCK_SLOTS]i32 = undefined;
        for (0..slot + 1) |j| back_ids[j] = @intCast(slot - j);
        const idx = mlx.mlx_array_new_data(&back_ids, &[_]c_int{ci(slot + 1)}, 1, .int32);
        defer _ = mlx.mlx_array_free(idx);
        var took = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(took);
        try mlx.check(mlx.mlx_take_axis(&took, rel_f32, idx, 1, s));
        rel_slots[slot] = try dfly.ownReshape(took, &.{ 1, ci(cfg.num_heads), ci(slot + 1) });

        var gb_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gb_sl);
        try mlx.check(mlx.mlx_slice(&gb_sl, gbias_f32, &[_]c_int{ 0, ci(slot) }, 2, &[_]c_int{ ci(cfg.num_heads), ci(slot + 1) }, 2, &[_]c_int{ 1, 1 }, 2, s));
        gbias_slots[slot] = try dfly.ownReshape(gb_sl, &.{ 1, ci(cfg.num_heads) });
    }

    var ac_out_layer: Layer = std.mem.zeroes(Layer);
    ac_out_layer.wo_a = try reshapeWoA(dfly, try loadLin(dfly, sr, dense_bits, "model.hidden_correction.attention.wo_a.weight", .{}), cfg.o_groups, cfg.o_lora_rank);
    ac_out_layer.wo_b = try loadLin(dfly, sr, dense_bits, "model.hidden_correction.attention.wo_b.weight", .{});

    dfly.hc = .{
        .hidden_norm = try loadNorm(dfly, sr, "model.hidden_correction.hidden_norm.weight", .{}),
        .embed_norm = try loadNorm(dfly, sr, "model.hidden_correction.embed_norm.weight", .{}),
        .gate_proj = try loadLin(dfly, sr, dense_bits, "model.hidden_correction.gate_proj.weight", .{}),
        .up_proj = try loadLin(dfly, sr, dense_bits, "model.hidden_correction.up_proj.weight", .{}),
        .down_proj = try loadLin(dfly, sr, dense_bits, "model.hidden_correction.down_proj.weight", .{}),
        .attn = .{
            .q_in = try loadLin(dfly, sr, dense_bits, "model.hidden_correction.attention.q_in.weight", .{}),
            .q_norm = try loadNorm(dfly, sr, "model.hidden_correction.attention.q_norm.weight", .{}),
            .wq_b = try loadLin(dfly, sr, dense_bits, "model.hidden_correction.attention.wq_b.weight", .{}),
            .kv_in = try loadLin(dfly, sr, dense_bits, "model.hidden_correction.attention.kv_in.weight", .{}),
            .kv_norm = try loadNorm(dfly, sr, "model.hidden_correction.attention.kv_norm.weight", .{}),
            .attn_sink = try dfly.ownReshape(try dfly.ownCast(ac_sink_raw, .float32), &.{ 1, ci(cfg.num_heads), 1 }),
            .block_sink = try dfly.ownReshape(try dfly.ownCast(ac_bsink_raw, .float32), &.{ 1, ci(cfg.num_heads), 1 }),
            .block_rel_bias = rel_slots,
            // block_gate is [64, 10240] (1.3 MB): keep dense for precision (out_dim=64)
            .block_gate = try loadLin(dfly, sr, 0, "model.hidden_correction.attention.block_gate.weight", .{}),
            .block_gate_bias = gbias_slots,
            .out_layer = ac_out_layer,
        },
    };
    return dfly;
}

// ── Forward math ──────────────────────────────────────────────────────────

const CtxKeys = struct {
    keys: A = none, // [K_ctx, hd] act (none if empty)
    mask: A = none, // [1, 1, K_ctx] bool (none if all valid)
};

/// Build target layer `L_i`'s two-segment context keys for DFly2 draft layer `li`:
/// `[comp_global[valid_picks] | window_latents]` (NOT deduplicated, matching `two_segment=True`).
fn buildContextKeys(sc: *Scope, m: *const Dsv41Model, st: *const State, dfly: *const Dfly2, li: usize) !CtxKeys {
    const target_kv = dfly.cfg.target_kv_layers[li];
    const n = st.n;
    if (n == 0) return .{};

    var cand = none;
    var cand_valid = none;
    const picks_in = st.dfly_topk[li];
    if (picks_in.ctx != null) {
        const kv_src = m.latestKvSource(target_kv);
        if (st.layers[kv_src].comp) |*r| {
            const avail = @min(n, r.used);
            if (avail > 0) {
                const comp = try sc.keep(try r.view(avail, sc.s));
                const k = mlx.mlx_array_size(picks_in);
                const picks = try sc.reshape(try sc.astype(picks_in, .int32), &.{ci(k)});
                const ge0 = try sc.op2(mlx.mlx_greater_equal, picks, try sc.i(0));
                const lt_n = try sc.op2(mlx.mlx_less, picks, try sc.i(ci(avail)));
                const valid = try sc.op2(mlx.mlx_logical_and, ge0, lt_n);
                const safe = try sc.where(valid, picks, try sc.i(0));
                cand = try sc.take(comp, safe, 0);
                cand_valid = valid;
            }
        }
    }

    const win_len = @min(n, dfly.cfg.sliding_window);
    const win = if (win_len > 0) try st.layers[target_kv].win.read(sc, n - win_len, n) else none;

    if (cand.ctx != null and win.ctx != null) {
        const keys = try sc.concat(&.{ cand, win }, 0);
        const w_ok = try sc.ones(&.{ci(win_len)}, .bool_);
        const mask = try sc.reshape(try sc.concat(&.{ cand_valid, w_ok }, 0), &.{ 1, 1, ci(dim(keys, 0)) });
        return .{ .keys = keys, .mask = mask };
    }
    if (cand.ctx != null) {
        return .{ .keys = cand, .mask = try sc.reshape(cand_valid, &.{ 1, 1, ci(dim(cand, 0)) }) };
    }
    return .{ .keys = win, .mask = none };
}

/// Latent MQA attention in f32 with per-head sink and optional `[1, 1, K]` bool valid mask.
/// Returns `[L, H, hd]` in `float32`.
fn latentAttnF32(sc: *Scope, q: A, keys: A, mask: A, sink: A, scale: f32) !A {
    const qf = try sc.astype(q, .float32);
    const kf = try sc.astype(keys, .float32);
    var logits = try sc.mul(try sc.matmul(qf, try sc.t2(kf)), try sc.f(scale));
    if (mask.ctx != null) {
        logits = try sc.where(mask, logits, try sc.f(-std.math.inf(f32)));
    }
    const mx = try sc.op2(mlx.mlx_maximum, try sc.max(logits, -1, true), sink);
    const p = try sc.op1(mlx.mlx_exp, try sc.sub(logits, mx));
    const denom = try sc.add(try sc.sum(p, -1, true), try sc.op1(mlx.mlx_exp, try sc.sub(sink, mx)));
    return sc.div(try sc.matmul(p, kf), denom);
}

/// One DFly2 draft layer over block `x` (`[B, hc, D]`) at positions `[pos0, pos0 + B)`.
fn draftLayer(sc: *Scope, m: *Dsv41Model, dfly: *const Dfly2, li: usize, x: A, pre: *A, pos0: usize, ctx: CtxKeys) !A {
    const ly = &dfly.layers[li];
    const cfg = &dfly.cfg;
    const B = dim(x, 0);
    const hd = cfg.head_dim;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const pos = try sc.i(ci(pos0));

    // mHC pre-norm -> attention
    const pa = try dsv41.hcPreNorm(sc, m, x, pre.*, &ly.hc_attn, ly.attn_norm);
    const qa = try ly.wq_a.apply(sc, pa.h);
    const qr = try sc.rms(qa, ly.q_norm, cfg.rms_norm_eps);
    const q_raw = try sc.reshape(try ly.wq_b.apply(sc, qr), &.{ ci(B), ci(cfg.num_heads), ci(hd) });
    const q = try dsv41.ropeTail(sc, m, q_raw, dfly.rope_yarn.fwd, pos, 1.0);

    // Draft block's own latents (no FP8 QAT round-trip!)
    const kv_normed = try sc.rms(try ly.wkv.apply(sc, pa.h), ly.kv_norm, cfg.rms_norm_eps);
    const draft_kv = try dsv41.ropeTail(sc, m, kv_normed, dfly.rope_yarn.fwd, pos, 1.0);

    const all_keys = if (ctx.keys.ctx != null) try sc.concat(&.{ ctx.keys, draft_kv }, 0) else draft_kv;
    const all_mask = if (ctx.mask.ctx != null) blk: {
        const d_ok = try sc.ones(&.{ 1, 1, ci(B) }, .bool_);
        break :blk try sc.concat(&.{ ctx.mask, d_ok }, 2);
    } else none;

    const attn_f32 = try latentAttnF32(sc, q, all_keys, all_mask, ly.sink, scale);
    const attn_roped = try dsv41.ropeTail(sc, m, try sc.astype(attn_f32, dfly.act), dfly.rope_yarn.inv, pos, 1.0);
    const attn_out = try dsv41.attnOutRoped(sc, m, ly, attn_roped);

    // mHC post + FFN pre-norm -> MoE (routed + shared)
    const pf = try dsv41.hcExpandPreNorm(sc, m, x, attn_out, &pa.sp, pa.sp.pre, &ly.hc_ffn, ly.ffn_norm);
    const r = try dsv41.route(sc, m, ly, pf.h, none);
    const ro = try dsv41.routed(sc, m, ly, pf.h, r.idx, r.wts);
    const ffn_out = try dsv41.withShared(sc, m, ly, pf.h, ro);
    pre.* = pf.sp.pre;
    return dsv41.hcExpand(sc, pf.x1, ffn_out, &pf.sp);
}

/// Embed one GPU token `[1]` (int32) via the trunk's embedding table (supports resident and pread tables).
fn embedOneGpu(sc: *Scope, m: *Dsv41Model, tok: A) !A {
    if (m.embed_tab != null) {
        const host_id = try dsv41.hostTokenPub(tok);
        return dsv41.embedIdsPub(m, sc, &.{host_id}, m.act);
    }
    return m.embed.rows(sc, tok, m.act);
}

pub const GraphOut = struct {
    toks: A, // int32 [B - 1]
    conf: A, // f32 [B - 1] (calibrated logit of max softmax probability)
    logits: A, // f32 [B - 1, V] when keep_logits else toks
    h_final: A, // [B, D] act (for oracle test inspection)
    h_corrected: A, // [B - 1, D] act (for oracle test inspection)
};

/// Build the full DFly2 draft graph for `[t1, mask, ..., mask]` at position `st.n`.
/// Emits `B - 1` draft tokens (5 for B = 6) with zero mid-draft CPU syncs (when `embed` is resident).
pub fn buildDraftGraph(sc: *Scope, m: *Dsv41Model, dfly: *const Dfly2, st: *const State, t1: u32, keep_logits: bool) !GraphOut {
    const cfg = &dfly.cfg;
    const B = cfg.block_size;
    const n_draft = B - 1;
    const d = cfg.hidden_size;
    const hc_mult = cfg.hc_mult;
    const hd = cfg.head_dim;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const pos0 = st.n;

    var uids: [MAX_BLOCK_SLOTS]u32 = undefined;
    for (0..B) |k| uids[k] = if (k == 0) t1 else cfg.mask_token_id;
    var emb = try dsv41.embedIdsPub(m, sc, uids[0..B], dfly.act);

    // 1. MTP fusion (slot0) with target's post-norm final hidden at n - 1
    if (dfly.mtp_fusion) |*mf| {
        if (pos0 > 0 and st.dfly_last_hidden.ctx != null) {
            const emb0 = try sc.slice(emb, 0, 0, 1);
            const en = try sc.rms(emb0, mf.enorm, cfg.rms_norm_eps);
            const hn = try sc.rms(try sc.astype(st.dfly_last_hidden, dfly.act), mf.hnorm, cfg.rms_norm_eps);
            const fused = try mf.eh_proj.apply(sc, try sc.concat(&.{ en, hn }, -1));
            const new0 = try sc.add(emb0, try sc.mul(mf.gate, fused));
            emb = try sc.concat(&.{ new0, try sc.slice(emb, 0, 1, B) }, 0);
        }
    }

    // 2. 3 DFly2 MoE/MLA/mHC layers reading target KV + top-k picks
    var x = try sc.broadcast(try sc.expand(emb, 1), &.{ ci(B), ci(hc_mult), ci(d) });
    var pre = try dsv41.onehotPre(sc, m, B);
    var ac_ctx: CtxKeys = .{};
    for (0..cfg.n_layers) |li| {
        const ctx = try buildContextKeys(sc, m, st, dfly, li);
        if (li == cfg.ac_source_layer) ac_ctx = ctx;
        x = try draftLayer(sc, m, dfly, li, x, &pre, pos0, ctx);
    }

    // 3. Final mHC collapse + RMSNorm
    const h_final = try sc.rms(try dsv41.hcCollapse(sc, x, pre), dfly.final_norm, cfg.rms_norm_eps);

    // 4. Sequential slot-by-slot hidden_correction + DSV41AttentiveCorrection + shared lm_head
    const hc = &dfly.hc;
    const ac = &hc.attn;
    const h_norm_all = try sc.rms(h_final, hc.hidden_norm, cfg.rms_norm_eps);

    var bk: [MAX_BLOCK_SLOTS]A = undefined;
    var toks: [MAX_BLOCK_SLOTS]A = undefined;
    var confs: [MAX_BLOCK_SLOTS]A = undefined;
    var rows_logits: [MAX_BLOCK_SLOTS]A = undefined;
    var rows_hcorr: [MAX_BLOCK_SLOTS]A = undefined;

    const t1_i32 = [_]i32{@intCast(t1)};
    const t1_gpu = try sc.ints(&t1_i32, &.{1});
    const t1_embed_norm = try sc.rms(try dsv41.embedIdsPub(m, sc, &.{t1}, dfly.act), hc.embed_norm, cfg.rms_norm_eps);

    // Slot 0 (anchor): only computes block_key[0] for slots 1..B-1 to attend over
    {
        const inp0 = try sc.concat(&.{ try sc.slice(h_norm_all, 0, 0, 1), t1_embed_norm }, -1);
        const kv0 = try sc.rms(try ac.kv_in.apply(sc, inp0), ac.kv_norm, cfg.rms_norm_eps);
        bk[0] = try dsv41.ropeTail(sc, m, kv0, dfly.rope_yarn.fwd, try sc.i(ci(pos0)), 1.0);
    }

    // Optional Top-K hybrid lm_head (AngelSpec wrap_dflash.py:2154-2158): 1x batched full lm_head on
    // h_final[1..B] -> top-K candidate rows per slot; per-slot correction scores only those K rows
    // and scatters them back into base, saving (n_draft - 1) full-vocab lm_head GEMVs.
    const use_topk_head = dfly.topk_head > 0 and m.head.ext == null;
    var base_all: A = none;
    var top_all: A = none;
    var topk_k: usize = 0;
    if (use_topk_head) {
        base_all = try sc.astype(try m.head.apply(sc, try sc.slice(h_final, 0, 1, B)), .float32); // [n_draft, V]
        topk_k = @min(dfly.topk_head, dim(base_all, -1));
        top_all = try sc.astype(try sc.topk(base_all, topk_k), .int32); // [n_draft, K]
    }

    var cur_tok = t1_gpu;
    for (1..B) |slot| {
        const slot_pos = try sc.i(ci(pos0 + slot));
        const e_n = if (slot == 1) t1_embed_norm else try sc.rms(try embedOneGpu(sc, m, cur_tok), hc.embed_norm, cfg.rms_norm_eps);
        const h_s = try sc.slice(h_final, 0, slot, slot + 1);
        const h_n = try sc.slice(h_norm_all, 0, slot, slot + 1);
        const inp = try sc.concat(&.{ h_n, e_n }, -1); // [1, 2*D]

        // Block key for this slot
        const kv_s = try sc.rms(try ac.kv_in.apply(sc, inp), ac.kv_norm, cfg.rms_norm_eps);
        bk[slot] = try dsv41.ropeTail(sc, m, kv_s, dfly.rope_yarn.fwd, slot_pos, 1.0);

        // Plain SwiGLU MLP correction (no clamp)
        const g_mlp = try sc.astype(try hc.gate_proj.apply(sc, inp), .float32);
        const u_mlp = try sc.astype(try hc.up_proj.apply(sc, inp), .float32);
        const act_mlp = try sc.astype(try sc.mul(try sc.mul(g_mlp, try sc.sigmoid(g_mlp)), u_mlp), dfly.act);
        const delta_mlp = try hc.down_proj.apply(sc, act_mlp);

        // Attentive correction query
        const q_raw = try sc.reshape(try ac.wq_b.apply(sc, try sc.rms(try ac.q_in.apply(sc, inp), ac.q_norm, cfg.rms_norm_eps)), &.{ 1, ci(cfg.num_heads), ci(hd) });
        const q = try dsv41.ropeTail(sc, m, q_raw, dfly.rope_yarn.fwd, slot_pos, 1.0);

        // Context read (target L_last context keys only, without draft layer's block keys)
        const ctx_read_f32 = if (ac_ctx.keys.ctx != null)
            try latentAttnF32(sc, q, ac_ctx.keys, ac_ctx.mask, ac.attn_sink, scale)
        else
            try sc.zeros(&.{ 1, ci(cfg.num_heads), ci(hd) }, .float32);

        // Gated causal block read over bk[0..slot+1]
        const bk_all_f32 = try sc.astype(try sc.concat(bk[0 .. slot + 1], 0), .float32); // [slot+1, hd]
        const qf = try sc.astype(q, .float32); // [1, H, hd]
        const b_logits = try sc.add(try sc.mul(try sc.matmul(qf, try sc.t2(bk_all_f32)), try sc.f(scale)), ac.block_rel_bias[slot]);
        const b_mx = try sc.op2(mlx.mlx_maximum, try sc.max(b_logits, -1, true), ac.block_sink);
        const b_p = try sc.op1(mlx.mlx_exp, try sc.sub(b_logits, b_mx));
        const b_denom = try sc.add(try sc.sum(b_p, -1, true), try sc.op1(mlx.mlx_exp, try sc.sub(ac.block_sink, b_mx)));
        const b_read = try sc.div(try sc.matmul(b_p, bk_all_f32), b_denom); // [1, H, hd] f32

        const gate_pre = try sc.add(try sc.astype(try ac.block_gate.apply(sc, inp), .float32), ac.block_gate_bias[slot]);
        const gate = try sc.op1(mlx.mlx_tanh, gate_pre); // [1, H] f32
        const block_read_f32 = try sc.mul(b_read, try sc.expand(gate, -1));

        const read_act = try sc.astype(try sc.add(ctx_read_f32, block_read_f32), dfly.act);
        const read_unroped = try dsv41.ropeTail(sc, m, read_act, dfly.rope_yarn.inv, slot_pos, 1.0);
        const delta_attn = try dsv41.attnOutRoped(sc, m, &ac.out_layer, read_unroped);

        const h_corr = try sc.add(h_s, try sc.add(delta_mlp, delta_attn));
        rows_hcorr[slot - 1] = h_corr;

        const row_logits = if (use_topk_head) blk: {
            const base_s = try sc.slice(base_all, 0, slot - 1, slot); // [1, V] f32
            const top_s_2d = try sc.slice(top_all, 0, slot - 1, slot); // [1, K] int32
            const top_s_1d = try sc.reshape(top_s_2d, &.{ci(topk_k)}); // [K] int32
            const w_sub = try m.head.rows(sc, top_s_1d, dfly.act); // [K, D] act
            const corr_sub = try sc.astype(try sc.matmul(h_corr, try sc.t2(w_sub)), .float32); // [1, K] f32
            var put_o = mlx.mlx_array_new();
            break :blk try sc.res(mlx.mlx_put_along_axis(&put_o, base_s, top_s_2d, corr_sub, -1, sc.s), &put_o);
        } else try sc.astype(try m.head.apply(sc, h_corr), .float32);
        rows_logits[slot - 1] = row_logits;
        cur_tok = try sc.astype(try sc.argmax(row_logits, -1), .int32);
        toks[slot - 1] = cur_tok;

        // Calibrated confidence logit: logit(max_softmax(row_logits)) = -log(max(sum(exp(l - max_l)) - 1, 1e-6))
        const max_l = try sc.max(row_logits, -1, true);
        const sum_exp = try sc.sum(try sc.op1(mlx.mlx_exp, try sc.sub(row_logits, max_l)), -1, false);
        const conf_logit = try sc.op1(mlx.mlx_negative, try sc.op1(mlx.mlx_log, try sc.op2(mlx.mlx_maximum, try sc.sub(sum_exp, try sc.f(1.0)), try sc.f(1e-6))));
        confs[slot - 1] = try sc.reshape(conf_logit, &.{1});
    }

    const all_toks = try sc.concat(toks[0..n_draft], 0);
    const all_conf = try sc.concat(confs[0..n_draft], 0);
    return .{
        .toks = all_toks,
        .conf = all_conf,
        .logits = if (keep_logits) try sc.concat(rows_logits[0..n_draft], 0) else all_toks,
        .h_final = h_final,
        .h_corrected = try sc.concat(rows_hcorr[0..n_draft], 0),
    };
}

// ── Phase 0 PyTorch oracle unit test ──────────────────────────────────────

const testing = std.testing;
extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

test "dfly2 oracle: mtp_fusion + 3 MoE/MLA/mHC layers + hidden_correction + attentive_correction match PyTorch reference (DFLY2_ORACLE)" {
    const path = std.mem.span(std.c.getenv("DFLY2_ORACLE") orelse return error.SkipZigTest);
    _ = setenv("MLX_ENABLE_TF32", "0", 1);
    const gpa = testing.allocator;
    const s = mlx.gpuStream();

    var sr = try ShardReader.openSingleFile(gpa, path);
    defer sr.deinit();

    // Exact tiny geometry matching scratch/dump_dfly2_fixture.py
    const cfg: DflyConfig = .{
        .block_size = 6,
        .causal_block = false,
        .mask_token_id = 127,
        .n_layers = 3,
        .target_kv_layers = .{ 1, 2, 3, 0, 0, 0, 0, 0 },
        .target_index_layers = .{ 1, 2, 3, 0, 0, 0, 0, 0 },
        .index_topk = 4,
        .sliding_window = 6,
        .hidden_size = 64,
        .num_heads = 4,
        .head_dim = 64,
        .rope_head_dim = 16,
        .q_lora_rank = 32,
        .o_lora_rank = 16,
        .o_groups = 2,
        .moe_intermediate_size = 32,
        .top_k = 2,
        .hc_mult = 4,
        .hc_sinkhorn_iters = 20,
        .hc_eps = 1e-6,
        .rms_norm_eps = 1e-20,
        .swiglu_limit = 10.0,
        .routed_scaling_factor = 1.5,
        .rope_theta = 160000.0,
        .rope_orig_seq_len = 65536,
        .rope_factor = 16.0,
        .rope_beta_fast = 32.0,
        .rope_beta_slow = 1.0,
        .mtp_fusion_slot0 = true,
        .hc_intermediate_size = 64,
        .ac_source_layer = 2,
        .ac_block_keys = true,
        .ac_block_gated = true,
        .ac_block_kv_in_embed = true,
        .ac_max_block_slots = 16,
    };

    const dfly = try loadFromReader(gpa, &cfg, &sr, s, .float32, 0);
    defer dfly.deinit();

    // Minimal Dsv41Model host carrying the Metal kernels + shared embed/head
    var mcfg: @import("../config.zig").Config = .{
        .model_type = "deepseek_v41",
        .vocab_size = 128,
        .hidden_size = 64,
        .num_hidden_layers = 4,
        .num_attention_heads = 4,
        .head_dim = 64,
        .dsv4_rope_head_dim = 16,
        .dsv4_q_lora_rank = 32,
        .dsv4_o_lora_rank = 16,
        .dsv4_o_groups = 2,
        .moe_intermediate_size = 32,
        .num_experts = 8,
        .num_experts_per_tok = 2,
        .dsv4_hc_mult = 4,
        .dsv4_hc_sinkhorn_iters = 20,
        .dsv4_hc_eps = 1e-6,
        .rms_norm_eps = 1e-20,
        .dsv4_swiglu_limit = 10.0,
        .router_scaling_factor = 1.5,
        .moe_route_norm = true,
        .sliding_window = 6,
        .dsv4_index_topk = 4,
        .dsv41_kv_sources = 1 << 0, // layer 0 is KV source
        .dsv41_index_sources = (1 << 1) | (1 << 2) | (1 << 3),
    };
    mcfg.dsv4_compress_ratios[0] = 1;
    mcfg.dsv4_compress_ratios[1] = 1;
    mcfg.dsv4_compress_ratios[2] = 1;
    mcfg.dsv4_compress_ratios[3] = 1;

    const embed_w = try sr.readArray(gpa, "target.embed_tokens.weight", .{});
    defer _ = mlx.mlx_array_free(embed_w);
    const head_w = try sr.readArray(gpa, "target.lm_head.weight", .{});
    defer _ = mlx.mlx_array_free(head_w);

    const m = try dsv41.initMinimalForDflyTest(gpa, &mcfg, embed_w, head_w, s);
    defer m.deinit();

    var st = try dsv41.initState(m, gpa);
    defer st.deinit();

    // Populate target state from fixture
    const meta_a = try sr.readArray(gpa, "in.meta", .{});
    defer _ = mlx.mlx_array_free(meta_a);
    const meta = mlx.mlx_array_data_int32(meta_a).?;
    const pos0: usize = @intCast(meta[0]);
    const t1: u32 = @intCast(meta[1]);
    st.n = pos0;

    const prev_h = try sr.readArray(gpa, "in.prev_hidden", .{});
    st.dfly_last_hidden = prev_h;

    const comp_g = try sr.readArray(gpa, "in.comp_global", .{});
    defer _ = mlx.mlx_array_free(comp_g);
    try st.layers[0].comp.?.appendPub(comp_g, s);

    for (0..3) |li| {
        const win = try sr.readArray(gpa, "in.win.{d}", .{li});
        defer _ = mlx.mlx_array_free(win);
        try st.layers[cfg.target_kv_layers[li]].win.writePub(win, pos0 - cfg.sliding_window, s);
        st.dfly_topk[li] = try sr.readArray(gpa, "in.picks.{d}", .{li});
    }

    var sc = Scope.init(gpa, s);
    defer sc.deinit();
    const out = try buildDraftGraph(&sc, m, dfly, &st, t1, true);
    try dsv41.evalAll(&.{ out.toks, out.logits, out.h_final, out.h_corrected });

    // Verify intermediates & logits against PyTorch oracle
    const checkClose = struct {
        fn run(label: []const u8, got_a: A, sr_: *const ShardReader, key: []const u8, atol: f32) !void {
            const ref_a = try sr_.readArray(testing.allocator, "{s}", .{key});
            defer _ = mlx.mlx_array_free(ref_a);
            const got = try dsv41.hostF32(got_a);
            defer testing.allocator.free(got);
            const want = try dsv41.hostF32(ref_a);
            defer testing.allocator.free(want);
            try testing.expectEqual(want.len, got.len);
            var max_err: f32 = 0;
            for (got, want) |a, b| max_err = @max(max_err, @abs(a - b));
            std.debug.print("dfly2 oracle {s}: max_abs_err = {e:.3}\n", .{ label, max_err });
            try testing.expect(max_err <= atol);
        }
    }.run;

    try checkClose("h_final", out.h_final, &sr, "ref.h_final", 1e-3);
    try checkClose("h_corrected", out.h_corrected, &sr, "ref.h_corrected", 1e-3);
    try checkClose("draft_logits", out.logits, &sr, "ref.draft_logits", 1e-3);

    const ref_toks_a = try sr.readArray(gpa, "ref.draft_tokens", .{});
    defer _ = mlx.mlx_array_free(ref_toks_a);
    const got_toks = try dsv41.hostI32(out.toks);
    defer gpa.free(got_toks);
    const ref_toks = try dsv41.hostI32(ref_toks_a);
    defer gpa.free(ref_toks);
    std.debug.print("dfly2 oracle draft_tokens: got={any} want={any}\n", .{ got_toks, ref_toks });
    try testing.expectEqualSlices(i32, ref_toks, got_toks);

    // Also verify Top-K lm_head gather + scatter path matches full vocab identically when K == V (128).
    dfly.topk_head = 128;
    const out_tk = try buildDraftGraph(&sc, m, dfly, &st, t1, true);
    try dsv41.evalAll(&.{ out_tk.toks, out_tk.logits });
    try checkClose("draft_logits_topk128", out_tk.logits, &sr, "ref.draft_logits", 1e-3);
    const tk_toks = try dsv41.hostI32(out_tk.toks);
    defer gpa.free(tk_toks);
    try testing.expectEqualSlices(i32, ref_toks, tk_toks);
}

test "dfly2 config parse: AngelSlim DS-V4.1-Flash-DFly2-B6 selects top_k=3" {
    const raw =
        \\{
        \\  "architectures": ["DFlyDeepseekV41DraftModel"],
        \\  "text_config": { "hidden_size": 5120, "n_routed_experts": 384, "num_experts_per_tok": 6, "sliding_window": 128, "routed_scaling_factor": 1.5 },
        \\  "dfly_config": {
        \\    "block_size": 6,
        \\    "target_kv_layers": [28, 32, 36],
        \\    "target_index_layers": [28, 32, 36],
        \\    "index_topk": 512,
        \\    "mask_token_id": 128799,
        \\    "rope": { "theta": 160000.0, "original_seq_len": 65536, "factor": 16.0, "beta_fast": 32.0, "beta_slow": 1.0 },
        \\    "mtp_fusion": "slot0",
        \\    "hidden_correction": { "intermediate_size": 5120 },
        \\    "attentive_correction": { "source_layer": -1, "block_keys": true, "block_mode": "gated", "block_kv_in": "hidden_embed", "max_block_slots": 16 }
        \\  }
        \\}
    ;
    const cfg = try parseConfigJson(testing.allocator, raw);
    try testing.expectEqual(@as(usize, 3), cfg.top_k);
    try testing.expectEqual(@as(usize, 3), cfg.n_layers);
    try testing.expectEqualSlices(usize, &.{ 28, 32, 36 }, cfg.target_kv_layers[0..3]);
    try testing.expectEqual(@as(u32, 128799), cfg.mask_token_id);
}
