//! Draft-tree prework, recurrence and accepted-path commit replay for KDA (vector-gated delta rule).
//! Two verify dispatches (`kda_tree_pre` + `kda_tree_recur`) evaluate every tree node along its own ancestors without
//! writing `state_seq`; `replay` (`kda_tree_replay`) commits the accepted path's final recurrent state and conv window.
const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const gdn_decode = @import("../gdn/decode.zig");

pub const MAX_SEQ: c_int = 65;

const HEADER = kernelSource("kernels/gdn/log1p.metal");
const PRE_SOURCE = kernelSource("kernels/kda/kda_tree_pre.metal");
const RECUR_SOURCE = kernelSource("kernels/kda/kda_tree_recur.metal");
const REPLAY_SOURCE = kernelSource("kernels/kda/kda_tree_replay.metal");

pub const Prework = struct {
    k: mlx.mlx_array = .{ .ctx = null },
    v: mlx.mlx_array = .{ .ctx = null },
    gb: mlx.mlx_array = .{ .ctx = null },
};

pub const RecurTree = struct {
    y: mlx.mlx_array,
    conv_input: mlx.mlx_array,
    prework: Prework,
};

pub const Commit = struct {
    ssm_state: mlx.mlx_array,
    conv_state: mlx.mlx_array,
};

pub const Inputs = struct {
    qkv: mlx.mlx_array, // [1, T, C] (or joined)
    a: mlx.mlx_array, // [1, T, H*Dk] (or joined)
    b: mlx.mlx_array, // [1, T, H] (or joined)
    conv_state: mlx.mlx_array, // [1, 3, C]
    ssm_state: mlx.mlx_array, // [1, H, Dv, Dk]
    conv_w: mlx.mlx_array, // [C, 4, 1] or [C, 4]
    a_log_h: mlx.mlx_array, // [H] f32
    dt_f32: mlx.mlx_array, // [H*Dk] f32
    q_scale: f32,
    k_scale: f32,
    qk_eps: f32,
    lower_bound: f32, // < 0 for bounded-sigmoid gate, 0 for softplus
};

pub const Joined = struct {
    all: mlx.mlx_array,
    a_off: c_int,
    b_off: c_int,
};

fn makeKernel(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, source: [*:0]const u8, header: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

fn rowsAre(a: mlx.mlx_array, t_len: c_int, width: c_int) bool {
    const sh = mlx.getShape(a);
    return sh.len == 3 and sh[0] == 1 and sh[1] == t_len and sh[2] == width;
}

fn sizeIs(a: mlx.mlx_array, n: c_int) bool {
    return mlx.mlx_array_size(a) == @as(usize, @intCast(n));
}

fn sgFor(t_len: c_int, st: mlx.mlx_dtype) c_int {
    const kept_n: c_int = @max(1, t_len - 1);
    const elem_bytes: c_int = if (st == .float32) 4 else 2;
    const per_sg: c_int = kept_n * 128 * elem_bytes;
    if (4 * per_sg <= 16384) return 4;
    if (2 * per_sg <= 16384) return 2;
    return 1;
}

var pre_kernel: ?mlx.mlx_fast_metal_kernel = null;
var recur_kernel: ?mlx.mlx_fast_metal_kernel = null;
var replay_kernel: ?mlx.mlx_fast_metal_kernel = null;

const TreeKey = struct {
    h: c_int,
    dt: mlx.mlx_dtype,
    st: mlx.mlx_dtype,
    bounded: bool,
    cols: [5]c_int,
};

var tree_cfgs: [MAX_SEQ + 1]?[2]mlx.mlx_fast_metal_kernel_config = @splat(null);
var tree_cfg_key: ?TreeKey = null;

fn buildTreeConfigs(h: c_int, t_len: c_int, dt: mlx.mlx_dtype, st: mlx.mlx_dtype, bounded: bool, cols: [5]c_int) ![2]mlx.mlx_fast_metal_kernel_config {
    const dk: c_int = 128;
    const dv: c_int = 128;
    const c: c_int = 3 * h * dk;
    const pre = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(pre);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(pre, &[_]c_int{ t_len, h, dk }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(pre, &[_]c_int{ t_len, h, dk }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(pre, &[_]c_int{ t_len, h, dv }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(pre, &[_]c_int{ t_len, h, dk + 4 }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(pre, &[_]c_int{ 1, 3 + t_len, c }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(pre, 32, 3 * h, t_len));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(pre, 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(pre, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(pre, "GT", gdn_decode.gateDtype(dt, st)));
    inline for (.{ .{ "H", h }, .{ "DK", dk }, .{ "DV", dv }, .{ "C", c }, .{ "TL", t_len }, .{ "BOUNDED", @as(c_int, @intFromBool(bounded)) } }) |kv|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(pre, kv[0], kv[1]));
    inline for (.{ "QS", "AS", "BS", "AOFF", "BOFF" }, 0..) |name, i|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(pre, name, cols[i]));

    const sg = sgFor(t_len, st);
    const rec = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(rec);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(rec, &[_]c_int{ 1, t_len, h, dv }, 4, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(rec, 32, dv, h));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(rec, 32, sg, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(rec, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(rec, "StT", st));
    inline for (.{ .{ "H", h }, .{ "DK", dk }, .{ "DV", dv }, .{ "TL", t_len }, .{ "SG", sg } }) |kv|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(rec, kv[0], kv[1]));
    return .{ pre, rec };
}

/// Evaluates KDA over a draft tree of `t_len` rows (`1..MAX_SEQ`), `table` `[6 * t_len]` from `gdn_decode.treeTable`.
/// Returns `y [1, T, H, 128]`, `conv_input [1, 3+T, C]`, and per-row prework `k, v, gb` for `replay`.
pub fn recurTree(h: c_int, dk: c_int, dv: c_int, t_len: c_int, in: Inputs, joined: ?Joined, table: mlx.mlx_array, s: mlx.mlx_stream) !?RecurTree {
    if (!mlx.streamIsGpu(s)) return null;
    if (dk != 128 or dv != 128 or h < 1 or t_len < 1 or t_len > MAX_SEQ) return null;
    const dt = mlx.mlx_array_dtype(in.qkv);
    if (dt != .bfloat16 and dt != .float16) return null;
    const st = mlx.mlx_array_dtype(in.ssm_state);
    if (st != dt and st != .float32) return null;
    if (mlx.mlx_array_dtype(in.conv_state) != dt or mlx.mlx_array_dtype(in.conv_w) != dt) return null;
    if (mlx.mlx_array_dtype(in.a_log_h) != .float32 or mlx.mlx_array_dtype(in.dt_f32) != .float32) return null;
    const c: c_int = 3 * h * dk;
    if (!sizeIs(in.conv_state, 3 * c) or !sizeIs(in.ssm_state, h * dv * dk) or !sizeIs(in.conv_w, 4 * c)) return null;
    if (!sizeIs(in.a_log_h, h) or !sizeIs(in.dt_f32, h * dk) or !sizeIs(table, 6 * t_len)) return null;

    var cols = [5]c_int{ c, h * dk, h, 0, 0 };
    var srcs = [3]mlx.mlx_array{ in.qkv, in.a, in.b };
    if (joined) |j| {
        const w = mlx.getShape(j.all)[2];
        if (!rowsAre(j.all, t_len, w) or mlx.mlx_array_dtype(j.all) != dt or j.a_off < c or j.b_off < c or j.a_off + h * dk > w or j.b_off + h > w) return null;
        cols = .{ w, w, w, j.a_off, j.b_off };
        srcs = .{ j.all, j.all, j.all };
    } else {
        if (!rowsAre(in.qkv, t_len, c) or !rowsAre(in.a, t_len, h * dk) or !rowsAre(in.b, t_len, h)) return null;
        if (mlx.mlx_array_dtype(in.a) != dt or mlx.mlx_array_dtype(in.b) != dt) return null;
    }

    if (pre_kernel == null) pre_kernel = try makeKernel("msv_kda_tree_pre", &.{ "qkv", "a_in", "b_in", "conv_state", "conv_w", "a_log", "dt_bias", "consts", "parents" }, &.{ "pq", "pk", "pv", "pg", "conv_in" }, PRE_SOURCE, HEADER);
    if (recur_kernel == null) recur_kernel = try makeKernel("msv_kda_tree_recur", &.{ "pq", "pk", "pv", "pg", "state_in", "parents" }, &.{"y"}, RECUR_SOURCE, "");

    const bounded = in.lower_bound != 0.0;
    const tkey = TreeKey{ .h = h, .dt = dt, .st = st, .bounded = bounded, .cols = cols };
    if (tree_cfg_key == null or !std.meta.eql(tree_cfg_key.?, tkey)) {
        for (&tree_cfgs) |*slot| if (slot.*) |cs| {
            for (cs) |cfg| _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            slot.* = null;
        };
        tree_cfg_key = tkey;
    }
    const idx: usize = @intCast(t_len);
    if (tree_cfgs[idx] == null) tree_cfgs[idx] = try buildTreeConfigs(h, t_len, dt, st, bounded, cols);
    const cfgs = tree_cfgs[idx].?;

    const cv = [4]f32{ in.q_scale, in.k_scale, in.qk_eps, in.lower_bound };
    const consts = mlx.mlx_array_new_data(&cv, &[_]c_int{4}, 1, .float32);
    defer _ = mlx.mlx_array_free(consts);

    const in1 = [_]mlx.mlx_array{ srcs[0], srcs[1], srcs[2], in.conv_state, in.conv_w, in.a_log_h, in.dt_f32, consts, table };
    const v1 = mlx.mlx_vector_array_new_data(&in1, in1.len);
    defer _ = mlx.mlx_vector_array_free(v1);
    var o1 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o1);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o1, pre_kernel.?, v1, cfgs[0], s));
    var pre: [5]mlx.mlx_array = @splat(.{ .ctx = null });
    defer _ = mlx.mlx_array_free(pre[0]);
    errdefer for (pre[1..]) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    for (&pre, 0..) |*a, i| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(a, o1, i));
    }

    const in2 = [_]mlx.mlx_array{ pre[0], pre[1], pre[2], pre[3], in.ssm_state, table };
    const v2 = mlx.mlx_vector_array_new_data(&in2, in2.len);
    defer _ = mlx.mlx_vector_array_free(v2);
    var o2 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o2);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o2, recur_kernel.?, v2, cfgs[1], s));
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&y, o2, 0));
    return .{ .y = y, .conv_input = pre[4], .prework = .{ .k = pre[1], .v = pre[2], .gb = pre[3] } };
}

const ReplayKey = struct { h: c_int, dt: mlx.mlx_dtype, st: mlx.mlx_dtype };
var replay_cfg: mlx.mlx_fast_metal_kernel_config = .{ .ctx = null };
var replay_key: ?ReplayKey = null;

/// Replays the accepted tree `path` from `state_in` using `recurTree`'s prework and copies `conv_rows` into `conv_state`.
pub fn replay(h: c_int, dk: c_int, dv: c_int, state_in: mlx.mlx_array, pk: mlx.mlx_array, pv: mlx.mlx_array, pg: mlx.mlx_array, path: []const i32, conv_input: mlx.mlx_array, conv_rows: [3]i32, s: mlx.mlx_stream) !?Commit {
    if (!mlx.streamIsGpu(s) or pk.ctx == null or path.len == 0) return null;
    if (dk != 128 or dv != 128 or h < 1) return null;
    const c: c_int = 3 * h * dk;
    const csh = mlx.getShape(conv_input);
    if (csh.len != 3 or csh[0] != 1 or csh[2] != c or 3 * c > 32 * dv * h) return null;
    for (conv_rows) |r| if (r < 0 or r >= csh[1]) return null;
    const st = mlx.mlx_array_dtype(state_in);
    const dt = mlx.mlx_array_dtype(conv_input);
    if (replay_kernel == null) replay_kernel = try makeKernel("msv_kda_tree_replay", &.{ "state_in", "pk", "pv", "pg", "path", "n_path", "conv_in", "conv_rows" }, &.{ "state_out", "conv_out" }, REPLAY_SOURCE, "");
    const key = ReplayKey{ .h = h, .dt = dt, .st = st };
    if (replay_key == null or !std.meta.eql(replay_key.?, key)) {
        if (replay_cfg.ctx != null) _ = mlx.mlx_fast_metal_kernel_config_free(replay_cfg);
        replay_cfg = mlx.mlx_fast_metal_kernel_config_new();
        replay_key = null;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(replay_cfg, &[_]c_int{ 1, h, dv, dk }, 4, st));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(replay_cfg, &[_]c_int{ 1, 3, c }, 3, dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(replay_cfg, 32, dv, h));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(replay_cfg, 32, 4, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(replay_cfg, "StT", st));
        inline for (.{ .{ "H", h }, .{ "DK", dk }, .{ "DV", dv }, .{ "C", c } }) |kv|
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(replay_cfg, kv[0], kv[1]));
        replay_key = key;
    }
    const path_arr = mlx.mlx_array_new_data(path.ptr, &[_]c_int{@intCast(path.len)}, 1, .int32);
    defer _ = mlx.mlx_array_free(path_arr);
    const n: i32 = @intCast(path.len);
    const n_arr = mlx.mlx_array_new_data(&n, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(n_arr);
    const rows_arr = mlx.mlx_array_new_data(&conv_rows, &[_]c_int{3}, 1, .int32);
    defer _ = mlx.mlx_array_free(rows_arr);
    const ins = [_]mlx.mlx_array{ state_in, pk, pv, pg, path_arr, n_arr, conv_input, rows_arr };
    const v = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(v);
    var o = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o, replay_kernel.?, v, replay_cfg, s));
    var st_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(st_out);
    try mlx.check(mlx.mlx_vector_array_get(&st_out, o, 0));
    var conv_out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&conv_out, o, 1));
    return .{ .ssm_state = st_out, .conv_state = conv_out };
}

// ── tests ──────────────────────────────────────────────────────────────

const testing = std.testing;

fn testTreeParity(parents: []const i32, kept: []const i32, st_dt: mlx.mlx_dtype, lower_bound: f32) !void {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const a = testing.allocator;
    const h: c_int = 8;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const c: c_int = 3 * h * dk;
    const w: c_int = @intCast(parents.len);
    var prng = std.Random.DefaultPrng.init(31);
    const rand = prng.random();
    const mk = struct {
        fn arr(al: std.mem.Allocator, r: std.Random, shape: []const c_int, sc: f32, dt: mlx.mlx_dtype, st: mlx.mlx_stream) !mlx.mlx_array {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try al.alloc(f32, n);
            defer al.free(buf);
            for (buf) |*x| x.* = sc * r.floatNorm(f32);
            const f = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
            defer _ = mlx.mlx_array_free(f);
            var o = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&o, f, dt, st));
            return o;
        }
        fn eq(x: mlx.mlx_array, y: mlx.mlx_array, st: mlx.mlx_stream) !bool {
            var e = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(e);
            try mlx.check(mlx.mlx_array_equal(&e, x, y, false, st));
            var ok = false;
            try mlx.check(mlx.mlx_array_item_bool(&ok, e));
            return ok;
        }
    };
    const qkv = try mk.arr(a, rand, &.{ 1, w, c }, 0.5, .bfloat16, s);
    defer _ = mlx.mlx_array_free(qkv);
    const a_in = try mk.arr(a, rand, &.{ 1, w, h * dk }, 0.5, .bfloat16, s);
    defer _ = mlx.mlx_array_free(a_in);
    const b_in = try mk.arr(a, rand, &.{ 1, w, h }, 0.5, .bfloat16, s);
    defer _ = mlx.mlx_array_free(b_in);
    const conv0 = try mk.arr(a, rand, &.{ 1, 3, c }, 0.5, .bfloat16, s);
    defer _ = mlx.mlx_array_free(conv0);
    const conv_w = try mk.arr(a, rand, &.{ c, 4, 1 }, 0.25, .bfloat16, s);
    defer _ = mlx.mlx_array_free(conv_w);
    const alog = try mk.arr(a, rand, &.{h}, 0.5, .float32, s);
    defer _ = mlx.mlx_array_free(alog);
    const dtb = try mk.arr(a, rand, &.{h * dk}, 0.1, .float32, s);
    defer _ = mlx.mlx_array_free(dtb);
    const st0 = try mk.arr(a, rand, &.{ 1, h, dv, dk }, 0.1, st_dt, s);
    defer _ = mlx.mlx_array_free(st0);

    const tab_buf = try a.alloc(i32, 6 * parents.len);
    defer a.free(tab_buf);
    gdn_decode.treeTable(parents, tab_buf);
    const tab = mlx.mlx_array_new_data(tab_buf.ptr, &[_]c_int{@intCast(tab_buf.len)}, 1, .int32);
    defer _ = mlx.mlx_array_free(tab);

    const inv: f32 = 1.0 / @as(f32, @floatFromInt(dk));
    const tree = (try recurTree(h, dk, dv, w, .{
        .qkv = qkv,
        .a = a_in,
        .b = b_in,
        .conv_state = conv0,
        .ssm_state = st0,
        .conv_w = conv_w,
        .a_log_h = alog,
        .dt_f32 = dtb,
        .q_scale = inv,
        .k_scale = @sqrt(inv),
        .qk_eps = 1e-6,
        .lower_bound = lower_bound,
    }, null, tab, s)) orelse return error.Declined;
    defer {
        _ = mlx.mlx_array_free(tree.y);
        _ = mlx.mlx_array_free(tree.conv_input);
        _ = mlx.mlx_array_free(tree.prework.k);
        _ = mlx.mlx_array_free(tree.prework.v);
        _ = mlx.mlx_array_free(tree.prework.gb);
    }

    // Check every row against serial 1-row steps along its exact ancestor path.
    var tab1_buf: [6]i32 = undefined;
    gdn_decode.treeTable(&.{-1}, &tab1_buf);
    const tab1 = mlx.mlx_array_new_data(&tab1_buf, &[_]c_int{6}, 1, .int32);
    defer _ = mlx.mlx_array_free(tab1);
    const st3 = [_]c_int{ 1, 1, 1 };
    for (0..parents.len) |r| {
        var path_buf: [MAX_SEQ]i32 = undefined;
        var len: usize = 0;
        var cur: i32 = @intCast(r);
        while (cur >= 0) : (cur = parents[@intCast(cur)]) {
            path_buf[len] = cur;
            len += 1;
        }
        std.mem.reverse(i32, path_buf[0..len]);
        var cs = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&cs, conv0);
        defer _ = mlx.mlx_array_free(cs);
        var ss = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&ss, st0);
        defer _ = mlx.mlx_array_free(ss);
        var last_y = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(last_y);
        for (path_buf[0..len]) |node| {
            var q1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q1);
            var a1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(a1);
            var b1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(b1);
            try mlx.check(mlx.mlx_slice(&q1, qkv, &[_]c_int{ 0, node, 0 }, 3, &[_]c_int{ 1, node + 1, c }, 3, &st3, 3, s));
            try mlx.check(mlx.mlx_slice(&a1, a_in, &[_]c_int{ 0, node, 0 }, 3, &[_]c_int{ 1, node + 1, h * dk }, 3, &st3, 3, s));
            try mlx.check(mlx.mlx_slice(&b1, b_in, &[_]c_int{ 0, node, 0 }, 3, &[_]c_int{ 1, node + 1, h }, 3, &st3, 3, s));
            const step = (try recurTree(h, dk, dv, 1, .{
                .qkv = q1,
                .a = a1,
                .b = b1,
                .conv_state = cs,
                .ssm_state = ss,
                .conv_w = conv_w,
                .a_log_h = alog,
                .dt_f32 = dtb,
                .q_scale = inv,
                .k_scale = @sqrt(inv),
                .qk_eps = 1e-6,
                .lower_bound = lower_bound,
            }, null, tab1, s)) orelse return error.Declined;
            defer {
                _ = mlx.mlx_array_free(step.conv_input);
                _ = mlx.mlx_array_free(step.prework.k);
                _ = mlx.mlx_array_free(step.prework.v);
                _ = mlx.mlx_array_free(step.prework.gb);
            }
            const com = (try replay(h, dk, dv, ss, step.prework.k, step.prework.v, step.prework.gb, &.{0}, step.conv_input, .{ 1, 2, 3 }, s)) orelse return error.Declined;
            _ = mlx.mlx_array_free(cs);
            cs = com.conv_state;
            _ = mlx.mlx_array_free(ss);
            ss = com.ssm_state;
            _ = mlx.mlx_array_free(last_y);
            last_y = step.y;
        }
        const ri: c_int = @intCast(r);
        var got_row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(got_row);
        try mlx.check(mlx.mlx_slice(&got_row, tree.y, &[_]c_int{ 0, ri, 0, 0 }, 4, &[_]c_int{ 1, ri + 1, h, dv }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        try testing.expect(try mk.eq(got_row, last_y, s));
        if (r == @as(usize, @intCast(kept[kept.len - 1]))) {
            var conv_rows: [3]i32 = undefined;
            const acc: i32 = @intCast(kept.len - 1);
            for (0..3) |i| {
                const dd = acc - 2 + @as(i32, @intCast(i));
                conv_rows[i] = if (dd < 0) dd + 3 else 3 + kept[@intCast(dd)];
            }
            const com = (try replay(h, dk, dv, st0, tree.prework.k, tree.prework.v, tree.prework.gb, kept, tree.conv_input, conv_rows, s)) orelse return error.Declined;
            defer {
                _ = mlx.mlx_array_free(com.ssm_state);
                _ = mlx.mlx_array_free(com.conv_state);
            }
            try testing.expect(try mk.eq(com.ssm_state, ss, s));
            try testing.expect(try mk.eq(com.conv_state, cs, s));
        }
    }
}

test "kda tree: non-DFS branchy 8-node tree matches serial decode bit for bit (bf16 bounded and softplus, f32 bounded)" {
    const parents = [_]i32{ -1, 0, 1, 1, 3, 0, 5, 2 };
    const kept = [_]i32{ 0, 1, 3, 4 };
    try testTreeParity(&parents, &kept, .bfloat16, -5.0);
    try testTreeParity(&parents, &kept, .bfloat16, 0.0);
    try testTreeParity(&parents, &kept, .float32, -5.0);
}

test "kda tree: full MAX_SEQ (65-node) UBTree-shaped tree matches serial decode bit for bit (bf16 and f32)" {
    var parents: [MAX_SEQ]i32 = undefined;
    parents[0] = -1;
    for (1..MAX_SEQ) |i| {
        // Branching tree of depth up to 15 with sibling restarts across full MAX_SEQ=65 nodes.
        parents[i] = if (i <= 15) @intCast(i - 1) else if (i <= 35) @intCast((i - 16) % 10) else @intCast((i - 36) % 15);
    }
    const kept = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    try testTreeParity(&parents, &kept, .bfloat16, -5.0);
    try testTreeParity(&parents, &kept, .float32, -5.0);
}

test "kda tree: softplus gate stays finite on large positive inputs (no exp->inf log1p NaN)" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const a = testing.allocator;
    const h: c_int = 8;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const c: c_int = 3 * h * dk;
    const parents = [_]i32{ -1, 0, 1, 0 };
    const w: c_int = parents.len;
    const big_a = try a.alloc(f32, @intCast(w * h * dk));
    defer a.free(big_a);
    @memset(big_a, 100.0);
    const a_f = mlx.mlx_array_new_data(big_a.ptr, &[_]c_int{ 1, w, h * dk }, 3, .float32);
    defer _ = mlx.mlx_array_free(a_f);
    var a_in = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_in);
    try mlx.check(mlx.mlx_astype(&a_in, a_f, .bfloat16, s));

    var qkv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qkv);
    try mlx.check(mlx.mlx_ones(&qkv, &[_]c_int{ 1, w, c }, 3, .bfloat16, s));
    var b_in = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_in);
    try mlx.check(mlx.mlx_zeros(&b_in, &[_]c_int{ 1, w, h }, 3, .bfloat16, s));
    var conv0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(conv0);
    try mlx.check(mlx.mlx_zeros(&conv0, &[_]c_int{ 1, 3, c }, 3, .bfloat16, s));
    var conv_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(conv_w);
    try mlx.check(mlx.mlx_ones(&conv_w, &[_]c_int{ c, 4, 1 }, 3, .bfloat16, s));
    var alog = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(alog);
    try mlx.check(mlx.mlx_zeros(&alog, &[_]c_int{h}, 1, .float32, s));
    var dtb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dtb);
    try mlx.check(mlx.mlx_zeros(&dtb, &[_]c_int{h * dk}, 1, .float32, s));
    var st0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(st0);
    try mlx.check(mlx.mlx_ones(&st0, &[_]c_int{ 1, h, dv, dk }, 4, .float32, s));

    var tab_buf: [6 * parents.len]i32 = undefined;
    gdn_decode.treeTable(&parents, &tab_buf);
    const tab = mlx.mlx_array_new_data(&tab_buf, &[_]c_int{tab_buf.len}, 1, .int32);
    defer _ = mlx.mlx_array_free(tab);

    const inv: f32 = 1.0 / @as(f32, @floatFromInt(dk));
    const tree = (try recurTree(h, dk, dv, w, .{
        .qkv = qkv,
        .a = a_in,
        .b = b_in,
        .conv_state = conv0,
        .ssm_state = st0,
        .conv_w = conv_w,
        .a_log_h = alog,
        .dt_f32 = dtb,
        .q_scale = inv,
        .k_scale = @sqrt(inv),
        .qk_eps = 1e-6,
        .lower_bound = 0.0,
    }, null, tab, s)) orelse return error.Declined;
    defer {
        _ = mlx.mlx_array_free(tree.y);
        _ = mlx.mlx_array_free(tree.conv_input);
        _ = mlx.mlx_array_free(tree.prework.k);
        _ = mlx.mlx_array_free(tree.prework.v);
        _ = mlx.mlx_array_free(tree.prework.gb);
    }
    var y32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y32);
    try mlx.check(mlx.mlx_astype(&y32, tree.y, .float32, s));
    try mlx.check(mlx.mlx_array_eval(y32));
    try mlx.check(mlx.mlx_array_eval(tree.prework.gb));
    const yp = mlx.mlx_array_data_float32(y32).?;
    for (0..@intCast(w * h * dv)) |i| try testing.expect(std.math.isFinite(yp[i]));
    const gp = mlx.mlx_array_data_float32(tree.prework.gb).?;
    for (0..@intCast(w * h * (dk + 4))) |i| {
        if (i % @as(usize, @intCast(dk + 4)) <= @as(usize, @intCast(dk))) try testing.expect(std.math.isFinite(gp[i]));
    }
}
