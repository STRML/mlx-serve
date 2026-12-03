//! Prefill recurrence of the vector-gated delta rule (KDA) with the bounded-sigmoid gate,
//! one threadgroup per GPU core: oMLX's per-core kernel (`kernels/kda_percore.metal`, see
//! NOTICE). The gate `exp(lb * sigmoid(exp(A_log) * (a + dt_bias)))` is evaluated while
//! staging, so the f32 [T, H, Dk] gate never reaches memory; the f32 state stays in registers.
const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const status = @import("../../util/system.zig");
const sigmoidTableFor = @import("../mlp/fused_activations.zig").sigmoidTableFor;

/// Value rows one threadgroup carries: 8 lanes each, at most two heads.
const MAX_ROWS: c_int = 128;

var kernel: ?mlx.mlx_fast_metal_kernel = null;
/// Whether this GPU launches the kernel at its thread count (probed once per geometry).
var launchable: ?bool = null;
var engaged = false;

pub const Plan = struct { ntg: c_int, rows: c_int };

/// Threadgroups (one per core) and value rows per threadgroup for `h * dv` rows, or null.
pub fn planFor(h: c_int, dv: c_int, cores: c_int) ?Plan {
    const total = h * dv;
    if (cores < 1 or total > cores * MAX_ROWS) return null;
    const ntg = @min(cores, @divTrunc(total, 2));
    if (ntg < 1) return null;
    const rows = 2 * @divTrunc(@divTrunc(total, 2) + ntg - 1, ntg);
    return if (rows <= MAX_ROWS) .{ .ntg = ntg, .rows = rows } else null;
}

fn getKernel() !mlx.mlx_fast_metal_kernel {
    if (kernel) |k| return k;
    const ins = [_][*:0]const u8{ "q", "k", "v", "a", "beta", "A_log", "dt_bias", "lower_bound", "state_in", "T" };
    const outs = [_][*:0]const u8{ "y", "state_out" };
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("msv_kda_percore", iv, ov, kernelSource("kernels/kda/kda_percore.metal"), "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    kernel = k;
    return k;
}

pub const Out = struct { y: mlx.mlx_array, state: mlx.mlx_array };

/// Whether `recur` serves this geometry: q/k/v heads alike, 128-wide, 16-bit activations,
/// an f32 state, and a GPU whose core count spreads the value rows at most 128 per core.
pub fn serves(s: mlx.mlx_stream, hk: c_int, hv: c_int, dk: c_int, dv: c_int, act: mlx.mlx_dtype, state: mlx.mlx_dtype) bool {
    if (!mlx.streamIsGpu(s) or hk != hv or dk != 128 or dv != 128) return false;
    if ((act != .bfloat16 and act != .float16) or state != .float32) return false;
    const plan = planFor(hv, dv, @intCast(status.gpuCoreCount())) orelse return false;
    if (launchable == null) launchable = probe(s, hv, act, plan) catch false;
    return launchable.?;
}

/// One tiny launch: Metal caps a kernel's threadgroup by its register use, and MLX only
/// reports that at evaluation.
pub fn probe(s: mlx.mlx_stream, h: c_int, act: mlx.mlx_dtype, plan: Plan) !bool {
    var arrs: [6]mlx.mlx_array = undefined;
    const shapes = [_][]const c_int{ &.{ 1, 1, h, 128 }, &.{ 1, 1, h }, &.{h}, &.{ h, 128 }, &.{ 1, h, 128, 128 }, &.{1} };
    const dts = [_]mlx.mlx_dtype{ act, act, .float32, .float32, .float32, .float32 };
    for (&arrs, shapes, dts) |*a, sh, dt| {
        a.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(a, sh.ptr, sh.len, dt, s));
    }
    defer for (arrs) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const r = try launch(s, arrs[0], arrs[0], arrs[0], arrs[0], arrs[1], arrs[2], arrs[3], arrs[5], arrs[4], plan);
    defer {
        _ = mlx.mlx_array_free(r.y);
        _ = mlx.mlx_array_free(r.state);
    }
    mlx.check(mlx.mlx_array_eval(r.state)) catch |e| {
        if (e == error.MlxError and mlx.takeErrorIf("Thread group size")) return false;
        return e;
    };
    return true;
}

fn launch(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, a: mlx.mlx_array, beta: mlx.mlx_array, a_log: mlx.mlx_array, dt_bias: mlx.mlx_array, lower_bound: mlx.mlx_array, state: mlx.mlx_array, plan: Plan) !Out {
    const qs = mlx.getShape(q);
    const b = qs[0];
    const t = qs[1];
    const h = qs[2];
    const dt = mlx.mlx_array_dtype(q);
    const t_arr = mlx.mlx_array_new_int(t);
    defer _ = mlx.mlx_array_free(t_arr);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ b, t, h, 128 }, 4, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ b, h, 128, 128 }, 4, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, plan.rows * 8 * plan.ntg, 1, b));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, plan.rows * 8, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "InT", dt));
    inline for (.{ .{ "Dk", 128 }, .{ "Dv", 128 }, .{ "H", h }, .{ "NTG", plan.ntg }, .{ "MR", plan.rows } }) |ta| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, ta[0], ta[1]));
    }
    const inputs = [_]mlx.mlx_array{ q, k, v, a, beta, a_log, dt_bias, lower_bound, state, t_arr };
    const iv = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try getKernel(), iv, cfg, s));
    var out: Out = .{ .y = mlx.mlx_array_new(), .state = mlx.mlx_array_new() };
    errdefer {
        _ = mlx.mlx_array_free(out.y);
        _ = mlx.mlx_array_free(out.state);
    }
    try mlx.check(mlx.mlx_vector_array_get(&out.y, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.state, ov, 1));
    return out;
}

/// The recurrence over a chunk: q, k [B, T, H, 128] normalized and scaled, v [B, T, H, 128],
/// `a` the gate pre-activation [B, T, H*128] in the activation dtype, `beta` sigmoid(b)
/// [B, T, H], `a_log` [H] (any float), `dt_bias` [H*128], f32 `state` [B, H, 128, 128].
/// Returns y [B, T, H, 128] in q's dtype and the new f32 state. Call only where `serves`.
pub fn recur(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, a: mlx.mlx_array, beta: mlx.mlx_array, a_log: mlx.mlx_array, dt_bias: mlx.mlx_array, lower_bound: f32, state: mlx.mlx_array) !Out {
    const h = mlx.getShape(q)[2];
    const plan = planFor(h, 128, @intCast(status.gpuCoreCount())).?;
    const out = try recurAt(s, q, k, v, a, beta, a_log, dt_bias, lower_bound, state, plan);
    if (!engaged) {
        engaged = true;
        @import("../../util/log.zig").info("[kda] per-core prefill recurrence engaged ({d} threadgroups x {d} rows)\n", .{ plan.ntg, plan.rows });
    }
    return out;
}

/// `recur` at a caller's plan, which the caller probes (`probe`) before it calls: its row ranges, not a row's
/// arithmetic, follow the plan.
pub fn recurAt(s: mlx.mlx_stream, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, a: mlx.mlx_array, beta: mlx.mlx_array, a_log: mlx.mlx_array, dt_bias: mlx.mlx_array, lower_bound: f32, state: mlx.mlx_array, plan: Plan) !Out {
    const dt = mlx.mlx_array_dtype(q);
    var a_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_c);
    try mlx.check(mlx.mlx_astype(&a_c, a, dt, s));
    var beta_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(beta_c);
    try mlx.check(mlx.mlx_astype(&beta_c, beta, dt, s));
    var alog = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(alog);
    try mlx.check(mlx.mlx_astype(&alog, a_log, .float32, s));
    var dtb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dtb);
    try mlx.check(mlx.mlx_astype(&dtb, dt_bias, .float32, s));
    const lbv = [1]f32{lower_bound};
    const lb = mlx.mlx_array_new_data(&lbv, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(lb);
    return launch(s, q, k, v, a_c, beta_c, alog, dtb, lb, state, plan);
}

// ── decode ─────────────────────────────────────────────────────────────

/// oMLX's KDA decode step (`kernels/kda_decode.metal`): one threadgroup per head runs the
/// short conv, the low-rank gate projections, the q/k l2 norms, the gate, the delta rule and
/// the gated RMSNorm for T <= 8 tokens of one sequence.
var decode_kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
/// Threads per threadgroup; a test raises it past any GPU's cap.
var decode_threads: c_int = 1024;
/// Whether this GPU launches the decode kernel at that count, per [gate slot][tokens][8-bit gates]:
/// Metal caps a kernel's threadgroup by its register use and MLX reports it only at evaluation.
var decode_launchable: [2][9][2]?bool = @splat(@splat(@splat(null)));

pub const Low = struct { w: mlx.mlx_array, s: mlx.mlx_array, b: mlx.mlx_array, bits: u32, gs: u32 };
/// `state_seq` f32 [T, H, 128, 128], the state after each row, only under `capture`.
pub const DecodeOut = struct { y: mlx.mlx_array, conv_state: mlx.mlx_array, state: mlx.mlx_array, state_seq: mlx.mlx_array = .{ .ctx = null } };

/// `proj` [1, T, W] is the row-joined input projection: q|k|v at 0, then the first gate stages
/// and b at `off_ga`, `off_fa`, `off_b`. `f_b`/`g_b` are the second gate stages ([H*Dk, Dk]),
/// `a_log` f32 [H], `dt_bias` f32 [H*Dk]. Null outside the shapes served.
/// Rows one kernel launch takes: its threadgroup arrays hold TOK rows of the 32 KB budget.
const STEP_ROWS: c_int = 8;
/// Rows `decodeStep` serves: two launches, the second continuing from the first's conv window and state.
pub const MAX_WINDOW: c_int = 2 * STEP_ROWS;

/// `decodeRows` over up to `MAX_WINDOW` rows: a window past one launch's rows runs in passes of 8, each starting
/// from the previous pass's conv window and state, so the rows see the recurrence one launch would give them.
pub fn decodeStep(s: mlx.mlx_stream, proj: mlx.mlx_array, off_ga: c_int, off_fa: c_int, off_b: c_int, heads: c_int, conv_state: mlx.mlx_array, conv_w: mlx.mlx_array, a_log: mlx.mlx_array, dt_bias: mlx.mlx_array, state: mlx.mlx_array, norm_w: mlx.mlx_array, f_b: Low, g_b: Low, lower_bound: f32, norm_eps: f32, capture: bool) !?DecodeOut {
    const ps = mlx.getShape(proj);
    if (ps.len != 3 or ps[1] <= STEP_ROWS) return decodeRows(s, proj, off_ga, off_fa, off_b, heads, conv_state, conv_w, a_log, dt_bias, state, norm_w, f_b, g_b, lower_bound, norm_eps, capture);
    if (ps[1] > MAX_WINDOW) return null;
    var first_in = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(first_in);
    try mlx.check(mlx.mlx_slice(&first_in, proj, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, STEP_ROWS, ps[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    var rest_in = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rest_in);
    try mlx.check(mlx.mlx_slice(&rest_in, proj, &[_]c_int{ 0, STEP_ROWS, 0 }, 3, &[_]c_int{ 1, ps[1], ps[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    const a = (try decodeRows(s, first_in, off_ga, off_fa, off_b, heads, conv_state, conv_w, a_log, dt_bias, state, norm_w, f_b, g_b, lower_bound, norm_eps, capture)) orelse return null;
    defer _ = mlx.mlx_array_free(a.conv_state);
    defer _ = mlx.mlx_array_free(a.state);
    defer _ = mlx.mlx_array_free(a.y);
    defer if (a.state_seq.ctx != null) {
        _ = mlx.mlx_array_free(a.state_seq);
    };
    const b = (try decodeRows(s, rest_in, off_ga, off_fa, off_b, heads, a.conv_state, conv_w, a_log, dt_bias, a.state, norm_w, f_b, g_b, lower_bound, norm_eps, capture)) orelse return null;
    errdefer {
        _ = mlx.mlx_array_free(b.conv_state);
        _ = mlx.mlx_array_free(b.state);
    }
    defer _ = mlx.mlx_array_free(b.y);
    defer if (b.state_seq.ctx != null) {
        _ = mlx.mlx_array_free(b.state_seq);
    };
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    var seq = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(seq);
    {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        _ = mlx.mlx_vector_array_append_value(vec, a.y);
        _ = mlx.mlx_vector_array_append_value(vec, b.y);
        try mlx.check(mlx.mlx_concatenate_axis(&y, vec, 1, s));
    }
    if (capture) {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        _ = mlx.mlx_vector_array_append_value(vec, a.state_seq);
        _ = mlx.mlx_vector_array_append_value(vec, b.state_seq);
        try mlx.check(mlx.mlx_concatenate_axis(&seq, vec, 0, s));
    }
    return .{ .y = y, .conv_state = b.conv_state, .state = b.state, .state_seq = if (capture) seq else .{ .ctx = null } };
}

fn decodeRows(s: mlx.mlx_stream, proj: mlx.mlx_array, off_ga: c_int, off_fa: c_int, off_b: c_int, heads: c_int, conv_state: mlx.mlx_array, conv_w: mlx.mlx_array, a_log: mlx.mlx_array, dt_bias: mlx.mlx_array, state: mlx.mlx_array, norm_w: mlx.mlx_array, f_b: Low, g_b: Low, lower_bound: f32, norm_eps: f32, capture: bool) !?DecodeOut {
    if (!mlx.streamIsGpu(s)) return null;
    const ps = mlx.getShape(proj);
    const dt = mlx.mlx_array_dtype(proj);
    if (ps.len != 3 or ps[0] != 1 or ps[1] < 1 or ps[1] > 8 or (dt != .bfloat16 and dt != .float16)) return null;
    const t = ps[1];
    const qkv = heads * 128;
    if (mlx.mlx_array_dtype(conv_w) != dt or mlx.mlx_array_dtype(norm_w) != dt or mlx.mlx_array_size(norm_w) != 128) return null;
    if (mlx.mlx_array_dtype(a_log) != .float32 or mlx.mlx_array_size(a_log) != @as(usize, @intCast(heads))) return null;
    if (mlx.mlx_array_dtype(dt_bias) != .float32 or mlx.mlx_array_size(dt_bias) != @as(usize, @intCast(qkv))) return null;
    if (!std.mem.eql(c_int, mlx.getShape(conv_state), &[_]c_int{ 1, 3, 3 * qkv }) or mlx.mlx_array_dtype(conv_state) != dt) return null;
    if (!std.mem.eql(c_int, mlx.getShape(state), &[_]c_int{ 1, heads, 128, 128 }) or mlx.mlx_array_dtype(state) != .float32) return null;
    if (f_b.bits != g_b.bits or f_b.gs != g_b.gs or (f_b.gs != 32 and f_b.gs != 64 and f_b.gs != 128)) return null;
    // 4/8 bits: MLX's qmv_quad rows; 5 bits: the one-row qmv.
    const gate5 = f_b.bits == 5;
    if (!(f_b.bits == 4 or f_b.bits == 8 or (gate5 and t == 1))) return null;
    if (f_b.s.ctx == null or f_b.b.ctx == null or g_b.s.ctx == null or g_b.b.ctx == null) return null;
    const ws = [_]c_int{ qkv, @intCast(128 * f_b.bits / 32) };
    if (!std.mem.eql(c_int, mlx.getShape(f_b.w), &ws) or !std.mem.eql(c_int, mlx.getShape(g_b.w), &ws)) return null;
    if (mlx.mlx_array_dtype(f_b.s) != dt or mlx.mlx_array_dtype(g_b.s) != dt) return null;

    const slot: usize = @intFromBool(gate5);
    const launchable_at = &decode_launchable[slot][@intCast(t)][@intFromBool(f_b.bits == 8)];
    if (launchable_at.* == false) return null;
    const kern = decode_kernels[slot] orelse blk: {
        const ins = [_][*:0]const u8{ "proj", "conv_w", "a_log", "dt_bias", "norm_w", "consts", "conv_state", "state_in", "fb_w", "fb_s", "fb_b", "gb_w", "gb_s", "gb_b" };
        const outs = [_][*:0]const u8{ "y", "conv_state_out", "state_out", "state_seq" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const body = kernelSource("kernels/kda/kda_decode.metal");
        const source = if (gate5) "#define GATE5 1\n" ++ body else "#define GATE5 0\n" ++ body;
        const k = mlx.mlx_fast_metal_kernel_new(if (gate5) "msv_kda_decode_q5" else "msv_kda_decode", iv, ov, source, kernelSource("kernels/kda/qmv_header.metal"), true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        decode_kernels[slot] = k;
        break :blk k;
    };
    const cv = [5]f32{ 1.0 / @sqrt(128.0), 1e-6, norm_eps, lower_bound, 1.0 / 128.0 };
    const consts = mlx.mlx_array_new_data(&cv, &[_]c_int{5}, 1, .float32);
    defer _ = mlx.mlx_array_free(consts);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, t, qkv }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, 3, 3 * qkv }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, heads, 128, 128 }, 4, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, if (capture) &[_]c_int{ t, heads, 128, 128 } else &[_]c_int{ 1, 1, 1, 1 }, 4, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, decode_threads * heads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, decode_threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    inline for (.{ .{ "TOK", t }, .{ "DK", 128 }, .{ "QKV", qkv }, .{ "PROJ_W", ps[2] }, .{ "OFF_FA", off_fa }, .{ "OFF_GA", off_ga }, .{ "OFF_B", off_b }, .{ "BITS", @as(c_int, @intCast(f_b.bits)) }, .{ "GS", @as(c_int, @intCast(f_b.gs)) }, .{ "CAP", @as(c_int, @intFromBool(capture)) } }) |ta| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, ta[0], ta[1]));
    }
    const inputs = [_]mlx.mlx_array{ proj, conv_w, a_log, dt_bias, norm_w, consts, conv_state, state, f_b.w, f_b.s, f_b.b, g_b.w, g_b.s, g_b.b };
    const iv = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var out: DecodeOut = .{ .y = mlx.mlx_array_new(), .conv_state = mlx.mlx_array_new(), .state = mlx.mlx_array_new() };
    errdefer inline for (.{ out.y, out.conv_state, out.state }) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try mlx.check(mlx.mlx_vector_array_get(&out.y, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.conv_state, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.state, ov, 2));
    if (capture) {
        out.state_seq = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.state_seq, ov, 3));
    }
    if (launchable_at.* == null) {
        mlx.check(mlx.mlx_array_eval(out.state)) catch |e| {
            if (e != error.MlxError or !mlx.takeErrorIf("Thread group size")) return e;
            launchable_at.* = false;
            inline for (.{ out.y, out.conv_state, out.state, out.state_seq }) |a| {
                _ = mlx.mlx_array_free(a);
            }
            @import("../../util/log.zig").info("[kda] decode step declined: this GPU launches fewer than {d} threads per threadgroup\n", .{decode_threads});
            return null;
        };
        launchable_at.* = true;
    }
    if (!decode_engaged) {
        decode_engaged = true;
        @import("../../util/log.zig").info("[kda] decode step engaged (T={d}, gate bits {d})\n", .{ t, f_b.bits });
    }
    return out;
}
var decode_engaged = false;

var decode_full_kernel: ?mlx.mlx_fast_metal_kernel = null;
var decode_full_engaged = false;
var decode_full_launchable: [9]?bool = @splat(null);

/// Single-dispatch KDA decode for full-rank gates (Ling 3.0 / bailing_hybrid): reads `q|k|v`, `z`, `a`, `b`
/// directly from the row-joined projection `proj [1, T, PROJ_W]` (1 <= T <= 8), supports both `bf16` and `f32`
/// recurrent state and both bounded-sigmoid (`lower_bound != 0`) and softplus (`lower_bound == 0`) decay gates.
pub fn decodeFull(
    s: mlx.mlx_stream,
    proj: mlx.mlx_array,
    off_z: c_int,
    off_a: c_int,
    off_b: c_int,
    heads: c_int,
    conv_state: mlx.mlx_array,
    conv_w: mlx.mlx_array,
    a_log: mlx.mlx_array,
    dt_bias: mlx.mlx_array,
    state: mlx.mlx_array,
    norm_w: mlx.mlx_array,
    qk_eps: f32,
    lower_bound: f32,
    norm_eps: f32,
) !?DecodeOut {
    if (!mlx.streamIsGpu(s)) return null;
    const ps = mlx.getShape(proj);
    const dt = mlx.mlx_array_dtype(proj);
    const st_dt = mlx.mlx_array_dtype(state);
    if (ps.len != 3 or ps[0] != 1 or ps[1] < 1 or ps[1] > STEP_ROWS or (dt != .bfloat16 and dt != .float16)) return null;
    if (heads < 8 or (st_dt != .bfloat16 and st_dt != .float32)) return null;
    const t = ps[1];
    const qkv = heads * 128;
    if (mlx.mlx_array_dtype(conv_w) != dt or mlx.mlx_array_dtype(norm_w) != dt or mlx.mlx_array_size(norm_w) != 128) return null;
    if (mlx.mlx_array_dtype(a_log) != .float32 or mlx.mlx_array_size(a_log) != @as(usize, @intCast(heads))) return null;
    if (mlx.mlx_array_dtype(dt_bias) != .float32 or mlx.mlx_array_size(dt_bias) != @as(usize, @intCast(qkv))) return null;
    if (!std.mem.eql(c_int, mlx.getShape(conv_state), &[_]c_int{ 1, 3, 3 * qkv }) or mlx.mlx_array_dtype(conv_state) != dt) return null;
    if (!std.mem.eql(c_int, mlx.getShape(state), &[_]c_int{ 1, heads, 128, 128 })) return null;

    const launchable_at = &decode_full_launchable[@intCast(t)];
    if (launchable_at.* == false) return null;
    const kern = decode_full_kernel orelse blk: {
        const ins = [_][*:0]const u8{ "proj", "conv_w", "a_log", "dt_bias", "norm_w", "consts", "conv_state", "state_in", "sigtab" };
        const outs = [_][*:0]const u8{ "y", "conv_state_out", "state_out" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_kda_decode_full", iv, ov, kernelSource("kernels/kda/kda_decode_full.metal"), "", true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        decode_full_kernel = k;
        break :blk k;
    };
    const sigtab = try sigmoidTableFor(s, dt);
    const cv = [6]f32{ 1.0 / 128.0, qk_eps, norm_eps, lower_bound, 1.0 / 128.0, 1.0 / @sqrt(128.0) };
    const consts = mlx.mlx_array_new_data(&cv, &[_]c_int{6}, 1, .float32);
    defer _ = mlx.mlx_array_free(consts);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, t, qkv }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, 3, 3 * qkv }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, heads, 128, 128 }, 4, st_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, decode_threads * heads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, decode_threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "StT", st_dt));
    inline for (.{
        .{ "TOK", t },
        .{ "DK", 128 },
        .{ "QKV", qkv },
        .{ "PROJ_W", ps[2] },
        .{ "OFF_Z", off_z },
        .{ "OFF_A", off_a },
        .{ "OFF_B", off_b },
        .{ "BOUNDED", @as(c_int, @intFromBool(lower_bound != 0.0)) },
    }) |ta| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, ta[0], ta[1]));
    }
    const inputs = [_]mlx.mlx_array{ proj, conv_w, a_log, dt_bias, norm_w, consts, conv_state, state, sigtab };
    const iv = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var out: DecodeOut = .{ .y = mlx.mlx_array_new(), .conv_state = mlx.mlx_array_new(), .state = mlx.mlx_array_new() };
    errdefer inline for (.{ out.y, out.conv_state, out.state }) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try mlx.check(mlx.mlx_vector_array_get(&out.y, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.conv_state, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.state, ov, 2));
    if (launchable_at.* == null) {
        mlx.check(mlx.mlx_array_eval(out.state)) catch |e| {
            if (e != error.MlxError or !mlx.takeErrorIf("Thread group size")) return e;
            launchable_at.* = false;
            inline for (.{ out.y, out.conv_state, out.state }) |a| {
                _ = mlx.mlx_array_free(a);
            }
            return null;
        };
        launchable_at.* = true;
    }
    if (!decode_full_engaged) {
        decode_full_engaged = true;
        @import("../../util/log.zig").info("[kda] full-rank decode step engaged (T={d}, H={d}, bounded={})\n", .{ t, heads, lower_bound != 0.0 });
    }
    return out;
}

// ── tests ──────────────────────────────────────────────────────────────

const testing = std.testing;

test "planFor spreads the value rows one threadgroup per core" {
    // GLM-5.3 (64 heads x 128) on 80 cores: 104 rows each; 40 cores would need 205.
    try testing.expectEqual(Plan{ .ntg = 80, .rows = 104 }, planFor(64, 128, 80).?);
    try testing.expect(planFor(64, 128, 40) == null);
    try testing.expect(planFor(64, 128, 0) == null);
}

test "kda per-core recurrence follows the bounded-gate delta rule" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const h: c_int = 64;
    const t: c_int = 29; // two full 12-token blocks and a tail
    if (!serves(s, h, h, 128, 128, .bfloat16, .float32)) return error.SkipZigTest;
    const alloc = testing.allocator;
    var prng = std.Random.DefaultPrng.init(5);
    const rand = prng.random();
    const n_qk: usize = @intCast(t * h * 128);
    const bf = struct {
        fn round(x: f32) f32 {
            const u: u32 = @bitCast(x);
            return @bitCast((u +% 0x7fff +% ((u >> 16) & 1)) & 0xffff0000);
        }
    };
    const qv = try alloc.alloc(f32, n_qk);
    defer alloc.free(qv);
    const kv = try alloc.alloc(f32, n_qk);
    defer alloc.free(kv);
    const vv = try alloc.alloc(f32, n_qk);
    defer alloc.free(vv);
    const av = try alloc.alloc(f32, n_qk);
    defer alloc.free(av);
    const bv = try alloc.alloc(f32, @intCast(t * h));
    defer alloc.free(bv);
    const alog = try alloc.alloc(f32, @intCast(h));
    defer alloc.free(alog);
    const dtb = try alloc.alloc(f32, @intCast(h * 128));
    defer alloc.free(dtb);
    const st0 = try alloc.alloc(f32, @intCast(h * 128 * 128));
    defer alloc.free(st0);
    // q/k at unit norm like the normalized inputs; values bf16-exact so host and GPU agree on inputs.
    for (qv) |*x| x.* = bf.round(rand.floatNorm(f32) / 11.3);
    for (kv) |*x| x.* = bf.round(rand.floatNorm(f32) / 11.3);
    for (vv) |*x| x.* = bf.round(rand.floatNorm(f32));
    for (av) |*x| x.* = bf.round(rand.floatNorm(f32));
    for (bv) |*x| x.* = bf.round(rand.float(f32));
    for (alog) |*x| x.* = @log(1.0 + 15.0 * rand.float(f32));
    for (dtb) |*x| x.* = 0.1 * rand.floatNorm(f32);
    for (st0) |*x| x.* = 0.1 * rand.floatNorm(f32);
    const lb: f32 = -5.0;

    const mk = struct {
        fn arr(data: []const f32, shape: []const c_int, dt: mlx.mlx_dtype, st: mlx.mlx_stream) !mlx.mlx_array {
            const f = mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), .float32);
            defer _ = mlx.mlx_array_free(f);
            var o = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&o, f, dt, st));
            return o;
        }
    };
    const q = try mk.arr(qv, &.{ 1, t, h, 128 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try mk.arr(kv, &.{ 1, t, h, 128 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try mk.arr(vv, &.{ 1, t, h, 128 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(v);
    const a = try mk.arr(av, &.{ 1, t, h * 128 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(a);
    const beta = try mk.arr(bv, &.{ 1, t, h }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(beta);
    const a_log = try mk.arr(alog, &.{h}, .float32, s);
    defer _ = mlx.mlx_array_free(a_log);
    const dt_bias = try mk.arr(dtb, &.{h * 128}, .float32, s);
    defer _ = mlx.mlx_array_free(dt_bias);
    const state = try mk.arr(st0, &.{ 1, h, 128, 128 }, .float32, s);
    defer _ = mlx.mlx_array_free(state);
    const out = try recur(s, q, k, v, a, beta, a_log, dt_bias, lb, state);
    defer {
        _ = mlx.mlx_array_free(out.y);
        _ = mlx.mlx_array_free(out.state);
    }
    var y32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y32);
    try mlx.check(mlx.mlx_astype(&y32, out.y, .float32, s));
    try mlx.check(mlx.mlx_array_eval(y32));
    try mlx.check(mlx.mlx_array_eval(out.state));
    const yg = mlx.mlx_array_data_float32(y32).?;
    const sg = mlx.mlx_array_data_float32(out.state).?;

    // Host reference in f64, per head.
    var max_y: f64 = 0;
    var max_s: f64 = 0;
    const S = try alloc.alloc(f64, 128 * 128);
    defer alloc.free(S);
    for (0..@intCast(h)) |hh| {
        for (S, st0[hh * 128 * 128 ..][0 .. 128 * 128]) |*d, x| d.* = x;
        for (0..@intCast(t)) |tt| {
            const base = (tt * @as(usize, @intCast(h)) + hh) * 128;
            var g: [128]f64 = undefined;
            for (0..128) |c| {
                const x = @exp(@as(f64, alog[hh])) * (@as(f64, av[base + c]) + dtb[hh * 128 + c]);
                g[c] = @exp(lb * (1.0 / (1.0 + @exp(-x))));
            }
            const bt: f64 = bv[tt * @as(usize, @intCast(h)) + hh];
            for (0..128) |r| {
                const row = S[r * 128 ..][0..128];
                var p: f64 = 0;
                for (0..128) |c| {
                    row[c] *= g[c];
                    p += row[c] * kv[base + c];
                }
                const delta = (vv[base + r] - p) * bt;
                var o: f64 = 0;
                for (0..128) |c| {
                    row[c] += kv[base + c] * delta;
                    o += row[c] * qv[base + c];
                }
                max_y = @max(max_y, @abs(o - yg[base + r]));
            }
        }
        for (S, sg[hh * 128 * 128 ..][0 .. 128 * 128]) |want, got| max_s = @max(max_s, @abs(want - got));
    }
    // y leaves in bf16 (|y| < ~4: half an ulp is <= 2^-7); the f32 state tracks f64 closely.
    try testing.expect(max_y < 0.02);
    try testing.expect(max_s < 1e-4);
}

fn kdaRowsCase(rows: c_int) !void {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    mlx.installErrorHandler();
    const s = mlx.gpuStream();
    const heads: c_int = 64;
    const qkv: c_int = heads * 128;
    const off_ga: c_int = 3 * qkv;
    const off_fa = off_ga + 128;
    const off_b = off_fa + 128;
    const w_cols = off_b + heads;
    var prng = std.Random.DefaultPrng.init(11);
    const rand = prng.random();
    const alloc = testing.allocator;
    const mk = struct {
        fn f32s(a: std.mem.Allocator, r: std.Random, shape: []const c_int, scale: f32, dt: mlx.mlx_dtype, st: mlx.mlx_stream) !mlx.mlx_array {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try a.alloc(f32, n);
            defer a.free(buf);
            for (buf) |*x| x.* = scale * r.floatNorm(f32);
            const f = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
            defer _ = mlx.mlx_array_free(f);
            var o = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&o, f, dt, st));
            return o;
        }
        fn words(a: std.mem.Allocator, r: std.Random, rows_: c_int, cols: c_int) !mlx.mlx_array {
            const n: usize = @intCast(rows_ * cols);
            const buf = try a.alloc(u32, n);
            defer a.free(buf);
            for (buf) |*x| x.* = r.int(u32);
            return mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ rows_, cols }, 2, .uint32);
        }
        fn equal(a: mlx.mlx_array, b: mlx.mlx_array, st: mlx.mlx_stream) !bool {
            var e = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(e);
            try mlx.check(mlx.mlx_array_equal(&e, a, b, false, st));
            try mlx.check(mlx.mlx_array_eval(e));
            var same = false;
            try mlx.check(mlx.mlx_array_item_bool(&same, e));
            return same;
        }
    };
    const proj = try mk.f32s(alloc, rand, &.{ 1, rows, w_cols }, 1.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(proj);
    const conv_w = try mk.f32s(alloc, rand, &.{ 3 * qkv, 4 }, 0.5, .bfloat16, s);
    defer _ = mlx.mlx_array_free(conv_w);
    const conv0 = try mk.f32s(alloc, rand, &.{ 1, 3, 3 * qkv }, 1.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(conv0);
    const alog_host = try alloc.alloc(f32, @intCast(heads));
    defer alloc.free(alog_host);
    for (alog_host) |*x| x.* = @log(1.0 + 15.0 * rand.float(f32));
    const a_log = mlx.mlx_array_new_data(alog_host.ptr, &[_]c_int{heads}, 1, .float32);
    defer _ = mlx.mlx_array_free(a_log);
    const dt_bias = try mk.f32s(alloc, rand, &.{qkv}, 0.1, .float32, s);
    defer _ = mlx.mlx_array_free(dt_bias);
    const state0 = try mk.f32s(alloc, rand, &.{ 1, heads, 128, 128 }, 0.1, .float32, s);
    defer _ = mlx.mlx_array_free(state0);
    const norm_w = try mk.f32s(alloc, rand, &.{128}, 1.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(norm_w);

    for ([_]u32{ 4, 8 }) |bits| {
        const cols: c_int = @intCast(128 * bits / 32);
        const fw = try mk.words(alloc, rand, qkv, cols);
        defer _ = mlx.mlx_array_free(fw);
        const gw = try mk.words(alloc, rand, qkv, cols);
        defer _ = mlx.mlx_array_free(gw);
        const fs = try mk.f32s(alloc, rand, &.{ qkv, 2 }, 0.02, .bfloat16, s);
        defer _ = mlx.mlx_array_free(fs);
        const fbias = try mk.f32s(alloc, rand, &.{ qkv, 2 }, 0.02, .bfloat16, s);
        defer _ = mlx.mlx_array_free(fbias);
        const gs_ = try mk.f32s(alloc, rand, &.{ qkv, 2 }, 0.02, .bfloat16, s);
        defer _ = mlx.mlx_array_free(gs_);
        const gbias = try mk.f32s(alloc, rand, &.{ qkv, 2 }, 0.02, .bfloat16, s);
        defer _ = mlx.mlx_array_free(gbias);
        const f_b: Low = .{ .w = fw, .s = fs, .b = fbias, .bits = bits, .gs = 64 };
        const g_b: Low = .{ .w = gw, .s = gs_, .b = gbias, .bits = bits, .gs = 64 };

        // A threadgroup past the GPU's cap declines and leaves no latched error behind.
        const launchable_at = &decode_launchable[0][@intCast(@min(rows, STEP_ROWS))][@intFromBool(bits == 8)];
        launchable_at.* = null; // an earlier case may have probed this width already
        {
            decode_threads = 2048;
            defer decode_threads = 1024;
            const too_wide = try decodeStep(s, proj, off_ga, off_fa, off_b, heads, conv0, conv_w, a_log, dt_bias, state0, norm_w, f_b, g_b, -5.0, 1e-6, true);
            try testing.expect(too_wide == null and launchable_at.* == false and !mlx.errorPending());
        }
        launchable_at.* = null;

        const multi = (try decodeStep(s, proj, off_ga, off_fa, off_b, heads, conv0, conv_w, a_log, dt_bias, state0, norm_w, f_b, g_b, -5.0, 1e-6, true)) orelse {
            if (launchable_at.* == false) return error.SkipZigTest; // a GPU that cannot launch the kernel
            std.debug.print("decodeStep declined {d} rows at {d}-bit gates\n", .{ rows, bits });
            return error.Declined;
        };
        defer {
            _ = mlx.mlx_array_free(multi.y);
            _ = mlx.mlx_array_free(multi.conv_state);
            _ = mlx.mlx_array_free(multi.state);
            _ = mlx.mlx_array_free(multi.state_seq);
        }
        var conv = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&conv, conv0);
        var st = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&st, state0);
        defer _ = mlx.mlx_array_free(conv);
        defer _ = mlx.mlx_array_free(st);
        for (0..@intCast(rows)) |t| {
            const ti: c_int = @intCast(t);
            var p1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(p1);
            try mlx.check(mlx.mlx_slice(&p1, proj, &[_]c_int{ 0, ti, 0 }, 3, &[_]c_int{ 1, ti + 1, w_cols }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            const one = (try decodeStep(s, p1, off_ga, off_fa, off_b, heads, conv, conv_w, a_log, dt_bias, st, norm_w, f_b, g_b, -5.0, 1e-6, false)) orelse return error.Declined;
            defer _ = mlx.mlx_array_free(one.y);
            _ = mlx.mlx_array_free(conv);
            conv = one.conv_state;
            _ = mlx.mlx_array_free(st);
            st = one.state;
            var y_row = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_row);
            try mlx.check(mlx.mlx_slice(&y_row, multi.y, &[_]c_int{ 0, ti, 0 }, 3, &[_]c_int{ 1, ti + 1, qkv }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            var seq_row = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(seq_row);
            try mlx.check(mlx.mlx_slice(&seq_row, multi.state_seq, &[_]c_int{ ti, 0, 0, 0 }, 4, &[_]c_int{ ti + 1, heads, 128, 128 }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
            var st4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(st4);
            try mlx.check(mlx.mlx_reshape(&st4, st, &[_]c_int{ 1, heads, 128, 128 }, 4, s));
            if (!try mk.equal(y_row, one.y, s)) std.debug.print("{d}-bit gates: row {d} output differs\n", .{ bits, t });
            try testing.expect(try mk.equal(y_row, one.y, s));
            if (!try mk.equal(seq_row, st4, s)) std.debug.print("{d}-bit gates: row {d} captured state differs\n", .{ bits, t });
            try testing.expect(try mk.equal(seq_row, st4, s));
        }
        try testing.expect(try mk.equal(multi.conv_state, conv, s));
        try testing.expect(try mk.equal(multi.state, st, s));
    }
}

test "kda decode step over T rows equals T one-row steps, bit for bit, at the gate widths a verify window serves" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try kdaRowsCase(4);
}

test "kda decode step in two launches (9 and 16 rows) equals the one-row steps, bit for bit" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try kdaRowsCase(9);
    try kdaRowsCase(16);
}

test "kda decodeFull matches f64 reference and multi-row equals serial T=1 for bf16 and f32 state, bounded and softplus" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = testing.allocator;
    const heads: c_int = 8;
    const dk: c_int = 128;
    const qkv: c_int = heads * dk;
    const off_z: c_int = 3 * qkv;
    const off_a: c_int = 4 * qkv;
    const off_b: c_int = 5 * qkv;
    const proj_w: c_int = off_b + heads;
    const toks: c_int = 4;
    const qk_eps: f32 = 1e-6;
    const norm_eps: f32 = 1e-6;
    var prng = std.Random.DefaultPrng.init(0x7DA1);
    const rnd = prng.random();
    const bf = struct {
        fn round(x: f32) f32 {
            const u: u32 = @bitCast(x);
            return @bitCast((u +% 0x7fff +% ((u >> 16) & 1)) & 0xffff0000);
        }
        fn fillBf(a: std.mem.Allocator, r: std.Random, n: usize, scale: f32) ![]f32 {
            const buf = try a.alloc(f32, n);
            for (buf) |*v| v.* = round(r.floatNorm(f32) * scale);
            return buf;
        }
        fn fillF32(a: std.mem.Allocator, r: std.Random, n: usize, scale: f32) ![]f32 {
            const buf = try a.alloc(f32, n);
            for (buf) |*v| v.* = r.floatNorm(f32) * scale;
            return buf;
        }
        fn toArr(buf: []const f32, sh: []const c_int, dt: mlx.mlx_dtype, st: mlx.mlx_stream) !mlx.mlx_array {
            const f = mlx.mlx_array_new_data(buf.ptr, sh.ptr, @intCast(sh.len), .float32);
            defer _ = mlx.mlx_array_free(f);
            var out = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&out, f, dt, st));
            return out;
        }
        fn arrEq(a: mlx.mlx_array, b: mlx.mlx_array, st: mlx.mlx_stream) !bool {
            var e = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(e);
            try mlx.check(mlx.mlx_array_equal(&e, a, b, false, st));
            try mlx.check(mlx.mlx_array_eval(e));
            var same = false;
            try mlx.check(mlx.mlx_array_item_bool(&same, e));
            return same;
        }
        fn sig(x: f64) f64 {
            return 1.0 / (1.0 + @exp(-x));
        }
    };

    const hu: usize = @intCast(heads);
    const dku: usize = @intCast(dk);
    const qkvu: usize = @intCast(qkv);
    const np: usize = 3 * qkvu;
    const pwu: usize = @intCast(proj_w);
    const tu: usize = @intCast(toks);

    const proj_v = try bf.fillBf(alloc, rnd, tu * pwu, 0.3);
    defer alloc.free(proj_v);
    const conv0_v = try bf.fillBf(alloc, rnd, 3 * np, 0.3);
    defer alloc.free(conv0_v);
    const convw_v = try bf.fillBf(alloc, rnd, np * 4, 0.2);
    defer alloc.free(convw_v);
    const alog_v = try bf.fillF32(alloc, rnd, hu, 0.4);
    defer alloc.free(alog_v);
    const dtb_v = try bf.fillF32(alloc, rnd, qkvu, 0.2);
    defer alloc.free(dtb_v);
    const normw_v = try bf.fillBf(alloc, rnd, dku, 0.5);
    defer alloc.free(normw_v);
    const st0_raw = try bf.fillF32(alloc, rnd, hu * dku * dku, 0.05);
    defer alloc.free(st0_raw);

    const proj = try bf.toArr(proj_v, &.{ 1, toks, proj_w }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(proj);
    const conv_st = try bf.toArr(conv0_v, &.{ 1, 3, 3 * qkv }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(conv_st);
    const conv_w = try bf.toArr(convw_v, &.{ 3 * qkv, 4, 1 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(conv_w);
    const a_log = mlx.mlx_array_new_data(alog_v.ptr, &[_]c_int{heads}, 1, .float32);
    defer _ = mlx.mlx_array_free(a_log);
    const dt_bias = mlx.mlx_array_new_data(dtb_v.ptr, &[_]c_int{qkv}, 1, .float32);
    defer _ = mlx.mlx_array_free(dt_bias);
    const norm_w = try bf.toArr(normw_v, &.{dk}, .bfloat16, s);
    defer _ = mlx.mlx_array_free(norm_w);

    const S_ref = try alloc.alloc(f64, dku * dku);
    defer alloc.free(S_ref);
    const q_buf = try alloc.alloc(f64, dku);
    defer alloc.free(q_buf);
    const k_buf = try alloc.alloc(f64, dku);
    defer alloc.free(k_buf);
    const v_buf = try alloc.alloc(f64, dku);
    defer alloc.free(v_buf);
    const y_buf = try alloc.alloc(f64, dku);
    defer alloc.free(y_buf);
    const g_buf = try alloc.alloc(f64, dku);
    defer alloc.free(g_buf);

    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |st_dt| {
        const st0_v = try alloc.alloc(f32, st0_raw.len);
        defer alloc.free(st0_v);
        for (st0_v, st0_raw) |*d, x| d.* = if (st_dt == .bfloat16) bf.round(x) else x;
        const state = try bf.toArr(st0_v, &.{ 1, heads, dk, dk }, st_dt, s);
        defer _ = mlx.mlx_array_free(state);

        for ([_]f32{ -5.0, 0.0 }) |lb| {
            // Multi-row T=4 call must equal 4 serial T=1 calls bit-for-bit, and match the f64 host reference.
            const got = (try decodeFull(s, proj, off_z, off_a, off_b, heads, conv_st, conv_w, a_log, dt_bias, state, norm_w, qk_eps, lb, norm_eps)) orelse return error.Declined;
            defer {
                _ = mlx.mlx_array_free(got.y);
                _ = mlx.mlx_array_free(got.conv_state);
                _ = mlx.mlx_array_free(got.state);
            }
            try testing.expectEqualSlices(c_int, &.{ 1, toks, qkv }, mlx.getShape(got.y));
            try testing.expectEqualSlices(c_int, &.{ 1, 3, 3 * qkv }, mlx.getShape(got.conv_state));
            try testing.expectEqualSlices(c_int, &.{ 1, heads, dk, dk }, mlx.getShape(got.state));
            try testing.expectEqual(st_dt, mlx.mlx_array_dtype(got.state));

            // 1. Check multi-row T=4 matches 4 serial T=1 steps bit-for-bit.
            var cs_ser = mlx.mlx_array_new();
            _ = mlx.mlx_array_set(&cs_ser, conv_st);
            defer _ = mlx.mlx_array_free(cs_ser);
            var st_ser = mlx.mlx_array_new();
            _ = mlx.mlx_array_set(&st_ser, state);
            defer _ = mlx.mlx_array_free(st_ser);
            for (0..tu) |t| {
                const tc: c_int = @intCast(t);
                var p1 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(p1);
                try mlx.check(mlx.mlx_slice(&p1, proj, &[_]c_int{ 0, tc, 0 }, 3, &[_]c_int{ 1, tc + 1, proj_w }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                const one = (try decodeFull(s, p1, off_z, off_a, off_b, heads, cs_ser, conv_w, a_log, dt_bias, st_ser, norm_w, qk_eps, lb, norm_eps)) orelse return error.Declined;
                defer _ = mlx.mlx_array_free(one.y);
                _ = mlx.mlx_array_free(cs_ser);
                cs_ser = one.conv_state;
                _ = mlx.mlx_array_free(st_ser);
                st_ser = one.state;
                var y_row = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(y_row);
                try mlx.check(mlx.mlx_slice(&y_row, got.y, &[_]c_int{ 0, tc, 0 }, 3, &[_]c_int{ 1, tc + 1, qkv }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                try testing.expect(try bf.arrEq(y_row, one.y, s));
            }
            try testing.expect(try bf.arrEq(got.conv_state, cs_ser, s));
            try testing.expect(try bf.arrEq(got.state, st_ser, s));

            // 2. Check against exact f64 host reference for y, conv_state, and recurrent state.
            var y32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y32);
            var cs32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cs32);
            var st32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(st32);
            try mlx.check(mlx.mlx_astype(&y32, got.y, .float32, s));
            try mlx.check(mlx.mlx_astype(&cs32, got.conv_state, .float32, s));
            try mlx.check(mlx.mlx_astype(&st32, got.state, .float32, s));
            try mlx.check(mlx.mlx_array_eval(y32));
            try mlx.check(mlx.mlx_array_eval(cs32));
            try mlx.check(mlx.mlx_array_eval(st32));
            const yg = mlx.mlx_array_data_float32(y32).?;
            const csg = mlx.mlx_array_data_float32(cs32).?;
            const stg = mlx.mlx_array_data_float32(st32).?;

            var max_y: f64 = 0;
            var max_s: f64 = 0;
            var max_c: f64 = 0;
            const q_sc: f64 = 1.0 / 128.0;
            const k_sc: f64 = 1.0 / @sqrt(128.0);
            for (0..hu) |hh| {
                for (S_ref, st0_v[hh * dku * dku ..][0 .. dku * dku]) |*d, x| d.* = x;
                const ea = @exp(@as(f64, alog_v[hh]));
                for (0..tu) |t| {
                    // Depthwise 4-tap conv1d + SiLU on q, k, v.
                    for (0..3) |part| {
                        const dst = if (part == 0) q_buf else if (part == 1) k_buf else v_buf;
                        for (0..dku) |c| {
                            const gc = part * qkvu + hh * dku + c;
                            var acc: f64 = 0;
                            for (0..4) |tap| {
                                const pos = t + tap;
                                const xv: f64 = if (pos < 3) conv0_v[pos * np + gc] else proj_v[(pos - 3) * pwu + gc];
                                acc += xv * convw_v[gc * 4 + tap];
                            }
                            dst[c] = acc * bf.sig(acc);
                        }
                    }
                    // Q/K RMSNorm + scales.
                    var q_sq: f64 = 0;
                    var k_sq: f64 = 0;
                    for (0..dku) |c| {
                        q_sq += q_buf[c] * q_buf[c];
                        k_sq += k_buf[c] * k_buf[c];
                    }
                    const q_inv = 1.0 / @sqrt(q_sq / 128.0 + qk_eps);
                    const k_inv = 1.0 / @sqrt(k_sq / 128.0 + qk_eps);
                    for (0..dku) |c| {
                        q_buf[c] = q_buf[c] * q_inv * q_sc;
                        k_buf[c] = k_buf[c] * k_inv * k_sc;
                    }
                    // Per-channel decay gate and per-head beta.
                    for (0..dku) |c| {
                        const s1 = @as(f64, proj_v[t * pwu + @as(usize, @intCast(off_a)) + hh * dku + c]) + dtb_v[hh * dku + c];
                        if (lb != 0.0) {
                            g_buf[c] = @exp(@as(f64, lb) * bf.sig(ea * s1));
                        } else {
                            const sp = if (s1 > 20.0) s1 else @log(1.0 + @exp(s1));
                            g_buf[c] = @exp(-ea * sp);
                        }
                    }
                    const beta = bf.sig(proj_v[t * pwu + @as(usize, @intCast(off_b)) + hh]);
                    // Vector-gated delta rule.
                    for (0..dku) |r| {
                        const row = S_ref[r * dku ..][0..dku];
                        var kv_mem: f64 = 0;
                        for (0..dku) |c| {
                            row[c] *= g_buf[c];
                            kv_mem += row[c] * k_buf[c];
                        }
                        const delta = (v_buf[r] - kv_mem) * beta;
                        var out_r: f64 = 0;
                        for (0..dku) |c| {
                            row[c] += k_buf[c] * delta;
                            out_r += row[c] * q_buf[c];
                        }
                        y_buf[r] = out_r;
                    }
                    // RMSNormGated: rms_norm(y, norm_w) * sigmoid(z).
                    var y_sq: f64 = 0;
                    for (0..dku) |c| y_sq += y_buf[c] * y_buf[c];
                    const y_inv = 1.0 / @sqrt(y_sq / 128.0 + norm_eps);
                    for (0..dku) |c| {
                        const zv: f64 = proj_v[t * pwu + @as(usize, @intCast(off_z)) + hh * dku + c];
                        const want = y_buf[c] * y_inv * normw_v[c] * bf.sig(zv);
                        const got_v: f64 = yg[t * qkvu + hh * dku + c];
                        max_y = @max(max_y, @abs(want - got_v));
                    }
                }
                for (S_ref, stg[hh * dku * dku ..][0 .. dku * dku]) |want, got_v| max_s = @max(max_s, @abs(want - got_v));
            }
            for (0..3) |r| {
                const pos = tu + r;
                for (0..np) |gc| {
                    const want: f64 = if (pos < 3) conv0_v[pos * np + gc] else proj_v[(pos - 3) * pwu + gc];
                    max_c = @max(max_c, @abs(want - csg[r * np + gc]));
                }
            }
            const y_tol: f64 = if (st_dt == .bfloat16) 0.03 else 0.02;
            const s_tol: f64 = if (st_dt == .bfloat16) 0.02 else 2e-3;
            try testing.expect(max_c == 0.0);
            try testing.expect(max_y < y_tol);
            try testing.expect(max_s < s_tol);
        }
    }
}
