// Single-dispatch KDA decode for full-rank gates (Ling 3.0 / bailing_hybrid):
// conv1d + SiLU + q/k RMSNorm + per-channel gate + delta rule + RMSNormGated
// reading q|k|v, z (output gate), a (decay), b (beta) directly from row-joined `proj`.
// Template args: T (bf16/f16), StT (bf16/f32), TOK (1..8), DK (128), QKV (H*128),
// PROJ_W, OFF_Z, OFF_A, OFF_B, BOUNDED (0 or 1).
  constexpr int CK = 4;
  constexpr int NROW = CK - 1 + TOK;
  constexpr int NP = 3 * QKV;
  const uint tid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const int h = int(threadgroup_position_in_grid.x);
  const float q_scale = consts[0];
  const float qk_eps = consts[1];
  const float norm_eps = consts[2];
  const float lower = consts[3];
  const float inv_n = consts[4];
  const float k_scale = consts[5];

  threadgroup T qs[TOK][DK];
  threadgroup T ks[TOK][DK];
  threadgroup T vs[TOK][DK];
  threadgroup T ys[TOK][DK];
  threadgroup float gs[TOK][DK];
  threadgroup T betas[TOK];

  // 1. Depthwise 4-tap conv1d + SiLU over q, k, v; update conv_state_out.
  if (tid < uint(3 * DK)) {
    const int part = int(tid) / DK;
    const int i = int(tid) % DK;
    const int gc = part * QKV + h * DK + i;
    T win[NROW];
    for (int r = 0; r < CK - 1; r++) {
      win[r] = conv_state[r * NP + gc];
    }
    for (int t = 0; t < TOK; t++) {
      win[CK - 1 + t] = proj[t * PROJ_W + gc];
    }
    const device T* w = conv_w + gc * CK;
    for (int t = 0; t < TOK; t++) {
      float acc = 0.0f;
      for (int j = 0; j < CK; ++j) {
        acc += float(win[t + j]) * float(w[j]);
      }
      T co = T(acc);
      T sv = co * sigtab[as_type<ushort>(co)];
      if (part == 0) {
        qs[t][i] = sv;
      } else if (part == 1) {
        ks[t][i] = sv;
      } else {
        vs[t][i] = sv;
      }
    }
    for (int r = 0; r < CK - 1; r++) {
      conv_state_out[r * NP + gc] = win[TOK + r];
    }
  }

  // 2. Per-channel decay gate g and per-head beta directly from joined `proj`.
  if (tid < uint(TOK * DK)) {
    const int t = int(tid) / DK;
    const int i = int(tid) % DK;
    const float ea = metal::precise::exp(a_log[h]);
    const float af = float(proj[t * PROJ_W + OFF_A + h * DK + i]);
    const float s1 = af + dt_bias[h * DK + i];
    if (BOUNDED != 0) {
      const float x = ea * s1;
      const float ax = metal::abs(x);
      const float ex = metal::precise::exp(-ax);
      const float sig = (x >= 0.0f) ? (1.0f / (1.0f + ex)) : (ex / (1.0f + ex));
      gs[t][i] = metal::precise::exp(lower * sig);
    } else {
      const float sp = (s1 > 20.0f) ? s1 : metal::precise::log(1.0f + metal::precise::exp(s1));
      gs[t][i] = metal::precise::exp(-ea * sp);
    }
  }
  if (tid < uint(TOK)) {
    T bv = proj[tid * PROJ_W + OFF_B + h];
    betas[tid] = sigtab[as_type<ushort>(bv)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 3. Q and K RMSNorm + scales.
  if (sg < uint(2 * TOK)) {
    const int t = int(sg) / 2;
    const bool is_q = (sg % 2) == 0;
    threadgroup T* row = is_q ? qs[t] : ks[t];
    float x[4];
    float tot = 0.0f;
    for (int e = 0; e < 4; e++) {
      x[e] = float(row[4 * lane + e]);
      tot += x[e] * x[e];
    }
    tot = simd_sum(tot);
    const float inv_rms = metal::precise::rsqrt(tot * inv_n + qk_eps);
    const T sc = T(is_q ? q_scale : k_scale);
    for (int e = 0; e < 4; e++) {
      row[4 * lane + e] = T(x[e] * inv_rms) * sc;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 4. Vector-gated delta rule (32 simdgroups, 4 dv-rows each).
  for (int j = 0; j < DK / 32; j++) {
    const int dv_idx = int(sg) + 32 * j;
    constexpr int n_per_t = DK / 32;
    const int dk_idx = int(lane);
    float state[n_per_t];
    for (int i = 0; i < n_per_t; ++i) {
      const int s_idx = n_per_t * dk_idx + i;
      state[i] = float(state_in[(size_t(h) * DK + dv_idx) * DK + s_idx]);
    }
    for (int t = 0; t < TOK; ++t) {
      float kv_mem = 0.0f;
      for (int i = 0; i < n_per_t; ++i) {
        const int s_idx = n_per_t * dk_idx + i;
        state[i] = state[i] * gs[t][s_idx];
        kv_mem += state[i] * float(ks[t][s_idx]);
      }
      kv_mem = simd_sum(kv_mem);
      const float delta = (float(vs[t][dv_idx]) - kv_mem) * float(betas[t]);
      float out = 0.0f;
      for (int i = 0; i < n_per_t; ++i) {
        const int s_idx = n_per_t * dk_idx + i;
        state[i] = state[i] + float(ks[t][s_idx]) * delta;
        out += state[i] * float(qs[t][s_idx]);
      }
      out = simd_sum(out);
      if (lane == 0) {
        ys[t][dv_idx] = T(out);
      }
      for (int i = 0; i < n_per_t; ++i) {
        state[i] = float(StT(state[i]));
      }
    }
    for (int i = 0; i < n_per_t; ++i) {
      const int s_idx = n_per_t * dk_idx + i;
      state_out[(size_t(h) * DK + dv_idx) * DK + s_idx] = StT(state[i]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 5. RMSNormGated: rms_norm(y, norm_w) * sigmoid(z).
  if (sg < uint(TOK)) {
    const int t = int(sg);
    float x[4];
    float tot = 0.0f;
    for (int e = 0; e < 4; e++) {
      x[e] = float(ys[t][4 * lane + e]);
      tot += x[e] * x[e];
    }
    tot = simd_sum(tot);
    const float inv_rms = metal::precise::rsqrt(tot * inv_n + norm_eps);
    for (int e = 0; e < 4; e++) {
      const int c = 4 * lane + e;
      const T yn = T(x[e] * inv_rms * float(norm_w[c]));
      const T zv = proj[t * PROJ_W + OFF_Z + h * DK + c];
      y[t * QKV + h * DK + c] = yn * sigtab[as_type<ushort>(zv)];
    }
  }
