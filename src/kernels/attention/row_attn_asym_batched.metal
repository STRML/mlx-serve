// Shared-prefix batched-W tree/unmasked attention partial kernel (bf16).
// One threadgroup per (query head, prefix chunk) loads each prefix K/V tile ONCE
// into threadgroup memory and evaluates all W <= 16 query rows across SG=4 simdgroups,
// avoiding Wx redundant prefix KV cache DRAM reads at 4K-32K context.
// Output layout matches `row_attn_merge.metal` directly.
  const uint tid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sgi = simdgroup_index_in_threadgroup;
  const int c = int(threadgroup_position_in_grid.y);
  const int qh = int(threadgroup_position_in_grid.z);
  const int h = qh / G;
  const int P = dims[0], W = dims[1], NCH = dims[2], MAXD = dims[3], CHUNK = dims[4];
  constexpr int DKPL = DK / 32;
  constexpr int DVPL = DV / 32;
  const size_t kh = size_t(h) * size_t(K_strides[1]), kp = size_t(K_strides[2]);
  const size_t vh = size_t(h) * size_t(V_strides[1]), vp = size_t(V_strides[2]);
  const float sc0 = scale[0];

  threadgroup bfloat kt[TK][DK];
  threadgroup bfloat vt[TK][DV];

  float q[QW][DKPL];
  float o[QW][DVPL];
  float m[QW];
  float l[QW];
  for (int qi = 0; qi < QW; qi++) {
    const int w = int(sgi) + qi * SG;
    m[qi] = -INFINITY;
    l[qi] = 0.0f;
    for (int i = 0; i < DVPL; i++) o[qi][i] = 0.0f;
    if (w < W) {
      for (int i = 0; i < DKPL; i++) q[qi][i] = float(Q[((qh * W) + w) * DK + int(lane) * DKPL + i]);
    } else {
      for (int i = 0; i < DKPL; i++) q[qi][i] = 0.0f;
    }
  }

  // Shared prefix [t0, t1) within [0, P): cooperative tile load into SRAM, dotted against all W queries.
  const int t0 = c * CHUNK;
  const int t1 = min(P, t0 + CHUNK);
  for (int base = t0; base < t1; base += TK) {
    const int tn = min(TK, t1 - base);
    for (int idx = int(tid); idx < tn * DK; idx += 32 * SG) {
      const int j = idx / DK;
      const int d = idx % DK;
      kt[j][d] = K[kh + size_t(base + j) * kp + d];
    }
    for (int idx = int(tid); idx < tn * DV; idx += 32 * SG) {
      const int j = idx / DV;
      const int d = idx % DV;
      vt[j][d] = V[vh + size_t(base + j) * vp + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = 0; j < tn; j++) {
      float kv[DKPL];
      float vv[DVPL];
      for (int i = 0; i < DKPL; i++) kv[i] = float(kt[j][int(lane) * DKPL + i]);
      for (int i = 0; i < DVPL; i++) vv[i] = float(vt[j][int(lane) * DVPL + i]);
      for (int qi = 0; qi < QW; qi++) {
        const int w = int(sgi) + qi * SG;
        if (w >= W) continue;
        float dot = 0.0f;
        for (int i = 0; i < DKPL; i++) dot = fma(q[qi][i], kv[i], dot);
        const float sc = simd_sum(dot) * sc0;
        const float mn = metal::max(m[qi], sc);
        const float a = metal::exp(m[qi] - mn);
        const float b = metal::exp(sc - mn);
        l[qi] = fma(l[qi], a, b);
        for (int i = 0; i < DVPL; i++) o[qi][i] = fma(o[qi][i], a, b * vv[i]);
        m[qi] = mn;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Window suffix [P, P + W) handled on the final chunk.
  if (c == NCH - 1) {
    if (UNMASKED != 0) {
      for (int sw = 0; sw < W; sw++) {
        const device bfloat* kr = K + kh + size_t(P + sw) * kp + int(lane) * DKPL;
        const device bfloat* vr = V + vh + size_t(P + sw) * vp + int(lane) * DVPL;
        float kv[DKPL];
        float vv[DVPL];
        for (int i = 0; i < DKPL; i++) kv[i] = float(kr[i]);
        for (int i = 0; i < DVPL; i++) vv[i] = float(vr[i]);
        for (int qi = 0; qi < QW; qi++) {
          const int w = int(sgi) + qi * SG;
          if (w >= W) continue;
          float dot = 0.0f;
          for (int i = 0; i < DKPL; i++) dot = fma(q[qi][i], kv[i], dot);
          const float sc = simd_sum(dot) * sc0;
          const float mn = metal::max(m[qi], sc);
          const float a = metal::exp(m[qi] - mn);
          const float b = metal::exp(sc - mn);
          l[qi] = fma(l[qi], a, b);
          for (int i = 0; i < DVPL; i++) o[qi][i] = fma(o[qi][i], a, b * vv[i]);
          m[qi] = mn;
        }
      }
    } else {
      for (int qi = 0; qi < QW; qi++) {
        const int w = int(sgi) + qi * SG;
        if (w >= W) continue;
        const int dep = depth[w];
        for (int step = 0; step <= dep; step++) {
          const int row = P + path[w * MAXD + step];
          const device bfloat* kr = K + kh + size_t(row) * kp + int(lane) * DKPL;
          const device bfloat* vr = V + vh + size_t(row) * vp + int(lane) * DVPL;
          float dot = 0.0f;
          for (int i = 0; i < DKPL; i++) dot = fma(q[qi][i], float(kr[i]), dot);
          const float sc = simd_sum(dot) * sc0;
          const float mn = metal::max(m[qi], sc);
          const float a = metal::exp(m[qi] - mn);
          const float b = metal::exp(sc - mn);
          l[qi] = fma(l[qi], a, b);
          for (int i = 0; i < DVPL; i++) o[qi][i] = fma(o[qi][i], a, b * float(vr[i]));
          m[qi] = mn;
        }
      }
    }
  }

  for (int qi = 0; qi < QW; qi++) {
    const int w = int(sgi) + qi * SG;
    if (w >= W) continue;
    const int slot = (qh * W + w) * NCH + c;
    if (lane == 0) {
      PM[slot] = m[qi];
      PL[slot] = l[qi];
    }
    for (int i = 0; i < DVPL; i++) PO[size_t(slot) * DV + int(lane) * DVPL + i] = o[qi][i];
  }
