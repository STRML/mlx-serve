uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint dv = thread_position_in_grid.y;
uint hv = thread_position_in_grid.z;
constexpr int KEPT_N = TL > 1 ? (TL - 1) : 1;
constexpr int PGS = DK + 4;
threadgroup StT kept[SG][KEPT_N][DK];
float st[4];
uint base = (hv * uint(DV) + dv) * uint(DK) + lane * 4;
for (int i = 0; i < 4; ++i) st[i] = float(state_in[base + uint(i)]);
// Row t + 1's inputs load while row t reduces.
float4 kn = *(const device float4*)(pk + int(hv) * DK + int(lane) * 4);
float4 qn = *(const device float4*)(pq + int(hv) * DK + int(lane) * 4);
float4 gn = *(const device float4*)(pg + int(hv) * PGS + int(lane) * 4);
float bn = pg[int(hv) * PGS + DK];
float vn = pv[int(hv) * DV + int(dv)];
for (int t = 0; t < TL; ++t) {
  const float4 kk = kn, qq = qn, gg = gn;
  const float beta = bn, vt = vn;
  if (t + 1 < TL) {
    const int n_h = (t + 1) * H + int(hv);
    kn = *(const device float4*)(pk + n_h * DK + int(lane) * 4);
    qn = *(const device float4*)(pq + n_h * DK + int(lane) * 4);
    gn = *(const device float4*)(pg + n_h * PGS + int(lane) * 4);
    bn = pg[n_h * PGS + DK];
    vn = pv[n_h * DV + int(dv)];
  }
  const int p = parents[t];
  if (t > 0 && p != t - 1) {
    for (int i = 0; i < 4; ++i) st[i] = float(kept[sg][p][i * 32 + int(lane)]);
  }
  float kv_mem = 0.0f;
  for (int i = 0; i < 4; ++i) {
    st[i] = st[i] * gg[i];
    kv_mem += st[i] * kk[i];
  }
  kv_mem = simd_sum(kv_mem);
  float delta = (vt - kv_mem) * beta;
  float out = 0.0f;
  for (int i = 0; i < 4; ++i) {
    st[i] = st[i] + kk[i] * delta;
    out += st[i] * qq[i];
  }
  out = simd_sum(out);
  if (lane == 0) y[(t * H + int(hv)) * DV + int(dv)] = static_cast<T>(out);
  for (int i = 0; i < 4; ++i) st[i] = float(static_cast<StT>(st[i]));
  if (t < TL - 1 && parents[5 * TL + t] != 0) {
    for (int i = 0; i < 4; ++i) kept[sg][t][i * 32 + int(lane)] = static_cast<StT>(st[i]);
  }
}
