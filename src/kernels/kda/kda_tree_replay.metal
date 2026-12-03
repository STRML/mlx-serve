uint lane = thread_index_in_simdgroup;
uint dv = thread_position_in_grid.y;
uint hv = thread_position_in_grid.z;
constexpr int PGS = DK + 4;
const uint tid = (hv * uint(DV) + dv) * 32 + lane;
if (tid < uint(3 * C)) conv_out[tid] = conv_in[conv_rows[tid / uint(C)] * C + int(tid % uint(C))];
float st[4];
uint base = (hv * uint(DV) + dv) * uint(DK) + lane * 4;
for (int i = 0; i < 4; ++i) st[i] = float(state_in[base + uint(i)]);
for (int p = 0; p < int(n_path[0]); ++p) {
  const int t = path[p];
  const int th = t * H + int(hv);
  const float4 kk = *(const device float4*)(pk + th * DK + int(lane) * 4);
  const float4 gg = *(const device float4*)(pg + th * PGS + int(lane) * 4);
  const float beta = pg[th * PGS + DK];
  float kv_mem = 0.0f;
  for (int i = 0; i < 4; ++i) {
    st[i] = st[i] * gg[i];
    kv_mem += st[i] * kk[i];
  }
  kv_mem = simd_sum(kv_mem);
  float delta = (pv[th * DV + int(dv)] - kv_mem) * beta;
  for (int i = 0; i < 4; ++i) st[i] = st[i] + kk[i] * delta;
  for (int i = 0; i < 4; ++i) st[i] = float(static_cast<StT>(st[i]));
}
for (int i = 0; i < 4; ++i) state_out[base + uint(i)] = static_cast<StT>(st[i]);
