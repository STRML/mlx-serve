uint lane = thread_index_in_simdgroup;
uint head = threadgroup_position_in_grid.y;
uint t = threadgroup_position_in_grid.z;
const int comp = int(head) < H ? 0 : (int(head) < 2 * H ? 1 : 2);
uint h = comp == 0 ? head : (comp == 1 ? head - uint(H) : head - uint(2 * H));
uint cb = comp == 0 ? h * uint(DK) : (comp == 1 ? uint(H * DK) + h * uint(DK) : uint(2 * H * DK) + h * uint(DV));
T act[4];
float sumsq = 0.0f;
for (int i = 0; i < 4; ++i) {
  uint ch = cb + lane * 4 + uint(i);
  float acc = 0.0f;
  for (int tap = 0; tap < 4; ++tap) {
    const int w = parents[TL + int(t) * 4 + tap];
    const T xv = w < 3 ? conv_state[w * C + int(ch)] : qkv[(w - 3) * QS + int(ch)];
    acc += float(xv) * float(conv_w[int(ch) * 4 + tap]);
  }
  const T conv = T(acc);
  T sy = T(1) / (T(1) + metal::exp(metal::abs(conv)));
  T sig = conv < T(0) ? sy : T(1) - sy;
  act[i] = conv * sig;
  float v = float(act[i]);
  sumsq += v * v;
  conv_in[(3 + int(t)) * C + int(ch)] = qkv[int(t) * QS + int(ch)];
  for (int r = int(t); r < 3; r += TL) conv_in[r * C + int(ch)] = conv_state[r * C + int(ch)];
}
if (comp < 2) {
  sumsq = simd_sum(sumsq);
  float inv = metal::precise::rsqrt(sumsq / float(DK) + consts[2]);
  const T scale = comp == 0 ? T(consts[0]) : T(consts[1]);
  device float* dst = (comp == 0 ? pq : pk) + (int(t) * H + int(h)) * DK;
  for (int i = 0; i < 4; ++i) dst[lane * 4 + uint(i)] = float(scale * T(float(act[i]) * inv));
} else {
  for (int i = 0; i < 4; ++i) pv[(int(t) * H + int(h)) * DV + int(lane) * 4 + i] = float(act[i]);
  const float ea = metal::precise::exp(a_log[h]);
  const float lower = consts[3];
  device float* pg_row = pg + (int(t) * H + int(h)) * (DK + 4);
  for (int i = 0; i < 4; ++i) {
    const int c = int(h) * DK + int(lane) * 4 + i;
    const float apd = float(a_in[int(t) * AS + AOFF + c]) + dt_bias[c];
    if (BOUNDED) {
      const float s2 = ea * apd;
      const float sy = 1.0f / (1.0f + metal::exp(metal::abs(s2)));
      const float gsig = s2 < 0.0f ? sy : 1.0f - sy;
      pg_row[int(lane) * 4 + i] = metal::precise::exp(lower * gsig);
    } else {
      const GT apd_q = GT(apd);
      const float af = float(apd_q);
      const float sp = (af > 20.0f) ? af : msv_log1p(metal::precise::exp(af));
      pg_row[int(lane) * 4 + i] = float(GT(metal::precise::exp(-(ea * sp))));
    }
  }
  if (lane == 0) {
    const T bv = b_in[int(t) * BS + BOFF + int(h)];
    T by = T(1) / (T(1) + metal::exp(metal::abs(bv)));
    T bsig = bv < T(0) ? by : T(1) - by;
    pg_row[DK] = float(bsig);
  }
}
