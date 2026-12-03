// Exact 2-pass bf16 radix histogram top-K per row (K <= 64, e.g. UBTree candidate_k=64).
// Avoids mlx_argpartition_axis over full [M, V] logits (~1.0 ms -> ~0.05 ms for [15, 157184]).
  constexpr int NT = 512;
  const uint row = threadgroup_position_in_grid.y;
  const uint tid = thread_position_in_threadgroup.x;
  const device bfloat* x = logits + size_t(row) * size_t(V);

  threadgroup atomic_uint hist1[256];
  threadgroup atomic_uint hist2[256];
  threadgroup uint tg_tb;
  threadgroup uint tg_above;
  threadgroup uint tg_tb2;
  threadgroup uint tg_above2;
  threadgroup atomic_uint tg_gt_cnt;
  threadgroup uint sg_eq_cnt[16];
  threadgroup uint tg_eq_done;
  threadgroup uint out_ord[K];
  threadgroup int out_id[K];

  if (tid < 256u) {
    atomic_store_explicit(&hist1[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&hist2[tid], 0u, memory_order_relaxed);
  }
  if (tid == 0u) {
    atomic_store_explicit(&tg_gt_cnt, 0u, memory_order_relaxed);
    tg_eq_done = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 1: coarse 8-bit histogram over ordered bf16 key (NaN -> 0, -inf -> 0x007F, -0.0 == +0.0 -> 0x8000, +inf -> 0xFF80).
  for (int i = int(tid); i < V; i += NT) {
    const ushort raw = as_type<ushort>(x[i]);
    const ushort u = (raw == 0x8000u) ? 0x0000u : raw;
    const uint ord = ((u & 0x7FFFu) > 0x7F80u) ? 0u : ((u & 0x8000u) ? uint(ushort(~u)) : (uint(u) | 0x8000u));
    atomic_fetch_add_explicit(&hist1[ord >> 8], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint cnt = 0u;
    uint tb = 0u;
    for (int b = 255; b >= 0; --b) {
      const uint h = atomic_load_explicit(&hist1[b], memory_order_relaxed);
      if (cnt + h >= uint(K)) {
        tb = uint(b);
        break;
      }
      cnt += h;
    }
    tg_tb = tb;
    tg_above = cnt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 2: collect strictly-above elements (< K) and build fine 8-bit histogram inside bucket `tb`.
  const uint tb = tg_tb;
  for (int i = int(tid); i < V; i += NT) {
    const ushort raw = as_type<ushort>(x[i]);
    const ushort u = (raw == 0x8000u) ? 0x0000u : raw;
    const uint ord = ((u & 0x7FFFu) > 0x7F80u) ? 0u : ((u & 0x8000u) ? uint(ushort(~u)) : (uint(u) | 0x8000u));
    const uint hi = ord >> 8;
    if (hi > tb) {
      const uint pos = atomic_fetch_add_explicit(&tg_gt_cnt, 1u, memory_order_relaxed);
      if (pos < uint(K)) {
        out_ord[pos] = ord;
        out_id[pos] = i;
      }
    } else if (hi == tb) {
      atomic_fetch_add_explicit(&hist2[ord & 0xFFu], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint cnt = tg_above;
    uint tb2 = 0u;
    for (int b = 255; b >= 0; --b) {
      const uint h = atomic_load_explicit(&hist2[b], memory_order_relaxed);
      if (cnt + h >= uint(K)) {
        tb2 = uint(b);
        break;
      }
      cnt += h;
    }
    tg_tb2 = tb2;
    tg_above2 = cnt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 3: collect remaining elements inside bucket `tb` (lo > tb2 and the lowest `need_eq` indices at lo == tb2).
  const uint tb2 = tg_tb2;
  const uint above2 = tg_above2;
  const uint need_eq = uint(K) - above2;
  const uint thresh_ord = (tb << 8) | tb2;
  const uint sgi = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  for (int base = 0; base < V; base += NT) {
    const int i = base + int(tid);
    bool is_eq = false;
    if (i < V) {
      const ushort raw = as_type<ushort>(x[i]);
      const ushort u = (raw == 0x8000u) ? 0x0000u : raw;
      const uint ord = ((u & 0x7FFFu) > 0x7F80u) ? 0u : ((u & 0x8000u) ? uint(ushort(~u)) : (uint(u) | 0x8000u));
      if ((ord >> 8) == tb) {
        const uint lo = ord & 0xFFu;
        if (lo > tb2) {
          const uint pos = atomic_fetch_add_explicit(&tg_gt_cnt, 1u, memory_order_relaxed);
          if (pos < uint(K)) {
            out_ord[pos] = ord;
            out_id[pos] = i;
          }
        } else if (lo == tb2) {
          is_eq = true;
        }
      }
    }
    const uint done = tg_eq_done;
    if (done < need_eq) {
      const uint my_in_sg = simd_prefix_exclusive_sum(uint(is_eq));
      const uint tot_sg = simd_sum(uint(is_eq));
      if (lane == 0u) sg_eq_cnt[sgi] = tot_sg;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      uint prior = done;
      for (uint s = 0u; s < sgi; ++s) prior += sg_eq_cnt[s];
      if (is_eq) {
        const uint slot = prior + my_in_sg;
        if (slot < need_eq) {
          out_ord[above2 + slot] = thresh_ord;
          out_id[above2 + slot] = i;
        }
      }
      if (tid == 0u) {
        uint chunk_tot = 0u;
        for (uint s = 0u; s < 16u; ++s) chunk_tot += sg_eq_cnt[s];
        tg_eq_done = done + chunk_tot;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Parallel rank-count sort of K <= 64 unique indices (descending value, ascending token id on ties).
  if (tid < uint(K)) {
    const uint my_ord = out_ord[tid];
    const int my_id = out_id[tid];
    uint rank = 0u;
    for (int j = 0; j < K; ++j) {
      const uint jo = out_ord[j];
      if (jo > my_ord || (jo == my_ord && out_id[j] < my_id)) rank++;
    }
    idx[row * K + rank] = my_id;
    val[row * K + rank] = float(x[my_id]);
  }
