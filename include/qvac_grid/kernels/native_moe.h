#pragma once
#include <ATen/core/Tensor.h>

namespace qvac_grid::native_moe {
using at::Tensor;
// Returns false for shapes handled by the regular Marlin launcher.
bool ordered_nvfp4(const Tensor& x, const Tensor& weight, const Tensor& scales,
                  const Tensor& global, const Tensor& locks, const Tensor& out,
                  const Tensor& scratch);
void norm(const Tensor& input, const Tensor& weight, const Tensor& output, double eps,
          const Tensor& residual = {}, const Tensor& bias = {});
void reduce_experts(const Tensor& down, const Tensor& routes, const Tensor& weights, const Tensor& output,
                    float scale, bool packed, const Tensor& shared = {});
void quantize(const Tensor& input, const Tensor& output, const Tensor& scales, int group, bool round);

void mhc_post(const Tensor& branch, const Tensor& residual, const Tensor& post, const Tensor& combine,
              const Tensor& out);
void hc_project(const Tensor& x, const Tensor& hi, const Tensor& mid, const Tensor& lo,
                const Tensor& dot, const Tensor& sq);
void mhc_post_project(const Tensor& x, const Tensor& r, const Tensor& post, const Tensor& combine,
                      const Tensor& fn, const Tensor& out, const Tensor& partial, const Tensor& square);
void mhc_dot(const Tensor& current, const Tensor& fn, const Tensor& partial, const Tensor& square,
             std::int64_t reference_rows = 0);
void mhc_stats(const Tensor& dot, const Tensor& square, const Tensor& scale, const Tensor& base,
               const Tensor& pre, const Tensor& post, const Tensor& combine, int hidden,
               float rms_eps, float eps, int steps, bool split_sinkhorn = false,
               std::int64_t reference_rows = 0);
void mhc_mix(const Tensor& dot, const Tensor& square, const Tensor& residual, const Tensor& scale,
             const Tensor& base, const Tensor& weight, const Tensor& input, const Tensor& post,
             const Tensor& combine, float rms_eps, float eps, float post_factor, int steps);

void align_small(const Tensor& ids, const Tensor& sorted, const Tensor& experts, const Tensor& count,
                 int block);
void permute(const Tensor& x, const Tensor& out, const Tensor& map, int k);
void activate(const Tensor& x, const Tensor& out, float limit, const Tensor& live_rows = {});

void token_counts(const Tensor& out, const int64_t* values, int n);
void copy_rows(const Tensor& dst, const Tensor& src, const Tensor& offset, const Tensor& count, bool from);
void cache_latent(const Tensor& buffer, const Tensor& key, const Tensor& loc, int width);
void cache_prefix(const Tensor& k, const Tensor& v, const Tensor& kc, const Tensor& vc, const Tensor& loc,
                  const Tensor& commit, int h, float sk, float sv, bool tk, bool tv);

void draft_prepare(const Tensor& bonus, const Tensor& prefix, const Tensor& req, const Tensor& table,
                   const Tensor& ids, const Tensor& pos, const Tensor& loc, int64_t mask);
void draft_accept(const Tensor& x, const Tensor& y, const Tensor& accepted, const Tensor& committed,
                  const Tensor& bonus, const Tensor& out, const Tensor& prefix, const Tensor& next);
void draft_conv(const Tensor& x, const Tensor& delta, const Tensor& base, const Tensor& out, int block,
                int group, int taps);
void draft_walk(const Tensor& scores, const Tensor& ids, const Tensor& uniforms, const Tensor& temp,
                const Tensor& greedy, const Tensor& chosen, const Tensor& prob);

void pool_layout(const Tensor& pages, const Tensor& offsets, const Tensor& sizes, const Tensor& starts,
                 const Tensor& lengths, const Tensor& pooled, const Tensor& concat, const Tensor& ks,
                 const Tensor& ke, int pool);
void pool_plan(const Tensor& start, const Tensor& req, const Tensor& pages, const Tensor& requests,
               const Tensor& ws, const Tensor& first, const Tensor& loc, const Tensor& lengths,
               const Tensor& pooled, int width, int pool);
void pool_gather(const Tensor& buf, const Tensor& pages, const Tensor& key, const Tensor& scale, int pool);
void pool_scatter(const Tensor& tk, const Tensor& ts, const Tensor& k, const Tensor& s, const Tensor& req,
                  const Tensor& dst, const Tensor& src, const Tensor& lengths, int pool);
void pool_extend(const Tensor& tk, const Tensor& ts, const Tensor& k, const Tensor& s, const Tensor& req,
                 const Tensor& old, const Tensor& src, const Tensor& base, const Tensor& ape,
                 const Tensor& buf, const Tensor& loc, bool round);
void pool_decode(const Tensor& tk, const Tensor& ts, const Tensor& k, const Tensor& s,
                 const Tensor& req, const Tensor& positions, const Tensor& seq, const Tensor& cache,
                 const Tensor& pages, const Tensor& ape, const Tensor& buf, bool round);
void pool_commit(const Tensor& tk, const Tensor& ts, const Tensor& k, const Tensor& s, const Tensor& req,
                 const Tensor& start, const Tensor& base, const Tensor& loc, const Tensor& cache,
                 const Tensor& effective, const Tensor& ape, const Tensor& buf, int width, bool round);

void kda_fold(const Tensor& state, const Tensor& v, const Tensor& k, const Tensor& gate, const Tensor& beta,
              const Tensor& slots, const Tensor& lengths, const Tensor& tracks, const Tensor& steps);
void conv_scatter(const Tensor& src, const Tensor& dst, const Tensor& ids, const Tensor& steps,
                  const Tensor& tracks, const Tensor& checkpoints, int n, int m);

void dspark_window(const Tensor& lens, const Tensor& requests, const Tensor& valid, const Tensor& table,
                   const Tensor& map, const Tensor& loc, const Tensor& output, const Tensor& lengths,
                   int block, int window);
void query_rope_tail(const Tensor& tail, const Tensor& freqs, const Tensor& positions);
void table_rope(const Tensor& qkv, const Tensor& q, const Tensor& k, const Tensor& table, const Tensor& pos,
                const Tensor& axes, int nq, int nk, int dim, float eps, bool match);
void stacked_rope(const Tensor& kv, const Tensor& norm, const Tensor& eps, const Tensor& table,
                  const Tensor& pos, const Tensor& k, const Tensor& v, int rot);

void kda(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& a, const Tensor& b,
         const Tensor& al, const Tensor& dt, const Tensor& state, const Tensor& slots, const Tensor& offsets,
         const Tensor& out, bool bounded, float lower, const Tensor& scratch, const Tensor& snapshots,
         const Tensor& rv, const Tensor& rk, const Tensor& gate, const Tensor& beta, const Tensor& track,
         const Tensor& checkpoint);
void track_mamba(const Tensor& conv, const Tensor& ssm, const Tensor& slots, const Tensor& mask,
                 const Tensor& targets, std::int64_t batch);
void kda_conv(const Tensor& x, const Tensor& w, const Tensor& state, const Tensor& slots,
              const Tensor& windows, const Tensor& scratch, const Tensor& out, int steps);
void gated_norm(const Tensor& x, const Tensor& g, const Tensor& w, float eps, bool sigmoid);

void dsa_pooled_metadata(const Tensor& seq, const Tensor& requests, const Tensor& table, const Tensor& full,
                const Tensor& cu, const Tensor& pages, const Tensor& expanded, const Tensor& dsa,
                const Tensor& sum, const Tensor& real, int batch, int n, int pool, int topk, int splits, bool verify);
void hc_combine(const Tensor& x, const Tensor& pre, const Tensor& out,
                const Tensor& gain = {}, double eps = 0, std::int64_t reference_rows = 0);

void kda_prompt(const Tensor& x, const Tensor& w, const Tensor& state, const Tensor& ids,
                const Tensor& initial, const Tensor& offsets, const Tensor& tiles, const Tensor& out,
                int longest);

void markov(const Tensor& x, const Tensor& bias, const Tensor& store, const Tensor& temp,
            const Tensor& offset, const Tensor& parts, int64_t key, int64_t step, int64_t start,
            int64_t width, int round, bool select, bool sample);
void markov_finish(const Tensor& parts, const Tensor& result);
void dspark_verify(const Tensor& x, const Tensor& y, const Tensor& count, const Tensor& bonus,
                   const Tensor& out);

void engram_hash(const Tensor& ids, const Tensor& pos, const Tensor& slots, const Tensor& starts,
                 const Tensor& loc, const Tensor& history, const Tensor& map, const Tensor& mult,
                 const Tensor& primes, const Tensor& offsets, const Tensor& out, const Tensor& tokens,
                 int64_t real, int64_t pad, bool external);
void engram_commit(const Tensor& history, const Tensor& tokens, const Tensor& slots, const Tensor& starts,
                   const Tensor& lengths, const Tensor& loc);
void engram_gather(const Tensor& w, const Tensor& scale, const Tensor& ids, const Tensor& dest,
                   const Tensor& out, int64_t start);
void engram_gate(const Tensor& x, const Tensor& kv, const Tensor& q, const Tensor& k, const Tensor& ids,
                 const Tensor& out, float eps, float clamp, int64_t image);

void dequant_page(const Tensor& cache, const Tensor& loc, const Tensor& out, int page, int rotary_dim, int scale_group);
void gather_page(const Tensor& cache, const Tensor& pages, const Tensor& lens, const Tensor& keys,
                 const Tensor& scales, int page, int longest);
void swa_map(const Tensor& table, const Tensor& map, const Tensor& slots, const Tensor& lengths,
             const Tensor& first, const Tensor& offsets, const Tensor& out, int window);
void swa_combine(const Tensor& top, const Tensor& start, const Tensor& pos, const Tensor& seq,
                 const Tensor& gather, const Tensor& base, const Tensor& sw, const Tensor& out,
                 const Tensor& lens, int k, int ratio, int window);

void index_fake(const Tensor& x, const Tensor& f, const Tensor& out, bool compressed);
void index_q(const Tensor& x, const Tensor& f, const Tensor& pos, const Tensor& w, const Tensor& q,
             const Tensor& weights);
void index_k(const Tensor& x, const Tensor& f, const Tensor& pos, const Tensor& loc, const Tensor& gain,
             const Tensor& cache, int page, int ratio, float eps);
void index_upcast(const Tensor& src, const Tensor& lengths, const Tensor& keep, const Tensor& out);
void index_finish(const Tensor& idx, const Tensor& scores, const Tensor& lens, const Tensor& req,
                  const Tensor& table, const Tensor& pages, const Tensor& raw, int ratio, bool mask);

void index_scores(const Tensor& q, const Tensor& k, const Tensor& w, const Tensor& blocks, const Tensor& lens,
                  const Tensor& out, int size);
}  // namespace qvac_grid::native_moe
