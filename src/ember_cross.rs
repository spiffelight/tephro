#![allow(clippy::needless_range_loop)]

use std::path::Path;
use crate::embed::read_safetensors_f32;

pub const D_IN: usize = 256;
pub const D_HID: usize = 64;
pub const N_FEATS: usize = 12;
pub const MLP_HID: usize = 32;
pub const MAX_Q: usize = 32;
pub const MAX_D: usize = 128;

pub struct QueryState {
    pub q_ids: Vec<u32>,
    pub q_raw_u: Vec<[f32; D_IN]>,
    pub q_sum_u: [f32; D_IN],
    pub uq: Vec<[f32; D_HID]>,
    pub cq_sum_u: [f32; D_HID],
    pub qw: Vec<f32>,
}

pub struct EmberCross {
    pub table: Vec<f32>,
    pub unit_table: Vec<f32>, // pre-normalized (vocab, D_IN)
    pub proj_table: Vec<f32>, // pre-projected (vocab, D_HID) = table @ proj.T
    pub vocab: usize,
    ln1_w: [f32; D_HID],
    ln1_b: [f32; D_HID],
    dw1_w: [f32; D_HID * 3],
    dw1_b: [f32; D_HID],
    pw1_w: Vec<f32>, // (D_HID, D_HID)
    pw1_b: [f32; D_HID],
    ln2_w: [f32; D_HID],
    ln2_b: [f32; D_HID],
    dw2_w: [f32; D_HID * 5],
    dw2_b: [f32; D_HID],
    pw2_w: Vec<f32>, // (D_HID, D_HID)
    pw2_b: [f32; D_HID],
    res_scale: [f32; 2],
    q_gate_w: [f32; D_HID],
    q_gate_b: f32,
    mlp1_w: Vec<f32>, // (MLP_HID, N_FEATS)
    mlp1_b: [f32; MLP_HID],
    mlp2_w: [f32; MLP_HID],
    mlp2_b: f32,
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn l2_norm_slice(v: &[f32]) -> f32 {
    v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-12)
}

#[inline]
fn layer_norm(x: &[f32], w: &[f32; D_HID], b: &[f32; D_HID], out: &mut [f32]) {
    let mean = x.iter().sum::<f32>() / D_HID as f32;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / D_HID as f32;
    let inv = 1.0 / (var + 1e-5).sqrt();
    for i in 0..D_HID {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

impl EmberCross {
    pub fn load(weights_path: &Path, model_dir: &Path) -> Self {
        let (table, vocab, dim) =
            read_safetensors_f32(&model_dir.join("model.safetensors"), "embeddings").unwrap();
        assert_eq!(dim, D_IN);

        let raw = std::fs::read(weights_path).unwrap();
        assert!(raw.len() >= 24 && &raw[0..8] == b"EMBX0001");
        let d_in = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        let d_hid = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        let n_feats = u32::from_le_bytes(raw[16..20].try_into().unwrap()) as usize;
        let mlp_hid = u32::from_le_bytes(raw[20..24].try_into().unwrap()) as usize;
        assert_eq!(
            (d_in, d_hid, n_feats, mlp_hid),
            (D_IN, D_HID, N_FEATS, MLP_HID)
        );

        let mut pos = 24usize;
        let mut read_vec = |n: usize| -> Vec<f32> {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(f32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap()));
                pos += 4;
            }
            v
        };

        let proj = read_vec(D_HID * D_IN);
        let ln1_w: [f32; D_HID] = read_vec(D_HID).try_into().unwrap();
        let ln1_b: [f32; D_HID] = read_vec(D_HID).try_into().unwrap();
        let dw1_w: [f32; D_HID * 3] = read_vec(D_HID * 3).try_into().unwrap();
        let dw1_b: [f32; D_HID] = read_vec(D_HID).try_into().unwrap();
        let pw1_w = read_vec(D_HID * D_HID);
        let pw1_b: [f32; D_HID] = read_vec(D_HID).try_into().unwrap();
        let ln2_w: [f32; D_HID] = read_vec(D_HID).try_into().unwrap();
        let ln2_b: [f32; D_HID] = read_vec(D_HID).try_into().unwrap();
        let dw2_w: [f32; D_HID * 5] = read_vec(D_HID * 5).try_into().unwrap();
        let dw2_b: [f32; D_HID] = read_vec(D_HID).try_into().unwrap();
        let pw2_w = read_vec(D_HID * D_HID);
        let pw2_b: [f32; D_HID] = read_vec(D_HID).try_into().unwrap();
        let res_scale: [f32; 2] = read_vec(2).try_into().unwrap();
        let q_gate_w: [f32; D_HID] = read_vec(D_HID).try_into().unwrap();
        let q_gate_b = read_vec(1)[0];
        let mlp1_w = read_vec(MLP_HID * N_FEATS);
        let mlp1_b: [f32; MLP_HID] = read_vec(MLP_HID).try_into().unwrap();
        let mlp2_w: [f32; MLP_HID] = read_vec(MLP_HID).try_into().unwrap();
        let mlp2_b = read_vec(1)[0];
        assert_eq!(pos, raw.len());

        // Precompute unit_table (vocab x 256) and proj_table (vocab x 64) ONCE at load time!
        let mut unit_table = vec![0.0f32; vocab * D_IN];
        let mut proj_table = vec![0.0f32; vocab * D_HID];
        for i in 0..vocab {
            let r = &table[i * D_IN..(i + 1) * D_IN];
            let n = l2_norm_slice(r);
            let inv_n = 1.0 / n;
            let u = &mut unit_table[i * D_IN..(i + 1) * D_IN];
            for k in 0..D_IN {
                u[k] = r[k] * inv_n;
            }
            let p = &mut proj_table[i * D_HID..(i + 1) * D_HID];
            for o in 0..D_HID {
                let w = &proj[o * D_IN..(o + 1) * D_IN];
                let mut acc = 0.0f32;
                for k in 0..D_IN {
                    acc += r[k] * w[k];
                }
                p[o] = acc;
            }
        }

        Self {
            table,
            unit_table,
            proj_table,
            vocab,
            ln1_w,
            ln1_b,
            dw1_w,
            dw1_b,
            pw1_w,
            pw1_b,
            ln2_w,
            ln2_b,
            dw2_w,
            dw2_b,
            pw2_w,
            pw2_b,
            res_scale,
            q_gate_w,
            q_gate_b,
            mlp1_w,
            mlp1_b,
            mlp2_w,
            mlp2_b,
        }
    }

    #[inline]
    fn row(&self, id: u32) -> &[f32] {
        let idx = (id as usize).min(self.vocab - 1);
        &self.table[idx * D_IN..(idx + 1) * D_IN]
    }

    #[inline]
    fn unit_row(&self, id: u32) -> &[f32] {
        let idx = (id as usize).min(self.vocab - 1);
        &self.unit_table[idx * D_IN..(idx + 1) * D_IN]
    }

    #[inline]
    fn proj_row(&self, id: u32) -> &[f32] {
        let idx = (id as usize).min(self.vocab - 1);
        &self.proj_table[idx * D_HID..(idx + 1) * D_HID]
    }

    fn encode_seq(&self, ids: &[u32]) -> Vec<[f32; D_HID]> {
        let len = ids.len();
        let mut x = vec![[0.0f32; D_HID]; len];
        for (t, &id) in ids.iter().enumerate() {
            x[t].copy_from_slice(self.proj_row(id));
        }

        // Conv block 1 (k=3, padding=1)
        let mut normed = vec![[0.0f32; D_HID]; len];
        for t in 0..len {
            layer_norm(&x[t], &self.ln1_w, &self.ln1_b, &mut normed[t]);
        }
        let mut dw = vec![[0.0f32; D_HID]; len];
        for t in 0..len {
            for c in 0..D_HID {
                let mut acc = self.dw1_b[c];
                let kbase = c * 3;
                if t > 0 {
                    acc += normed[t - 1][c] * self.dw1_w[kbase];
                }
                acc += normed[t][c] * self.dw1_w[kbase + 1];
                if t + 1 < len {
                    acc += normed[t + 1][c] * self.dw1_w[kbase + 2];
                }
                dw[t][c] = silu(acc);
            }
        }
        let s1 = self.res_scale[0];
        for t in 0..len {
            let dwt = &dw[t];
            for o in 0..D_HID {
                let w = &self.pw1_w[o * D_HID..(o + 1) * D_HID];
                let mut acc = self.pw1_b[o];
                for c in 0..D_HID {
                    acc += dwt[c] * w[c];
                }
                x[t][o] += s1 * acc;
            }
        }

        // Conv block 2 (k=5, padding=2)
        for t in 0..len {
            layer_norm(&x[t], &self.ln2_w, &self.ln2_b, &mut normed[t]);
        }
        for t in 0..len {
            for c in 0..D_HID {
                let mut acc = self.dw2_b[c];
                let kbase = c * 5;
                for ki in 0..5isize {
                    let src = t as isize + ki - 2;
                    if src >= 0 && (src as usize) < len {
                        acc += normed[src as usize][c] * self.dw2_w[kbase + ki as usize];
                    }
                }
                dw[t][c] = silu(acc);
            }
        }
        let s2 = self.res_scale[1];
        for t in 0..len {
            let dwt = &dw[t];
            for o in 0..D_HID {
                let w = &self.pw2_w[o * D_HID..(o + 1) * D_HID];
                let mut acc = self.pw2_b[o];
                for c in 0..D_HID {
                    acc += dwt[c] * w[c];
                }
                x[t][o] += s2 * acc;
            }
        }
        x
    }

    /// Precompute query representations ONCE per query.
    pub fn prepare_query(&self, q_ids_full: &[u32]) -> QueryState {
        let q_ids: Vec<u32> = q_ids_full.iter().copied().take(MAX_Q).collect();
        let lq = q_ids.len();
        let mut q_sum = [0.0f32; D_IN];
        let mut q_raw_u = Vec::with_capacity(lq);
        for &id in &q_ids {
            let r = self.row(id);
            for k in 0..D_IN {
                q_sum[k] += r[k];
            }
            let mut u = [0.0f32; D_IN];
            u.copy_from_slice(self.unit_row(id));
            q_raw_u.push(u);
        }
        let qn = l2_norm_slice(&q_sum);
        let mut q_sum_u = [0.0f32; D_IN];
        for k in 0..D_IN {
            q_sum_u[k] = q_sum[k] / qn;
        }

        let cq = self.encode_seq(&q_ids);
        let mut uq = vec![[0.0f32; D_HID]; lq];
        let mut cq_sum = [0.0f32; D_HID];
        for i in 0..lq {
            let n = l2_norm_slice(&cq[i]);
            for k in 0..D_HID {
                cq_sum[k] += cq[i][k];
                uq[i][k] = cq[i][k] / n;
            }
        }
        let cqn = l2_norm_slice(&cq_sum);
        let mut cq_sum_u = [0.0f32; D_HID];
        for k in 0..D_HID {
            cq_sum_u[k] = cq_sum[k] / cqn;
        }

        let mut g_logits = vec![0.0f32; lq];
        let mut g_max = f32::NEG_INFINITY;
        for i in 0..lq {
            let mut acc = self.q_gate_b;
            for k in 0..D_HID {
                acc += cq[i][k] * self.q_gate_w[k];
            }
            g_logits[i] = acc;
            if acc > g_max {
                g_max = acc;
            }
        }
        let mut qw = vec![0.0f32; lq];
        let mut g_sum = 0.0f32;
        for i in 0..lq {
            let e = (g_logits[i] - g_max).exp();
            qw[i] = e;
            g_sum += e;
        }
        if g_sum > 0.0 {
            for w in &mut qw {
                *w /= g_sum;
            }
        }

        QueryState {
            q_ids,
            q_raw_u,
            q_sum_u,
            uq,
            cq_sum_u,
            qw,
        }
    }

    pub fn score_prepared(&self, qs: &QueryState, d_ids_full: &[u32]) -> f32 {
        let d_ids = &d_ids_full[..d_ids_full.len().min(MAX_D)];
        let lq = qs.q_ids.len();
        let ld = d_ids.len();
        if lq == 0 || ld == 0 {
            return -10.0;
        }

        let mut d_sum = [0.0f32; D_IN];
        for &id in d_ids {
            let r = self.row(id);
            for k in 0..D_IN {
                d_sum[k] += r[k];
            }
        }
        let dn = l2_norm_slice(&d_sum);
        let mut raw_cos = 0.0f32;
        for k in 0..D_IN {
            raw_cos += qs.q_sum_u[k] * (d_sum[k] / dn);
        }

        let mut raw_ms_acc = 0.0f32;
        for qu in &qs.q_raw_u {
            let mut best = f32::NEG_INFINITY;
            for &id in d_ids {
                let du = self.unit_row(id);
                let mut dot = 0.0f32;
                for k in 0..D_IN {
                    dot += qu[k] * du[k];
                }
                if dot > best {
                    best = dot;
                }
            }
            raw_ms_acc += best;
        }
        let raw_ms = raw_ms_acc / lq as f32;

        let cd = self.encode_seq(d_ids);
        let mut ud = vec![[0.0f32; D_HID]; ld];
        let mut cd_sum = [0.0f32; D_HID];
        for j in 0..ld {
            let n = l2_norm_slice(&cd[j]);
            for k in 0..D_HID {
                cd_sum[k] += cd[j][k];
                ud[j][k] = cd[j][k] / n;
            }
        }
        let cdn = l2_norm_slice(&cd_sum);
        let mut ctx_cos = 0.0f32;
        for k in 0..D_HID {
            ctx_cos += qs.cq_sum_u[k] * (cd_sum[k] / cdn);
        }

        let mut sim = vec![0.0f32; lq * ld];
        let mut max_vals = vec![0.0f32; lq];
        let mut argmax_j = vec![0usize; lq];
        for i in 0..lq {
            let uqi = &qs.uq[i];
            let mut best = f32::NEG_INFINITY;
            let mut best_j = 0usize;
            for j in 0..ld {
                let udj = &ud[j];
                let mut dot = 0.0f32;
                for k in 0..D_HID {
                    dot += uqi[k] * udj[k];
                }
                sim[i * ld + j] = dot;
                if dot > best {
                    best = dot;
                    best_j = j;
                }
            }
            max_vals[i] = best;
            argmax_j[i] = best_j;
        }

        let mut ctx_ms_mean = 0.0f32;
        let mut ctx_ms_min = f32::INFINITY;
        let mut cov_05 = 0.0f32;
        let mut cov_07 = 0.0f32;
        let mut neg_max = f32::NEG_INFINITY;
        for i in 0..lq {
            let mv = max_vals[i];
            ctx_ms_mean += mv * qs.qw[i];
            if mv < ctx_ms_min {
                ctx_ms_min = mv;
            }
            cov_05 += sigmoid((mv - 0.5) * 8.0) * qs.qw[i];
            cov_07 += sigmoid((mv - 0.7) * 8.0) * qs.qw[i];
            if -4.0 * mv > neg_max {
                neg_max = -4.0 * mv;
            }
        }
        ctx_ms_min = ctx_ms_min.clamp(-1.0, 1.0);
        let mut neg_sum = 0.0f32;
        let mut ctx_ms_low = 0.0f32;
        for i in 0..lq {
            let e = (-4.0 * max_vals[i] - neg_max).exp();
            neg_sum += e;
            ctx_ms_low += e * max_vals[i];
        }
        ctx_ms_low /= neg_sum;

        let (fwd_align, rev_align, order_gap) = if lq > 1 {
            let mut f_acc = 0.0f32;
            let mut r_acc = 0.0f32;
            for i in 0..lq - 1 {
                let jc = argmax_j[i];
                let j1 = (jc + 1).min(ld - 1);
                let j2 = (jc + 2).min(ld - 1);
                let jp = jc.saturating_sub(1);
                let row = (i + 1) * ld;
                f_acc += sim[row + j1].max(sim[row + j2]);
                r_acc += sim[row + jp];
            }
            let denom = (lq - 1) as f32;
            let fa = f_acc / denom;
            let ra = r_acc / denom;
            (fa, ra, fa - ra)
        } else {
            (0.0, 0.0, 0.0)
        };

        let mut cross_cos = 0.0f32;
        for i in 0..lq {
            let row = i * ld;
            let mut smax = f32::NEG_INFINITY;
            for j in 0..ld {
                let v = sim[row + j] / 0.15;
                if v > smax {
                    smax = v;
                }
            }
            let mut att = [0.0f32; D_HID];
            let mut asum = 0.0f32;
            for j in 0..ld {
                let e = (sim[row + j] / 0.15 - smax).exp();
                asum += e;
                let udj = &ud[j];
                for k in 0..D_HID {
                    att[k] += e * udj[k];
                }
            }
            for v in &mut att {
                *v /= asum;
            }
            let an = l2_norm_slice(&att);
            let mut dot = 0.0f32;
            for k in 0..D_HID {
                dot += qs.uq[i][k] * (att[k] / an);
            }
            cross_cos += dot * qs.qw[i];
        }

        let feats = [
            raw_cos,
            raw_ms,
            ctx_ms_mean,
            ctx_ms_min,
            ctx_ms_low,
            cov_05,
            cov_07,
            fwd_align,
            rev_align,
            order_gap,
            ctx_cos,
            cross_cos,
        ];

        let mut h = [0.0f32; MLP_HID];
        for o in 0..MLP_HID {
            let w = &self.mlp1_w[o * N_FEATS..(o + 1) * N_FEATS];
            let mut acc = self.mlp1_b[o];
            for k in 0..N_FEATS {
                acc += feats[k] * w[k];
            }
            h[o] = silu(acc);
        }
        let mut out = self.mlp2_b;
        for o in 0..MLP_HID {
            out += h[o] * self.mlp2_w[o];
        }
        raw_ms + 0.5 * raw_cos + 0.6 * (out / 3.0).tanh()
    }

    #[allow(dead_code)]
    pub fn score_ids(&self, q_ids_full: &[u32], d_ids_full: &[u32]) -> f32 {
        let qs = self.prepare_query(q_ids_full);
        self.score_prepared(&qs, d_ids_full)
    }

    pub fn score_windowed_prepared(&self, qs: &QueryState, d_ids: &[u32], max_win: usize) -> f32 {
        if d_ids.len() <= MAX_D {
            return self.score_prepared(qs, d_ids);
        }
        let stride = 96usize;
        let mut windows: Vec<(usize, usize)> = Vec::new();
        let mut start = 0usize;
        while start < d_ids.len() {
            let end = (start + MAX_D).min(d_ids.len());
            windows.push((start, end));
            if end == d_ids.len() {
                break;
            }
            start += stride;
        }
        if windows.len() <= max_win {
            return windows
                .iter()
                .map(|&(s, e)| self.score_prepared(qs, &d_ids[s..e]))
                .fold(f32::NEG_INFINITY, f32::max);
        }
        let mut scored: Vec<(f32, usize, usize)> = windows
            .iter()
            .map(|&(s, e)| {
                let slice = &d_ids[s..e];
                let mut hits = 0usize;
                for &qt in &qs.q_ids {
                    if slice.contains(&qt) {
                        hits += 1;
                    }
                }
                (hits as f32, s, e)
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored
            .into_iter()
            .take(max_win)
            .map(|(_, s, e)| self.score_prepared(qs, &d_ids[s..e]))
            .fold(f32::NEG_INFINITY, f32::max)
    }
}
