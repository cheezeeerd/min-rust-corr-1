//! Biweight midcorrelation (Wilcox 2012, ch. 9; Langfelder & Horvath 2012,
//! J. Stat. Softw. 46(11)). Written from the published definition.
//!
//! For a row x with median `med` and raw MAD `mad` (no 1.4826 factor):
//! u_k = (x_k − med) / (9·mad), w_k = (1 − u_k²)² for |u_k| < 1 else 0,
//! a_k = (x_k − med)·w_k, z = a / ‖a‖. bicor(x, y) = Σ z^x_k z^y_k.
//!
//! `max_p_outliers = p < 1`: on each side of the median separately, the
//! weight-function scale is widened from 9·mad to twice the distance between
//! the median and the type-7 quantile at p (below) or 1 − p (above), when
//! that is larger. The behaviour follows the WGCNA documentation of
//! `maxPOutliers`; the exact scaling (factor 2) was determined by black-box
//! comparison with `WGCNA::bicor` output and reproduces it to ≤ 3.3e-16 on
//! every fixture (see docs/parity.md).

use crate::engine::RowTransform;
use crate::options::{BicorParams, MadZeroFallback};
use crate::prep::RowStatus;
use crate::prep::rank::Sorted;
use crate::prep::select::{median, quantile};
use crate::prep::standardize::{center_unit_norm, scale_unit_norm};

/// Bicor row transform.
#[derive(Debug, Clone, Copy, Default)]
pub struct Bicor {
    params: BicorParams,
}

impl Bicor {
    /// Create with validated parameters.
    pub fn new(params: BicorParams) -> Self {
        Self { params }
    }
}

impl RowTransform for Bicor {
    type Scratch = Vec<f64>;

    fn transform(&self, x: &[f64], out: &mut [f64], tmp: &mut Vec<f64>) -> RowStatus {
        if x.len() < 2 {
            out.fill(0.0);
            return RowStatus::Degenerate;
        }
        tmp.clear();
        tmp.extend_from_slice(x);
        let med = median(tmp);
        tmp.iter_mut().zip(x).for_each(|(t, &v)| *t = (v - med).abs());
        let mad = median(tmp);
        self.finish(x, out, med, mad, |p| {
            tmp.clear();
            tmp.extend_from_slice(x);
            (quantile(tmp, p), quantile(tmp, 1.0 - p))
        })
    }

    fn uses_order(&self) -> bool {
        true
    }

    fn order_threshold(&self) -> usize {
        // A few per-pair selections cost less than sorting every row.
        16
    }

    fn transform_sorted(&self, x: Sorted<'_>, out: &mut [f64], tmp: &mut Vec<f64>) -> RowStatus {
        if x.x.len() < 2 {
            return self.transform(x.x, out, tmp);
        }
        let mut med = ordered_quantile(x, 0.5);
        if !med.is_finite() {
            return self.transform(x.x, out, tmp);
        }
        // Selection orders -0.0 before +0.0. The shared row order breaks
        // zero ties by observation, so restore the sign of an odd median.
        if med == 0.0 && x.x.len() % 2 == 1 {
            let negative = x.x.iter().filter(|v| v.is_sign_negative()).count();
            med = if negative > x.x.len() / 2 { -0.0 } else { 0.0 };
        }
        let mad = ordered_mad(x, med);
        self.finish(x.x, out, med, mad, |p| (ordered_quantile(x, p), ordered_quantile(x, 1.0 - p)))
    }
}

impl Bicor {
    fn finish(
        &self,
        x: &[f64],
        out: &mut [f64],
        med: f64,
        mad: f64,
        quantiles: impl FnOnce(f64) -> (f64, f64),
    ) -> RowStatus {
        if !(mad > 0.0) {
            return match self.params.mad_zero_fallback {
                MadZeroFallback::Pearson => center_unit_norm(x, out),
                MadZeroFallback::Nan => {
                    out.fill(0.0);
                    RowStatus::Degenerate
                }
            };
        }
        let base = 9.0 * mad;
        let p = self.params.max_p_outliers;
        let (lo, hi) = if p >= 1.0 {
            (base, base)
        } else {
            let (q_lo, q_hi) = quantiles(p);
            (base.max(2.0 * (med - q_lo)), base.max(2.0 * (q_hi - med)))
        };
        for (o, &v) in out.iter_mut().zip(x) {
            let d = v - med;
            let u = d / if d < 0.0 { lo } else { hi };
            let w = if u.abs() < 1.0 { (1.0 - u * u) * (1.0 - u * u) } else { 0.0 };
            *o = d * w;
        }
        scale_unit_norm(out, true)
    }
}

/// Type 7, with the same interpolation as the selection path.
fn ordered_quantile(row: Sorted<'_>, p: f64) -> f64 {
    if !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    let h = (row.x.len() - 1) as f64 * p;
    let i = h as usize;
    let low = row.x[row.order[i] as usize];
    let fraction = h - i as f64;
    if fraction == 0.0 { low } else { low + fraction * (row.x[row.order[i + 1] as usize] - low) }
}

/// Absolute deviations form two ascending sequences when read outwards
/// from the median. Split their lower half without materialising either.
fn ordered_mad(row: Sorted<'_>, med: f64) -> f64 {
    let n = row.x.len();
    let mid = n / 2;
    let left = |k: usize| (row.x[row.order[mid - 1 - k] as usize] - med).abs();
    let right = |k: usize| (row.x[row.order[mid + k] as usize] - med).abs();

    // Take i from the left and count - i from the right. If the next
    // left value is smaller than the last chosen right value, take more.
    let count = n.div_ceil(2);
    let (mut lo, mut hi) = (0, mid);
    while lo < hi {
        let i = (lo + hi) / 2;
        if left(i) < right(count - i - 1) {
            lo = i + 1;
        } else {
            hi = i;
        }
    }
    let (i, j) = (lo, count - lo);
    let low = match (i, j) {
        (0, _) => right(j - 1),
        (_, 0) => left(i - 1),
        _ => left(i - 1).max(right(j - 1)),
    };
    if n % 2 == 1 {
        return low;
    }
    let high = match (i, j) {
        (0, _) => left(0),
        (_, 0) => right(0),
        _ => left(i).min(right(j)),
    };
    low + 0.5 * (high - low)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_transform_matches_selection_with_ties_and_signed_zeros() {
        let values = [-2.0, -0.0, 0.0, 1.0, 5.0];
        let (mut tmp, mut order) = (Vec::new(), Vec::new());
        for n in 2..=6 {
            let mut x = vec![0.0; n];
            for mut pattern in 0..values.len().pow(n as u32) {
                for v in &mut x {
                    *v = values[pattern % values.len()];
                    pattern /= values.len();
                }
                crate::prep::rank::sort_order(&x, &mut order);
                let sorted = Sorted { x: &x, order: &order };
                for max_p_outliers in [1.0, 0.1] {
                    let t = Bicor::new(BicorParams { max_p_outliers, ..Default::default() });
                    let (mut a, mut b) = ([0.0; 6], [0.0; 6]);
                    let expected = t.transform(&x, &mut a[..n], &mut tmp);
                    assert_eq!(t.transform_sorted(sorted, &mut b[..n], &mut tmp), expected);
                    assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits), "{x:?}");
                }
            }
        }
    }

    #[test]
    fn outlier_is_downweighted() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 100.0];
        let mut out = [0.0; 7];
        let mut s = Vec::new();
        assert_eq!(Bicor::default().transform(&x, &mut out, &mut s), RowStatus::Ok);
        assert_eq!(out[6], 0.0);
    }

    #[test]
    fn mad_zero_fallback() {
        let x = [2.0, 2.0, 2.0, 2.0, 5.0];
        let mut out = [0.0; 5];
        let mut s = Vec::new();
        assert_eq!(Bicor::default().transform(&x, &mut out, &mut s), RowStatus::Ok);
        let nan = Bicor::new(BicorParams { mad_zero_fallback: MadZeroFallback::Nan, ..Default::default() });
        assert_eq!(nan.transform(&x, &mut out, &mut s), RowStatus::Degenerate);
    }
}
