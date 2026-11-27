//! Whole-model agreement verdict against configured quality bars.

use serde::{Deserialize, Serialize};

use crate::metrics::{Aggregator, Bars, Counters};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptAgree {
    pub name: String,
    pub counters: Counters,
    pub first_position_in_top_k: Option<bool>,
    pub a1_pass: bool,
    pub a2_pass: bool,
    pub a3_pass: bool,
    pub a4_pass: bool,
    pub a5_pass: bool,
    pub pass: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgreeReport {
    pub prompts: Vec<PromptAgree>,
    pub overall: Counters,
    pub first_position: Counters,
    pub decode: Counters,
    pub a1_pass: bool,
    pub a2_pass: bool,
    pub a3_pass: bool,
    pub a4_pass: bool,
    pub a5_pass: bool,
    pub pass: bool,
}

/// Evaluate all prompts and overall counters in `agg` against §6.3's A1–A5 bars.
pub fn judge(agg: &Aggregator, bars: Bars) -> AgreeReport {
    let mut prompts = Vec::with_capacity(agg.prompts().len());
    let mut all_p_a1 = true;
    let mut all_p_a2 = true;
    let mut all_p_a3 = true;
    let mut all_p_a4 = true;
    let mut all_p_a5 = true;

    for p in agg.prompts() {
        let c = &p.counters;
        let a1 = c.positions > 0 && c.top1_share() >= bars.top1_prompt;
        let a2 = c.kl_positions > 0 && c.mean_kl().is_finite() && c.mean_kl() <= bars.kld_prompt;
        let a3 = c.positions > 0 && c.top1_in_top_k_share() >= bars.top_k_prompt;
        let a4 = p.first_position_in_top_k == Some(true);
        let a5 = c.nonfinite == 0;
        let pass = a1 && a2 && a3 && a4 && a5;
        all_p_a1 &= a1;
        all_p_a2 &= a2;
        all_p_a3 &= a3;
        all_p_a4 &= a4;
        all_p_a5 &= a5;
        prompts.push(PromptAgree {
            name: p.name.clone(),
            counters: c.clone(),
            first_position_in_top_k: p.first_position_in_top_k,
            a1_pass: a1,
            a2_pass: a2,
            a3_pass: a3,
            a4_pass: a4,
            a5_pass: a5,
            pass,
        });
    }

    let overall = agg.totals().clone();
    let a1_pass = overall.positions > 0 && overall.top1_share() >= bars.top1_overall && all_p_a1;
    let a2_pass = overall.kl_positions > 0
        && overall.mean_kl().is_finite()
        && overall.mean_kl() <= bars.kld_overall
        && all_p_a2;
    let a3_pass =
        overall.positions > 0 && overall.top1_in_top_k_share() >= bars.top_k_overall && all_p_a3;
    let a4_pass = !prompts.is_empty() && all_p_a4;
    let a5_pass = overall.nonfinite == 0 && all_p_a5;
    let pass = a1_pass && a2_pass && a3_pass && a4_pass && a5_pass;

    AgreeReport {
        prompts,
        overall,
        first_position: agg.first_position_totals().clone(),
        decode: agg.decode_totals().clone(),
        a1_pass,
        a2_pass,
        a3_pass,
        a4_pass,
        a5_pass,
        pass,
    }
}

/// Format human-readable lines for `hivengine agree`.
pub fn format_report(rep: &AgreeReport, bars: Bars) -> Vec<String> {
    let mut lines = Vec::new();
    for p in &rep.prompts {
        let c = &p.counters;
        let status = if p.pass { "PASS" } else { "FAIL" };
        lines.push(format!(
            "prompt {:<12}: pos {:>3}  top1 {:6.2}% (bar >= {:.1}%)  kld {:.4} (bar <= {:.3})  top5 {:6.2}% (bar >= {:.1}%)  first_top5 {}  nonfinite {}  {status}",
            p.name,
            c.positions,
            100.0 * c.top1_share(),
            100.0 * bars.top1_prompt,
            c.mean_kl(),
            bars.kld_prompt,
            100.0 * c.top1_in_top_k_share(),
            100.0 * bars.top_k_prompt,
            if p.a4_pass { "ok" } else { "MISS" },
            c.nonfinite,
        ));
    }
    let fp = &rep.first_position;
    let dc = &rep.decode;
    lines.push(format!(
        "split prefill     : pos {:>3}  top1 {:6.2}%  kld {:.4}  top5 {:6.2}%  nonfinite {}",
        fp.positions,
        100.0 * fp.top1_share(),
        fp.mean_kl(),
        100.0 * fp.top1_in_top_k_share(),
        fp.nonfinite,
    ));
    lines.push(format!(
        "split decode      : pos {:>3}  top1 {:6.2}%  kld {:.4}  top5 {:6.2}%  nonfinite {}",
        dc.positions,
        100.0 * dc.top1_share(),
        dc.mean_kl(),
        100.0 * dc.top1_in_top_k_share(),
        dc.nonfinite,
    ));
    let ov = &rep.overall;
    let a4_ok = rep.prompts.iter().filter(|p| p.a4_pass).count();
    lines.push(format!(
        "overall           : pos {:>3}  A1 top1 {:6.2}% ({})  A2 kld {:.4} ({})  A3 top5 {:6.2}% ({})  A4 {}/{} ({})  A5 nonfinite {} ({})",
        ov.positions,
        100.0 * ov.top1_share(),
        if rep.a1_pass { "PASS" } else { "FAIL" },
        ov.mean_kl(),
        if rep.a2_pass { "PASS" } else { "FAIL" },
        100.0 * ov.top1_in_top_k_share(),
        if rep.a3_pass { "PASS" } else { "FAIL" },
        a4_ok,
        rep.prompts.len(),
        if rep.a4_pass { "PASS" } else { "FAIL" },
        ov.nonfinite,
        if rep.a5_pass { "PASS" } else { "FAIL" },
    ));
    lines.push(format!(
        "AGREE: {} ({} positions across {} prompts)",
        if rep.pass { "PASS" } else { "FAIL" },
        ov.positions,
        rep.prompts.len()
    ));
    lines
}
