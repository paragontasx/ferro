//! A JPEG decoder whose pixels equal Pillow's. Pillow decodes with libjpeg-turbo at its
//! defaults: the accurate integer IDCT (`JDCT_ISLOW`), "fancy" (triangle) chroma upsampling, and table-driven YCbCr →
//! RGB. The pure-Rust decoders on crates.io use other IDCTs and differ by 1–9 levels, so this file decodes the entropy
//! stream itself (ITU-T T.81: baseline and progressive Huffman, restart markers) and then applies libjpeg's integer
//! arithmetic, written from the IJG's published algorithm descriptions (`NOTICE`): the islow IDCT (Loeffler, Ligtenberg
//! and Moschytz, 13 fraction bits, 2 extra bits between passes), the h2v1 / h2v2 triangle upsamplers with edge rows and
//! columns replicated, and the 16-bit fixed-point colour tables.
//!
//! Refused by name: arithmetic coding, lossless and hierarchical JPEG, 12-bit samples, CMYK / YCCK (4 components),
//! chroma sampling other than 4:4:4, 4:2:2 and 4:2:0 (libjpeg-turbo supports more; these three are what encoders write),
//! DNL markers. Corrupt data is an error, never a guess.

use super::preprocess::{Format, ImageError, check_size};

type R<T> = Result<T, ImageError>;

fn bad(why: impl Into<String>) -> ImageError {
    ImageError::Decode {
        format: Format::Jpeg,
        why: why.into(),
    }
}

fn unsupported(what: impl Into<String>) -> ImageError {
    ImageError::Unsupported {
        format: Format::Jpeg,
        what: what.into(),
    }
}

/// Zigzag position → natural (row-major) position.
const NATURAL: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// A Huffman table in the T.81 F.2.2.3 form.
#[derive(Clone)]
struct Huff {
    maxcode: [i32; 18],
    valptr: [i32; 17],
    mincode: [i32; 17],
    vals: Vec<u8>,
}

impl Huff {
    fn new(bits: &[u8; 16], vals: Vec<u8>) -> R<Huff> {
        let total: usize = bits.iter().map(|&b| b as usize).sum();
        if total != vals.len() || total > 256 {
            return Err(bad("Huffman table: counts do not match the values"));
        }
        let mut maxcode = [-1i32; 18];
        let mut valptr = [0i32; 17];
        let mut mincode = [0i32; 17];
        let mut code = 0i32;
        let mut k = 0i32;
        for l in 1..=16 {
            let n = i32::from(bits[l - 1]);
            if n > 0 {
                valptr[l] = k;
                mincode[l] = code;
                code += n;
                k += n;
                maxcode[l] = code - 1;
                if code > (1 << l) {
                    return Err(bad("Huffman table: too many codes"));
                }
            }
            code <<= 1;
        }
        maxcode[17] = i32::MAX;
        Ok(Huff {
            maxcode,
            valptr,
            mincode,
            vals,
        })
    }
}

/// The entropy-coded bits: `FF 00` is a data `FF`; any other marker ends the data and is not consumed (zeros are
/// fed past it, as libjpeg does).
struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u64,
    n: u32,
    marker: bool,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Bits {
            data,
            pos,
            acc: 0,
            n: 0,
            marker: false,
        }
    }

    fn fill(&mut self) {
        while self.n <= 56 {
            let mut byte = 0u8;
            if !self.marker {
                match self.data.get(self.pos) {
                    None => self.marker = true,
                    Some(&0xFF) => match self.data.get(self.pos + 1) {
                        Some(&0x00) => {
                            byte = 0xFF;
                            self.pos += 2;
                        }
                        _ => self.marker = true,
                    },
                    Some(&b) => {
                        byte = b;
                        self.pos += 1;
                    }
                }
            }
            self.acc |= u64::from(byte) << (56 - self.n);
            self.n += 8;
        }
    }

    fn bit(&mut self) -> u32 {
        if self.n == 0 {
            self.fill();
        }
        let b = (self.acc >> 63) as u32;
        self.acc <<= 1;
        self.n -= 1;
        b
    }

    fn bits(&mut self, count: u32) -> u32 {
        if count == 0 {
            return 0;
        }
        if self.n < count {
            self.fill();
        }
        let v = (self.acc >> (64 - count)) as u32;
        self.acc <<= count;
        self.n -= count;
        v
    }

    fn decode(&mut self, h: &Huff) -> R<u8> {
        let mut code = self.bit() as i32;
        let mut l = 1usize;
        while code > h.maxcode[l] {
            code = (code << 1) | self.bit() as i32;
            l += 1;
            if l > 16 {
                return Err(bad("bad Huffman code"));
            }
        }
        let i = (h.valptr[l] + code - h.mincode[l]) as usize;
        h.vals
            .get(i)
            .copied()
            .ok_or_else(|| bad("bad Huffman code"))
    }

    /// `RECEIVE` + `EXTEND` of T.81 F.2.2.1.
    fn extend(&mut self, s: u32) -> i32 {
        if s == 0 {
            return 0;
        }
        if s > 16 {
            return 0;
        }
        let v = self.bits(s) as i32;
        if v < (1 << (s - 1)) {
            v - (1 << s) + 1
        } else {
            v
        }
    }

    /// At a restart: drops the buffered bits and consumes `RSTn`.
    fn restart(&mut self, n: u8) -> R<()> {
        self.acc = 0;
        self.n = 0;
        self.marker = false;
        // Skip to the marker (padding bits were in the dropped byte; fill bytes FF may precede it).
        let d = self.data;
        let mut p = self.pos;
        while p + 1 < d.len() && !(d[p] == 0xFF && d[p + 1] != 0x00 && d[p + 1] != 0xFF) {
            p += 1;
        }
        if p + 1 >= d.len() || d[p + 1] != 0xD0 + (n & 7) {
            return Err(bad(format!("missing restart marker RST{}", n & 7)));
        }
        self.pos = p + 2;
        Ok(())
    }

    /// Position of the marker after the scan.
    fn end(&self) -> usize {
        let d = self.data;
        let mut p = self.pos;
        while p + 1 < d.len() {
            if d[p] == 0xFF
                && d[p + 1] != 0x00
                && d[p + 1] != 0xFF
                && !(0xD0..=0xD7).contains(&d[p + 1])
            {
                return p;
            }
            p += 1;
        }
        d.len()
    }
}

struct Comp {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    /// Latched at the component's first scan (libjpeg `latch_quant_tables`), natural order.
    quant: Option<[u16; 64]>,
    /// Blocks per line / column of the coefficient array (padded to whole MCUs).
    bw: usize,
    bh: usize,
    /// Blocks covering the component's own samples (a non-interleaved scan walks these).
    bw_real: usize,
    bh_real: usize,
    /// `downsampled_width / height`.
    w: usize,
    hgt: usize,
    coefs: Vec<[i16; 64]>,
    dc_pred: i32,
}

struct Frame {
    progressive: bool,
    width: usize,
    height: usize,
    hmax: usize,
    vmax: usize,
    mcux: usize,
    mcuy: usize,
    comps: Vec<Comp>,
}

struct Scan {
    comps: Vec<(usize, usize, usize)>, // (component index, dc table, ac table)
    ss: usize,
    se: usize,
    ah: u32,
    al: u32,
}

fn u16be(d: &[u8], p: usize) -> R<usize> {
    if p + 1 >= d.len() {
        return Err(bad("truncated"));
    }
    Ok(usize::from(d[p]) << 8 | usize::from(d[p + 1]))
}

/// The next marker at or after `p`: (code, position of its segment length).
fn next_marker(d: &[u8], mut p: usize) -> R<(u8, usize)> {
    if p >= d.len() || d[p] != 0xFF {
        return Err(bad("expected a marker"));
    }
    while p < d.len() && d[p] == 0xFF {
        p += 1;
    }
    if p >= d.len() {
        return Err(bad("truncated"));
    }
    Ok((d[p], p + 1))
}

fn segment(d: &[u8], start: usize) -> R<&[u8]> {
    let len = u16be(d, start)?;
    if len < 2 || start + len > d.len() {
        return Err(bad("bad segment length"));
    }
    Ok(&d[start + 2..start + len])
}

/// Decodes `d` to `(height, width, RGB bytes)`; the size limits are checked at the frame header, before any large
/// allocation.
pub(crate) fn decode(d: &[u8]) -> R<(u32, u32, Vec<u8>)> {
    if d.len() < 4 || d[0] != 0xFF || d[1] != 0xD8 {
        return Err(bad("no SOI marker"));
    }
    let mut qt: [Option<[u16; 64]>; 4] = [None; 4];
    let mut dc: [Option<Huff>; 4] = [None, None, None, None];
    let mut ac: [Option<Huff>; 4] = [None, None, None, None];
    let mut frame: Option<Frame> = None;
    let mut restart = 0usize;
    let (mut jfif, mut adobe) = (false, None::<u8>);
    let mut p = 2;
    loop {
        let (code, start) = next_marker(d, p)?;
        match code {
            0xD9 => break,
            0xD0..=0xD7 | 0x01 => {
                p = start;
                continue;
            }
            _ => {}
        }
        let seg = segment(d, start)?;
        p = start + seg.len() + 2;
        match code {
            0xE0 => jfif |= seg.starts_with(b"JFIF\0"),
            0xEE => {
                if seg.len() >= 12 && seg.starts_with(b"Adobe") {
                    adobe = Some(seg[11]);
                }
            }
            0xDB => {
                let mut i = 0;
                while i < seg.len() {
                    let (pq, tq) = (seg[i] >> 4, usize::from(seg[i] & 15));
                    i += 1;
                    if tq > 3 || pq > 1 {
                        return Err(bad("bad quantisation table"));
                    }
                    let mut t = [0u16; 64];
                    for z in 0..64 {
                        let v = if pq == 0 {
                            u16::from(*seg.get(i).ok_or_else(|| bad("truncated DQT"))?)
                        } else {
                            u16be(seg, i)? as u16
                        };
                        i += 1 + usize::from(pq);
                        t[NATURAL[z]] = v;
                    }
                    qt[tq] = Some(t);
                }
            }
            0xC4 => {
                let mut i = 0;
                while i < seg.len() {
                    let (tc, th) = (seg[i] >> 4, usize::from(seg[i] & 15));
                    if tc > 1 || th > 3 || i + 17 > seg.len() {
                        return Err(bad("bad Huffman table"));
                    }
                    let mut bits = [0u8; 16];
                    bits.copy_from_slice(&seg[i + 1..i + 17]);
                    let n: usize = bits.iter().map(|&b| b as usize).sum();
                    i += 17;
                    if i + n > seg.len() {
                        return Err(bad("truncated Huffman table"));
                    }
                    let h = Huff::new(&bits, seg[i..i + n].to_vec())?;
                    i += n;
                    if tc == 0 {
                        dc[th] = Some(h);
                    } else {
                        ac[th] = Some(h);
                    }
                }
            }
            0xDD => restart = u16be(seg, 0)?,
            0xC0..=0xC2 => {
                if frame.is_some() {
                    return Err(bad("two frame headers"));
                }
                frame = Some(read_frame(seg, code == 0xC2)?);
            }
            0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                let kind = match code {
                    0xC3 => "lossless JPEG",
                    0xC5..=0xC7 => "hierarchical JPEG",
                    _ => "arithmetic-coded JPEG",
                };
                return Err(unsupported(kind));
            }
            0xDC => return Err(unsupported("a DNL marker")),
            0xDA => {
                let f = frame
                    .as_mut()
                    .ok_or_else(|| bad("scan before the frame header"))?;
                let scan = read_scan(seg, f)?;
                for &(ci, _, _) in &scan.comps {
                    let c = &mut f.comps[ci];
                    if c.quant.is_none() {
                        c.quant = Some(qt[c.tq].ok_or_else(|| bad("missing quantisation table"))?);
                    }
                }
                p = decode_scan(d, p, f, &scan, &dc, &ac, restart)?;
            }
            _ => {}
        }
    }
    let f = frame.ok_or_else(|| bad("no frame header"))?;
    finish(f, jfif, adobe)
}

fn read_frame(seg: &[u8], progressive: bool) -> R<Frame> {
    if seg.len() < 6 {
        return Err(bad("short frame header"));
    }
    if seg[0] != 8 {
        return Err(unsupported(format!("{}-bit samples", seg[0])));
    }
    let height = u16be(seg, 1)?;
    let width = u16be(seg, 3)?;
    if height == 0 {
        return Err(unsupported("height 0 (DNL)"));
    }
    check_size(height as u32, width as u32)?;
    let nc = usize::from(seg[5]);
    if nc == 4 {
        return Err(unsupported("CMYK / YCCK (4 components)"));
    }
    if nc != 1 && nc != 3 {
        return Err(unsupported(format!("{nc} components")));
    }
    if seg.len() < 6 + 3 * nc {
        return Err(bad("short frame header"));
    }
    let mut comps = Vec::with_capacity(nc);
    for i in 0..nc {
        let b = &seg[6 + 3 * i..9 + 3 * i];
        let (h, v) = (usize::from(b[1] >> 4), usize::from(b[1] & 15));
        if !(1..=4).contains(&h) || !(1..=4).contains(&v) || b[2] > 3 {
            return Err(bad("bad component"));
        }
        comps.push((b[0], h, v, usize::from(b[2])));
    }
    let hmax = comps.iter().map(|c| c.1).max().unwrap_or(1);
    let vmax = comps.iter().map(|c| c.2).max().unwrap_or(1);
    if nc == 3 {
        let ok = comps[0].1 == hmax
            && comps[0].2 == vmax
            && comps[1..]
                .iter()
                .all(|c| (c.1, c.2) == (comps[1].1, comps[1].2))
            && matches!(
                (hmax / comps[1].1, vmax / comps[1].2),
                (1, 1) | (2, 1) | (2, 2)
            )
            && hmax % comps[1].1 == 0
            && vmax % comps[1].2 == 0;
        if !ok {
            let s: Vec<String> = comps.iter().map(|c| format!("{}x{}", c.1, c.2)).collect();
            return Err(unsupported(format!("chroma sampling {}", s.join(","))));
        }
    }
    let mcux = width.div_ceil(8 * hmax);
    let mcuy = height.div_ceil(8 * vmax);
    let comps = comps
        .into_iter()
        .map(|(id, h, v, tq)| {
            let (bw, bh) = (mcux * h, mcuy * v);
            Comp {
                id,
                h,
                v,
                tq,
                quant: None,
                bw,
                bh,
                bw_real: (width * h).div_ceil(8 * hmax),
                bh_real: (height * v).div_ceil(8 * vmax),
                w: (width * h).div_ceil(hmax),
                hgt: (height * v).div_ceil(vmax),
                coefs: vec![[0i16; 64]; bw * bh],
                dc_pred: 0,
            }
        })
        .collect();
    Ok(Frame {
        progressive,
        width,
        height,
        hmax,
        vmax,
        mcux,
        mcuy,
        comps,
    })
}

fn read_scan(seg: &[u8], f: &Frame) -> R<Scan> {
    let ns = usize::from(*seg.first().ok_or_else(|| bad("short scan header"))?);
    if ns == 0 || ns > 4 || seg.len() < 1 + 2 * ns + 3 {
        return Err(bad("bad scan header"));
    }
    let mut comps = Vec::with_capacity(ns);
    for i in 0..ns {
        let (id, t) = (seg[1 + 2 * i], seg[2 + 2 * i]);
        let ci = f
            .comps
            .iter()
            .position(|c| c.id == id)
            .ok_or_else(|| bad("scan names an unknown component"))?;
        let (td, ta) = (usize::from(t >> 4), usize::from(t & 15));
        if td > 3 || ta > 3 {
            return Err(bad("bad table index"));
        }
        comps.push((ci, td, ta));
    }
    let q = 1 + 2 * ns;
    let (ss, se, ah, al) = (
        usize::from(seg[q]),
        usize::from(seg[q + 1]),
        u32::from(seg[q + 2] >> 4),
        u32::from(seg[q + 2] & 15),
    );
    if f.progressive {
        let ok =
            ss <= se && se < 64 && al < 14 && ah < 14 && (ss == 0 && se == 0 || ss > 0 && ns == 1);
        if !ok {
            return Err(bad("bad progressive scan parameters"));
        }
    } else if ss != 0 || se != 63 || ah != 0 || al != 0 {
        return Err(bad("bad sequential scan parameters"));
    }
    Ok(Scan {
        comps,
        ss,
        se,
        ah,
        al,
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_scan(
    d: &[u8],
    p: usize,
    f: &mut Frame,
    s: &Scan,
    dc: &[Option<Huff>; 4],
    ac: &[Option<Huff>; 4],
    restart: usize,
) -> R<usize> {
    let need_dc = !f.progressive || (s.ss == 0 && s.ah == 0);
    let need_ac = !f.progressive || s.ss > 0;
    let mut tables = Vec::with_capacity(s.comps.len());
    for &(ci, td, ta) in &s.comps {
        let dct = if need_dc {
            Some(dc[td].as_ref().ok_or_else(|| bad("missing DC table"))?)
        } else {
            None
        };
        let act = if need_ac {
            Some(ac[ta].as_ref().ok_or_else(|| bad("missing AC table"))?)
        } else {
            None
        };
        tables.push((ci, dct, act));
    }
    for c in &mut f.comps {
        c.dc_pred = 0;
    }
    let mut bits = Bits::new(d, p);
    let mut eobrun = 0u32;
    // The units of the scan, each a list of (component, block index).
    let units: Vec<Vec<(usize, usize)>> = if s.comps.len() == 1 {
        let ci = s.comps[0].0;
        let c = &f.comps[ci];
        (0..c.bh_real)
            .flat_map(|by| (0..c.bw_real).map(move |bx| vec![(ci, by * c.bw + bx)]))
            .collect()
    } else {
        let mut u = Vec::with_capacity(f.mcux * f.mcuy);
        for my in 0..f.mcuy {
            for mx in 0..f.mcux {
                let mut blocks = Vec::new();
                for &(ci, _, _) in &s.comps {
                    let c = &f.comps[ci];
                    for by in 0..c.v {
                        for bx in 0..c.h {
                            blocks.push((ci, (my * c.v + by) * c.bw + mx * c.h + bx));
                        }
                    }
                }
                u.push(blocks);
            }
        }
        u
    };
    let mut rst = 0u8;
    for (n, unit) in units.iter().enumerate() {
        if restart > 0 && n > 0 && n % restart == 0 {
            bits.restart(rst)?;
            rst = rst.wrapping_add(1);
            for c in &mut f.comps {
                c.dc_pred = 0;
            }
            eobrun = 0;
        }
        for &(ci, bi) in unit {
            let (dct, act) = tables
                .iter()
                .find(|t| t.0 == ci)
                .map(|t| (t.1, t.2))
                .unwrap_or((None, None));
            let c = &mut f.comps[ci];
            if !f.progressive {
                block_baseline(&mut bits, c, bi, dct.unwrap(), act.unwrap())?;
            } else if s.ss == 0 {
                let blk = &mut c.coefs[bi];
                if s.ah == 0 {
                    let t = bits.decode(dct.unwrap())?;
                    c.dc_pred += bits.extend(u32::from(t));
                    blk[0] = (c.dc_pred << s.al) as i16;
                } else if bits.bit() == 1 {
                    blk[0] |= (1i32 << s.al) as i16;
                }
            } else if s.ah == 0 {
                ac_first(&mut bits, &mut c.coefs[bi], s, act.unwrap(), &mut eobrun)?;
            } else {
                ac_refine(&mut bits, &mut c.coefs[bi], s, act.unwrap(), &mut eobrun)?;
            }
        }
    }
    Ok(bits.end())
}

fn block_baseline(bits: &mut Bits<'_>, c: &mut Comp, bi: usize, dct: &Huff, act: &Huff) -> R<()> {
    let t = bits.decode(dct)?;
    c.dc_pred += bits.extend(u32::from(t));
    let blk = &mut c.coefs[bi];
    blk[0] = c.dc_pred as i16;
    let mut k = 1;
    while k < 64 {
        let rs = bits.decode(act)?;
        let (r, sz) = (usize::from(rs >> 4), u32::from(rs & 15));
        if sz == 0 {
            if r == 15 {
                k += 16;
                continue;
            }
            break;
        }
        k += r;
        if k > 63 {
            return Err(bad("coefficient index past 63"));
        }
        blk[NATURAL[k]] = bits.extend(sz) as i16;
        k += 1;
    }
    Ok(())
}

fn ac_first(
    bits: &mut Bits<'_>,
    blk: &mut [i16; 64],
    s: &Scan,
    act: &Huff,
    eobrun: &mut u32,
) -> R<()> {
    if *eobrun > 0 {
        *eobrun -= 1;
        return Ok(());
    }
    let mut k = s.ss;
    while k <= s.se {
        let rs = bits.decode(act)?;
        let (r, sz) = (u32::from(rs >> 4), u32::from(rs & 15));
        if sz != 0 {
            k += r as usize;
            if k > 63 {
                return Err(bad("coefficient index past 63"));
            }
            blk[NATURAL[k]] = (bits.extend(sz) << s.al) as i16;
        } else if r == 15 {
            k += 15;
        } else {
            *eobrun = (1 << r) + bits.bits(r) - 1;
            break;
        }
        k += 1;
    }
    Ok(())
}

fn ac_refine(
    bits: &mut Bits<'_>,
    blk: &mut [i16; 64],
    s: &Scan,
    act: &Huff,
    eobrun: &mut u32,
) -> R<()> {
    let p1 = 1i32 << s.al;
    let m1 = -1i32 << s.al;
    let mut k = s.ss;
    let refine = |bits: &mut Bits<'_>, v: &mut i16| {
        if bits.bit() == 1 && (i32::from(*v) & p1) == 0 {
            *v = if *v >= 0 {
                (i32::from(*v) + p1) as i16
            } else {
                (i32::from(*v) + m1) as i16
            };
        }
    };
    if *eobrun == 0 {
        while k <= s.se {
            let rs = bits.decode(act)?;
            let (mut r, sz) = (i32::from(rs >> 4), u32::from(rs & 15));
            let mut val = 0i32;
            if sz != 0 {
                if sz != 1 {
                    return Err(bad("refinement value of more than 1 bit"));
                }
                val = if bits.bit() == 1 { p1 } else { m1 };
            } else if r != 15 {
                *eobrun = (1 << r) + bits.bits(r as u32);
                break;
            }
            while k <= s.se {
                let v = &mut blk[NATURAL[k]];
                if *v != 0 {
                    refine(bits, v);
                } else {
                    r -= 1;
                    if r < 0 {
                        break;
                    }
                }
                k += 1;
            }
            if val != 0 {
                if k > 63 {
                    return Err(bad("coefficient index past 63"));
                }
                blk[NATURAL[k]] = val as i16;
            }
            k += 1;
        }
    }
    if *eobrun > 0 {
        while k <= s.se {
            let v = &mut blk[NATURAL[k]];
            if *v != 0 {
                refine(bits, v);
            }
            k += 1;
        }
        *eobrun -= 1;
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------------- arithmetic

const CONST_BITS: u32 = 13;
const PASS1_BITS: u32 = 2;
const FIX_0_298631336: i64 = 2446;
const FIX_0_390180644: i64 = 3196;
const FIX_0_541196100: i64 = 4433;
const FIX_0_765366865: i64 = 6270;
const FIX_0_899976223: i64 = 7373;
const FIX_1_175875602: i64 = 9633;
const FIX_1_501321110: i64 = 12299;
const FIX_1_847759065: i64 = 15137;
const FIX_1_961570560: i64 = 16069;
const FIX_2_053119869: i64 = 16819;
const FIX_2_562915447: i64 = 20995;
const FIX_3_072711026: i64 = 25172;

fn descale(x: i64, n: u32) -> i64 {
    (x + (1i64 << (n - 1))) >> n
}

/// libjpeg's post-IDCT range limit: the value is taken mod 1024 as a signed 10-bit number, then `+128` and clamped.
fn range_limit(x: i64) -> u8 {
    let mut v = (x & 1023) as i32;
    if v >= 512 {
        v -= 1024;
    }
    (v + 128).clamp(0, 255) as u8
}

/// The 8-point odd/even butterflies shared by both passes: returns the 8 outputs before descaling, in output order.
fn butterfly(v: [i64; 8], dc_shift: u32) -> [i64; 8] {
    // Even part.
    let (z2, z3) = (v[2], v[6]);
    let z1 = (z2 + z3) * FIX_0_541196100;
    let tmp2 = z1 + z3 * -FIX_1_847759065;
    let tmp3 = z1 + z2 * FIX_0_765366865;
    let tmp0 = (v[0] + v[4]) << dc_shift;
    let tmp1 = (v[0] - v[4]) << dc_shift;
    let (tmp10, tmp13, tmp11, tmp12) = (tmp0 + tmp3, tmp0 - tmp3, tmp1 + tmp2, tmp1 - tmp2);
    // Odd part.
    let (mut t0, mut t1, mut t2, mut t3) = (v[7], v[5], v[3], v[1]);
    let (mut z1, mut z2, mut z3, mut z4) = (t0 + t3, t1 + t2, t0 + t2, t1 + t3);
    let z5 = (z3 + z4) * FIX_1_175875602;
    t0 *= FIX_0_298631336;
    t1 *= FIX_2_053119869;
    t2 *= FIX_3_072711026;
    t3 *= FIX_1_501321110;
    z1 *= -FIX_0_899976223;
    z2 *= -FIX_2_562915447;
    z3 *= -FIX_1_961570560;
    z4 *= -FIX_0_390180644;
    z3 += z5;
    z4 += z5;
    t0 += z1 + z3;
    t1 += z2 + z4;
    t2 += z2 + z3;
    t3 += z1 + z4;
    [
        tmp10 + t3,
        tmp11 + t2,
        tmp12 + t1,
        tmp13 + t0,
        tmp13 - t0,
        tmp12 - t1,
        tmp11 - t2,
        tmp10 - t3,
    ]
}

/// The accurate integer IDCT of one block (`coef` natural order, raw) into `out` 8 × 8 samples.
fn idct_islow(coef: &[i16; 64], quant: &[u16; 64], out: &mut [u8; 64]) {
    let mut ws = [0i32; 64];
    for c in 0..8 {
        // DEQUANTIZE in `int` with libjpeg's 16-bit multiplier type.
        let dq = |r: usize| i32::from(coef[r * 8 + c]) * i32::from(quant[r * 8 + c] as i16);
        if (1..8).all(|r| coef[r * 8 + c] == 0) {
            let dcval = dq(0) << PASS1_BITS;
            for r in 0..8 {
                ws[r * 8 + c] = dcval;
            }
            continue;
        }
        let v: [i64; 8] = std::array::from_fn(|r| i64::from(dq(r)));
        let o = butterfly(v, CONST_BITS);
        for r in 0..8 {
            ws[r * 8 + c] = descale(o[r], CONST_BITS - PASS1_BITS) as i32;
        }
    }
    for r in 0..8 {
        let row = &ws[r * 8..r * 8 + 8];
        if row[1..].iter().all(|&x| x == 0) {
            let dc = range_limit(descale(i64::from(row[0]), PASS1_BITS + 3));
            out[r * 8..r * 8 + 8].fill(dc);
            continue;
        }
        let v: [i64; 8] = std::array::from_fn(|i| i64::from(row[i]));
        let o = butterfly(v, CONST_BITS);
        for i in 0..8 {
            out[r * 8 + i] = range_limit(descale(o[i], CONST_BITS + PASS1_BITS + 3));
        }
    }
}

/// A component's samples, `w × h`, row-major.
struct Plane {
    w: usize,
    h: usize,
    s: Vec<u8>,
}

fn plane(c: &Comp) -> R<Plane> {
    let q = c
        .quant
        .as_ref()
        .ok_or_else(|| bad("a component never appears in a scan"))?;
    let stride = c.bw * 8;
    let mut full = vec![0u8; stride * c.bh * 8];
    let mut blk = [0u8; 64];
    for by in 0..c.bh_real {
        for bx in 0..c.bw_real {
            idct_islow(&c.coefs[by * c.bw + bx], q, &mut blk);
            for r in 0..8 {
                let o = (by * 8 + r) * stride + bx * 8;
                full[o..o + 8].copy_from_slice(&blk[r * 8..r * 8 + 8]);
            }
        }
    }
    let mut s = Vec::with_capacity(c.w * c.hgt);
    for y in 0..c.hgt {
        s.extend_from_slice(&full[y * stride..y * stride + c.w]);
    }
    Ok(Plane {
        w: c.w,
        h: c.hgt,
        s,
    })
}

/// One row of 2× horizontal triangle upsampling (libjpeg `h2v1_fancy_upsample`), `w > 2`.
fn h2v1_row(inp: &[u8], out: &mut [u8]) {
    let w = inp.len();
    let i = |k: usize| i32::from(inp[k]);
    out[0] = inp[0];
    out[1] = ((i(0) * 3 + i(1) + 2) >> 2) as u8;
    for k in 1..w - 1 {
        let v = i(k) * 3;
        out[2 * k] = ((v + i(k - 1) + 1) >> 2) as u8;
        out[2 * k + 1] = ((v + i(k + 1) + 2) >> 2) as u8;
    }
    out[2 * w - 2] = ((i(w - 1) * 3 + i(w - 2) + 1) >> 2) as u8;
    out[2 * w - 1] = inp[w - 1];
}

/// Upsamples a chroma plane to `(w2, h2)` = `(2·w or w, 2·h or h)` as libjpeg-turbo does at its defaults.
fn upsample(p: &Plane, hs: usize, vs: usize) -> Plane {
    let (w, h) = (p.w, p.h);
    let row = |y: usize| &p.s[y * w..(y + 1) * w];
    match (hs, vs) {
        (1, 1) => Plane {
            w,
            h,
            s: p.s.clone(),
        },
        (2, 1) => {
            let mut s = vec![0u8; 2 * w * h];
            for y in 0..h {
                let o = &mut s[y * 2 * w..(y + 1) * 2 * w];
                if w > 2 {
                    h2v1_row(row(y), o);
                } else {
                    for (k, &v) in row(y).iter().enumerate() {
                        o[2 * k] = v;
                        o[2 * k + 1] = v;
                    }
                }
            }
            Plane { w: 2 * w, h, s }
        }
        _ => {
            // (2, 2): `h2v2_fancy_upsample` with the rows above the first and below the last replicated
            // (libjpeg's context rows); `h2v2_upsample` (box) when the plane is at most 2 wide.
            let mut s = vec![0u8; 4 * w * h];
            for y in 0..h {
                for v in 0..2 {
                    let near = row(y);
                    let far = if v == 0 {
                        row(y.saturating_sub(1))
                    } else {
                        row((y + 1).min(h - 1))
                    };
                    let o = &mut s[(2 * y + v) * 2 * w..(2 * y + v + 1) * 2 * w];
                    if w <= 2 {
                        for (k, &x) in near.iter().enumerate() {
                            o[2 * k] = x;
                            o[2 * k + 1] = x;
                        }
                        continue;
                    }
                    let col = |k: usize| i32::from(near[k]) * 3 + i32::from(far[k]);
                    let mut this = col(0);
                    let mut next = col(1);
                    o[0] = ((this * 4 + 8) >> 4) as u8;
                    o[1] = ((this * 3 + next + 7) >> 4) as u8;
                    let mut last = this;
                    this = next;
                    for k in 1..w - 1 {
                        next = col(k + 1);
                        o[2 * k] = ((this * 3 + last + 8) >> 4) as u8;
                        o[2 * k + 1] = ((this * 3 + next + 7) >> 4) as u8;
                        last = this;
                        this = next;
                    }
                    o[2 * w - 2] = ((this * 3 + last + 8) >> 4) as u8;
                    o[2 * w - 1] = ((this * 4 + 7) >> 4) as u8;
                }
            }
            Plane {
                w: 2 * w,
                h: 2 * h,
                s,
            }
        }
    }
}

/// libjpeg's colour tables: `FIX(x) = round(x · 2^16)`.
fn fix(x: f64) -> i64 {
    (x * 65536.0 + 0.5) as i64
}

fn finish(f: Frame, jfif: bool, adobe: Option<u8>) -> R<(u32, u32, Vec<u8>)> {
    let (w, h) = (f.width, f.height);
    let mut rgb = vec![0u8; w * h * 3];
    if f.comps.len() == 1 {
        let p = plane(&f.comps[0])?;
        for y in 0..h {
            for x in 0..w {
                let v = p.s[y * p.w + x];
                rgb[(y * w + x) * 3..(y * w + x) * 3 + 3].fill(v);
            }
        }
        return Ok((h as u32, w as u32, rgb));
    }
    let planes: Vec<Plane> = f
        .comps
        .iter()
        .map(|c| Ok(upsample(&plane(c)?, f.hmax / c.h, f.vmax / c.v)))
        .collect::<R<_>>()?;
    // libjpeg `default_decompress_parms`: JFIF → YCbCr; else Adobe transform 0 → RGB, 1 → YCbCr; else component ids
    // 'R' 'G' 'B' → RGB; else YCbCr.
    let ids: Vec<u8> = f.comps.iter().map(|c| c.id).collect();
    let is_rgb = !jfif
        && match adobe {
            Some(t) => t == 0,
            None => ids == b"RGB",
        };
    let (cr_r, cb_b, cr_g, cb_g): (Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>) = (0..256)
        .map(|i| {
            let x = i - 128i64;
            (
                (fix(1.40200) * x + (1 << 15)) >> 16,
                (fix(1.77200) * x + (1 << 15)) >> 16,
                -fix(0.71414) * x,
                -fix(0.34414) * x + (1 << 15),
            )
        })
        .fold((vec![], vec![], vec![], vec![]), |mut a, t| {
            a.0.push(t.0);
            a.1.push(t.1);
            a.2.push(t.2);
            a.3.push(t.3);
            a
        });
    let clamp = |v: i64| v.clamp(0, 255) as u8;
    for y in 0..h {
        for x in 0..w {
            let at = |k: usize| planes[k].s[y * planes[k].w + x];
            let o = (y * w + x) * 3;
            if is_rgb {
                rgb[o] = at(0);
                rgb[o + 1] = at(1);
                rgb[o + 2] = at(2);
            } else {
                let yy = i64::from(at(0));
                let (cb, cr) = (usize::from(at(1)), usize::from(at(2)));
                rgb[o] = clamp(yy + cr_r[cr]);
                rgb[o + 1] = clamp(yy + ((cb_g[cb] + cr_g[cr]) >> 16));
                rgb[o + 2] = clamp(yy + cb_b[cb]);
            }
        }
    }
    Ok((h as u32, w as u32, rgb))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_limit_wraps_like_the_table() {
        assert_eq!(range_limit(0), 128);
        assert_eq!(range_limit(127), 255);
        assert_eq!(range_limit(128), 255);
        assert_eq!(range_limit(511), 255);
        assert_eq!(range_limit(512), 0);
        assert_eq!(range_limit(-128), 0);
        assert_eq!(range_limit(-129), 0);
        assert_eq!(range_limit(1024 + 5), 133);
    }

    #[test]
    fn colour_constants() {
        assert_eq!(
            [fix(1.40200), fix(1.77200), fix(0.71414), fix(0.34414)],
            [91881, 116130, 46802, 22554]
        );
    }

    #[test]
    fn dc_only_block_is_flat() {
        let mut c = [0i16; 64];
        c[0] = 10;
        let q = [2u16; 64];
        let mut out = [0u8; 64];
        idct_islow(&c, &q, &mut out);
        // DC 20 → 20 / 8 = 2.5 → round → 3 (the shortcut path), centred at 128.
        assert!(out.iter().all(|&v| v == 131), "{out:?}");
    }
}
