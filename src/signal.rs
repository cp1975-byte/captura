//! The test signal that is played through the sound being converted, plus the measurements made on
//! what comes back.

use crate::math::Rng;
use crate::net::esr;
use std::path::{Path, PathBuf};

pub const RATE: usize = 48000;
const SECOND: usize = RATE;

/// The test signal and where each part of it is.
pub struct Signal {
    pub all: Vec<f32>,
    /// Up to here it is used for learning.
    pub learn: usize,
    /// A piece the network never learns from, used to measure the result.
    pub test: std::ops::Range<usize>,
    /// Silence after the test piece, where echoes and reverbs show up.
    pub silence: std::ops::Range<usize>,
    /// The start of the test piece played again, to see if the sound changes by itself.
    pub again: std::ops::Range<usize>,
    /// Whether NAM's own test signal is part of it.
    pub official: bool,
}

const CLICK: usize = SECOND / 2;

/// NAM's own test signal: 190 seconds, with the same 9 seconds of guitar at both ends.
const OFFICIAL: usize = 190 * SECOND;
const ENDS: usize = 9 * SECOND;

/// Reads NAM's own test signal, making sure that is what it is.
pub fn official(path: &Path) -> Result<Vec<f32>, String> {
    let (rate, mut c) = crate::wav::read(path)?;
    let fits = rate as usize == RATE && c.len() == 1 && c[0].len() == OFFICIAL;
    if !fits || c[0][..ENDS] != c[0][OFFICIAL - ENDS..] {
        return Err("Este ficheiro não é o sinal de teste do NAM. Procura o input.wav que se descarrega na página do NAM.".into());
    }
    Ok(c.remove(0))
}

/// Where the app keeps its copy of NAM's signal.
pub fn official_place() -> Option<PathBuf> {
    Some(PathBuf::from(std::env::var_os("APPDATA")?).join("Captura").join("input.wav"))
}

/// Looks for NAM's signal in the app's own place, and next to the program or above it.
pub fn find_official() -> Option<Vec<f32>> {
    let program = std::env::current_exe().ok()?;
    let near = program.ancestors().skip(1).take(4).map(|d| d.join("input.wav"));
    official_place().into_iter().chain(near).filter(|p| p.is_file()).find_map(|p| official(&p).ok())
}

/// The app's own sounds, joined with NAM's test signal when there is one. The own ones cover every
/// level and pitch; NAM's has real guitar, which is what counts in the end.
pub fn make(nam: Option<&[f32]>) -> Signal {
    let mut rng = Rng::new(2024);
    let mut all = vec![0.0; SECOND];
    // Two clicks, to line up recordings made in another program.
    all[CLICK] = 0.9;
    all[CLICK + 4800] = -0.9;

    // Rising tones, quiet to loud.
    for level in [0.03, 0.15, 0.5, 0.95] {
        let n = 3 * SECOND;
        let (low, high) = (20.0f64, 20000.0f64);
        let k = (high / low).ln();
        for i in 0..n {
            let t = i as f64 / n as f64;
            let phase = std::f64::consts::TAU * low * (n as f64 / RATE as f64) / k * ((k * t).exp() - 1.0);
            let edge = (i.min(n - i) as f32 / 480.0).min(1.0);
            all.push(phase.sin() as f32 * level * edge);
        }
    }

    // Short bursts of noise at every level, from hardly audible to full.
    let mut soft = 0.0;
    for _ in 0..44 {
        let n = RATE / 4;
        let level = 10f32.powf(rng.range(-55.0, -9.0) / 20.0);
        let dark = rng.range(0.0, 0.95);
        for i in 0..n {
            soft += (1.0 - dark) * (rng.gauss() - soft);
            let edge = (i.min(n - i) as f32 / 96.0).min(1.0);
            let make_up = ((1.0 + dark) / (1.0 - dark)).sqrt();
            all.push((soft * level * make_up * edge).clamp(-1.0, 1.0));
        }
    }

    playing(&mut rng, 52, &mut all);
    if let Some(o) = nam {
        all.extend(&o[ENDS + SECOND..o.len() - ENDS]);
    }
    let learn = all.len();
    all.extend(std::iter::repeat_n(0.0, SECOND / 4));
    let test_at = all.len();
    match nam {
        Some(o) => all.extend(&o[o.len() - ENDS..]),
        None => playing(&mut Rng::new(77), 9, &mut all),
    }
    let test = test_at..all.len();
    all.extend(std::iter::repeat_n(0.0, 5 * SECOND / 2));
    let silence = test.end..all.len();
    // An odd gap, so a steady wobble is unlikely to land on the same spot twice.
    all.extend(std::iter::repeat_n(0.0, 6131));
    let again = all.len()..all.len() + 2 * SECOND;
    all.extend_from_within(test_at..test_at + 2 * SECOND);
    Signal { all, learn, test, silence, again, official: nam.is_some() }
}

/// Something close to a guitar or bass being played: single notes, chords and muted chugs.
fn playing(rng: &mut Rng, seconds: usize, out: &mut Vec<f32>) {
    let from = out.len();
    let total = seconds * SECOND;
    out.resize(from + total, 0.0);
    let mix = &mut out[from..];
    let mut at = 0;
    while at < total {
        // A phrase has one style and one loudness.
        let style = rng.below(5);
        let peak = 10f32.powf(rng.range(-26.0, 0.0) / 20.0);
        let phrase = (rng.range(1.2, 2.6) * RATE as f32) as usize;
        let end = (at + phrase).min(total);
        let mut piece = vec![0.0f32; end - at];
        let root = if style == 4 { rng.range(28.0, 45.0) } else { rng.range(38.0, 64.0) }.round();
        let mut t = 0;
        while t < piece.len() {
            let (notes, gap, ring): (&[f32], f32, f32) = match style {
                0 => (&[0.0], rng.range(0.12, 0.45), 1.0),
                1 => (&[0.0, 7.0, 12.0], rng.range(0.25, 0.7), 1.0),
                2 => (&[0.0, 7.0], rng.range(0.09, 0.2), 0.12),
                3 => (&[0.0, 7.0, 12.0, 16.0, 19.0, 24.0], rng.range(0.6, 1.3), 1.5),
                _ => (&[0.0], rng.range(0.2, 0.6), 1.0),
            };
            let shift = if style == 3 { 0.0 } else { [0.0, 0.0, 3.0, 5.0, 7.0, 10.0, 12.0][rng.below(7)] };
            let hit = rng.range(0.35, 1.0);
            for (i, n) in notes.iter().enumerate() {
                let strum = i * rng.range(60.0, 500.0) as usize;
                let pitch = 440.0 * 2f32.powf((root + shift + n - 69.0 + rng.range(-0.08, 0.08)) / 12.0);
                if t + strum < piece.len() {
                    string(rng, pitch, hit, ring, &mut piece[t + strum..]);
                }
            }
            t += (gap * RATE as f32) as usize;
        }
        let top = piece.iter().fold(1e-6f32, |a, v| a.max(v.abs()));
        let n = piece.len();
        for (i, v) in piece.iter().enumerate() {
            let edge = (i.min(n - i) as f32 / 240.0).min(1.0);
            mix[at + i] = v / top * peak * edge;
        }
        at = end;
    }
}

/// One plucked string (a noise burst going round a delay line that slowly dulls it).
fn string(rng: &mut Rng, pitch: f32, hit: f32, ring: f32, out: &mut [f32]) {
    let period = RATE as f32 / pitch - 0.5;
    let n = period as usize;
    let part = period - n as f32;
    let len = n + 2;
    let mut line = vec![0.0f32; len];
    let bright = rng.range(0.25, 0.9);
    let mut soft = 0.0;
    for v in &mut line {
        soft += bright * (rng.range(-1.0, 1.0) - soft);
        *v = soft;
    }
    let mean = line.iter().sum::<f32>() / len as f32;
    line.iter_mut().for_each(|v| *v -= mean);
    let pick = ((n as f32 * rng.range(0.08, 0.4)) as usize).max(1);
    // How much is left after each trip round the string.
    let keep = (-1.0 / (pitch * 0.8 * ring)).exp();
    let mut last = 0.0;
    let mut pos = 0;
    for o in out.iter_mut().take((ring * 3.0 * RATE as f32) as usize) {
        let a = line[(pos + len - n) % len];
        let b = line[(pos + len - n - 1) % len];
        let v = a + (b - a) * part;
        let new = keep * 0.5 * (v + last);
        last = v;
        line[pos] = new;
        *o += hit * (new - line[(pos + len - pick.min(n)) % len]);
        pos = (pos + 1) % len;
    }
}

fn power(x: &[f32]) -> f64 {
    x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len().max(1) as f64
}

pub fn db(p: f64) -> f64 {
    10.0 * p.max(1e-20).log10()
}

/// What came back from the plugin, checked and turned into one channel.
pub struct Heard {
    pub mono: Vec<f32>,
    /// Sound goes on after the playing stops (echo or reverb).
    pub echo: bool,
    /// The same playing sounds different the second time (chorus, tremolo..).
    pub moving: bool,
    /// Left and right are different.
    pub stereo: bool,
}

pub fn listen(s: &Signal, left: &[f32], right: &[f32]) -> Result<Heard, String> {
    if left.len() < s.all.len() || right.len() < s.all.len() {
        return Err("A gravação é mais curta do que o sinal de teste. Grava o sinal até ao fim.".into());
    }
    let mono: Vec<f32> = left[..s.all.len()].iter().zip(right).map(|(a, b)| (a + b) * 0.5).collect();
    if mono.iter().any(|v| !v.is_finite()) {
        return Err("O TONEX devolveu um som inválido.".into());
    }
    let loud = power(&mono[s.test.clone()]);
    if db(loud) < -75.0 {
        return Err("Não saiu som nenhum. Confirma que este preset toca no TONEX.".into());
    }
    // Skip the first 0.2 s: speakers and amps also take a moment to go quiet.
    let after = &mono[s.silence.start + RATE / 5..s.silence.end];
    // What is there even with nothing playing (hiss) does not count.
    let hiss = power(&after[after.len() - RATE / 5..]);
    let tail = power(&after[..RATE]) - hiss;
    let first = &mono[s.test.start + RATE / 5..s.test.start + s.again.len()];
    let second = &mono[s.again.start + RATE / 5..s.again.end];
    Ok(Heard {
        echo: db(tail) > db(loud) - 45.0,
        moving: esr(second, first) > 0.01,
        stereo: esr(&right[s.test.clone()], &left[s.test.clone()]) > 0.01,
        mono,
    })
}

/// How loud each 5 ms is, in decibels down to 60 below the loudest.
fn outline(x: &[f32]) -> Vec<f64> {
    let p: Vec<f64> = x.chunks_exact(STEP).map(power).collect();
    let floor = p.iter().fold(1e-12, |a: f64, v| a.max(*v)) * 1e-6;
    p.iter().map(|v| db(v.max(floor))).collect()
}

const STEP: usize = RATE / 200;

/// How alike two outlines are, from -1 to 1.
fn alike(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (ma, mb) = (a[..n].iter().sum::<f64>() / n as f64, b[..n].iter().sum::<f64>() / n as f64);
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in a[..n].iter().zip(b) {
        let (x, y) = (x - ma, y - mb);
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    ab / (aa * bb).sqrt().max(1e-9)
}

/// Lines a recording up with the test signal: roughly by its rises and falls, then exactly by the first click.
pub fn line_up(s: &Signal, rec: &mut Vec<Vec<f32>>) -> Result<(), String> {
    let x = &rec[0];
    if x.len() < s.all.len() / 2 {
        return Err("A gravação é mais curta do que o sinal de teste. Grava o sinal até ao fim.".into());
    }
    let (want, got) = (outline(&s.all), outline(x));
    // From half a second early to five seconds late.
    let (likeness, late) = (-100isize..=1000)
        .map(|d| (alike(&want[(-d).max(0) as usize..], &got[d.max(0) as usize..]), d))
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap();
    // Real recordings reach 0.4 even with a lot of gain, other sounds stay near 0.1.
    if likeness < 0.25 {
        return Err("Isto não parece ser a gravação do sinal de teste, ou começa muito antes ou depois dele.".into());
    }
    // With a lot of gain the rough guess can be some 40 ms off; the second click is 100 ms after the first.
    let near = CLICK as isize + late * STEP as isize;
    let from = (near - 4000).max(0) as usize;
    let click = &x[from..(near + 4000).max(0) as usize];
    let top = click.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    if top < 1e-5 {
        return Err("Não encontrei o clique do início do sinal de teste. Grava desde o princípio do ficheiro.".into());
    }
    let first = from + click.iter().position(|v| v.abs() > top * 0.2).unwrap_or(0);
    // Programs that make up for the plugin's delay are already in place; a speaker may add a little.
    let shift = match first as isize - CLICK as isize {
        0..=64 => 0,
        late => late - 2,
    };
    for c in rec {
        if shift > 0 {
            c.drain(..shift as usize);
        } else {
            c.splice(..0, std::iter::repeat_n(0.0, -shift as usize));
        }
        // A few missing samples at the very end are only silence or the repeated piece.
        if c.len() < s.all.len() && c.len() + RATE / 10 >= s.all.len() {
            c.resize(s.all.len(), 0.0);
        }
    }
    Ok(())
}

/// One second of noise shaped and set as loud as the one NAM measures loudness with. NAM's own noise is
/// not copied: the level comes from 54 captures made by NAM, whose stored loudness this gives back
/// within about half a decibel.
pub fn noise() -> Vec<f32> {
    let mut rng = Rng::new(9);
    let mut p = [0.0f64; 3];
    let raw: Vec<f64> = (0..RATE)
        .map(|_| {
            let w = rng.gauss() as f64;
            p[0] = 0.99765 * p[0] + w * 0.0990460;
            p[1] = 0.96300 * p[1] + w * 0.2965164;
            p[2] = 0.57000 * p[2] + w * 1.0526913;
            p.iter().sum::<f64>() + w * 0.1848
        })
        .collect();
    let rms = (raw.iter().map(|v| v * v).sum::<f64>() / raw.len() as f64).sqrt();
    let gain = 10f64.powf(-17.0 / 20.0) / rms;
    raw.iter().map(|v| (v * gain) as f32).collect()
}

/// Loudness in dB of what the network makes of `noise`; the player uses it to even out the volume.
pub fn loudness(y: &[f32]) -> f64 {
    // The first moments are the network still filling up.
    db(power(&y[RATE * 3 / 100..]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signal_is_sane() {
        let nam = stand_in();
        for s in [make(None), make(Some(&nam))] {
            assert!(s.all.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
            assert!(db(power(&s.all[s.test.clone()])) > -40.0);
            assert!(s.all[s.silence.clone()].iter().all(|v| *v == 0.0));
            assert!(s.all[s.again.clone()] == s.all[s.test.start..s.test.start + s.again.len()]);
            assert!(!s.official || s.all[s.test.clone()] == nam[..ENDS]);
            println!("{} s", s.all.len() as f32 / RATE as f32);
        }
    }

    /// Shaped like NAM's signal, which is not ours to hand out.
    fn stand_in() -> Vec<f32> {
        let mut o = vec![];
        playing(&mut Rng::new(5), 9, &mut o);
        o.resize(ENDS, 0.0);
        let ends = o.clone();
        o.resize(ENDS + SECOND, 0.0);
        playing(&mut Rng::new(6), 171, &mut o);
        o.resize(OFFICIAL - ENDS, 0.0);
        o.extend(ends);
        o
    }

    #[test]
    fn knows_the_official_signal() {
        let dir = std::env::temp_dir().join(format!("captura-{}-official", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (good, bad) = (dir.join("good.wav"), dir.join("bad.wav"));
        let o = stand_in();
        crate::wav::write(&good, RATE as u32, &o).unwrap();
        crate::wav::write(&bad, RATE as u32, &o[1..]).unwrap();
        let (good, bad) = (official(&good), official(&bad));
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(good.unwrap().len(), OFFICIAL);
        assert!(bad.is_err());
    }

    #[test]
    fn hears_echo_and_stereo() {
        let s = make(None);
        let plain = listen(&s, &s.all, &s.all).unwrap();
        assert!(!plain.echo && !plain.moving && !plain.stereo);
        let mut wet = s.all.clone();
        for i in 20000..wet.len() {
            wet[i] += 0.4 * wet[i - 20000];
        }
        let h = listen(&s, &wet, &s.all).unwrap();
        assert!(h.echo && h.stereo);
    }

    #[test]
    fn lines_up_late_and_early_recordings() {
        let s = make(Some(&stand_in()));
        for shift in [700isize, -300, 24000, 200000, -20000] {
            let mut r = s.all.clone();
            if shift > 0 {
                r.splice(..0, vec![0.0; shift as usize]);
            } else {
                r.drain(..-shift as usize);
            }
            let mut rec = vec![r];
            line_up(&s, &mut rec).unwrap();
            assert!(rec[0][2..s.learn] == s.all[..s.learn - 2]);
        }
        let mut other = vec![s.all.iter().rev().copied().collect()];
        assert!(line_up(&s, &mut other).is_err());
    }
}
