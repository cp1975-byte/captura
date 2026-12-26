//! Reading and writing WAV files.

use std::path::Path;

/// Writes one channel as 24-bit.
pub fn write(path: &Path, rate: u32, x: &[f32]) -> std::io::Result<()> {
    let size = (x.len() * 3) as u32;
    let mut o = Vec::with_capacity(size as usize + 46);
    o.extend(b"RIFF");
    o.extend((36 + size + (size & 1)).to_le_bytes());
    o.extend(b"WAVEfmt ");
    o.extend(16u32.to_le_bytes());
    o.extend(1u16.to_le_bytes());
    o.extend(1u16.to_le_bytes());
    o.extend(rate.to_le_bytes());
    o.extend((rate * 3).to_le_bytes());
    o.extend(3u16.to_le_bytes());
    o.extend(24u16.to_le_bytes());
    o.extend(b"data");
    o.extend(size.to_le_bytes());
    for v in x {
        let i = (v.clamp(-1.0, 1.0) as f64 * 8388607.0).round() as i32;
        o.extend(&i.to_le_bytes()[..3]);
    }
    if size & 1 == 1 {
        o.push(0);
    }
    std::fs::write(path, o)
}

/// Reads any common WAV file: (rate, one list per channel).
pub fn read(path: &Path) -> Result<(u32, Vec<Vec<f32>>), String> {
    let bad = || "Este ficheiro não é um WAV que eu consiga ler.".to_string();
    let d = std::fs::read(path).map_err(|e| format!("Não consegui abrir o WAV: {e}"))?;
    if d.len() < 12 || &d[..4] != b"RIFF" || &d[8..12] != b"WAVE" {
        return Err(bad());
    }
    let u16at = |b: &[u8], i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
    let u32at = |b: &[u8], i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let mut at = 12;
    let mut format = None;
    while at + 8 <= d.len() {
        let size = u32at(&d, at + 4) as usize;
        let body = &d[at + 8..(at + 8).saturating_add(size).min(d.len())];
        match &d[at..at + 4] {
            b"fmt " if body.len() >= 16 => {
                let mut kind = u16at(body, 0);
                if kind == 0xfffe && body.len() >= 26 {
                    kind = u16at(body, 24);
                }
                format = Some((kind, u16at(body, 2) as usize, u32at(body, 4), u16at(body, 14) as usize / 8));
            }
            b"data" => {
                let (kind, channels, rate, bytes) = format.ok_or_else(bad)?;
                let one: fn(&[u8]) -> f32 = match (kind, bytes) {
                    (1, 2) => |b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0,
                    (1, 3) => |b| (i32::from_le_bytes([0, b[0], b[1], b[2]]) as f64 / 2147483648.0) as f32,
                    (1, 4) => |b| (i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64 / 2147483648.0) as f32,
                    (3, 4) => |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                    (3, 8) => |b| f64::from_le_bytes(b.try_into().unwrap()) as f32,
                    _ => return Err(bad()),
                };
                if channels == 0 {
                    return Err(bad());
                }
                let mut out = vec![Vec::new(); channels];
                for frame in body.chunks_exact(bytes * channels) {
                    for (c, b) in frame.chunks_exact(bytes).enumerate() {
                        out[c].push(one(b));
                    }
                }
                return Ok((rate, out));
            }
            _ => {}
        }
        at = at.saturating_add(8).saturating_add(size).saturating_add(size & 1);
    }
    Err(bad())
}

#[cfg(test)]
mod tests {
    #[test]
    fn round_trip() {
        let p = std::env::temp_dir().join(format!("captura-wav-test-{}.wav", std::process::id()));
        let x: Vec<f32> = (0..1001).map(|i| (i as f32 * 0.1).sin() * 0.7).collect();
        super::write(&p, 48000, &x).unwrap();
        let (rate, c) = super::read(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        assert_eq!((rate, c.len(), c[0].len()), (48000, 1, x.len()));
        assert!(c[0].iter().zip(&x).all(|(a, b)| (a - b).abs() < 1e-6));
    }
}
