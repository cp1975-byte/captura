//! From "what the sound did to the test signal" to a finished .nam file.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Value, json};

use crate::gpu::Teacher;
use crate::net::{Plan, Shape};
use crate::signal::{self, Heard, RATE, Signal};
use crate::tonex::STOPPED;

/// What is written inside the file about the sound.
#[derive(Clone, Default)]
pub struct About {
    pub name: String,
    pub gear: String,
    pub gear_type: Option<&'static str>,
    pub tone_type: Option<&'static str>,
}

pub struct Outcome {
    pub path: PathBuf,
    /// 0 = identical.
    pub error: f32,
}

/// Learns the sound and saves it. `tell` gets how far it is (0 to 1) and the best error so far.
pub fn convert(teacher: &mut Teacher, s: &Signal, heard: &Heard, about: &About, folder: &Path, steps: usize, stop: &AtomicBool, mut tell: impl FnMut(f32, f32)) -> Result<Outcome, String> {
    let shape = Shape::standard();
    let plan = Plan::new(steps);
    let test = (&s.all[s.test.clone()], &heard.mono[s.test.clone()]);
    let learned = teacher.train(&shape, &s.all[..s.learn], &heard.mono[..s.learn], test, &plan, |r| {
        tell(r.step as f32 / steps as f32, r.error);
        !stop.load(Ordering::Relaxed)
    });
    let Some((w, gain, error)) = learned else {
        return Err(if stop.load(Ordering::Relaxed) { STOPPED } else { "Não consegui aprender este som." }.into());
    };
    let loud = shape.play(&w, &signal::noise(), plan.threads);
    let loudness = signal::loudness(&loud.iter().map(|v| v * gain).collect::<Vec<_>>());
    let meta = metadata(about, loudness);
    let file = shape.nam(&w, gain, RATE as f64, meta);
    let path = free_name(folder, &about.name);
    save(&path, &file)?;
    Ok(Outcome { path, error })
}

fn metadata(a: &About, loudness: f64) -> Value {
    let t = unsafe {
        let mut t = std::mem::zeroed();
        windows_sys::Win32::System::SystemInformation::GetLocalTime(&mut t);
        t
    };
    let mut m = json!({
        "date": {"year": t.wYear, "month": t.wMonth, "day": t.wDay, "hour": t.wHour, "minute": t.wMinute, "second": t.wSecond},
        "loudness": loudness,
        "name": a.name,
    });
    if !a.gear.is_empty() {
        m["gear_model"] = json!(a.gear);
    }
    if let Some(g) = a.gear_type {
        m["gear_type"] = json!(g);
    }
    if let Some(g) = a.tone_type {
        m["tone_type"] = json!(g);
    }
    m
}

/// Written next to the final place first, so a half-written file is never left behind.
fn save(path: &Path, v: &Value) -> Result<(), String> {
    let part = path.with_extension("nam.part");
    std::fs::write(&part, v.to_string())
        .and_then(|_| std::fs::rename(&part, path))
        .map_err(|e| format!("Não consegui gravar na pasta escolhida: {e}"))
}

pub fn safe_name(name: &str) -> String {
    let s: String = name.chars().map(|c| if c.is_control() || r#"<>:"/\|?*"#.contains(c) { '-' } else { c }).collect();
    let s: String = s.trim().trim_end_matches('.').chars().take(120).collect();
    let stem = s.split('.').next().unwrap_or("").trim().to_uppercase();
    let numbered = stem.len() == 4 && (stem.starts_with("COM") || stem.starts_with("LPT"));
    if s.trim().is_empty() {
        "Som".into()
    } else if numbered || ["CON", "PRN", "AUX", "NUL"].contains(&stem.as_str()) {
        format!("{} -", s.trim())
    } else {
        s.trim().into()
    }
}

/// Never writes over a file that is already there.
fn free_name(folder: &Path, name: &str) -> PathBuf {
    (1..).map(|n| nth_name(folder, name, n)).find(|p| !p.exists()).unwrap()
}

/// Where the nth sound with this name goes.
pub fn nth_name(folder: &Path, name: &str, n: usize) -> PathBuf {
    let base = safe_name(name);
    folder.join(if n < 2 { format!("{base}.nam") } else { format!("{base} ({n}).nam") })
}

#[cfg(test)]
mod tests {
    #[test]
    fn names_work_as_files() {
        assert_eq!(super::safe_name("AC/DC: Live?"), "AC-DC- Live-");
        assert_eq!(super::safe_name("  ... "), "Som");
        assert_eq!(super::safe_name("con"), "con -");
    }
}
