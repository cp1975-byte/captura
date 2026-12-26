//! Talks to the child process that holds the TONEX plugin, and puts presets into it.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::host::{read_f32, write_f32};

pub const STOPPED: &str = "Parado.";

pub struct Link {
    child: Child,
    stdin: ChildStdin,
    rx: Receiver<Value>,
    dir: PathBuf,
}

impl Drop for Link {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "{}", json!({"cmd": "quit"}));
        let end = Instant::now() + Duration::from_millis(1500);
        while Instant::now() < end {
            if !matches!(self.child.try_wait(), Ok(None)) {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Link {
    pub fn open(plugin: &Path, background: bool, stop: &AtomicBool) -> Result<Link, String> {
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        Self::open_with(&exe, plugin, background, stop)
    }

    fn open_with(exe: &Path, plugin: &Path, background: bool, stop: &AtomicBool) -> Result<Link, String> {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let n = COUNT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("captura-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).map_err(|e| format!("Não consegui criar uma pasta temporária: {e}"))?;
        let mut c = Command::new(exe);
        c.arg("--host").arg(plugin).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
        if background {
            c.arg("--background");
        }
        {
            use std::os::windows::process::CommandExt;
            c.creation_flags(0x0800_0000); // no console window
        }
        let mut child = c.spawn().map_err(|e| format!("Não consegui abrir o TONEX: {e}"))?;
        let stdin = child.stdin.take().unwrap();
        let out = child.stdout.take().unwrap();
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(out).lines().map_while(Result::ok) {
                // The plugin may print things of its own, only our JSON objects count.
                if let Ok(v @ Value::Object(_)) = serde_json::from_str(&line)
                    && tx.send(v).is_err()
                {
                    break;
                }
            }
        });
        let link = Link { child, stdin, rx, dir };
        let hello = link.wait(Duration::from_secs(90), stop, |v| v.get("ready").is_some() || v.get("fatal").is_some(), &mut |_| {})?;
        match hello.get("fatal") {
            Some(e) => Err(format!("O TONEX não abriu: {}", e.as_str().unwrap_or("motivo desconhecido"))),
            None => Ok(link),
        }
    }

    fn wait(&self, limit: Duration, stop: &AtomicBool, last: impl Fn(&Value) -> bool, progress: &mut dyn FnMut(f32)) -> Result<Value, String> {
        let mut heard = Instant::now();
        loop {
            if stop.load(Ordering::Relaxed) {
                return Err(STOPPED.into());
            }
            match self.rx.recv_timeout(Duration::from_millis(50)) {
                Ok(v) if last(&v) => return Ok(v),
                Ok(v) => {
                    heard = Instant::now();
                    if let Some(p) = v["progress"].as_f64() {
                        progress(p as f32);
                    }
                }
                Err(RecvTimeoutError::Timeout) if heard.elapsed() > limit => {
                    return Err("O TONEX deixou de responder.".into());
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Err("O TONEX fechou-se sem avisar.".into()),
            }
        }
    }

    fn ask(&mut self, c: Value, stop: &AtomicBool, progress: &mut dyn FnMut(f32)) -> Result<Value, String> {
        writeln!(self.stdin, "{c}").map_err(|_| "O TONEX fechou-se sem avisar.".to_string())?;
        let v = self.wait(Duration::from_secs(60), stop, |v| v["done"] == c["cmd"], progress)?;
        match v.get("error") {
            Some(e) => Err(format!("O TONEX respondeu com um erro: {}", e.as_str().unwrap_or("?"))),
            None => Ok(v),
        }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    pub fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    /// Whether the person closed the plugin's window since the last time this was asked.
    pub fn window_closed(&mut self) -> bool {
        self.rx.try_iter().any(|v| v.get("closed").is_some())
    }

    /// Opens (or brings back) the plugin's own window.
    pub fn show(&mut self, stop: &AtomicBool) -> Result<(), String> {
        self.ask(json!({"cmd": "show"}), stop, &mut |_| {}).map(|_| ())
    }

    fn state(&mut self, stop: &AtomicBool) -> Result<Vec<u8>, String> {
        let p = self.file("state");
        self.ask(json!({"cmd": "get_state", "component": p, "controller": self.file("other")}), stop, &mut |_| {})?;
        std::fs::read(p).map_err(|e| e.to_string())
    }

    /// Puts a preset file into the plugin.
    pub fn load(&mut self, preset: &Path, stop: &AtomicBool) -> Result<(), String> {
        let text = text(preset)?;
        // Right after opening, the plugin has no preset yet; give it a moment.
        let mut new = splice(&self.state(stop)?, &text);
        for _ in 0..50 {
            if new.is_ok() {
                break;
            }
            self.ask(json!({"cmd": "idle", "ms": 100}), stop, &mut |_| {})?;
            new = splice(&self.state(stop)?, &text);
        }
        let new = new?;
        let p = self.file("new");
        std::fs::write(&p, new).map_err(|e| e.to_string())?;
        let v = self.ask(json!({"cmd": "set_state", "component": p, "controller": self.file("none")}), stop, &mut |_| {})?;
        if v["accepted"] == false {
            return Err("O TONEX não aceitou este preset.".into());
        }
        Ok(())
    }

    /// Switches off TONEX's own pedals (gate, compressor, modulation, delay, reverb), leaving the capture
    /// alone. Only the copy of the preset in memory changes. True when every pedal was seen switched off,
    /// false when that could not be confirmed.
    pub fn effects_off(&mut self, stop: &AtomicBool) -> Result<bool, String> {
        self.show(stop)?;
        for _ in 0..6 {
            match self.press_pedals(stop) {
                // Done only when a whole round finds nothing left to switch off.
                Ok(0) => return Ok(true),
                Ok(_) => {}
                Err(e) if e == STOPPED || !self.alive() => return Err(e),
                // Right after opening, the window may still be drawing itself.
                Err(_) => self.ask(json!({"cmd": "idle", "ms": 400}), stop, &mut |_| {}).map(|_| ())?,
            }
        }
        Ok(false)
    }

    /// One round over the pedals, the way a person would do it: opens each one in TONEX's window and presses
    /// its footswitch while its light is on. Gives how many presses it took.
    fn press_pedals(&mut self, stop: &AtomicBool) -> Result<usize, String> {
        let mut modules = Vec::new();
        for _ in 0..40 {
            modules = self.look(stop)?.modules();
            if modules.len() >= PEDALS {
                break;
            }
            self.ask(json!({"cmd": "idle", "ms": 100}), stop, &mut |_| {})?;
        }
        let (mut seen, mut pressed) = (0, 0);
        for m in modules {
            self.click((m.0 + m.1) / 2.0, 584.0, stop)?;
            let Some(mut lit) = self.light(m, stop)? else { continue }; // the amp or the cabinet
            for _ in 0..3 {
                if !lit {
                    break;
                }
                self.click(672.0, 356.0, stop)?;
                pressed += 1;
                for _ in 0..8 {
                    lit = self.light(m, stop)?.unwrap_or(true);
                    if !lit {
                        break;
                    }
                }
            }
            if lit {
                return Err("Um dos efeitos do TONEX não se desligou.".into());
            }
            seen += 1;
        }
        if seen == PEDALS { Ok(pressed) } else { Err("Não encontrei todos os efeitos na janela do TONEX.".into()) }
    }

    /// Whether the light of the pedal at `m` is on. `None` when what is there is not one of TONEX's pedals.
    fn light(&mut self, m: (f32, f32), stop: &AtomicBool) -> Result<Option<bool>, String> {
        let mut last = None;
        for _ in 0..12 {
            let p = self.look(stop)?;
            let now = p.chosen(m).then(|| p.pedal_light());
            // Two pictures in a row have to agree, one could be from before the click.
            if now.is_some() && now == last {
                return Ok(now.flatten());
            }
            last = now;
            self.ask(json!({"cmd": "idle", "ms": 60}), stop, &mut |_| {})?;
        }
        Ok(None)
    }

    fn look(&mut self, stop: &AtomicBool) -> Result<Picture, String> {
        let p = self.file("picture");
        let v = self.ask(json!({"cmd": "look", "picture": p}), stop, &mut |_| {})?;
        let dots = std::fs::read(p).map_err(|e| e.to_string())?;
        let (w, h) = (v["w"].as_u64().unwrap_or(0) as usize, v["h"].as_u64().unwrap_or(0) as usize);
        if w < 320 || h < 180 || dots.len() != w * h * 3 {
            return Err("Não consegui ver a janela do TONEX.".into());
        }
        Ok(Picture { w, h, dots })
    }

    /// Clicks at a place given as if the window were 1280 dots wide.
    fn click(&mut self, x: f32, y: f32, stop: &AtomicBool) -> Result<(), String> {
        self.ask(json!({"cmd": "click", "x": x, "y": y, "wait": 120}), stop, &mut |_| {}).map(|_| ())
    }

    /// Plays `x` through the plugin.
    pub fn play(&mut self, x: &[f32], stop: &AtomicBool, progress: &mut dyn FnMut(f32)) -> Result<(Vec<f32>, Vec<f32>), String> {
        let (i, l, r) = (self.file("in"), self.file("left"), self.file("right"));
        write_f32(&i, x).map_err(|e| e.to_string())?;
        self.ask(json!({"cmd": "render", "input": i, "left": l, "right": r}), stop, progress)?;
        Ok((read_f32(&l).map_err(|e| e.to_string())?, read_f32(&r).map_err(|e| e.to_string())?))
    }
}

/// How many pedals TONEX puts around the amp and the cabinet.
const PEDALS: usize = 5;

/// A picture of TONEX's window. Places are given as if it were 1280 dots wide.
struct Picture {
    w: usize,
    h: usize,
    dots: Vec<u8>,
}

impl Picture {
    /// The average colour of a rectangle.
    fn mean(&self, x0: f32, y0: f32, x1: f32, y1: f32) -> [f32; 3] {
        let s = self.w as f32 / 1280.0;
        let at = |v: f32, end: usize| ((v * s).round() as usize).min(end - 1);
        let (x0, y0) = (at(x0, self.w), at(y0, self.h));
        let (x1, y1) = (at(x1, self.w).max(x0 + 1), at(y1, self.h).max(y0 + 1));
        let mut sum = [0.0f32; 3];
        for y in y0..y1 {
            for x in x0..x1 {
                for (c, v) in sum.iter_mut().enumerate() {
                    *v += self.dots[(y * self.w + x) * 3 + c] as f32;
                }
            }
        }
        sum.map(|v| v / ((x1 - x0) * (y1 - y0)) as f32)
    }

    /// Whether anything is drawn in this column of the row of modules.
    fn drawn(&self, x: f32) -> bool {
        (0..8).any(|i| {
            let y = 564.0 + 2.0 * i as f32;
            self.mean(x, y, x + 1.0, y + 1.0).iter().any(|v| *v > 27.0)
        })
    }

    /// Where the modules between IN and OUT start and end. A dark amp can come out in pieces.
    fn modules(&self) -> Vec<(f32, f32)> {
        let mut all: Vec<(f32, f32)> = Vec::new();
        for x in (352..1004).map(|x| x as f32).filter(|x| self.drawn(*x)) {
            match all.last_mut() {
                Some(m) if x - m.1 < 9.0 => m.1 = x,
                _ => all.push((x, x)),
            }
        }
        // Pedals are 46 wide, 52 with the frame around the chosen one.
        all.retain(|m| (40.0..58.0).contains(&(m.1 - m.0)));
        all
    }

    /// Whether the frame of the chosen module is around `m`.
    fn chosen(&self, m: (f32, f32)) -> bool {
        // The middle never moves; the frame lies 25 to 26 dots from it.
        let c = (m.0 + m.1) / 2.0;
        [c - 25.5, c + 24.5].iter().all(|x| self.mean(*x, 570.0, x + 1.5, 580.0).iter().any(|v| *v > 60.0))
    }

    /// The light of the pedal shown large, or `None` when it is not one of TONEX's pedals.
    fn pedal_light(&self) -> Option<bool> {
        let near = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 12.0);
        let pedal = near(self.mean(540.0, 72.0, 570.0, 96.0), [121.0, 105.0, 88.0])
            && near(self.mean(500.0, 215.0, 520.0, 225.0), [185.0, 168.0, 155.0])
            && near(self.mean(478.0, 295.0, 482.0, 305.0), [18.0, 18.0, 18.0]);
        // Dark it is about 30 in every colour; lit it is a strong colour.
        pedal.then(|| self.mean(664.0, 290.0, 680.0, 306.0).iter().any(|v| *v > 70.0))
    }
}

/// Reads a preset file. Says so when it is not one.
pub fn text(preset: &Path) -> Result<Vec<u8>, String> {
    let text = std::fs::read(preset).map_err(|e| format!("Não consegui ler o preset: {e}"))?;
    splice(b"1.\0\0\0\0\0\0\0\0JUCEPrivateData", &text)?;
    Ok(text)
}

fn find(all: &[u8], part: &[u8]) -> Option<usize> {
    all.windows(part.len()).position(|w| w == part)
}

/// The plugin keeps its current preset as text inside its saved state; a preset file is that same text.
fn splice(state: &[u8], preset: &[u8]) -> Result<Vec<u8>, String> {
    let len = preset.iter().rposition(|b| *b != 0).map_or(0, |i| i + 1);
    let text = &preset[..len];
    let digits = text.iter().take_while(|b| b.is_ascii_digit()).count();
    if digits == 0 || digits > 8 || text.get(digits) != Some(&b'.') || !text.is_ascii() {
        return Err("Este ficheiro não parece ser um preset do TONEX (.txp).".into());
    }
    let changed = || "Esta versão do TONEX guarda os presets de outra forma. Usa a janela do TONEX para escolher o som.".to_string();
    let end = find(state, b"\0\0\0\0\0\0\0\0JUCEPrivateData").ok_or_else(changed)?;
    // The text runs back from there to the first byte that is not printable.
    let start = state[..end].iter().rposition(|b| !(0x20..0x7f).contains(b)).map_or(0, |i| i + 1);
    let old = &state[start..end];
    let old = old.iter().take(12).position(|b| *b == b'.').and_then(|dot| {
        let d = old[..dot].iter().rev().take_while(|b| b.is_ascii_digit()).count();
        (d > 0).then_some(start + dot - d)
    });
    let start = old.ok_or_else(changed)?;
    Ok([&state[..start], text, &state[end..]].concat())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splice_swaps_only_the_preset() {
        let state = [b"\x01\x02head\0".as_slice(), b"29832.abc+", b"\0\0\0\0\0\0\0\0JUCEPrivateData\x05"].concat();
        let new = splice(&state, b"29832.XYZ/12\0").unwrap();
        assert_eq!(new, [b"\x01\x02head\0".as_slice(), b"29832.XYZ/12", b"\0\0\0\0\0\0\0\0JUCEPrivateData\x05"].concat());
        assert!(splice(&state, b"PK\x03\x04").is_err());
    }

    /// Needs TONEX: switches the effects off in `CAPTURA_PRESETS` (names or files separated by `;`) and
    /// listens to what is left. The sound is saved in `CAPTURA_OUT` when that is set; with `CAPTURA_VISIBLE`
    /// TONEX's window is shown as it is to the person.
    #[test]
    #[ignore]
    fn effects() {
        let stop = AtomicBool::new(false);
        let s = crate::signal::make(crate::signal::find_official().as_deref());
        let mut link = Link::open_with(Path::new("target/debug/captura.exe"), &crate::library::plugin().unwrap(), std::env::var("CAPTURA_VISIBLE").is_err(), &stop).unwrap();
        let library = crate::library::presets();
        let mut wrong = 0;
        for name in std::env::var("CAPTURA_PRESETS").unwrap().split(';') {
            let path = library.iter().find(|p| p.name == name).map_or(PathBuf::from(name), |p| p.path.clone());
            link.load(&path, &stop).unwrap();
            let off = link.effects_off(&stop);
            let (l, r) = link.play(&s.all, &stop, &mut |_| {}).unwrap();
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            if let Ok(d) = std::env::var("CAPTURA_OUT") {
                let mono: Vec<f32> = l.iter().zip(&r).map(|(l, r)| (l + r) / 2.0).collect();
                write_f32(&Path::new(&d).join(format!("{name}.f32")), &mono).unwrap();
            }
            match crate::signal::listen(&s, &l, &r) {
                Ok(h) => println!("{name:24} {off:?} echo {:5} moving {:5} stereo {:5}", h.echo, h.moving, h.stereo),
                Err(e) => println!("{name:24} {off:?} {e}"),
            }
            wrong += (off != Ok(true)) as usize;
        }
        assert_eq!(wrong, 0);
    }
    /// Needs TONEX: how many presets carry effects, and whether both preset folders sound alike.
    #[test]
    #[ignore]
    fn survey() {
        let stop = AtomicBool::new(false);
        let s = crate::signal::make(crate::signal::find_official().as_deref());
        let mut link = Link::open_with(Path::new("target/debug/captura.exe"), &crate::library::plugin().unwrap(), true, &stop).unwrap();
        let all = crate::library::presets();
        for (i, p) in all.iter().step_by(all.len() / 24).enumerate() {
            link.load(&p.path, &stop).unwrap();
            let (l, r) = link.play(&s.all, &stop, &mut |_| {}).unwrap();
            let h = match crate::signal::listen(&s, &l, &r) {
                Ok(h) => h,
                Err(e) => {
                    println!("{:24} {e}", p.name);
                    continue;
                }
            };
            let mut same = String::new();
            let old = crate::library::documents().join("IK Multimedia/TONEX/Backup/Presets").join(p.path.file_name().unwrap());
            if i < 8 && old.exists() {
                link.load(&old, &stop).unwrap();
                let (l2, _) = link.play(&s.all, &stop, &mut |_| {}).unwrap();
                same = format!("difference to the other folder {:.6}", crate::net::esr(&l2[s.test.clone()], &l[s.test.clone()]));
            }
            println!("{:24} {:20} echo {:5} moving {:5} stereo {:5} {same}", p.name, p.kind, h.echo, h.moving, h.stereo);
        }
    }
}