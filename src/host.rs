//! The child process that holds the plugin. It reads one JSON command per line on stdin and
//! answers with one JSON object per line on stdout.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use windows_sys::Win32::Foundation::*;
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::Storage::Xps::PrintWindow;
use windows_sys::Win32::System::Ole::OleInitialize;
use windows_sys::Win32::UI::WindowsAndMessaging::*;

use crate::vst::{BLOCK, Plugin};

pub const RATE: f64 = 48000.0;

thread_local! {
    static CLOSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SIZED: std::cell::Cell<Option<(i32, i32)>> = const { std::cell::Cell::new(None) };
}

unsafe extern "system" fn wndproc(h: HWND, m: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    match m {
        WM_CLOSE => {
            CLOSED.with(|c| c.set(true));
            0
        }
        WM_SIZE => {
            SIZED.with(|s| s.set(Some(((l & 0xffff) as i32, ((l >> 16) & 0xffff) as i32))));
            0
        }
        _ => unsafe { DefWindowProcW(h, m, w, l) },
    }
}

/// Resizes a window so its inside is exactly w x h.
pub fn size_client(hwnd: isize, w: i32, h: i32) {
    unsafe {
        let hwnd = hwnd as HWND;
        let style = GetWindowLongPtrW(hwnd, GWL_STYLE) as u32;
        let ex = GetWindowLongPtrW(hwnd, GWL_EXSTYLE) as u32;
        let mut r = RECT { left: 0, top: 0, right: w, bottom: h };
        AdjustWindowRectEx(&mut r, style, 0, ex);
        SetWindowPos(
            hwnd,
            ptr::null_mut(),
            0,
            0,
            r.right - r.left,
            r.bottom - r.top,
            SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE,
        );
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

fn make_window(title: &str, background: bool) -> HWND {
    unsafe {
        let class = wide("CapturaPluginWindow");
        let mut wc: WNDCLASSW = std::mem::zeroed();
        wc.lpfnWndProc = Some(wndproc);
        wc.lpszClassName = class.as_ptr();
        wc.hCursor = LoadCursorW(ptr::null_mut(), IDC_ARROW);
        RegisterClassW(&wc);
        CreateWindowExW(
            if background { WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_LAYERED } else { 0 },
            class.as_ptr(),
            wide(title).as_ptr(),
            WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX | WS_CLIPCHILDREN,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            1000,
            700,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null(),
        )
    }
}

fn pump() {
    unsafe {
        let mut msg: MSG = std::mem::zeroed();
        while PeekMessageW(&mut msg, ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

fn say(v: Value) {
    let mut o = std::io::stdout().lock();
    let _ = writeln!(o, "{v}");
    let _ = o.flush();
}

pub fn read_f32(p: &Path) -> std::io::Result<Vec<f32>> {
    Ok(std::fs::read(p)?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}
pub fn write_f32(p: &Path, x: &[f32]) -> std::io::Result<()> {
    std::fs::write(p, x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
}

struct Host {
    plugin: Plugin,
    hwnd: HWND,
    rx: Receiver<Value>,
    background: bool,
}

impl Host {
    /// Keeps the plugin alive between commands: window messages and a little silence.
    fn idle(&self, ms: u64) {
        let end = Instant::now() + Duration::from_millis(ms);
        let (mut l, mut r) = ([0.0; BLOCK], [0.0; BLOCK]);
        loop {
            pump();
            self.plugin.process(&[0.0; BLOCK], &mut l, &mut r);
            if Instant::now() >= end {
                break;
            }
            std::thread::sleep(Duration::from_millis(8));
        }
    }

    fn show(&mut self) -> Result<(i32, i32), String> {
        if self.hwnd.is_null() {
            self.hwnd = make_window(&self.plugin.name, self.background);
            let size = self.plugin.open_view(self.hwnd as isize)?;
            unsafe {
                if self.background {
                    // Practically invisible: the person never needs to see this one.
                    SetLayeredWindowAttributes(self.hwnd, 0, 1, LWA_ALPHA);
                    SetWindowPos(self.hwnd, HWND_BOTTOM, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
                    ShowWindow(self.hwnd, SW_SHOWNOACTIVATE);
                } else {
                    ShowWindow(self.hwnd, SW_SHOW);
                    SetForegroundWindow(self.hwnd);
                }
            }
            return Ok(size);
        }
        unsafe {
            if !self.background {
                ShowWindow(self.hwnd, SW_RESTORE);
                SetForegroundWindow(self.hwnd);
            }
        }
        Ok((0, 0))
    }

    /// The plugin's own window, inside ours.
    fn view(&self) -> Result<HWND, String> {
        let h = if self.hwnd.is_null() { self.hwnd } else { unsafe { GetWindow(self.hwnd, GW_CHILD) } };
        if h.is_null() { Err("no window".into()) } else { Ok(h) }
    }

    /// A picture of the plugin's window, three bytes (red, green, blue) per dot. Works while covered.
    fn look(&self) -> Result<(i32, i32, Vec<u8>), String> {
        unsafe {
            let hwnd = self.view()?;
            let mut r: RECT = std::mem::zeroed();
            GetClientRect(hwnd, &mut r);
            let (w, h) = (r.right, r.bottom);
            if w <= 0 || h <= 0 {
                return Err("empty window".into());
            }
            let screen = GetDC(hwnd);
            let dc = CreateCompatibleDC(screen);
            let bmp = CreateCompatibleBitmap(screen, w, h);
            let old = SelectObject(dc, bmp);
            let ok = PrintWindow(hwnd, dc, 1 | PW_RENDERFULLCONTENT /* client area only */);
            SelectObject(dc, old);
            let mut info: BITMAPINFO = std::mem::zeroed();
            info.bmiHeader.biSize = size_of::<BITMAPINFOHEADER>() as u32;
            info.bmiHeader.biWidth = w;
            info.bmiHeader.biHeight = -h;
            info.bmiHeader.biPlanes = 1;
            info.bmiHeader.biBitCount = 32;
            let mut dots = vec![0u8; (w * h * 4) as usize];
            let lines = GetDIBits(dc, bmp, 0, h as u32, dots.as_mut_ptr().cast(), &mut info, DIB_RGB_COLORS);
            DeleteObject(bmp);
            DeleteDC(dc);
            ReleaseDC(hwnd, screen);
            if ok == 0 || lines != h {
                return Err("no picture".into());
            }
            Ok((w, h, dots.chunks_exact(4).flat_map(|p| [p[2], p[1], p[0]]).collect()))
        }
    }

    /// Clicks inside the plugin's window without touching the person's mouse. The place is given as if
    /// the window were 1280 dots wide.
    fn click(&self, x: f64, y: f64) -> Result<(), String> {
        let hwnd = self.view()?;
        let mut size: RECT = unsafe { std::mem::zeroed() };
        unsafe { GetClientRect(hwnd, &mut size) };
        let scale = size.right as f64 / 1280.0;
        let (x, y) = ((x * scale).round() as i32, (y * scale).round() as i32);
        let at = ((y << 16) | (x & 0xffff)) as LPARAM;
        unsafe {
            // The plugin ignores clicks at places where another window lies on top, so ours has to be
            // on top, with that place on the screen, for the instant of the click.
            let mut was: RECT = std::mem::zeroed();
            GetWindowRect(self.hwnd, &mut was);
            let mut p = POINT { x, y };
            ClientToScreen(hwnd, &mut p);
            let (cx, cy) = (GetSystemMetrics(SM_CXSCREEN) / 2, GetSystemMetrics(SM_CYSCREEN) / 2);
            let quiet = SWP_NOSIZE | SWP_NOACTIVATE;
            let above = GetWindow(self.hwnd, GW_HWNDPREV);
            // A window the person can see only moves when that place is off the screen.
            let seen = !self.background && (0..cx * 2).contains(&p.x) && (0..cy * 2).contains(&p.y);
            let (dx, dy) = if seen { (0, 0) } else { (cx - p.x, cy - p.y) };
            SetWindowPos(self.hwnd, HWND_TOPMOST, was.left + dx, was.top + dy, 0, 0, quiet);
            SendMessageW(hwnd, WM_MOUSEMOVE, 0, at);
            SendMessageW(hwnd, WM_LBUTTONDOWN, 1, at);
            SendMessageW(hwnd, WM_LBUTTONUP, 0, at);
            SetWindowPos(self.hwnd, HWND_NOTOPMOST, was.left, was.top, 0, 0, quiet);
            let back = if self.background { HWND_BOTTOM } else { above };
            if !back.is_null() {
                SetWindowPos(self.hwnd, back, 0, 0, 0, 0, quiet | SWP_NOMOVE);
            }
        }
        Ok(())
    }

    fn render(&self, input: &[f32], report: bool) -> (Vec<f32>, Vec<f32>) {
        let lat = self.plugin.latency();
        let total = input.len() + lat;
        let (mut left, mut right) = (vec![0.0f32; total], vec![0.0f32; total]);
        let mut block = [0.0f32; BLOCK];
        let mut last = Instant::now();
        let mut at = 0;
        while at < total {
            let n = BLOCK.min(total - at);
            for (i, b) in block[..n].iter_mut().enumerate() {
                *b = input.get(at + i).copied().unwrap_or(0.0);
            }
            self.plugin.process(&block[..n], &mut left[at..at + n], &mut right[at..at + n]);
            at += n;
            if last.elapsed() > Duration::from_millis(100) {
                pump();
                if report {
                    say(json!({"progress": at as f64 / total as f64}));
                }
                last = Instant::now();
            }
        }
        left.drain(..lat);
        right.drain(..lat);
        (left, right)
    }

    fn command(&mut self, c: &Value) -> Result<Value, String> {
        let path = |k: &str| c[k].as_str().map(PathBuf::from).ok_or(format!("missing {k}"));
        match c["cmd"].as_str().unwrap_or("") {
            "show" => {
                let (w, h) = self.show()?;
                Ok(json!({"w": w, "h": h}))
            }
            "params" => Ok(json!({"params": self.plugin.params().iter().map(|p| {
                let v = self.plugin.get(p.id);
                json!({"id": p.id, "name": p.name, "steps": p.steps, "flags": p.flags, "value": v, "text": self.plugin.text(p.id, v)})
            }).collect::<Vec<_>>()})),
            "set" => {
                self.plugin.set(c["id"].as_u64().unwrap_or(0) as u32, c["value"].as_f64().unwrap_or(0.0));
                self.idle(c["wait"].as_u64().unwrap_or(50));
                Ok(json!({}))
            }
            "idle" => {
                self.idle(c["ms"].as_u64().unwrap_or(200));
                Ok(json!({}))
            }
            "look" => {
                let (w, h, dots) = self.look()?;
                std::fs::write(path("picture")?, &dots).map_err(|e| e.to_string())?;
                Ok(json!({"w": w, "h": h}))
            }
            "click" => {
                self.click(c["x"].as_f64().unwrap_or(0.0), c["y"].as_f64().unwrap_or(0.0))?;
                self.idle(c["wait"].as_u64().unwrap_or(50));
                Ok(json!({}))
            }
            "get_state" => {
                let (a, b) = self.plugin.state();
                std::fs::write(path("component")?, &a).map_err(|e| e.to_string())?;
                std::fs::write(path("controller")?, &b).map_err(|e| e.to_string())?;
                Ok(json!({"component": a.len(), "controller": b.len()}))
            }
            "set_state" => {
                let a = std::fs::read(path("component")?).map_err(|e| e.to_string())?;
                let b = std::fs::read(path("controller")?).unwrap_or_default();
                let ok = self.plugin.set_state(a, b);
                self.idle(300);
                Ok(json!({"accepted": ok}))
            }
            "render" => {
                let input = read_f32(&path("input")?).map_err(|e| e.to_string())?;
                let (l, r) = self.render(&input, true);
                write_f32(&path("left")?, &l).map_err(|e| e.to_string())?;
                write_f32(&path("right")?, &r).map_err(|e| e.to_string())?;
                Ok(json!({"latency": self.plugin.latency()}))
            }
            other => Err(format!("unknown command {other}")),
        }
    }

    fn run(mut self) {
        loop {
            match self.rx.recv_timeout(Duration::from_millis(5)) {
                Ok(c) if c["cmd"] == "quit" => break,
                Ok(c) => match self.command(&c) {
                    Ok(mut v) => {
                        v["done"] = c["cmd"].clone();
                        say(v);
                    }
                    Err(e) => say(json!({"done": c["cmd"], "error": e})),
                },
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(_) => break,
            }
            self.idle(0);
            if let Some((w, h)) = SIZED.with(|s| s.take()) {
                self.plugin.view_resized(w, h);
            }
            if CLOSED.with(|c| c.take()) && !self.hwnd.is_null() {
                self.plugin.close_view();
                unsafe { DestroyWindow(self.hwnd) };
                self.hwnd = ptr::null_mut();
                say(json!({"closed": true}));
            }
        }
        self.plugin.close_view();
        // Some plugins hang while shutting down; leaving at once is safe, everything is already saved.
        std::process::exit(0);
    }
}

pub fn main(path: &Path, background: bool) {
    unsafe { OleInitialize(ptr::null()) };
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            if let Ok(v) = serde_json::from_str::<Value>(&line) {
                if tx.send(v).is_err() {
                    break;
                }
            }
        }
    });
    match Plugin::load(path, RATE) {
        Ok(plugin) => {
            say(json!({"ready": plugin.name, "latency": plugin.latency()}));
            Host { plugin, hwnd: ptr::null_mut(), rx, background }.run();
        }
        Err(e) => {
            say(json!({"fatal": e}));
            std::process::exit(1);
        }
    }
}
