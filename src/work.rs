//! The queue of conversions and the open TONEX window, each on its own thread.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, SyncSender, channel, sync_channel};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::convert::{About, convert};
use crate::gpu::Teacher;
use crate::signal::{self, Heard, Signal};
use crate::tonex::{Link, STOPPED};

pub enum Source {
    /// A preset file, still to be played through TONEX.
    Preset(PathBuf),
    /// Sound that already went through it.
    Recorded(Sound),
}

/// What came out of TONEX, ready to be learned.
pub struct Sound {
    /// What was played through it.
    signal: Arc<Signal>,
    left: Vec<f32>,
    right: Vec<f32>,
    /// Whether TONEX's effects were seen switched off.
    bare: bool,
}

#[derive(Clone, PartialEq)]
pub enum State {
    Waiting,
    Opening,
    Recording(f32),
    /// Recorded, while the one before is still being learned.
    Recorded,
    Learning,
    Done { path: PathBuf, error: f32 },
    Failed(String),
    Stopped,
}

impl State {
    pub fn over(&self) -> bool {
        matches!(self, State::Done { .. } | State::Failed(_) | State::Stopped)
    }
}

/// What the file cannot hold.
#[derive(Clone, Copy, Default)]
pub struct Lost {
    pub echo: bool,
    pub moving: bool,
    pub stereo: bool,
    /// TONEX's effects could not be confirmed as switched off.
    pub unsure: bool,
}

pub struct Job {
    pub id: u64,
    pub about: About,
    source: Option<Source>,
    steps: usize,
    folder: PathBuf,
    pub state: State,
    /// How much has been learned, 0 to 1.
    pub at: f32,
    /// (how far, error) each time the error got smaller.
    pub curve: Vec<(f32, f32)>,
    pub lost: Lost,
    learning_since: Option<Instant>,
    stop: Arc<AtomicBool>,
}

impl Job {
    /// Seconds of learning still to do.
    fn to_learn(&self, pace: f32) -> f32 {
        match (&self.state, self.learning_since) {
            (s, _) if s.over() => 0.0,
            (State::Learning, Some(t)) if self.at > 0.03 => t.elapsed().as_secs_f32() / self.at * (1.0 - self.at),
            _ => self.steps as f32 * pace * (1.0 - self.at),
        }
    }

    /// Seconds of recording still to do. `setup`: how long one takes with TONEX already open.
    fn to_record(&self, setup: f32) -> f32 {
        match &self.state {
            State::Opening => OPENING + setup,
            State::Waiting if matches!(self.source, Some(Source::Preset(_))) => setup,
            State::Recording(p) => setup * (1.0 - p),
            _ => 0.0,
        }
    }

    pub fn left(&self, pace: f32) -> Duration {
        Duration::from_secs_f32(self.to_learn(pace))
    }
}
/// The TONEX window the person picks sounds in.
#[derive(Clone, PartialEq)]
pub enum Live {
    Closed,
    Opening,
    Open { window: bool },
    Recording(f32),
}

/// Seconds it takes to open TONEX.
const OPENING: f32 = 6.0;
/// Seconds it takes to load a sound and record it, until it has been timed.
fn setup(signal: &Signal) -> f32 {
    6.0 + 0.1 * (signal.all.len() / signal::RATE) as f32
}
/// Seconds one learning step takes, until this computer has been timed.
const CARD_PACE: f32 = 0.015;
pub const PROCESSOR_PACE: f32 = 0.12;

pub struct Shared {
    pub jobs: Vec<Job>,
    pub live: Live,
    /// Something to tell the person: is it a problem, and the text.
    pub notice: Option<(bool, String)>,
    /// Seconds one learning step takes on this computer.
    pub pace: f32,
    /// Seconds the last recording took, or a guess before the first.
    pub setup: f32,
    /// What is played through the sounds from now on.
    pub signal: Arc<Signal>,
    /// What does the learning: the graphics card's name, or empty for the processor. None until known.
    pub card: Option<String>,
    next: u64,
}

impl Shared {
    fn job(&mut self, id: u64) -> Option<&mut Job> {
        self.jobs.iter_mut().find(|j| j.id == id)
    }

    /// The processor needs all of itself for learning, so nothing is recorded meanwhile.
    fn one_at_a_time(&self) -> bool {
        self.card.as_deref() == Some("")
    }

    /// Until everything on the list is done.
    pub fn left(&self) -> Duration {
        let (mut recorded, mut learned) = (0.0f32, 0.0f32);
        for j in self.jobs.iter().filter(|j| !j.state.over()) {
            if self.one_at_a_time() {
                recorded = recorded.max(learned);
            }
            recorded += j.to_record(self.setup);
            learned = learned.max(recorded) + j.to_learn(self.pace);
        }
        Duration::from_secs_f32(learned)
    }
}

enum Ask {
    Show,
    Take(About, usize, PathBuf),
    Close,
}

/// The window's side of both threads.
pub struct Work {
    shared: Arc<Mutex<Shared>>,
    queue: Option<Sender<u64>>,
    live: Option<Sender<Ask>>,
    leaving: Arc<AtomicBool>,
    threads: Vec<JoinHandle<()>>,
}

fn lock(m: &Mutex<Shared>) -> MutexGuard<'_, Shared> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn add(shared: &Mutex<Shared>, queue: &Sender<u64>, source: Source, about: About, steps: usize, folder: PathBuf) {
    let mut s = lock(shared);
    s.next += 1;
    let id = s.next;
    s.jobs.push(Job {
        id,
        about,
        source: Some(source),
        steps,
        folder,
        state: State::Waiting,
        at: 0.0,
        curve: vec![],
        lost: Lost::default(),
        learning_since: None,
        stop: Arc::default(),
    });
    let _ = queue.send(id);
}

impl Work {
    /// `pace` and `card`: what was found out the last time. `nam`: NAM's own test signal, if there is one.
    pub fn start(plugin: Option<PathBuf>, pace: f32, card: Option<String>, nam: Option<&[f32]>) -> Work {
        let signal = Arc::new(signal::make(nam));
        let setup = setup(&signal);
        let shared = Arc::new(Mutex::new(Shared { jobs: vec![], live: Live::Closed, notice: None, pace, setup, signal, card, next: 0 }));
        let leaving = Arc::new(AtomicBool::new(false));
        let (queue, jobs) = channel();
        let (live, asks) = channel();
        let (learn, recorded) = sync_channel(0);
        let a = {
            let (shared, plugin) = (shared.clone(), plugin.clone());
            std::thread::spawn(move || run_recording(&shared, plugin.as_deref(), jobs, learn))
        };
        let c = {
            let shared = shared.clone();
            std::thread::spawn(move || run_learning(&shared, recorded))
        };
        let b = {
            let (shared, leaving, queue) = (shared.clone(), leaving.clone(), queue.clone());
            std::thread::spawn(move || run_live(&shared, plugin.as_deref(), asks, queue, &leaving))
        };
        Work { shared, queue: Some(queue), live: Some(live), leaving, threads: vec![a, b, c] }
    }

    pub fn look(&self) -> MutexGuard<'_, Shared> {
        lock(&self.shared)
    }

    pub fn add(&self, source: Source, about: About, steps: usize, folder: PathBuf) {
        if let Some(q) = &self.queue {
            add(&self.shared, q, source, about, steps, folder);
        }
    }

    pub fn stop(&self, id: u64) {
        let mut s = self.look();
        if let Some(j) = s.job(id) {
            j.stop.store(true, Ordering::Relaxed);
            if matches!(j.state, State::Waiting | State::Recorded) {
                j.state = State::Stopped;
                j.source = None;
            }
        }
    }

    /// Stops what is running and takes everything that waits off the list.
    pub fn stop_all(&self) {
        let mut s = self.look();
        for j in &mut s.jobs {
            j.stop.store(true, Ordering::Relaxed);
            if j.state == State::Recorded {
                j.state = State::Stopped;
            }
        }
        s.jobs.retain(|j| j.state != State::Waiting);
    }

    pub fn clear_finished(&self) {
        self.look().jobs.retain(|j| !j.state.over());
    }

    fn ask(&self, a: Ask) {
        if let Some(l) = &self.live {
            let _ = l.send(a);
        }
    }

    pub fn show_window(&self) {
        self.ask(Ask::Show);
    }

    pub fn close_window(&self) {
        self.ask(Ask::Close);
    }

    /// Records what is chosen in the TONEX window right now, and queues it.
    pub fn take(&self, about: About, steps: usize, folder: PathBuf) {
        self.ask(Ask::Take(about, steps, folder));
    }

    /// From now on NAM's own test signal is used too. What was recorded before keeps the one it had.
    pub fn use_official(&self, nam: &[f32]) {
        let signal = Arc::new(signal::make(Some(nam)));
        let mut s = self.look();
        s.setup = setup(&signal);
        s.signal = signal;
    }

    pub fn save_signal(&self, path: &Path) -> Result<(), String> {
        let signal = self.look().signal.clone();
        crate::wav::write(path, signal::RATE as u32, &signal.all).map_err(|e| format!("Não consegui guardar o sinal de teste: {e}"))
    }

    /// Opens a recording the person made of the test signal.
    pub fn open_recording(&self, path: &Path) -> Result<Source, String> {
        let (rate, mut c) = crate::wav::read(path)?;
        if rate as usize != signal::RATE {
            return Err(format!("Esta gravação está a {rate} Hz. Exporta-a a 48000 Hz e tenta outra vez."));
        }
        c.truncate(2);
        if c.is_empty() {
            return Err("Esta gravação está vazia.".into());
        }
        let signal = self.look().signal.clone();
        signal::line_up(&signal, &mut c)?;
        let left = c.remove(0);
        let right = c.pop().unwrap_or_else(|| left.clone());
        signal::listen(&signal, &left, &right)?;
        Ok(Source::Recorded(Sound { signal, left, right, bare: true }))
    }

    /// Stops everything and waits for it, so TONEX is not left open behind.
    pub fn leave(&mut self) {
        self.leaving.store(true, Ordering::Relaxed);
        for j in &self.look().jobs {
            j.stop.store(true, Ordering::Relaxed);
        }
        self.queue = None;
        self.live = None;
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

fn keep_awake(on: bool) {
    use windows_sys::Win32::System::Power::*;
    unsafe { SetThreadExecutionState(if on { ES_CONTINUOUS | ES_SYSTEM_REQUIRED } else { ES_CONTINUOUS }) };
}

/// Notes who does the learning. Someone new starts with a guess of how long a step takes.
fn who(shared: &Mutex<Shared>, teacher: &Teacher) {
    let card = Some(teacher.card().unwrap_or_default().to_string());
    let mut s = lock(shared);
    if s.card != card {
        s.pace = if teacher.card().is_some() { CARD_PACE } else { PROCESSOR_PACE };
        s.card = card;
    }
}


fn change(shared: &Mutex<Shared>, id: u64, f: impl FnOnce(&mut Job)) {
    if let Some(j) = lock(shared).job(id) {
        f(j)
    }
}

fn ended(e: String) -> State {
    if e == STOPPED { State::Stopped } else { State::Failed(e) }
}

/// Records one after the other, one ahead of the learning. TONEX stays open until the list is empty.
fn run_recording(shared: &Mutex<Shared>, plugin: Option<&Path>, jobs: Receiver<u64>, learn: SyncSender<(u64, Sound)>) {
    let mut link = None;
    loop {
        let id = match jobs.try_recv() {
            Ok(id) => id,
            Err(_) => {
                link = None;
                let Ok(id) = jobs.recv() else { return };
                id
            }
        };
        let busy = |s: &Shared| s.one_at_a_time() && s.jobs.iter().any(|j| matches!(j.state, State::Recorded | State::Learning));
        while busy(&lock(shared)) {
            std::thread::sleep(Duration::from_millis(50));
        }
        let Some((source, folder, stop)) = ({
            let mut s = lock(shared);
            s.job(id).and_then(|j| Some((j.source.take()?, j.folder.clone(), j.stop.clone())))
        }) else {
            continue;
        };
        if stop.load(Ordering::Relaxed) {
            change(shared, id, |j| j.state = State::Stopped);
            continue;
        }
        keep_awake(true);
        // Find out now, not after minutes of work, that nothing can be saved there.
        let result = can_write(&folder).and_then(|_| match source {
            Source::Recorded(s) => Ok(s),
            Source::Preset(p) => record(shared, plugin, &mut link, id, &p, &stop),
        });
        keep_awake(false);
        match result {
            Ok(sound) => {
                change(shared, id, |j| j.state = State::Recorded);
                if learn.send((id, sound)).is_err() {
                    return;
                }
            }
            Err(e) => change(shared, id, |j| j.state = ended(e)),
        }
    }
}

/// Plays the test signal through a preset in TONEX.
fn record(
    shared: &Mutex<Shared>,
    plugin: Option<&Path>,
    link: &mut Option<Link>,
    id: u64,
    preset: &Path,
    stop: &AtomicBool,
) -> Result<Sound, String> {
    let plugin = plugin.ok_or("Não encontrei o TONEX instalado neste computador.")?;
    crate::tonex::text(preset)?;
    loop {
        let used = link.is_some();
        // Taken out, so that a TONEX that went wrong is closed and not used again.
        let mut l = match link.take() {
            Some(l) => l,
            None => {
                change(shared, id, |j| j.state = State::Opening);
                Link::open(plugin, true, stop)?
            }
        };
        let signal = lock(shared).signal.clone();
        let start = Instant::now();
        change(shared, id, |j| j.state = State::Recording(0.0));
        let result = (|| {
            l.load(preset, stop)?;
            let bare = l.effects_off(stop)?;
            let (left, right) = l.play(&signal.all, stop, &mut |p| change(shared, id, |j| j.state = State::Recording(p)))?;
            Ok(Sound { signal: signal.clone(), left, right, bare })
        })();
        match result {
            Ok(r) if r.bare || !used => {
                lock(shared).setup = start.elapsed().as_secs_f32();
                *link = Some(l);
                return Ok(r);
            }
            Err(e) if e == STOPPED || !used => return Err(e),
            // It may have been the TONEX left from the one before: try once more with a new one.
            _ => {}
        }
    }
}

fn run_learning(shared: &Mutex<Shared>, recorded: Receiver<(u64, Sound)>) {
    let mut teacher = Teacher::new();
    who(shared, &teacher);
    loop {
        let (id, r) = match recorded.recv_timeout(Duration::from_secs(30)) {
            Ok(r) => r,
            Err(RecvTimeoutError::Disconnected) => return,
            Err(RecvTimeoutError::Timeout) => {
                teacher.rest();
                let Ok(r) = recorded.recv() else { return };
                r
            }
        };
        keep_awake(true);
        let state = match learn(&mut teacher, shared, id, r) {
            Ok(o) => State::Done { path: o.path, error: o.error },
            Err(e) => ended(e),
        };
        change(shared, id, |j| j.state = state);
        keep_awake(false);
    }
}

fn learn(teacher: &mut Teacher, shared: &Mutex<Shared>, id: u64, r: Sound) -> Result<crate::convert::Outcome, String> {
    let (about, steps, folder, stop) = {
        let mut s = lock(shared);
        let j = s.job(id).ok_or(STOPPED)?;
        (j.about.clone(), j.steps, j.folder.clone(), j.stop.clone())
    };
    if stop.load(Ordering::Relaxed) {
        return Err(STOPPED.into());
    }
    let heard: Heard = signal::listen(&r.signal, &r.left, &r.right)?;
    teacher.ready();
    who(shared, teacher);
    let start = Instant::now();
    change(shared, id, |j| {
        j.lost = Lost { echo: heard.echo, moving: heard.moving, stereo: heard.stereo, unsure: !r.bare };
        j.state = State::Learning;
        j.learning_since = Some(start);
    });
    let out = convert(teacher, &r.signal, &heard, &about, &folder, steps, &stop, |at, error| {
        change(shared, id, |j| {
            j.at = at;
            if error.is_finite() && j.curve.last().is_none_or(|c| error < c.1) {
                j.curve.push((at, error));
            }
        })
    })?;
    who(shared, teacher);
    lock(shared).pace = start.elapsed().as_secs_f32() / steps as f32;
    Ok(out)
}

fn can_write(folder: &Path) -> Result<(), String> {
    let test = folder.join(format!(".captura-{}", std::process::id()));
    std::fs::create_dir_all(folder)
        .and_then(|_| std::fs::write(&test, b""))
        .and_then(|_| std::fs::remove_file(&test))
        .map_err(|e| format!("Não consigo gravar na pasta escolhida: {e}"))
}

fn run_live(shared: &Mutex<Shared>, plugin: Option<&Path>, asks: Receiver<Ask>, queue: Sender<u64>, leaving: &AtomicBool) {
    let mut link: Option<Link> = None;
    let mut window = false;
    loop {
        let ask = match asks.recv_timeout(Duration::from_millis(300)) {
            Ok(a) => Some(a),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => return,
        };
        if link.as_mut().is_some_and(|l| !l.alive()) {
            link = None;
        }
        if link.as_mut().is_some_and(Link::window_closed) {
            window = false;
        }
        let result = match ask {
            None => Ok(()),
            Some(Ask::Close) => {
                link = None;
                Ok(())
            }
            Some(Ask::Show) => (|| {
                if link.is_none() {
                    lock(shared).live = Live::Opening;
                    link = Some(Link::open(plugin.ok_or("Não encontrei o TONEX instalado neste computador.")?, false, leaving)?);
                }
                link.as_mut().unwrap().show(leaving)?;
                window = true;
                Ok(())
            })(),
            Some(Ask::Take(about, steps, folder)) => (|| {
                let l = link.as_mut().ok_or("Abre primeiro a janela do TONEX.")?;
                let signal = {
                    let mut s = lock(shared);
                    s.live = Live::Recording(0.0);
                    s.signal.clone()
                };
                let bare = l.effects_off(leaving)?;
                let (left, right) = l.play(&signal.all, leaving, &mut |p| lock(shared).live = Live::Recording(p))?;
                signal::listen(&signal, &left, &right)?;
                lock(shared).notice = Some((false, format!("“{}” gravado. Já podes escolher outro som.", about.name)));
                add(shared, &queue, Source::Recorded(Sound { signal, left, right, bare }), about, steps, folder);
                Ok(())
            })(),
        };
        let result: Result<(), String> = result;
        let mut s = lock(shared);
        s.live = if link.is_some() { Live::Open { window } } else { Live::Closed };
        if let Err(e) = result
            && e != STOPPED
        {
            s.notice = Some((true, e));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A recording made by hand goes through the whole queue and ends as a file.
    #[test]
    fn a_recording_becomes_a_file() {
        let dir = std::env::temp_dir().join(format!("captura-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut w = Work::start(None, 0.2, None, None);
        // A made-up amp: softly squashed, starting half a second late in the file.
        let mut rec = vec![0.0; 24000];
        rec.extend(w.look().signal.all.iter().map(|v| (v * 3.0).tanh() * 0.4));
        let wav = dir.join("rec.wav");
        crate::wav::write(&wav, 48000, &rec).unwrap();
        let src = w.open_recording(&wav).unwrap();
        w.add(src, About { name: "Teste".into(), ..Default::default() }, 24, dir.join("nova"));
        w.add(Source::Preset("nada.txp".into()), About { name: "Sem TONEX".into(), ..Default::default() }, 24, dir.clone());
        w.add(Source::Preset("nada.txp".into()), About::default(), 24, dir.clone());
        w.stop(3);
        let end = Instant::now() + Duration::from_secs(120);
        while !w.look().jobs.iter().all(|j| j.state.over()) && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(50));
        }
        {
            let s = w.look();
            assert!(matches!(&s.jobs[0].state, State::Done { path, error } if path.ends_with("nova/Teste.nam") && path.exists() && error.is_finite()));
            assert!(matches!(&s.jobs[1].state, State::Failed(e) if e.contains("TONEX")));
            assert!(s.jobs[2].state == State::Stopped);
        }
        w.leave();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Stopping a whole folder ends the running one and drops the rest.
    #[test]
    fn stopping_everything() {
        let dir = std::env::temp_dir().join(format!("captura-stop-{}", std::process::id()));
        let mut w = Work::start(None, 0.2, None, None);
        let signal = w.look().signal.clone();
        let sound: Vec<f32> = signal.all.iter().map(|v| (v * 3.0).tanh() * 0.4).collect();
        for _ in 0..3 {
            w.add(Source::Recorded(Sound { signal: signal.clone(), left: sound.clone(), right: sound.clone(), bare: true }), About::default(), 1_000_000, dir.clone());
        }
        let end = Instant::now() + Duration::from_secs(60);
        while w.look().jobs[0].state != State::Learning && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(20));
        }
        w.stop_all();
        assert!(w.look().jobs.len() < 3);
        while !w.look().jobs.iter().all(|j| j.state.over()) && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(w.look().jobs.iter().all(|j| j.state == State::Stopped));
        w.leave();
        assert!(std::fs::read_dir(&dir).is_ok_and(|mut d| d.next().is_none()));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
