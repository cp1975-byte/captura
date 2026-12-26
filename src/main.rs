// No black console window behind the app.
#![windows_subsystem = "windows"]

mod convert;
mod gpu;
mod host;
mod library;
mod math;
mod net;
mod signal;
mod tonex;
mod ui;
mod vst;
mod wav;
mod work;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("--host") => host::main(std::path::Path::new(&args[2]), args.iter().any(|a| a == "--background")),
        Some("--convert") => {
            if let Err(e) = by_hand(&args[2..]) {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
        _ => ui::main(&args[1..]),
    }
}

/// Conversion without a window, for testing: preset, folder, steps. CAPTURA_CPU=1 leaves the
/// graphics card out.
fn by_hand(a: &[String]) -> Result<(), String> {
    let [preset, folder, steps] = a else { return Err("--convert <preset> <folder> <steps>".into()) };
    let stop = std::sync::atomic::AtomicBool::new(false);
    let start = std::time::Instant::now();
    let s = signal::make(signal::find_official().as_deref());
    let mut link = tonex::Link::open(&library::plugin().ok_or("no plugin")?, true, &stop)?;
    let p = library::from_file(std::path::Path::new(preset));
    link.load(&p.path, &stop)?;
    println!("official signal: {}", s.official);
    println!("effects off: {}", link.effects_off(&stop)?);
    let (l, r) = link.play(&s.all, &stop, &mut |_| {})?;
    drop(link);
    let heard = signal::listen(&s, &l, &r)?;
    println!("{}: recorded {:.1?} echo {} moving {} stereo {}", p.name, start.elapsed(), heard.echo, heard.moving, heard.stereo);
    let mut last = f32::INFINITY;
    let steps = steps.parse().map_err(|_| "steps?")?;
    let mut teacher = if std::env::var_os("CAPTURA_CPU").is_some() { gpu::Teacher::processor() } else { gpu::Teacher::new() };
    println!("{} {:.1?}", teacher.card().unwrap_or("processor"), start.elapsed());
    let done = convert::convert(&mut teacher, &s, &heard, &p.about(), std::path::Path::new(folder), steps, &stop, |at, e| {
        if e < last {
            last = e;
            println!("  {:3.0}% {e:.4} {:.0?}", at * 100.0, start.elapsed());
        }
    })?;
    println!("{} error {:.4} in {:.0?}", done.path.display(), done.error, start.elapsed());
    Ok(())
}
