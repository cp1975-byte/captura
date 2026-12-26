//! Finds TONEX and the person's presets. Everything here only reads.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::convert::About;

#[derive(Clone)]
pub struct Preset {
    pub path: PathBuf,
    pub name: String,
    /// What TONEX says it is: CLEAN, DRIVE, HI-GAIN...
    pub kind: String,
    /// The amp, pedal or cabinet names, when known.
    pub gear: String,
    /// 0 pedal, 1 pedal and amp, 2 amp, 3 amp and cabinet, 4 everything together.
    pub target: Option<i64>,
}

impl Preset {
    pub fn about(&self) -> About {
        let k = self.kind.to_uppercase();
        About {
            name: self.name.clone(),
            gear: self.gear.clone(),
            gear_type: match self.target {
                // For the others the preset may add a cabinet of its own, so nothing is claimed.
                Some(3) => Some("amp_cab"),
                Some(4) => Some("amp_pedal_cab"),
                _ => None,
            },
            tone_type: if k.contains("CLEAN") {
                Some("clean")
            } else if k.contains("HI-GAIN") || k.contains("DISTORTION") {
                Some("hi_gain")
            } else if k.contains("FUZZ") {
                Some("fuzz")
            } else if k.contains("DRIVE") {
                Some("overdrive")
            } else {
                None
            },
        }
    }
}

pub fn plugin() -> Option<PathBuf> {
    let base = std::env::var_os("CommonProgramFiles")?;
    let p = Path::new(&base).join("VST3").join("TONEX.vst3");
    p.exists().then_some(p)
}

/// The person's Documents folder, wherever Windows keeps it.
pub fn documents() -> PathBuf {
    use windows_sys::Win32::System::Com::CoTaskMemFree;
    use windows_sys::Win32::UI::Shell::{FOLDERID_Documents, SHGetKnownFolderPath};
    unsafe {
        let mut p = std::ptr::null_mut();
        let ok = SHGetKnownFolderPath(&FOLDERID_Documents, 0, std::ptr::null_mut(), &mut p) >= 0 && !p.is_null();
        if ok {
            let n = (0..).take_while(|i| *p.add(*i) != 0).count();
            let s = String::from_utf16_lossy(std::slice::from_raw_parts(p, n));
            CoTaskMemFree(p as _);
            return s.into();
        }
    }
    std::env::var_os("USERPROFILE").map(PathBuf::from).unwrap_or_default().join("Documents")
}

/// Every preset TONEX has on this computer.
pub fn presets() -> Vec<Preset> {
    let home = documents().join("IK Multimedia").join("TONEX");
    let mut files: HashMap<String, PathBuf> = HashMap::new();
    // The newer folder wins over the older one.
    for d in ["Backup\\Presets", "Library\\Presets"] {
        for f in std::fs::read_dir(home.join(d)).into_iter().flatten().flatten() {
            let p = f.path();
            if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("txp")) {
                files.insert(p.file_stem().unwrap().to_string_lossy().into_owned(), p);
            }
        }
    }
    let mut list = Vec::new();
    for (file, name, kind, gear, target) in names(&home).unwrap_or_default() {
        if let Some(path) = files.remove(&file) {
            list.push(Preset { path, name, kind, gear, target });
        }
    }
    // Files the library does not mention still count.
    list.extend(files.into_values().map(|p| from_file(&p)));
    list.sort_by_cached_key(|p| p.name.to_lowercase());
    list
}

pub fn from_file(p: &Path) -> Preset {
    let name = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    Preset { path: p.into(), name, kind: String::new(), gear: String::new(), target: None }
}

/// A preset found in a folder, and the folders it sits in, starting with the name of the one opened.
pub type Found = (PathBuf, PathBuf);

/// Every preset file in a folder and the folders inside it. False when the folder was too big to
/// read whole.
pub fn inside(folder: &Path) -> (Vec<Found>, bool) {
    const MOST: usize = 100_000;
    let mut found = vec![];
    let mut read = 0;
    let mut todo = vec![(folder.to_path_buf(), folder.file_name().map(PathBuf::from).unwrap_or_default())];
    while let Some((dir, place)) = todo.pop() {
        for e in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            read += 1;
            if read > MOST {
                found.sort();
                return (found, false);
            }
            // Links are not followed, so a folder that leads back to itself does no harm.
            let Ok(kind) = e.file_type() else { continue };
            let p = e.path();
            if kind.is_dir() {
                todo.push((p, place.join(e.file_name())));
            } else if kind.is_file() && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("txp")) {
                found.push((p, place.clone()));
            }
        }
    }
    found.sort();
    (found, true)
}

type Row = (String, String, String, String, Option<i64>);

/// Names and categories from a copy of the library, so the real one is never touched.
fn names(home: &Path) -> Option<Vec<Row>> {
    let dir = std::env::temp_dir().join(format!("captura-lib-{}", std::process::id()));
    std::fs::create_dir_all(&dir).ok()?;
    let rows = (|| {
        std::fs::copy(home.join("Library2.db"), dir.join("l.db")).ok()?;
        let _ = std::fs::copy(home.join("Library2.db-wal"), dir.join("l.db-wal"));
        let db = rusqlite::Connection::open(dir.join("l.db")).ok()?;
        let mut q = db
            .prepare(
                "select p.FileName, p.Tag_PresetName, p.Tag_ModelCategory,
                    t.Tag_AmpName, t.Tag_CabName, t.Tag_StompName, t.Target
                 from Presets p
                 left join PresetsToneModelsMatch m on m.PresetID = p.ID
                 left join ToneModels t on t.ID = m.ToneModelID",
            )
            .ok()?;
        let text = |r: &rusqlite::Row, i| r.get::<_, Option<String>>(i).ok().flatten().unwrap_or_default().trim().to_string();
        let rows: Vec<_> = q
            .query_map([], |r| {
                let all = [text(r, 5), text(r, 3), text(r, 4)];
                Ok((text(r, 0), text(r, 1), text(r, 2), all, r.get::<_, Option<i64>>(6).ok().flatten()))
            })
            .ok()?
            .flatten()
            .collect();
        // A preset can use more than one tone model; put them together.
        let mut out: Vec<(String, String, String, Vec<String>, Option<i64>)> = Vec::new();
        let mut seen: HashMap<String, usize> = HashMap::new();
        for (file, name, kind, gear, target) in rows {
            let i = *seen.entry(file.clone()).or_insert_with(|| {
                let shown = if name.is_empty() { file.clone() } else { name };
                out.push((file, shown, kind, vec![], target));
                out.len() - 1
            });
            if out[i].4 != target {
                out[i].4 = None;
            }
            for g in gear {
                if !g.is_empty() && !out[i].3.contains(&g) {
                    out[i].3.push(g);
                }
            }
        }
        Some(out.into_iter().map(|(a, b, c, d, e)| (a, b, c, d.join(" · "), e)).collect())
    })();
    let _ = std::fs::remove_dir_all(&dir);
    rows
}

#[cfg(test)]
mod tests {
    #[test]
    fn finds_presets_in_folders() {
        let dir = std::env::temp_dir().join(format!("captura-inside-{}", std::process::id()));
        let pack = dir.join("Pack");
        std::fs::create_dir_all(pack.join("a").join("b")).unwrap();
        for f in ["1.txp", "a/2.TXP", "a/b/3.txp", "a/notas.txt"] {
            std::fs::write(pack.join(f), b"").unwrap();
        }
        let (l, whole) = super::inside(&pack);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(whole);
        let l: Vec<String> = l.iter().map(|(p, at)| format!("{}|{}", p.file_name().unwrap().display(), at.display())).collect();
        assert_eq!(l, ["1.txp|Pack", "2.TXP|Pack\\a", "3.txp|Pack\\a\\b"]);
    }

    /// Only means something on a computer with TONEX.
    #[test]
    fn lists_presets() {
        let t = std::time::Instant::now();
        let l = super::presets();
        println!("{} presets in {:?}, {} with gear", l.len(), t.elapsed(), l.iter().filter(|p| !p.gear.is_empty()).count());
        for p in l.iter().step_by(60) {
            println!("{} | {} | {} | {:?} | {}", p.name, p.kind, p.gear, p.target, p.path.display());
        }
    }
}
