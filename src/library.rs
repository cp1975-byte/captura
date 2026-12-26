//! Finds TONEX and reads what the person opens. Everything here only reads.

use std::path::{Path, PathBuf};

#[derive(Clone)]
pub struct Preset {
    pub path: PathBuf,
    pub name: String,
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

pub fn from_file(p: &Path) -> Preset {
    let name = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    Preset { path: p.into(), name }
}

/// A TONEX file found in a folder, and the folders it sits in, starting with the name of the one opened.
pub type Found = (PathBuf, PathBuf);

/// Every .txp and .txm in a folder and the folders inside it. False when the folder was too big to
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
            } else if kind.is_file() && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("txp") || e.eq_ignore_ascii_case("txm")) {
                found.push((p, place.clone()));
            }
        }
    }
    found.sort();
    (found, true)
}

#[cfg(test)]
mod tests {
    #[test]
    fn finds_presets_in_folders() {
        let dir = std::env::temp_dir().join(format!("captura-inside-{}", std::process::id()));
        let pack = dir.join("Pack");
        std::fs::create_dir_all(pack.join("a").join("b")).unwrap();
        for f in ["1.txp", "a/2.TXP", "a/b/3.txp", "a/4.txm", "a/notas.txt"] {
            std::fs::write(pack.join(f), b"").unwrap();
        }
        let (l, whole) = super::inside(&pack);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(whole);
        let l: Vec<String> = l.iter().map(|(p, at)| format!("{}|{}", p.file_name().unwrap().display(), at.display())).collect();
        assert_eq!(l, ["1.txp|Pack", "2.TXP|Pack\\a", "4.txm|Pack\\a", "3.txp|Pack\\a\\b"]);
    }
}
