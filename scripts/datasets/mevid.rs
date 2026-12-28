//! MEVID's source videos: 289 surveillance recordings of five minutes at 1080p, about 48 GB.
//!
//! MEVID extends MEVA to recognizing people again. Its recordings are from the cameras at the
//! admin, bus, hospital and school sites of the same Muscatatuck facility, filmed in May 2018. The
//! public bucket `s3://mevadata-public-01/drop-5-mevid/` ships them as
//! `<date>.<start>.<end>.<site>.<camera>.r13.avi`, H.264 in AVI. `fetch_downloads_by_ranges` lists
//! no bucket, so they are fetched by `aws s3 sync --no-sign-request`, which needs no account.
//!
//! Each recording is cut at its keyframes into clips of about 10 s. The tracks of the people come
//! as cropped pictures in another release, not as spans of these recordings, so every clip is
//! uncaptioned and grounded by the site and camera that its file's name carries.
//!
//! File: scripts/datasets/mevid.rs
//! Author: Ash Vardanian
//! Date: December 15, 2026

use std::fmt::Write as _;
use std::path::Path;

use anyhow::Result;

use crate::library::downloads_and_row_readers::{Dataset, FilmReader, Films, Reader, Role, Set, file_name, glob_paths};

pub const DATASET: Dataset = Dataset {
    name: "mevid",
    sources: &[],
    sets: &[Set {
        name: "mevid",
        folder: "mevid",
        reader: Reader::Films(FilmReader { corpus: "MEVID", subsets: ["captioned", "uncaptioned"], list }),
    }],
};

/// The site and camera in a MEVA or MEVID name, `<date>.<start>.<end>.<site>.<camera>...`.
fn site_and_camera(name: &str) -> Option<(&str, &str)> {
    let mut parts = name.split('.');
    let [date, start, end, site, camera] = [(); 5].map(|()| parts.next());
    let clock = |part: Option<&str>| {
        part.is_some_and(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit() || byte == b'-'))
    };
    let date = date?.as_bytes();
    let is_date = date.len() == 10
        && date
            .iter()
            .enumerate()
            .all(|(at, byte)| if at == 4 || at == 7 { *byte == b'-' } else { byte.is_ascii_digit() });
    let site = site.filter(|site| !site.is_empty() && site.bytes().all(|byte| byte.is_ascii_lowercase()))?;
    let camera = camera?;
    let digits = camera.strip_prefix('G')?.bytes().take_while(u8::is_ascii_digit).count();
    (is_date && clock(start) && clock(end) && digits > 0).then(|| (site, &camera[..1 + digits]))
}

fn list(folder: &Path, films: &mut Films) -> Result<()> {
    let mut label = String::new();
    for path in glob_paths(folder, "**/*.avi")? {
        let name = file_name(&path)?;
        let place = site_and_camera(name);
        films.file(&path, name.strip_suffix(".r13.avi").unwrap_or(name), place.map_or("", |(site, _)| site))?;
        if let Some((site, camera)) = place {
            label.clear();
            write!(label, "{site} site")?;
            films.whole(Role::Grounding, &label);
            label.clear();
            write!(label, "camera {camera}")?;
            films.whole(Role::Grounding, &label);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_holds_its_site_and_camera() {
        let place = site_and_camera("2018-03-07.16-50-00.16-55-00.school.G330.r13.avi");
        assert_eq!(place, Some(("school", "G330")));
        assert_eq!(site_and_camera("2018-03-07.16-50-00.16-55-00.School.G330.r13.avi"), None);
    }
}
