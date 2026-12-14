// Copyright © Advanced Micro Devices, Inc., or its affiliates.
//
// SPDX-License-Identifier: MIT

//! The records of a tar pax header, read the way the script's Python `tarfile`
//! reads them, for [`crate::verify_dist_archive`].
//!
//! The `tar` crate has a parser of its own (`PaxExtensions`), and it reads a
//! payload differently from `tarfile` in ways a hostile archive can use to hide a
//! record from the gate that `tarfile` applies: it takes a signed length such as
//! `+19`, it ends the records silently at the first blank line, it takes a record
//! with no trailing newline, and it splits on newlines, so a value holding one is
//! an error where `tarfile` reads the value. So the gate parses the payload itself,
//! by the grammar below, and refuses what does not fit it.
//!
//! The grammar is `tarfile`'s own (`TarInfo._proc_pax`, Python 3.13), a record being
//! `<length> <key>=<value>\n`:
//!
//! | Point | `tarfile` | Here |
//! |---|---|---|
//! | The length | 1 to 20 ASCII digits, then one space; leading zeros are fine | the same; a sign, a space or a non-ASCII digit before it is refused |
//! | What it counts | the whole record, its own digits, the space and the newline included | the same; shorter than 5 or past the data is refused |
//! | The last byte | must be a newline | the same |
//! | The key | the bytes up to the first `=`, which may not be empty | the same; it may hold a space or any other byte, and `path` is exactly those four bytes |
//! | The value | everything after the first `=` up to the final newline, so it may hold a newline, a NUL or another `=`, and be empty | the same |
//! | What ends the records | the first NUL, or the end of the data; what follows is ignored | the same point, but what follows must be NULs, or the data is refused |
//! | An invalid record | the whole header is invalid, and `tarfile` stops reading the archive there without an error unless it is the first header; another Python version may read the records before it instead | refused, so that no version's reading of it is ever less strict than the gate's |
//! | A repeated key | the last record wins (a dictionary assignment) | the caller refuses a repeated `path` or `size` |
//! | A key with an empty value | sets the key to the empty string (it does not delete it) | the caller reads an empty `path` as an empty name, and refuses an empty `size` |
//! | `hdrcharset` | the first record picks how `path` and the other name fields are decoded, `BINARY` meaning the file system encoding | ignored: a name that is not UTF-8 is refused wherever it is read |
//! | A value that is not UTF-8 | kept, with `surrogateescape` | kept as bytes |

use std::io;

/// One pax record: the bytes before the first `=` and the bytes after it, up to the
/// newline that ends the record.
pub(crate) struct PaxRecord {
    pub(crate) key: Vec<u8>,
    pub(crate) value: Vec<u8>,
}

fn invalid(why: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("an invalid pax record: {why}"),
    )
}

/// The records in `buf`, which `tarfile` reads as one pax header, or an error where
/// it reads none of the records or could read them differently.
pub(crate) fn parse_pax_records(buf: &[u8]) -> io::Result<Vec<PaxRecord>> {
    let mut records = Vec::new();
    let mut pos = 0;
    while pos < buf.len() && buf[pos] != 0 {
        let digits = buf[pos..]
            .iter()
            .take_while(|byte| byte.is_ascii_digit())
            .count();
        if digits == 0 || digits > 20 {
            return Err(invalid("the length is not 1 to 20 decimal digits"));
        }
        if buf.get(pos + digits) != Some(&b' ') {
            return Err(invalid("the length is not followed by a space"));
        }
        let length: usize = std::str::from_utf8(&buf[pos..pos + digits])
            .ok()
            .and_then(|text| text.parse().ok())
            .ok_or_else(|| invalid("the length is out of range"))?;
        if length < 5 {
            return Err(invalid("the length is below 5"));
        }
        let end = pos
            .checked_add(length)
            .filter(|end| *end <= buf.len())
            .ok_or_else(|| invalid("the record runs past the data"))?;
        let last = end - 1;
        if buf[last] != b'\n' {
            return Err(invalid("the record does not end in a newline"));
        }
        let body = buf.get(pos + digits + 1..last).unwrap_or_default();
        let Some(equals) = body.iter().position(|byte| *byte == b'=') else {
            return Err(invalid("the record has no `=`"));
        };
        if equals == 0 {
            return Err(invalid("the key is empty"));
        }
        records.push(PaxRecord {
            key: body[..equals].to_vec(),
            value: body[equals + 1..].to_vec(),
        });
        pos = end;
    }
    if buf[pos..].iter().any(|byte| *byte != 0) {
        return Err(invalid("data that is not padding follows the records"));
    }
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The key and value of each record a payload holds.
    type Records<'a> = &'a [(&'a [u8], &'a [u8])];

    /// The payloads and what Python 3.13.11's `tarfile` took from each, written out by
    /// hand and checked against `tarfile` itself: the key and value of every record.
    #[test]
    fn a_payload_tarfile_reads_gives_the_records_it_reads() {
        let cases: [(&[u8], Records<'_>); 10] = [
            (b"19 path=root/extra\n", &[(b"path", b"root/extra")]),
            // Leading zeros are digits to `tarfile`.
            (b"0021 path=root/extra\n", &[(b"path", b"root/extra")]),
            // The shortest record, with an empty value.
            (b"5 x=\n", &[(b"x", b"")]),
            // The length counts the value's newline, and nothing else ends a value.
            (b"15 comment=a\nb\n", &[(b"comment", b"a\nb")]),
            // The first `=` ends the key.
            (b"11 a=b=c d\n", &[(b"a", b"b=c d")]),
            (
                b"19 path=root/extra\n5 x=\n\0\0\0",
                &[(b"path", b"root/extra"), (b"x", b"")],
            ),
            (b"10 k=a\0b\0\n", &[(b"k", b"a\0b\0")]),
            // A space before the key is part of the key, not of the framing.
            (b"20  path=root/extra\n", &[(b" path", b"root/extra")]),
            (b"", &[]),
            (b"\0\0\0\0", &[]),
        ];
        for (payload, expected) in cases {
            let records =
                parse_pax_records(payload).unwrap_or_else(|error| panic!("{payload:?}: {error}"));
            let got: Vec<(&[u8], &[u8])> = records
                .iter()
                .map(|record| (record.key.as_slice(), record.value.as_slice()))
                .collect();
            assert_eq!(got, expected, "{payload:?}");
        }
    }

    /// Payloads `tarfile` 3.13 cannot read, so that it stops reading the archive at
    /// the header, each with the part of the grammar it breaks. The `tar` crate's own
    /// parser takes the first three.
    #[test]
    fn a_payload_tarfile_cannot_read_is_refused() {
        let cases: [(&[u8], &str); 14] = [
            (b"+19 path=root/extra\n", "not 1 to 20 decimal digits"),
            (b" 5 x=\n", "not 1 to 20 decimal digits"),
            (b"000000000000000000021 x=\n", "not 1 to 20 decimal digits"),
            ("\u{663} x=\n".as_bytes(), "not 1 to 20 decimal digits"),
            (b"19path=root/extra\n", "not followed by a space"),
            (b"1 9 x=\n", "below 5"),
            (b"4 x=\n", "below 5"),
            (b"0 x=\n", "below 5"),
            (b"99 path=root/extra\n", "runs past the data"),
            (b"7 abcd\n", "has no `=`"),
            (b"6 =ab\n", "key is empty"),
            // The last byte is not a newline.
            (b"19 path=root/extra\0", "does not end in a newline"),
            // A blank line is not a record, and the crate ends its records there.
            (
                b"19 path=root/extra\n\n5 x=\n",
                "not 1 to 20 decimal digits",
            ),
            (b"19 path=root/extra\n\0junk", "data that is not padding"),
        ];
        for (payload, needle) in cases {
            let error = match parse_pax_records(payload) {
                Ok(_) => panic!("{payload:?} was read"),
                Err(error) => error.to_string(),
            };
            assert!(error.contains(needle), "{payload:?}: {error}");
        }
    }
}
