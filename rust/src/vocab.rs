//! The recognizer's tokens, ready to write into JSON. Token id 0 is the CTC blank.
use serde_json::Value;
use std::path::Path;

pub struct Vocab {
    pub long_side: usize,
    tokens: Vec<Token>,
}

struct Token {
    json: Box<[u8]>,
    /// A LaTeX command such as \alpha: a letter right after it needs a space between.
    command: bool,
    letter: bool,
}

impl Token {
    fn new(t: &str) -> Self {
        let quoted = serde_json::to_vec(t).unwrap();
        Token {
            json: quoted[1..quoted.len() - 1].into(),
            command: t.chars().count() > 2 && t.starts_with('\\') && t[1..].chars().all(char::is_alphabetic),
            letter: t.starts_with(char::is_alphabetic),
        }
    }
}

impl Vocab {
    pub fn load(meta: &Path) -> Result<Self, String> {
        let parse = |b: &[u8]| serde_json::from_slice::<Value>(b).map_err(|e| e.to_string());
        let m = parse(&std::fs::read(meta).map_err(|e| format!("{}: {e}", meta.display()))?)?;
        let v = parse(m["vocab"].as_str().ok_or("no vocab")?.as_bytes())?;
        let chars = v["chars"].as_array().ok_or("no chars")?;
        Ok(Vocab {
            long_side: m["det_long_side"].as_u64().ok_or("no det_long_side")? as usize,
            tokens: chars.iter().map(|c| Token::new(c.as_str().unwrap_or(""))).collect(),
        })
    }

    pub fn write(&self, out: &mut Vec<u8>, ids: &[u32]) {
        let token = |id: u32| &self.tokens[id as usize - 1];
        for (i, &id) in ids.iter().enumerate() {
            let t = token(id);
            out.extend_from_slice(&t.json);
            if t.command && ids.get(i + 1).is_some_and(|&n| token(n).letter) {
                out.push(b' ');
            }
        }
    }
}
