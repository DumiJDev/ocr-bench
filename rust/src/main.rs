use ocr::{ort::Ort, pipeline::Pipeline, server, vocab::Vocab};
use std::path::PathBuf;

fn env<T: std::str::FromStr>(name: &str, otherwise: T) -> T {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(otherwise)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Only in the image tools/pgo.sh collects the profile with: a normal exit writes it.
    #[cfg(profiling)]
    std::thread::spawn(|| {
        std::thread::sleep(std::time::Duration::from_secs(env("PROFILE_SECONDS", 60)));
        std::process::exit(0);
    });
    let models: PathBuf = env("MODEL_DIR", "/models".into());
    let vocab = Vocab::load(&models.join("meta.json"))?;
    let ort = Ort::new(&models, env("INTRA_THREADS", 1)).map_err(|e| format!("{e:?}"))?;
    let runtime = tokio::runtime::Builder::new_current_thread().enable_io().build()?;
    runtime.block_on(server::serve(Pipeline { vocab, ort }, env("PORT", 8080), env("WORKERS", 4), env("QUEUE", 64)))?;
    Ok(())
}
