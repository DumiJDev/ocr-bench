//! POST /ocr and GET /health. One async thread does the I/O; a fixed set of workers does the pages.
use crate::{Error, pipeline::Pipeline, worker::Worker};
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderValue, StatusCode, header::CONTENT_TYPE};
use axum::response::Response;
use axum::routing::{get, post};
use axum::serve::ListenerExt;
use http_body_util::BodyExt;
use std::sync::{Arc, Mutex, mpsc};
use tokio::sync::{Semaphore, oneshot};

const MAX_BODY: usize = 64 << 20;

struct Job {
    body: Vec<u8>,
    reply: oneshot::Sender<Result<Vec<u8>, Error>>,
}

struct Service {
    jobs: mpsc::Sender<Job>,
    /// One per page in the service, running or waiting.
    places: Semaphore,
}

fn reply(status: StatusCode, body: Vec<u8>) -> Response {
    let mut r = Response::new(Body::from(body));
    *r.status_mut() = status;
    r.headers_mut().insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    r
}

fn error(status: StatusCode, m: &str) -> Response {
    reply(status, format!("{{\"error\":\"{m}\"}}").into_bytes())
}

/// The whole body, or None when it is too large or breaks off.
async fn read(mut body: Body, expected: usize) -> Option<Vec<u8>> {
    let mut all = Vec::with_capacity(expected.min(MAX_BODY));
    while let Some(frame) = body.frame().await {
        if let Ok(data) = frame.ok()?.into_data() {
            if all.len() + data.len() > MAX_BODY {
                return None;
            }
            all.extend_from_slice(&data);
        }
    }
    Some(all)
}

async fn ocr(State(s): State<Arc<Service>>, request: Request) -> Response {
    let expected = request.headers().get("content-length").and_then(|v| v.to_str().ok()?.parse().ok()).unwrap_or(0);
    let mut body = request.into_body();
    let Ok(_place) = s.places.try_acquire() else {
        while let Some(Ok(_)) = body.frame().await {}
        return error(StatusCode::SERVICE_UNAVAILABLE, "queue full");
    };
    let Some(body) = read(body, expected).await else {
        return error(StatusCode::BAD_REQUEST, "body too large");
    };
    let (tx, rx) = oneshot::channel();
    let _ = s.jobs.send(Job { body, reply: tx });
    match rx.await {
        Ok(Ok(json)) => reply(StatusCode::OK, json),
        Ok(Err(Error::BadImage(m))) => error(StatusCode::BAD_REQUEST, m),
        other => {
            eprintln!("{other:?}");
            error(StatusCode::INTERNAL_SERVER_ERROR, "internal error")
        }
    }
}

pub async fn serve(pipeline: Pipeline, port: u16, workers: usize, queue: usize) -> std::io::Result<()> {
    let (jobs, waiting) = mpsc::channel::<Job>();
    let (pipeline, waiting) = (Arc::new(pipeline), Arc::new(Mutex::new(waiting)));
    for i in 0..workers {
        let (pipeline, waiting) = (pipeline.clone(), waiting.clone());
        std::thread::Builder::new().name(format!("ocr-{i}")).spawn(move || {
            let mut k = Worker::default();
            loop {
                let next = waiting.lock().unwrap().recv();
                let Ok(job) = next else { return };
                let _ = job.reply.send(pipeline.run(&mut k, &job.body));
            }
        })?;
    }
    let service = Arc::new(Service { jobs, places: Semaphore::new(workers + queue) });
    let app = axum::Router::new().route("/ocr", post(ocr)).route("/health", get(async || "ok")).with_state(service);
    let listener = tokio::net::TcpListener::bind((std::env::var("HOST").as_deref().unwrap_or("0.0.0.0"), port)).await?.tap_io(|s| {
        let _ = s.set_nodelay(true);
    });
    axum::serve(listener, app).await
}
