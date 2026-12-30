//! Experiment lifecycle: explicit stale-`RUNNING` recovery and the
//! completion-side artifact guard.
//!
//! The frozen contract states the lifecycle is `CREATED`, `QUEUED`, `RUNNING`,
//! `COMPLETED`, `FAILED`, `INTERRUPTED`, `INVALID`, that a stale `RUNNING`
//! record is recovered as interrupted *through an explicit operation*, that a
//! run is `COMPLETED` only after all expected evaluation artifacts exist, and
//! that a completed run is never overwritten.
//!
//! This module owns the SQL row transitions and never deletes a row. Every
//! transition is guarded by the expected predecessor status (`WHERE status =
//! <from>`), so a `COMPLETED` row can never be rewritten, even by a concurrent
//! writer.
use crate::data::atomic_json;
use anyhow::{Context, Result, ensure};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
    str::FromStr,
    time::{SystemTime, UNIX_EPOCH},
};
/// Lifecycle schema. `CREATE TABLE IF NOT EXISTS` keeps this idempotent and the
/// single source of truth for both training and recovery.
pub const SCHEMA: &str = "CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY,status TEXT NOT NULL,config_hash TEXT NOT NULL,feature_hash TEXT NOT NULL,path TEXT NOT NULL,error TEXT,summary TEXT);";
/// Version of the persisted recovery report and interruption artifacts.
pub const SCHEMA_VERSION: u32 = 1;
/// Artifacts a run must have before it may be marked `COMPLETED`.
///
/// Contract: "a run is COMPLETED only after checkpoint reload and prediction
/// parity pass and all expected evaluation artifacts exist".
pub const REQUIRED_ARTIFACTS: [&str; 5] = [
    "checkpoint.json",
    "summary.json",
    "predictions.json",
    "validation_predictions.json",
    "config.json",
];
/// Declared recovery predicate, recorded in every report.
pub const STALE_PREDICATE: &str = "status = RUNNING and max(run directory mtime, newest direct child mtime, run id start) is at least --older-than seconds old";
/// The declared lifecycle states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// The run row exists but no worker has claimed it.
    Created,
    /// A worker has claimed the run and is about to start.
    Queued,
    /// The run is in progress. A row in this state is what stale-run recovery looks for.
    Running,
    /// The run finished and its artifacts passed the completion guard.
    Completed,
    /// The run ended in an error.
    Failed,
    /// The row was RUNNING past its staleness threshold and was recovered. Artifacts may be partial.
    Interrupted,
    /// The run's declared inputs or artifacts are unusable.
    Invalid,
}
impl Status {
    /// Stable persisted spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Created => "CREATED",
            Self::Queued => "QUEUED",
            Self::Running => "RUNNING",
            Self::Completed => "COMPLETED",
            Self::Failed => "FAILED",
            Self::Interrupted => "INTERRUPTED",
            Self::Invalid => "INVALID",
        }
    }
}
impl std::fmt::Display for Status {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}
/// Open (and, if needed, initialise) the experiment database.
pub fn open(path: &Path) -> Result<Connection> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("create database directory {}", parent.display()))?;
    }
    let db = Connection::open(path).with_context(|| format!("open database {}", path.display()))?;
    db.execute_batch(&format!(
        "PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; {SCHEMA}"
    ))
    .with_context(|| format!("initialise database {}", path.display()))?;
    Ok(db)
}
/// Open an existing database for read/recovery work. Unlike [`open`] this never
/// creates a database from a wrong path — a typo must fail loudly rather than
/// report "0 runs" and look healthy.
pub fn open_existing(path: &Path) -> Result<Connection> {
    ensure!(
        path.is_file(),
        "database {} does not exist; pass --db <path to experiments.sqlite>",
        path.display()
    );
    let db = Connection::open(path).with_context(|| format!("open database {}", path.display()))?;
    db.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;")
        .with_context(|| format!("open database {}", path.display()))?;
    let table: Option<String> = db
        .prepare("SELECT name FROM sqlite_master WHERE type='table' AND name='runs'")?
        .query_row([], |row| row.get::<_, String>(0))
        .optional()?;
    ensure!(
        table.is_some(),
        "database {} has no runs table; not an experiment database",
        path.display()
    );
    Ok(db)
}
/// Where a run's last-activity timestamp came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivitySource {
    /// Newest of the run directory and its direct children.
    DirectoryMtime,
    /// Fallback: the UTC nanosecond prefix of the run ID.
    RunIdStart,
}
impl ActivitySource {
    fn as_str(self) -> &'static str {
        match self {
            Self::DirectoryMtime => "directory_mtime",
            Self::RunIdStart => "run_id_start",
        }
    }
}
/// Latest activity observed for a run directory.
#[derive(Debug, Clone, Copy)]
pub struct Activity {
    pub unix_seconds: u64,
    pub source: ActivitySource,
}
/// UTC seconds from a `SystemTime`; pre-epoch values clamp to zero.
fn unix_seconds(time: SystemTime) -> u64 {
    time.duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
/// Newest mtime of the directory itself and its direct children.
fn directory_mtime(run: &Path) -> Option<u64> {
    let mut newest = fs::metadata(run)
        .ok()
        .and_then(|m| m.modified().ok())
        .map(unix_seconds);
    let entries = fs::read_dir(run).ok()?;
    for entry in entries.flatten() {
        let modified = entry.metadata().ok().and_then(|m| m.modified().ok());
        if let Some(seconds) = modified.map(unix_seconds) {
            newest = Some(newest.map_or(seconds, |n: u64| n.max(seconds)));
        }
    }
    newest
}
/// UTC seconds encoded as the nanosecond prefix of a run ID.
fn id_start(run_id: &str) -> Option<u64> {
    run_id
        .split_once('-')
        .and_then(|(prefix, _)| prefix.parse::<u64>().ok())
        .map(|nanos| nanos / 1_000_000_000)
}
/// Where the last activity of a run should be measured from.
pub fn activity(run: &Path, run_id: &str) -> Activity {
    match directory_mtime(run) {
        Some(unix_seconds) => Activity {
            unix_seconds,
            source: ActivitySource::DirectoryMtime,
        },
        None => Activity {
            unix_seconds: id_start(run_id).unwrap_or(0),
            source: ActivitySource::RunIdStart,
        },
    }
}
/// Check the artifacts a completed run must have. Missing or empty files fail.
pub fn verify_artifacts(run: &Path) -> Result<Vec<String>> {
    ensure!(
        run.is_dir(),
        "run directory {} does not exist",
        run.display()
    );
    let mut verified = Vec::with_capacity(REQUIRED_ARTIFACTS.len());
    let mut missing = Vec::new();
    for name in REQUIRED_ARTIFACTS {
        let path = run.join(name);
        match fs::metadata(&path) {
            Ok(meta) if meta.is_file() && meta.len() > 0 => verified.push(name.to_owned()),
            Ok(_) => missing.push(format!("{name} (empty or not a regular file)")),
            Err(_) => missing.push(name.to_owned()),
        }
    }
    ensure!(
        missing.is_empty(),
        "run {} is missing required artifacts: {}",
        run.display(),
        missing.join(", ")
    );
    Ok(verified)
}
/// Current reason text stored on a row, if any.
fn current_error(db: &Connection, run_id: &str) -> Result<Option<String>> {
    let mut statement = db.prepare("SELECT error FROM runs WHERE id=?1")?;
    let value: Option<Option<String>> = statement
        .query_row([run_id], |row| row.get::<_, Option<String>>(0))
        .optional()?;
    Ok(value.flatten())
}
/// Guarded status transition. Returns `false` when the row is not in `from`,
/// which is how a `COMPLETED` row is protected from being overwritten.
pub fn transition(
    db: &Connection,
    run_id: &str,
    from: Status,
    to: Status,
    reason: Option<&str>,
) -> Result<bool> {
    ensure!(from != to, "lifecycle transition is a no-op");
    let reason = match reason {
        Some(reason) => match current_error(db, run_id)? {
            Some(previous) if !previous.trim().is_empty() => {
                Some(format!("{reason} | previous error: {previous}"))
            }
            _ => Some(reason.to_owned()),
        },
        None => None,
    };
    let changed = db.execute(
        "UPDATE runs SET status=?2,error=?3 WHERE id=?1 AND status=?4",
        params![run_id, to.as_str(), reason, from.as_str()],
    )?;
    Ok(changed == 1)
}
/// Record a run as `COMPLETED`; fails when the row is not `RUNNING` anymore, so
/// an existing `COMPLETED`/`INVALID` row is never overwritten.
pub fn complete(db: &Connection, run_id: &str, summary: &impl Serialize) -> Result<()> {
    let changed = db.execute(
        "UPDATE runs SET status='COMPLETED',summary=?2 WHERE id=?1 AND status='RUNNING'",
        params![run_id, serde_json::to_string(summary)?],
    )?;
    ensure!(
        changed == 1,
        "run {run_id} is not RUNNING; refusing to mark it COMPLETED"
    );
    Ok(())
}
/// Record a run as `FAILED` only while it is still `RUNNING`.
pub fn fail(db: &Connection, run_id: &str, reason: &str) -> Result<bool> {
    transition(db, run_id, Status::Running, Status::Failed, Some(reason))
}
/// The completion-side guard: verify the expected artifacts, and on failure mark
/// the run `INVALID` with the reason instead of `COMPLETED`.
pub fn guard_completion(db: &Connection, run: &Path, run_id: &str) -> Result<Vec<String>> {
    match verify_artifacts(run) {
        Ok(verified) => Ok(verified),
        Err(error) => {
            let reason = format!("{error:#}");
            transition(db, run_id, Status::Running, Status::Invalid, Some(&reason))?;
            let artifact = serde_json::json!({
                "schema_version":SCHEMA_VERSION,
                "run_id":run_id,
                "status":Status::Invalid.as_str(),
                "reason":reason,
                "required_artifacts":REQUIRED_ARTIFACTS,
                "checked_at_unix_seconds":unix_seconds(SystemTime::now()),
            });
            if run.is_dir() {
                atomic_json(&run.join("invalid.json"), &artifact)
                    .with_context(|| format!("write INVALID reason for {run_id}"))?;
            }
            Err(error)
        }
    }
}
/// Recovery request.
#[derive(Debug, Clone)]
pub struct RecoverOptions {
    /// SQLite database holding run rows.
    pub db: PathBuf,
    /// A `RUNNING` row is stale once its last activity is at least this old.
    pub older_than_seconds: u64,
    /// Report what would change without writing anything.
    pub dry_run: bool,
}
/// One scanned row, with the decision taken for it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Row {
    pub id: String,
    pub status_before: String,
    pub status_after: String,
    pub path: String,
    pub last_activity_unix_seconds: Option<u64>,
    pub last_activity_source: Option<String>,
    pub age_seconds: Option<u64>,
    pub reason: String,
}
/// Row counts for the recovery report.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Counts {
    pub scanned: usize,
    pub running: usize,
    /// Rows set to `INTERRUPTED` (or that would be, under `--dry-run`).
    pub stale: usize,
    /// `RUNNING` rows younger than the threshold.
    pub fresh: usize,
    pub skipped: usize,
}
/// Persisted recovery report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecoveryReport {
    /// Document schema version. A value this build does not know is refused rather than guessed at.
    pub schema_version: u32,
    /// Path to the lifecycle database that was inspected.
    pub db: String,
    /// Whether anything was written. A dry run changes no row.
    pub dry_run: bool,
    /// The staleness threshold that was applied, in seconds.
    pub older_than_seconds: u64,
    /// When the recovery decision was made, in Unix seconds.
    pub evaluated_at_unix_seconds: u64,
    /// The staleness rule as applied, recorded so the decision can be re-derived.
    pub stale_predicate: String,
    /// Row counts before and after. A dry run reports the same counts with nothing written.
    pub counts: Counts,
    /// Stale `RUNNING` rows, recovered (or that would be under `--dry-run`).
    pub interrupted: Vec<Row>,
    /// Rows deliberately left untouched, with the reason.
    pub skipped: Vec<Row>,
}
/// Recover stale `RUNNING` rows as `INTERRUPTED`. Rows are preserved, never deleted.
pub fn recover(options: &RecoverOptions) -> Result<RecoveryReport> {
    let db = open_existing(&options.db)?;
    let now = unix_seconds(SystemTime::now());
    let rows: Vec<(String, String, String)> = {
        let mut statement = db.prepare("SELECT id,status,path FROM runs ORDER BY id")?;
        let mapped = statement.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
            ))
        })?;
        mapped.collect::<rusqlite::Result<Vec<_>>>()?
    };
    let mut counts = Counts {
        scanned: 0,
        running: 0,
        stale: 0,
        fresh: 0,
        skipped: 0,
    };
    let mut interrupted = Vec::new();
    let mut skipped = Vec::new();
    for (id, status, path) in rows {
        counts.scanned += 1;
        if status != Status::Running.as_str() {
            counts.skipped += 1;
            skipped.push(Row {
                id,
                status_before: status.clone(),
                status_after: status.clone(),
                path,
                last_activity_unix_seconds: None,
                last_activity_source: None,
                age_seconds: None,
                reason: format!("status {status} is not RUNNING"),
            });
            continue;
        }
        counts.running += 1;
        let activity = activity(Path::new(&path), &id);
        let age = now.saturating_sub(activity.unix_seconds);
        if age < options.older_than_seconds {
            counts.fresh += 1;
            counts.skipped += 1;
            skipped.push(Row {
                id,
                status_before: status.clone(),
                status_after: status,
                path,
                last_activity_unix_seconds: Some(activity.unix_seconds),
                last_activity_source: Some(activity.source.as_str().into()),
                age_seconds: Some(age),
                reason: format!(
                    "last activity {age}s old is below --older-than {}",
                    options.older_than_seconds
                ),
            });
            continue;
        }
        let reason = format!(
            "recovered by explicit recover: RUNNING with no activity for {age}s \
             (>= --older-than {})",
            options.older_than_seconds
        );
        if !options.dry_run {
            let changed = transition(
                &db,
                &id,
                Status::Running,
                Status::Interrupted,
                Some(&reason),
            )?;
            if !changed {
                counts.skipped += 1;
                skipped.push(Row {
                    id,
                    status_before: status.clone(),
                    status_after: status,
                    path,
                    last_activity_unix_seconds: Some(activity.unix_seconds),
                    last_activity_source: Some(activity.source.as_str().into()),
                    age_seconds: Some(age),
                    reason: "row changed concurrently; left untouched".into(),
                });
                continue;
            }
            let run = Path::new(&path);
            if run.is_dir() {
                atomic_json(
                    &run.join("interrupted.json"),
                    &serde_json::json!({
                        "schema_version":SCHEMA_VERSION,
                        "run_id":id,
                        "status":Status::Interrupted.as_str(),
                        "status_before":Status::Running.as_str(),
                        "reason":reason,
                        "last_activity_unix_seconds":activity.unix_seconds,
                        "last_activity_source":activity.source.as_str(),
                        "interrupted_at_unix_seconds":now,
                        "resume_supported":false,
                    }),
                )
                .with_context(|| format!("write interruption reason for {id}"))?;
            }
        }
        counts.stale += 1;
        interrupted.push(Row {
            id,
            status_before: Status::Running.as_str().into(),
            status_after: Status::Interrupted.as_str().into(),
            path,
            last_activity_unix_seconds: Some(activity.unix_seconds),
            last_activity_source: Some(activity.source.as_str().into()),
            age_seconds: Some(age),
            reason,
        });
    }
    Ok(RecoveryReport {
        schema_version: SCHEMA_VERSION,
        db: options.db.display().to_string(),
        dry_run: options.dry_run,
        older_than_seconds: options.older_than_seconds,
        evaluated_at_unix_seconds: now,
        stale_predicate: STALE_PREDICATE.into(),
        counts,
        interrupted,
        skipped,
    })
}
/// Parse a persisted status spelling.
impl std::str::FromStr for Status {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        [
            Self::Created,
            Self::Queued,
            Self::Running,
            Self::Completed,
            Self::Failed,
            Self::Interrupted,
            Self::Invalid,
        ]
        .into_iter()
        .find(|status| status.as_str() == s)
        .with_context(|| format!("unsupported lifecycle status {s:?}"))
    }
}
/// Read one run's current status from the database at `db`, if the row exists.
pub fn run_status(db: &Path, run_id: &str) -> Result<Option<Status>> {
    let connection = open_existing(db)?;
    let mut statement = connection.prepare("SELECT status FROM runs WHERE id=?1")?;
    let value: Option<String> = statement
        .query_row([run_id], |row| row.get::<_, String>(0))
        .optional()?;
    value.map(|status| Status::from_str(&status)).transpose()
}
/// Read a single row's status; test and diagnostic helper over a live connection.
#[cfg(test)]
fn status_of(db: &Connection, run_id: &str) -> Result<Option<Status>> {
    let mut statement = db.prepare("SELECT status FROM runs WHERE id=?1")?;
    let value: Option<String> = statement
        .query_row([run_id], |row| row.get::<_, String>(0))
        .optional()?;
    value.map(|status| Status::from_str(&status)).transpose()
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    struct Scratch {
        root: PathBuf,
    }
    impl Scratch {
        fn new(name: &str) -> Self {
            let unique = COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
            let root = std::env::var_os("COMMANDCODE_SCRATCHPAD")
                .map(PathBuf::from)
                .unwrap_or_else(std::env::temp_dir)
                .join(format!(
                    "paramend-lifecycle-{name}-{}-{unique}",
                    std::process::id()
                ));
            let _ = fs::remove_dir_all(&root);
            Self { root }
        }
        fn db(&self) -> PathBuf {
            self.root.join("experiments.sqlite")
        }
        fn run(&self, id: &str) -> PathBuf {
            self.root.join("runs").join(id)
        }
        fn create_run(&self, id: &str, artifacts: &[&str]) -> Result<PathBuf> {
            let run = self.run(id);
            fs::create_dir_all(&run)?;
            for name in artifacts {
                fs::write(run.join(name), b"{}")?;
            }
            Ok(run)
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }
    fn now_nanos(offset_seconds: i64) -> u64 {
        let now = unix_seconds(SystemTime::now()) as i64;
        ((now + offset_seconds).max(0) as u64) * 1_000_000_000
    }
    fn id(offset_seconds: i64) -> String {
        format!("{}-deadbeef00", now_nanos(offset_seconds))
    }
    /// Age a run directory so staleness is deterministic without a clock override.
    fn set_mtime(run: &Path, offset_seconds: i64) -> Result<()> {
        let now = SystemTime::now();
        let delta = std::time::Duration::from_secs(offset_seconds.unsigned_abs());
        let target = if offset_seconds < 0 {
            now.checked_sub(delta).context("clock")?
        } else {
            now.checked_add(delta).context("clock")?
        };
        let handle = fs::File::open(run)?;
        handle.set_times(fs::FileTimes::new().set_modified(target))?;
        Ok(())
    }
    fn insert(db: &Connection, id: &str, status: Status, path: &Path) -> Result<()> {
        db.execute(
            "INSERT INTO runs(id,status,config_hash,feature_hash,path) VALUES(?1,?2,'c','f',?3)",
            params![id, status.as_str(), path.display().to_string()],
        )?;
        Ok(())
    }
    fn options(scratch: &Scratch, older_than_seconds: u64, dry_run: bool) -> RecoverOptions {
        RecoverOptions {
            db: scratch.db(),
            older_than_seconds,
            dry_run,
        }
    }
    #[test]
    fn missing_database_is_an_error_not_an_empty_success() -> Result<()> {
        let scratch = Scratch::new("missing-db");
        fs::create_dir_all(&scratch.root)?;
        match recover(&RecoverOptions {
            db: scratch.root.join("does-not-exist.sqlite"),
            older_than_seconds: 60,
            dry_run: true,
        }) {
            Err(error) => assert!(
                format!("{error:#}").contains("does not exist"),
                "unexpected error: {error:#}"
            ),
            Ok(_) => panic!("a wrong --db path must fail, not report an empty sweep"),
        }
        assert!(!scratch.root.join("does-not-exist.sqlite").exists());
        let other = scratch.root.join("other.sqlite");
        drop(Connection::open(&other).context("create")?);
        match recover(&RecoverOptions {
            db: other,
            older_than_seconds: 60,
            dry_run: true,
        }) {
            Err(error) => assert!(
                format!("{error:#}").contains("no runs table"),
                "unexpected error: {error:#}"
            ),
            Ok(_) => panic!("a database without a runs table must fail"),
        }
        Ok(())
    }
    #[test]
    fn dry_run_does_not_mutate() -> Result<()> {
        let scratch = Scratch::new("dry-run");
        let stale = id(-7200);
        let run = scratch.create_run(&stale, &[])?;
        set_mtime(&run, -7200)?;
        let db = open(&scratch.db())?;
        insert(&db, &stale, Status::Running, &run)?;
        drop(db);
        let report = recover(&options(&scratch, 3600, true))?;
        assert!(report.dry_run);
        assert_eq!(report.counts.stale, 1);
        assert_eq!(report.counts.running, 1);
        assert_eq!(report.interrupted.len(), 1);
        assert_eq!(report.interrupted[0].status_after, "INTERRUPTED");
        let db = open(&scratch.db())?;
        assert_eq!(status_of(&db, &stale)?, Some(Status::Running));
        assert!(!run.join("interrupted.json").exists());
        let report = recover(&options(&scratch, 3600, false))?;
        assert!(!report.dry_run);
        assert_eq!(report.counts.stale, 1);
        assert_eq!(status_of(&db, &stale)?, Some(Status::Interrupted));
        assert!(run.join("interrupted.json").is_file());
        assert_eq!(recover(&options(&scratch, 3600, false))?.counts.stale, 0);
        Ok(())
    }
    #[test]
    fn recovery_touches_only_stale_running_rows() -> Result<()> {
        let scratch = Scratch::new("stale-only");
        let db = open(&scratch.db())?;
        let stale = id(-9000);
        let fresh = id(-30);
        let completed = id(-9100);
        let failed = id(-9200);
        let interrupted = id(-9300);
        let missing = id(-9400);
        for (id, status, offset) in [
            (&stale, Status::Running, Some(-9000)),
            (&fresh, Status::Running, Some(-30)),
            (&completed, Status::Completed, Some(-9000)),
            (&failed, Status::Failed, Some(-9000)),
            (&interrupted, Status::Interrupted, Some(-9000)),
        ] {
            let run = scratch.create_run(id, &[])?;
            if let Some(offset) = offset
                && id != &fresh
            {
                set_mtime(&run, offset)?;
            }
            insert(&db, id, status, &run)?;
        }
        insert(
            &db,
            &missing,
            Status::Running,
            &scratch.root.join("runs").join("absent"),
        )?;
        let report = recover(&options(&scratch, 3600, false))?;
        assert_eq!(report.counts.scanned, 6);
        assert_eq!(report.counts.running, 3);
        assert_eq!(report.counts.stale, 2, "{report:?}");
        assert_eq!(report.counts.fresh, 1);
        assert_eq!(report.counts.skipped, 4);
        assert_eq!(status_of(&db, &stale)?, Some(Status::Interrupted));
        assert_eq!(status_of(&db, &fresh)?, Some(Status::Running));
        assert_eq!(status_of(&db, &completed)?, Some(Status::Completed));
        assert_eq!(status_of(&db, &failed)?, Some(Status::Failed));
        assert_eq!(status_of(&db, &interrupted)?, Some(Status::Interrupted));
        assert_eq!(status_of(&db, &missing)?, Some(Status::Interrupted));
        assert!(
            report
                .interrupted
                .iter()
                .any(|row| row.last_activity_source.as_deref() == Some("run_id_start"))
        );
        Ok(())
    }
    #[test]
    fn completed_rows_are_never_overwritten() -> Result<()> {
        let scratch = Scratch::new("completed-guard");
        let db = open(&scratch.db())?;
        let completed = id(-9000);
        let run = scratch.create_run(&completed, &[])?;
        insert(&db, &completed, Status::Completed, &run)?;
        assert!(!transition(
            &db,
            &completed,
            Status::Running,
            Status::Interrupted,
            Some("should not apply")
        )?);
        assert_eq!(status_of(&db, &completed)?, Some(Status::Completed));
        assert!(!fail(&db, &completed, "should not apply")?);
        assert_eq!(status_of(&db, &completed)?, Some(Status::Completed));
        assert!(complete(&db, &completed, &serde_json::json!({"x":1})).is_err());
        assert_eq!(status_of(&db, &completed)?, Some(Status::Completed));
        Ok(())
    }
    #[test]
    fn completion_guard_rejects_missing_artifacts() -> Result<()> {
        let scratch = Scratch::new("guard");
        let run_id = id(-10);
        let run = scratch.create_run(&run_id, &["config.json", "summary.json"])?;
        let error = verify_artifacts(&run).err().context("must reject")?;
        let rendered = format!("{error:#}");
        for name in [
            "checkpoint.json",
            "predictions.json",
            "validation_predictions.json",
        ] {
            assert!(rendered.contains(name), "{name} not in {rendered}");
        }
        assert!(!rendered.contains("summary.json"));
        let db = open(&scratch.db())?;
        insert(&db, &run_id, Status::Running, &run)?;
        assert!(guard_completion(&db, &run, &run_id).is_err());
        assert_eq!(status_of(&db, &run_id)?, Some(Status::Invalid));
        let artifact: serde_json::Value =
            serde_json::from_slice(&fs::read(run.join("invalid.json"))?)?;
        assert_eq!(artifact["status"], "INVALID");
        assert!(complete(&db, &run_id, &serde_json::json!({"x":1})).is_err());
        assert_eq!(status_of(&db, &run_id)?, Some(Status::Invalid));
        Ok(())
    }
    #[test]
    fn completion_guard_accepts_full_artifacts() -> Result<()> {
        let scratch = Scratch::new("guard-ok");
        let run_id = id(-10);
        let run = scratch.create_run(&run_id, &REQUIRED_ARTIFACTS)?;
        assert_eq!(verify_artifacts(&run)?.len(), REQUIRED_ARTIFACTS.len());
        let db = open(&scratch.db())?;
        insert(&db, &run_id, Status::Running, &run)?;
        assert_eq!(guard_completion(&db, &run, &run_id)?.len(), 5);
        complete(&db, &run_id, &serde_json::json!({"x":1}))?;
        assert_eq!(status_of(&db, &run_id)?, Some(Status::Completed));
        Ok(())
    }
    #[test]
    fn empty_artifact_fails_the_guard() -> Result<()> {
        let scratch = Scratch::new("guard-empty");
        let run = scratch.create_run("a", &REQUIRED_ARTIFACTS)?;
        fs::write(run.join("predictions.json"), b"")?;
        let error = verify_artifacts(&run).err().context("must reject")?;
        assert!(format!("{error:#}").contains("predictions.json"));
        Ok(())
    }
    #[test]
    fn interruption_preserves_the_previous_error() -> Result<()> {
        let scratch = Scratch::new("preserve");
        let db = open(&scratch.db())?;
        let run_id = id(-9000);
        let run = scratch.create_run(&run_id, &[])?;
        set_mtime(&run, -9000)?;
        insert(&db, &run_id, Status::Running, &run)?;
        db.execute(
            "UPDATE runs SET error='earlier warning' WHERE id=?1",
            [&run_id],
        )?;
        recover(&options(&scratch, 3600, false))?;
        let stored = current_error(&db, &run_id)?;
        assert!(
            stored
                .as_deref()
                .is_some_and(|s| s.contains("earlier warning")),
            "{stored:?}"
        );
        Ok(())
    }
    #[test]
    fn status_spellings_are_stable() {
        for status in [
            Status::Created,
            Status::Queued,
            Status::Running,
            Status::Completed,
            Status::Failed,
            Status::Interrupted,
            Status::Invalid,
        ] {
            assert_eq!(status.to_string(), status.as_str());
            assert!(status.as_str().bytes().all(|b| b.is_ascii_uppercase()));
        }
    }
}
