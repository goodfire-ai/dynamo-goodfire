// SPDX-License-Identifier: Apache-2.0

//! Loading `--monitor-rules` files and constructing the `goodfire-monitor` registry.

use std::{
    env, fs,
    path::{Path, PathBuf},
};

pub use goodfire_monitor::rules::{Action, MonitorRules, Rule};
use goodfire_monitor::{Error, MonitorRegistry, chat::OpenAiChat, rules::api_key};
use hf_hub::{
    Repo, RepoType,
    api::sync::{Api, ApiBuilder},
};

use super::judge::HttpTransport;

const DEFAULT_RULES_FILENAME: &str = "rules.toml";

/// Parsed `org/repo[@revision][:subpath]` Hugging Face specification.
#[derive(Clone, Debug, PartialEq, Eq)]
struct HfRepoSpec {
    repo_id: String,
    revision: Option<String>,
    filename: String,
}

impl HfRepoSpec {
    fn display(&self) -> String {
        match &self.revision {
            Some(rev) => format!("{}@{}:{}", self.repo_id, rev, self.filename),
            None => format!("{}:{}", self.repo_id, self.filename),
        }
    }

    fn resolve_relative(&self, rel_path: &str) -> Result<String, String> {
        if rel_path.is_empty() || rel_path.starts_with('/') || rel_path.contains('\\') {
            return Err(format!(
                "{}: relative path {rel_path:?} is not valid inside a Hugging Face repo",
                self.display()
            ));
        }
        let mut parts: Vec<&str> = match self.filename.rsplit_once('/') {
            Some((parent, _)) if !parent.is_empty() => parent.split('/').collect(),
            _ => Vec::new(),
        };
        for part in rel_path.split('/') {
            match part {
                "" | "." => {}
                ".." => {
                    if parts.pop().is_none() {
                        return Err(format!(
                            "{}: path {rel_path:?} escapes repository root",
                            self.display()
                        ));
                    }
                }
                other => parts.push(other),
            }
        }
        if parts.is_empty() {
            return Err(format!(
                "{}: path {rel_path:?} escapes repository root",
                self.display()
            ));
        }
        Ok(parts.join("/"))
    }
}

fn is_hf_segment(segment: &str) -> bool {
    let mut bytes = segment.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    first.is_ascii_alphanumeric()
        && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn parse_hf_spec(raw: &str, default_filename: &str) -> Option<HfRepoSpec> {
    if raw.is_empty() || raw.chars().any(char::is_whitespace) || raw.contains('\\') {
        return None;
    }
    if raw.starts_with('/')
        || raw.starts_with("./")
        || raw.starts_with("../")
        || raw.starts_with('~')
    {
        return None;
    }
    let bytes = raw.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
        return None;
    }

    let (repo_and_rev, filename, has_explicit_subpath) = match raw.split_once(':') {
        Some((repo_and_rev, subpath)) => {
            if subpath.is_empty() || subpath.starts_with('/') {
                return None;
            }
            let full = if subpath.ends_with('/') {
                format!("{subpath}{default_filename}")
            } else {
                subpath.to_owned()
            };
            if full.split('/').any(|part| matches!(part, "" | "." | "..")) {
                return None;
            }
            (repo_and_rev, full, true)
        }
        None => (raw, default_filename.to_owned(), false),
    };

    let (repo_id, revision) = match repo_and_rev.split_once('@') {
        Some((repo_id, rev)) => {
            if rev.is_empty() || rev.contains('@') {
                return None;
            }
            (repo_id, Some(rev.to_owned()))
        }
        None => (repo_and_rev, None),
    };

    let (org, repo) = repo_id.split_once('/')?;
    if repo.contains('/') || !is_hf_segment(org) || !is_hf_segment(repo) {
        return None;
    }
    if !has_explicit_subpath && revision.is_none() && repo.ends_with(".toml") {
        return None;
    }

    Some(HfRepoSpec {
        repo_id: repo_id.to_owned(),
        revision,
        filename,
    })
}

fn build_hf_api() -> Result<Api, String> {
    let _ = tokio_rustls::rustls::crypto::ring::default_provider().install_default();
    let mut builder = ApiBuilder::from_env().with_progress(false);
    if let Ok(cache_dir) = env::var("HF_HUB_CACHE")
        && !cache_dir.is_empty()
    {
        builder = builder.with_cache_dir(PathBuf::from(cache_dir));
    }
    if let Ok(token) = env::var("HF_TOKEN")
        && !token.is_empty()
    {
        builder = builder.with_token(Some(token));
    }
    builder
        .build()
        .map_err(|e| format!("monitor rules: failed to initialize Hugging Face client: {e}"))
}

fn load_from_hf(spec: &HfRepoSpec) -> Result<MonitorRules, String> {
    let api = build_hf_api()?;
    let repo = match &spec.revision {
        Some(rev) => api.repo(Repo::with_revision(
            spec.repo_id.clone(),
            RepoType::Model,
            rev.clone(),
        )),
        None => api.model(spec.repo_id.clone()),
    };
    let rules_path = repo.get(&spec.filename).map_err(|e| {
        format!(
            "monitor rules: failed to download {} from Hugging Face: {e}",
            spec.display()
        )
    })?;
    let toml_text = fs::read_to_string(&rules_path).map_err(|e| {
        format!(
            "monitor rules: cannot read downloaded {}: {e}",
            spec.display()
        )
    })?;
    MonitorRules::parse_with_loader(&toml_text, |rel| {
        let repo_file = spec.resolve_relative(rel).map_err(Error::Configuration)?;
        let local_path = repo.get(&repo_file).map_err(|e| {
            Error::Configuration(format!(
                "failed to download {repo_file} from {}: {e}",
                spec.repo_id
            ))
        })?;
        fs::read_to_string(&local_path)
            .map_err(|e| Error::Configuration(format!("cannot read downloaded {repo_file}: {e}")))
    })
    .map_err(|e| e.to_string())
}

/// Load monitor rules from a local TOML file, a local directory containing `rules.toml`,
/// or a Hugging Face repo spec (`org/repo[@rev][:subpath]`, defaulting to `rules.toml`).
pub fn load(path: impl AsRef<Path>) -> Result<MonitorRules, String> {
    let local = path.as_ref();
    if local.exists() {
        if local.is_dir() {
            let candidate = local.join(DEFAULT_RULES_FILENAME);
            if !candidate.is_file() {
                return Err(format!(
                    "monitor rules: expected {DEFAULT_RULES_FILENAME:?} inside directory {}, \
                     but {} does not exist",
                    local.display(),
                    candidate.display()
                ));
            }
            return MonitorRules::load(candidate).map_err(|e| e.to_string());
        }
        return MonitorRules::load(local).map_err(|e| e.to_string());
    }

    let Some(spec) = local
        .to_str()
        .and_then(|raw| parse_hf_spec(raw, DEFAULT_RULES_FILENAME))
    else {
        return MonitorRules::load(local).map_err(|e| e.to_string());
    };
    load_from_hf(&spec)
}

/// Build the `MonitorRegistry` for `rules` over reqwest's judge HTTP transport.
/// Reads every judge's `api_key_env` at startup so missing keys fail immediately.
pub fn registry(rules: &MonitorRules) -> Result<MonitorRegistry<OpenAiChat>, String> {
    rules
        .registry_with(|judge| {
            let key = api_key(judge, |name| env::var(name).ok())?;
            HttpTransport::new(judge, key).map_err(Error::Configuration)
        })
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hf_specs_and_rejects_local_paths() {
        assert_eq!(
            parse_hf_spec("Goodfire/Kimi-K3.1-monitors", DEFAULT_RULES_FILENAME),
            Some(HfRepoSpec {
                repo_id: "Goodfire/Kimi-K3.1-monitors".to_owned(),
                revision: None,
                filename: "rules.toml".to_owned(),
            })
        );
        assert_eq!(
            parse_hf_spec(
                "Goodfire/Kimi-K3.1-monitors@v1.0:sub/rules.toml",
                DEFAULT_RULES_FILENAME
            ),
            Some(HfRepoSpec {
                repo_id: "Goodfire/Kimi-K3.1-monitors".to_owned(),
                revision: Some("v1.0".to_owned()),
                filename: "sub/rules.toml".to_owned(),
            })
        );
        assert_eq!(
            parse_hf_spec("Goodfire/Kimi-K3.1-monitors:sub/", DEFAULT_RULES_FILENAME),
            Some(HfRepoSpec {
                repo_id: "Goodfire/Kimi-K3.1-monitors".to_owned(),
                revision: None,
                filename: "sub/rules.toml".to_owned(),
            })
        );
        for local_or_invalid in [
            "",
            "/etc/dynamo/rules.toml",
            "./rules.toml",
            "../rules.toml",
            "~/rules.toml",
            "configs/rules.toml",
            "C:/rules.toml",
            "org/repo:../escape.toml",
            "org/repo:sub/../escape.toml",
            "org/repo:./rules.toml",
            "org/repo:/abs.toml",
            "org/repo@:rules.toml",
            "org/repo@a@b",
            "only-one-segment",
            "a/b/c",
            "org/repo with space",
        ] {
            assert_eq!(
                parse_hf_spec(local_or_invalid, DEFAULT_RULES_FILENAME),
                None,
                "expected None for {local_or_invalid:?}"
            );
        }
    }

    #[test]
    fn resolves_relative_subpaths_and_rejects_escapes() {
        let root = parse_hf_spec("Goodfire/Kimi-K3.1-monitors", DEFAULT_RULES_FILENAME).unwrap();
        assert_eq!(
            root.resolve_relative("policies/cbrne.md").unwrap(),
            "policies/cbrne.md"
        );
        assert_eq!(
            root.resolve_relative("./policies/cbrne.md").unwrap(),
            "policies/cbrne.md"
        );
        assert!(root.resolve_relative("../escape.md").is_err());
        assert!(root.resolve_relative("policies/../../escape.md").is_err());
        assert!(root.resolve_relative("/abs/policy.md").is_err());
        assert!(root.resolve_relative("policies\\cbrne.md").is_err());
        assert!(root.resolve_relative("").is_err());

        let nested = parse_hf_spec(
            "Goodfire/Kimi-K3.1-monitors:sub/rules.toml",
            DEFAULT_RULES_FILENAME,
        )
        .unwrap();
        assert_eq!(
            nested.resolve_relative("policies/cbrne.md").unwrap(),
            "sub/policies/cbrne.md"
        );
        assert_eq!(
            nested.resolve_relative("../shared.md").unwrap(),
            "shared.md"
        );
        assert!(nested.resolve_relative("../../escape.md").is_err());
    }

    #[test]
    fn loads_rules_from_local_directory() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(
            dir.path().join("rules.toml"),
            "[[rules]]\nmonitor = 'harm'\naction = 'log'\nthreshold = 0.5\n",
        )
        .unwrap();
        let rules = load(dir.path()).unwrap();
        assert_eq!(rules.rules.len(), 1);
        assert_eq!(rules.rules[0].monitor, "harm");

        let empty_dir = tempfile::tempdir().unwrap();
        let err = load(empty_dir.path()).unwrap_err();
        assert!(err.contains("rules.toml"), "{err}");
    }
}
