//! The server's configuration: each setting is a flag and an environment
//! variable of the same name (the flag wins). `api/README.md` lists them.

use anyhow::{Context, Result, bail};
use clap::Args;
use std::collections::BTreeMap;
use std::path::PathBuf;

const MIB: u64 = 1024 * 1024;

#[derive(Args, Clone, Debug)]
pub struct Config {
    /// Where the database, uploaded files and job folders are kept
    #[arg(long, env = "DATA_DIR", default_value = "./data")]
    pub data_dir: PathBuf,
    /// Address the HTTP server listens on (behind a TLS-terminating proxy)
    #[arg(long, env = "BIND", default_value = "127.0.0.1:8080")]
    pub bind: String,
    /// The API's public URL, for links in responses and Stripe redirects
    #[arg(long, env = "PUBLIC_BASE_URL", default_value = "http://localhost:8080")]
    pub public_base_url: String,

    /// The rfpii binary
    #[arg(long, env = "RFPII_BIN", default_value = "rfpii")]
    pub rfpii_bin: PathBuf,
    /// The templates folder given to every job
    #[arg(long, env = "RFPII_TEMPLATES", default_value = "/opt/rfpii/templates")]
    pub rfpii_templates: PathBuf,
    /// The platform's manifest signing key (its passphrase in $RFPII_SIGN_PASSWORD)
    #[arg(long, env = "SIGN_KEY", default_value = "/keys/signing_key.pem")]
    pub sign_key: PathBuf,
    /// A certificate to sign the PDFs with (its password in $RFPII_CERT_PASSWORD)
    #[arg(long, env = "CERTIFICATE")]
    pub certificate: Option<PathBuf>,
    /// The model host for jobs (Ollama Cloud when unset; key in $OLLAMA_API_KEY)
    #[arg(long, env = "OLLAMA_HOST")]
    pub ollama_host: Option<String>,
    /// Orchestrator models, in order of preference (empty: none)
    #[arg(long, env = "ORCHESTRATOR_MODELS", default_value = "gpt-oss:120b", value_delimiter = ',')]
    pub orchestrator_models: Vec<String>,
    /// Vision models, in order of preference (empty: none)
    #[arg(long, env = "VISION_MODELS", default_value = "gemma4:31b", value_delimiter = ',')]
    pub vision_models: Vec<String>,
    /// Model hosts in Kenya: calls to them are not transfers abroad
    #[arg(long, env = "KENYA_HOSTS", value_delimiter = ',')]
    pub kenya_hosts: Vec<String>,
    /// Model requests a job may make per form it is given (its budget)
    #[arg(long, env = "MODEL_REQUESTS_PER_FORM", default_value_t = 40)]
    pub model_requests_per_form: u64,
    /// Pages a job has the vision model review at once. Every worker's job
    /// takes this many, and they share the model account: Ollama Cloud
    /// refused more than 12 at once from the account this was tested with
    #[arg(long, env = "MODEL_CONCURRENCY_PER_JOB", default_value_t = 5, value_parser = clap::value_parser!(u32).range(1..))]
    pub model_concurrency_per_job: u32,
    /// Wall-clock limit of one job, in seconds
    #[arg(long, env = "JOB_TIMEOUT_SECS", default_value_t = 12 * 3600)]
    pub job_timeout_secs: u64,

    /// Free forms every account has once, when it starts (never renewed)
    #[arg(long, env = "FREE_FORMS", default_value_t = 5)]
    pub free_forms: i64,
    /// Forms in a package (beyond the free forms, forms are sold in packages)
    #[arg(long, env = "PACKAGE_FORMS", default_value_t = 100)]
    pub package_forms: i64,
    /// A package's price in cents, before the card fee and VAT
    #[arg(long, env = "PACKAGE_PRICE_CENTS", default_value_t = 3500)]
    pub package_price_cents: i64,
    /// VAT on every purchase, in basis points (1600: 16%)
    #[arg(long, env = "VAT_RATE_BASIS_POINTS", default_value_t = 1600)]
    pub vat_rate_basis_points: i64,
    /// The card processor's rate, in basis points of the charge (440: 4.4%)
    #[arg(long, env = "CARD_FEE_BASIS_POINTS", default_value_t = 440)]
    pub card_fee_basis_points: i64,
    /// The card processor's fixed fee per charge, in cents
    #[arg(long, env = "CARD_FEE_FIXED_CENTS", default_value_t = 30)]
    pub card_fee_fixed_cents: i64,
    /// Most packages one purchase may hold
    #[arg(long, env = "MAX_PACKAGES_PER_PURCHASE", default_value_t = 100)]
    pub max_packages_per_purchase: i64,
    /// Days form credits last once added (0: they never expire)
    #[arg(long, env = "CREDIT_EXPIRY_DAYS", default_value_t = 0)]
    pub credit_expiry_days: i64,
    /// Token prices per model, micro-dollars per million tokens: MODEL=IN/OUT,...
    #[arg(long, env = "MODEL_PRICES", default_value = "gemma4:31b=140000/400000,gpt-oss:120b=150000/600000")]
    pub model_prices: String,
    /// Server price per vCPU-hour, in micro-dollars, for each job's actual cost
    #[arg(long, env = "SERVER_PRICE_PER_VCPU_HOUR_MICROUSD", default_value_t = 59850)]
    pub server_price_per_vcpu_hour_microusd: i64,

    /// Days a job's inputs are kept after it ends (0: deleted when it ends)
    #[arg(long, env = "RETENTION_INPUT_DAYS", default_value_t = 0)]
    pub retention_input_days: i64,
    /// Days a job's outputs are kept after it ends
    #[arg(long, env = "RETENTION_OUTPUT_DAYS", default_value_t = 30)]
    pub retention_output_days: i64,
    /// Hours an uploaded file no job has used is kept
    #[arg(long, env = "RETENTION_UNUSED_FILE_HOURS", default_value_t = 24)]
    pub retention_unused_file_hours: i64,
    /// Seconds between retention sweeps
    #[arg(long, env = "SWEEP_INTERVAL_SECS", default_value_t = 300)]
    pub sweep_interval_secs: u64,

    /// Largest file accepted by POST /v1/files, in bytes
    #[arg(long, env = "MAX_UPLOAD_BYTES", default_value_t = 512 * MIB)]
    pub max_upload_bytes: u64,
    /// Most entries a zip may hold
    #[arg(long, env = "MAX_ZIP_ENTRIES", default_value_t = 20_000)]
    pub max_zip_entries: u64,
    /// Most bytes a zip may expand to
    #[arg(long, env = "MAX_ZIP_UNCOMPRESSED_BYTES", default_value_t = 4096 * MIB)]
    pub max_zip_uncompressed_bytes: u64,
    /// Most files one job may name
    #[arg(long, env = "MAX_FILES_PER_JOB", default_value_t = 1000)]
    pub max_files_per_job: usize,
    /// Most forms one job may hold
    #[arg(long, env = "MAX_FORMS_PER_JOB", default_value_t = 100_000)]
    pub max_forms_per_job: i64,
    /// Largest JSON request body, in bytes
    #[arg(long, env = "MAX_JSON_BYTES", default_value_t = MIB as usize)]
    pub max_json_bytes: usize,
    /// Largest POST /v1/verify body, in bytes
    #[arg(long, env = "MAX_VERIFY_BYTES", default_value_t = 64 * MIB)]
    pub max_verify_bytes: u64,
    /// `rfpii verify` runs at once
    #[arg(long, env = "VERIFY_CONCURRENCY", default_value_t = 2)]
    pub verify_concurrency: usize,
    /// Time limit of one HTTP request, in seconds
    #[arg(long, env = "REQUEST_TIMEOUT_SECS", default_value_t = 300)]
    pub request_timeout_secs: u64,

    /// Requests per second per API key (token bucket refill)
    #[arg(long, env = "RATE_LIMIT_PER_SEC", default_value_t = 10.0)]
    pub rate_limit_per_sec: f64,
    /// Burst per API key (token bucket size)
    #[arg(long, env = "RATE_LIMIT_BURST", default_value_t = 60)]
    pub rate_limit_burst: u32,
    /// Requests per second per IP address on the public routes
    #[arg(long, env = "PUBLIC_RATE_LIMIT_PER_SEC", default_value_t = 0.2)]
    pub public_rate_limit_per_sec: f64,
    /// Burst per IP address on the public routes
    #[arg(long, env = "PUBLIC_RATE_LIMIT_BURST", default_value_t = 10)]
    pub public_rate_limit_burst: u32,
    /// Take the client's address from the last X-Forwarded-For entry (set it
    /// only behind a reverse proxy that writes that header)
    #[arg(long, env = "TRUST_FORWARDED_FOR", default_value_t = false)]
    pub trust_forwarded_for: bool,
    /// Origins allowed by CORS (none: CORS off)
    #[arg(long, env = "CORS_ALLOW_ORIGINS", value_delimiter = ',')]
    pub cors_allow_origins: Vec<String>,

    /// Accounts (their ids, or `*` for every account) whose jobs may publish
    /// their released forms in the public library (`"library": true`);
    /// none: the library stays empty
    #[arg(long, env = "LIBRARY_PUBLISHERS", value_delimiter = ',')]
    pub library_publishers: Vec<String>,
    /// What the library's reader shows of each page: "original" (the scan
    /// as it was sent, personal data included) or "redacted". The download
    /// is always the redacted PDF.
    #[arg(long, env = "LIBRARY_PAGES", default_value = "original")]
    pub library_pages: String,
    /// The library's name, at the top of its pages
    #[arg(long, env = "LIBRARY_TITLE", default_value = "Results library")]
    pub library_title: String,
    /// Width of the library's page images, px
    #[arg(long, env = "LIBRARY_PAGE_WIDTH", default_value_t = 1400)]
    pub library_page_width: u32,
    /// The organisation that runs the library, named above its pages (none: not named)
    #[arg(long, env = "LIBRARY_ORG_NAME", default_value = "")]
    pub library_org_name: String,
    /// A logo for the library's pages (PNG, JPEG, SVG, WebP or GIF; none: no logo)
    #[arg(long, env = "LIBRARY_LOGO")]
    pub library_logo: Option<PathBuf>,
    /// Links above the library's pages, LABEL=URL,... (https, http, mailto or tel)
    #[arg(long, env = "LIBRARY_LINKS", value_delimiter = ',')]
    pub library_links: Vec<String>,
    /// The library's accent colour, #RRGGBB (buttons, the top rule; none: the default)
    #[arg(long, env = "LIBRARY_ACCENT")]
    pub library_accent: Option<String>,
    /// Most forms one "Download all" zip may hold
    #[arg(long, env = "LIBRARY_ZIP_MAX_FORMS", default_value_t = 2000)]
    pub library_zip_max_forms: usize,
    /// Requests per second per IP address on the library's pages and images
    #[arg(long, env = "LIBRARY_RATE_LIMIT_PER_SEC", default_value_t = 5.0)]
    pub library_rate_limit_per_sec: f64,
    /// Burst per IP address on the library's pages and images
    #[arg(long, env = "LIBRARY_RATE_LIMIT_BURST", default_value_t = 120)]
    pub library_rate_limit_burst: u32,

    /// Token for /v1/admin/* (unset: those routes are off)
    #[arg(long, env = "ADMIN_TOKEN", hide_env_values = true)]
    pub admin_token: Option<String>,
    /// Token for /metrics (unset: /metrics is open; keep it off the public proxy)
    #[arg(long, env = "METRICS_TOKEN", hide_env_values = true)]
    pub metrics_token: Option<String>,

    /// Stripe secret key (unset: no Checkout; the operator adds packages paid otherwise)
    #[arg(long, env = "STRIPE_SECRET_KEY", hide_env_values = true)]
    pub stripe_secret_key: Option<String>,
    /// The Stripe tax rate for VAT (16%, exclusive), set on every Checkout line
    #[arg(long, env = "STRIPE_TAX_RATE_ID")]
    pub stripe_tax_rate_id: Option<String>,
    /// The signing secret of the Stripe webhook endpoint
    #[arg(long, env = "STRIPE_WEBHOOK_SECRET", hide_env_values = true)]
    pub stripe_webhook_secret: Option<String>,
    /// Stripe's API base URL (a stub in tests)
    #[arg(long, env = "STRIPE_API_BASE", default_value = "https://api.stripe.com")]
    pub stripe_api_base: String,
    /// Oldest Stripe-Signature timestamp accepted, in seconds
    #[arg(long, env = "STRIPE_SIGNATURE_TOLERANCE_SECS", default_value_t = 300)]
    pub stripe_signature_tolerance_secs: i64,

    /// Seconds before each webhook retry
    #[arg(long, env = "WEBHOOK_RETRY_SCHEDULE", default_value = "5,30,120,600,3600,21600", value_delimiter = ',')]
    pub webhook_retry_schedule: Vec<u64>,
    /// Allow webhook URLs over plain HTTP and to private addresses
    #[arg(long, env = "WEBHOOK_ALLOW_PRIVATE", default_value_t = false)]
    pub webhook_allow_private: bool,
    /// Time limit of one webhook delivery, in seconds
    #[arg(long, env = "WEBHOOK_TIMEOUT_SECS", default_value_t = 10)]
    pub webhook_timeout_secs: u64,

    /// Seconds a worker's lease on a job lasts without a heartbeat
    #[arg(long, env = "LEASE_SECS", default_value_t = 60)]
    pub lease_secs: i64,
    /// Times a job is started before it is failed
    #[arg(long, env = "MAX_ATTEMPTS", default_value_t = 3)]
    pub max_attempts: i64,
    /// How often idle workers and background tasks look for work, in ms
    #[arg(long, env = "POLL_INTERVAL_MS", default_value_t = 1000)]
    pub poll_interval_ms: u64,
    /// Seconds running jobs get to finish at shutdown before they are re-queued
    #[arg(long, env = "SHUTDOWN_GRACE_SECS", default_value_t = 30)]
    pub shutdown_grace_secs: u64,

    /// The platform's name, as a processor in each controller record
    #[arg(long, env = "PLATFORM_NAME", default_value = "rfpii API")]
    pub platform_name: String,
    /// Country (ISO 3166) where the platform processes the forms
    #[arg(long, env = "PLATFORM_COUNTRY", default_value = "KE")]
    pub platform_country: String,
    /// The model host's operator, as a processor
    #[arg(long, env = "MODEL_HOST_NAME", default_value = "Ollama")]
    pub model_host_name: String,
    /// Country of the model host
    #[arg(long, env = "MODEL_HOST_COUNTRY", default_value = "US")]
    pub model_host_country: String,
    /// Where the price is explained
    #[arg(long, env = "PRICING_URL", default_value = "https://github.com/masukuma/ResultFormPIIRemover/blob/main/PRICING.md")]
    pub pricing_url: String,
    /// Base of the problem type URIs (API.md, whose anchors document them)
    #[arg(long, env = "PROBLEM_TYPE_BASE", default_value = "https://github.com/masukuma/ResultFormPIIRemover/blob/main/API.md")]
    pub problem_type_base: String,
}

/// A model's token prices, in micro-dollars per million tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenPrice {
    pub input: i64,
    pub output: i64,
}

impl Config {
    /// The token prices of `MODEL_PRICES`, by model.
    pub fn token_prices(&self) -> Result<BTreeMap<String, TokenPrice>> {
        parse_model_prices(&self.model_prices)
    }

    /// The rates purchases are quoted at.
    pub fn rates(&self) -> crate::quote::Rates {
        crate::quote::Rates {
            package_forms: self.package_forms,
            package_price_cents: self.package_price_cents,
            vat_basis_points: self.vat_rate_basis_points,
            card_fee_basis_points: self.card_fee_basis_points,
            card_fee_fixed_cents: self.card_fee_fixed_cents,
        }
    }

    /// Trim the lists and drop their empty items: `VISION_MODELS=` means
    /// no vision model, not a model named "". An optional setting that is
    /// empty or only blanks is unset: `ADMIN_TOKEN=` turns the admin routes
    /// off, and `STRIPE_WEBHOOK_SECRET=` is no secret, not an empty HMAC
    /// key anyone can sign with (a compose file's `${VAR:-}` gives "").
    pub fn normalize(&mut self) {
        for list in
            [&mut self.orchestrator_models, &mut self.vision_models, &mut self.kenya_hosts, &mut self.cors_allow_origins, &mut self.library_publishers, &mut self.library_links]
        {
            *list = list.iter().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        }
        for setting in
            [&mut self.admin_token, &mut self.metrics_token, &mut self.stripe_secret_key, &mut self.stripe_tax_rate_id, &mut self.stripe_webhook_secret, &mut self.ollama_host]
        {
            if setting.as_deref().is_some_and(|v| v.trim().is_empty()) {
                *setting = None;
            }
        }
        if self.certificate.as_ref().is_some_and(|c| c.as_os_str().to_string_lossy().trim().is_empty()) {
            self.certificate = None;
        }
        if self.library_logo.as_ref().is_some_and(|c| c.as_os_str().to_string_lossy().trim().is_empty()) {
            self.library_logo = None;
        }
        if self.library_accent.as_deref().is_some_and(|v| v.trim().is_empty()) {
            self.library_accent = None;
        }
    }

    /// Whether jobs use any model.
    pub fn has_models(&self) -> bool {
        !self.orchestrator_models.is_empty() || !self.vision_models.is_empty()
    }

    /// The checks every command runs before it starts.
    pub fn validate(&self) -> Result<()> {
        self.token_prices()?;
        self.rates().check().map_err(anyhow::Error::msg)?;
        if self.free_forms < 0 || self.credit_expiry_days < 0 {
            bail!("FREE_FORMS and CREDIT_EXPIRY_DAYS can't be negative");
        }
        if !(1..=10_000).contains(&self.max_packages_per_purchase) {
            bail!("MAX_PACKAGES_PER_PURCHASE must be from 1 to 10000");
        }
        if self.rate_limit_per_sec <= 0.0 || self.public_rate_limit_per_sec <= 0.0 {
            bail!("rate limits must be above zero");
        }
        if self.lease_secs < 3 {
            bail!("LEASE_SECS must be at least 3");
        }
        if !matches!(self.library_pages.as_str(), "original" | "redacted") {
            bail!("LIBRARY_PAGES must be \"original\" or \"redacted\"");
        }
        if !(400..=4000).contains(&self.library_page_width) {
            bail!("LIBRARY_PAGE_WIDTH must be from 400 to 4000");
        }
        if self.library_rate_limit_per_sec <= 0.0 {
            bail!("rate limits must be above zero");
        }
        crate::http::library::check_branding(self)?;
        if self.stripe_secret_key.is_some() && self.stripe_webhook_secret.is_none() {
            bail!(
                "STRIPE_SECRET_KEY is set but STRIPE_WEBHOOK_SECRET is not: Checkout would take payments no webhook could confirm. \
                 Set the signing secret of the webhook endpoint (api/README.md, Stripe)"
            );
        }
        Ok(())
    }

    pub fn db_path(&self) -> PathBuf {
        self.data_dir.join("rfpii-api.sqlite3")
    }
}

/// `MODEL=IN/OUT,...`: model names may hold colons (gemma4:31b), so the
/// prices are split on the last `=`.
pub fn parse_model_prices(s: &str) -> Result<BTreeMap<String, TokenPrice>> {
    let mut out = BTreeMap::new();
    for item in s.split(',').map(str::trim).filter(|i| !i.is_empty()) {
        let (model, prices) = item.rsplit_once('=').with_context(|| format!("MODEL_PRICES: {item:?} is not MODEL=IN/OUT"))?;
        let (i, o) = prices.split_once('/').with_context(|| format!("MODEL_PRICES: {item:?} is not MODEL=IN/OUT"))?;
        let price = TokenPrice { input: i.trim().parse().context("MODEL_PRICES: input price")?, output: o.trim().parse().context("MODEL_PRICES: output price")? };
        out.insert(model.trim().to_string(), price);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_prices_are_read_with_colons_in_the_names() {
        let p = parse_model_prices("gemma4:31b=140000/400000, gpt-oss:120b=150000/600000").unwrap();
        assert_eq!(p["gemma4:31b"], TokenPrice { input: 140000, output: 400000 });
        assert_eq!(p["gpt-oss:120b"].output, 600000);
        assert!(parse_model_prices("gemma4:31b=140000").is_err());
        assert!(parse_model_prices("").unwrap().is_empty());
    }

    #[derive(clap::Parser)]
    struct Only {
        #[command(flatten)]
        c: Config,
    }

    #[test]
    fn an_empty_model_list_means_no_model() {
        use clap::Parser;
        let mut c = Only::try_parse_from(["x", "--vision-models", "", "--orchestrator-models", " gpt-oss:120b ,", "--ollama-host", ""]).unwrap().c;
        assert_eq!(c.vision_models, [""]);
        c.normalize();
        assert!(c.vision_models.is_empty() && c.orchestrator_models == ["gpt-oss:120b"] && c.ollama_host.is_none());
        assert!(c.has_models());
    }

    #[test]
    fn an_empty_secret_or_token_is_unset() {
        use clap::Parser;
        // as a compose file's `${STRIPE_WEBHOOK_SECRET:-}` passes them when unset
        let mut c =
            Only::try_parse_from(["x", "--stripe-webhook-secret", "", "--admin-token", "  ", "--metrics-token", "\t", "--stripe-tax-rate-id", "", "--certificate", " "]).unwrap().c;
        assert_eq!(c.stripe_webhook_secret.as_deref(), Some(""));
        c.normalize();
        assert_eq!((c.stripe_webhook_secret, c.admin_token, c.metrics_token, c.stripe_tax_rate_id, c.certificate), (None, None, None, None, None));
        // a real value stays as it was given
        let mut c = Only::try_parse_from(["x", "--stripe-webhook-secret", "whsec_test", "--admin-token", "t0ken"]).unwrap().c;
        c.normalize();
        assert_eq!((c.stripe_webhook_secret.as_deref(), c.admin_token.as_deref()), (Some("whsec_test"), Some("t0ken")));
    }

    #[test]
    fn a_stripe_key_without_a_webhook_secret_is_refused() {
        use clap::Parser;
        for secret in [None, Some(""), Some("   ")] {
            let mut args = vec!["x", "--stripe-secret-key", "sk_test_123", "--stripe-tax-rate-id", "txr_vat16"];
            if let Some(s) = secret {
                args.extend(["--stripe-webhook-secret", s]);
            }
            let mut c = Only::try_parse_from(args).unwrap().c;
            c.normalize();
            let e = c.validate().unwrap_err().to_string();
            assert!(e.contains("STRIPE_WEBHOOK_SECRET"), "{secret:?}: {e}");
        }
        let mut c = Only::try_parse_from(["x", "--stripe-secret-key", "sk_test_123", "--stripe-webhook-secret", "whsec_test"]).unwrap().c;
        c.normalize();
        c.validate().unwrap();
        // no Stripe at all is fine
        let mut c = Only::try_parse_from(["x"]).unwrap().c;
        c.normalize();
        c.validate().unwrap();
    }
}
