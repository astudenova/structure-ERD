#' Performs Bayesian regression analyses to investigate associations between
#' MRI-derived myelin-related measures, white matter tract properties, and
#' electrophysiological alpha activity.
#'
#' Bayesian linear mixed-effects models are fitted using the brms package.
#' The analysis includes prior specification, posterior estimation,
#' credible interval calculation, Bayesian R-squared estimation,
#' leave-one-out cross-validation (LOO), and Bayes factor comparison
#' between full and null models.
#'
#' Returns a list containing:
#' - Model formulas.
#' - Posterior fixed-effect estimates.
#' - 95% posterior credible intervals.
#' - LOO estimates.
#' - Bayesian R-squared estimates.
#' - Bayes factors comparing full and null models.
#'
#' Fitted models are additionally saved as RDS files, and summary
#' statistics are exported as JSON files.

library(brms)
library(jsonlite)
set.seed(1234)

# ── Helper: build formula strings ────────────────────────────────────────────
build_formula <- function(resp, include_alpha_post = FALSE, include_alpha_erd = TRUE) {
  if (include_alpha_post)
  {paste0('alpha_post_res ~', resp," + (1|region) + (1|subj)")}
  else if (include_alpha_erd)
  {paste0('alpha_erd_res ~', resp," + (1|region) + (1|subj)")}
  else
  {""}
}

# ── Helper: null prior ─────────────────────────────────────────────────────
null_prior <- function(prior) prior[prior$class != "b", ]

# ── Helper: fit one brm model ────────────────────────────────────────────────
fit_brm <- function(formula, data, prior, adapt_delta) {
  brm(
    formula     = formula,
    data        = data,
    family      = gaussian(),
    prior       = prior,
    warmup      = 1000,
    sample_prior = TRUE,
    iter        = 4000,
    chains      = 4,
    cores       = 4,
    control     = list(adapt_delta = adapt_delta, max_treedepth = 15),
    save_pars   = save_pars(all = TRUE)
  )
}

# ── Helper: serialise a matrix / array safely for JSON ───────────────────────
matrix_to_list <- function(x) {
  if (is.null(x)) return(NULL)
  df <- as.data.frame(x)
  lapply(seq_len(nrow(df)), function(i) as.list(df[i, ]))
}

# ── Main function: fit, save, evaluate one response variable ─────────────────
#' @param resp          Name of the predictor variable (string).
#' @param dat           Data frame (already scaled & residualised).
#' @param save_path     Directory for .rds and .json files.
#' @param prior         brms prior vectors.
#' @param adapt_delta   Default adapt_delta value.
#' @return              A list with all results (also written to JSON).
run_bayesian_analysis <- function(resp, indep, dat, save_path, prior,
                                  adapt_delta  = 0.9999) {
  message("\n", strrep("=", 60))
  message("Running: ", resp)
  message(strrep("=", 60))
  adj <- paste0(resp, "_adj")
  # ── Formulas ────────────────────────────────────────────────────────────────
  if (indep=='post'){fml  <- build_formula(adj, include_alpha_post = TRUE, include_alpha_erd = FALSE)}
  else {fml  <- build_formula(adj, include_alpha_post = FALSE, include_alpha_erd = TRUE)}
  if (indep=='post'){fml0  <- 'alpha_post_res ~ 1 + (1|region) + (1|subj)'}
  else {fml0  <- 'alpha_erd_res ~ 1+ (1|region) + (1|subj)'}
  
  # ── File paths ──────────────────────────────────────────────────────────────
  rds_m   <- file.path(save_path, paste0("brm_", indep, "_", resp, ".rds"))
  rds_m0  <- file.path(save_path, paste0("brm_0_", indep, "_",   resp, ".rds"))
  json_out <- file.path(save_path, paste0("JBA_",indep,"_results_", resp, ".json"))
  
  # ── Fit (or reload) models ──────────────────────────────────────────────────
  m <- fit_brm(fml,  dat, prior, adapt_delta)
  saveRDS(m,  rds_m)
  m0 <- fit_brm(fml0, dat, null_prior(prior), adapt_delta)
  saveRDS(m0, rds_m0)
  
  # ── Evaluation ──────────────────────────────────────────────────────────────
  smry    <- summary(m)
  fx      <- fixef(m)
  pi95    <- posterior_interval(m, prob = 0.95)
  m       <- add_criterion(m, criterion = "loo")  # computes & caches log-lik
  loo_res <- m$criteria$loo                        # extract from cached slot
  r2      <- bayes_R2(m)
  bf_10   <- bayes_factor(m, m0)
  
  # Print to console
  print(smry);  print(fx);  print(pi95)
  print(loo_res);  print(r2);  print(bf_10)
  
  # Safe accessor for loo estimates matrix
  loo_est <- if (!is.null(loo_res$estimates)) {
    loo_res$estimates
  } else if (!is.null(loo_res$pointwise)) {
    elpd <- sum(loo_res$pointwise[, "elpd_loo"])
    p    <- sum(loo_res$pointwise[, "p_loo"])
    matrix(
      c(elpd, NA, p, NA, -2 * elpd, NA),
      nrow = 3, ncol = 2,
      dimnames = list(c("elpd_loo", "p_loo", "looic"), c("Estimate", "SE"))
    )
  } else {
    NULL
  }
  
  # ── Collect results ─────────────────────────────────────────────────────────
  results <- list(
    response_variable = resp,
    formula_full      = fml,
    formula_null      = fml0,
    
    fixed_effects = matrix_to_list(fx),
    
    posterior_interval_95 = matrix_to_list(pi95),
    
    loo = list(
      estimates = matrix_to_list(loo_est),
      p_loo     = if (!is.null(loo_est)) loo_est["p_loo",   "Estimate"] else NA,
      elpd_loo  = if (!is.null(loo_est)) loo_est["elpd_loo","Estimate"] else NA,
      looic     = if (!is.null(loo_est)) loo_est["looic",   "Estimate"] else NA
    ),
    
    bayes_R2 = list(
      Estimate   = mean(r2),
      Q2.5       = quantile(r2, 0.025),
      Q97.5      = quantile(r2, 0.975)
    ),
    
    bayes_factor = list(
      BF10      = as.numeric(bf_10$bf),
      log_BF10  = log(as.numeric(bf_10$bf))
    )
  )
  
  
  # ── Write JSON ───────────────────────────────────────────────────────────────
  write(toJSON(results, auto_unbox = TRUE, pretty = TRUE), json_out)
  message("Results saved to: ", json_out)
  
  invisible(results)
}


CODE_DIR <- "/data/u_studenova_software/PycharmProjects/structure-ERD"
SUBJ_DIR <- "/data/p_03002/data/bids/"
dat <- read.csv(file.path(CODE_DIR,"stats/parc_JBA31_subtr_deepwm.csv"),
                colClasses = c("character","character","character","character","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric"))

# Identify numeric columns
dat$.orig_row <- seq_len(nrow(dat))

# Split, scale, and recombine
dat_scaled <- do.call(rbind, lapply(split(dat, dat$field), function(df_group) {
  num_cols <- names(df_group)[sapply(df_group, is.numeric)]
  df_group[num_cols] <- lapply(df_group[num_cols], function(x) {
    (x - mean(x, na.rm = TRUE)) / sd(x, na.rm = TRUE)
  })  
  df_group
}))

# Restore original order
dat <- dat_scaled[order(dat_scaled$.orig_row), ]

# Remove temporary column
dat$.orig_row <- NULL


alpha_post_res <- lm(alpha_post ~ alpha_pre, data=dat)$residuals
dat$alpha_post_res <- alpha_post_res
alpha_erd_res <- lm(alpha_erd ~ alpha_pre, data=dat)$residuals
dat$alpha_erd_res <- alpha_erd_res
r1_infra_res <- lm(r1_infra ~ tract_corr_v1, data=dat)$residuals
dat$r1_infra_res_wm_v1 <- r1_infra_res
r1_gran_res <- lm(r1_gran ~ tract_corr_v1, data=dat)$residuals
dat$r1_gran_res_wm_v1 <- r1_gran_res
r1_supra_res <- lm(r1_supra ~ tract_corr_v1, data=dat)$residuals
dat$r1_supra_res_wm_v1 <- r1_supra_res
r1_infra_res <- lm(r1_infra ~ tract_corr_v2, data=dat)$residuals
dat$r1_infra_res_wm_v2 <- r1_infra_res
r1_gran_res <- lm(r1_gran ~ tract_corr_v2, data=dat)$residuals
dat$r1_gran_res_wm_v2 <- r1_gran_res
r1_supra_res <- lm(r1_supra ~ tract_corr_v2, data=dat)$residuals
dat$r1_supra_res_wm_v2 <- r1_supra_res


covs_full <- " alpha_pre + brain_vol + field + skull_thick + age"

# returns residuals aligned to the rows of dat (NA where the model had NA)
adjust_var <- function(var, dat, covs, rows = rep(TRUE, nrow(dat))) {
  out <- rep(NA_real_, nrow(dat))
  fit <- lm(as.formula(paste(var, "~", covs)),
            data = dat[rows, ], na.action = na.exclude)
  out[rows] <- residuals(fit)
  out
}

myelin_vars  <- c("r1_supra", "r1_gran", "r1_infra",
                  "r2s_supra", "r2s_gran", "r2s_infra",
                  "mt_supra", "mt_gran", "mt_infra")
explor_vars  <- c("r1_slope", "r2s_slope", "mt_slope",
                  "r1_supra_res_wm_v1", "r1_gran_res_wm_v1", "r1_infra_res_wm_v1","r1_supra_res_wm_v2", "r1_gran_res_wm_v2", "r1_infra_res_wm_v2")
extra_vars   <- c("tract_corr_v1","tract_corr_v2")

for (v in c(myelin_vars, explor_vars, extra_vars)) {
  dat[[paste0(v, "_adj")]] <- adjust_var(v, dat, covs_full)
}

response_vars <- c(
  "tract_corr_v1","tract_corr_v2",
  "r1_supra_res_wm_v1", "r1_gran_res_wm_v1", "r1_infra_res_wm_v1","r1_supra_res_wm_v2", "r1_gran_res_wm_v2", "r1_infra_res_wm_v2"
)
save_path <- "/data/u_studenova_software/PycharmProjects/structure-ERD/stats"
adapt_delta = 0.99

prior <- c( set_prior("normal(0,1)", class="b"), 
            set_prior("normal(0,1)", class="Intercept"), 
            set_prior("exponential(3)", class="sd"), 
            set_prior("student_t(3,0,1)", class="sigma") )

# ── Run all ──────────────────────────────────────────────────────────────────

all_results <- lapply(response_vars, run_bayesian_analysis,
                      indep      = "post",
                      dat        = dat,
                      save_path  = save_path,
                      prior = prior,
                      adapt_delta = adapt_delta)
names(all_results) <- response_vars

# Optionally save all results in a single combined JSON
write(
  toJSON(all_results, auto_unbox = TRUE, pretty = TRUE),
  file.path(save_path, "JBA_results_bayes_post_deepwm.json")
)
message("All results combined in: ", file.path(save_path, "JBA_results_bayes_post_deepwm.json"))

all_results <- lapply(response_vars, run_bayesian_analysis,
                      indep      = "erd",
                      dat        = dat,
                      save_path  = save_path,
                      prior = prior,
                      adapt_delta = adapt_delta)
names(all_results) <- response_vars

# Optionally save all results in a single combined JSON
write(
  toJSON(all_results, auto_unbox = TRUE, pretty = TRUE),
  file.path(save_path, "JBA_results_bayes_erd_deepwm.json")
)
message("All results combined in: ", file.path(save_path, "JBA_results_bayes_erd_deepwm.json"))


#=============================
#=============================
#=============================
# LATENCY JBA
#=============================
#=============================
#=============================

CODE_DIR <- "/data/u_studenova_software/PycharmProjects/structure-ERD"
SUBJ_DIR <- "/data/p_03002/data/bids/"
dat <- read.csv(file.path(CODE_DIR,"stats/parc_JBA31_subtr_deepwm.csv"),
                colClasses = c("character","character","character","character","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric"))

# remove mov cond
dat <- dat[dat$region %in% c("S1_right", "A1_both", "V1_both"),]

# Identify numeric columns
dat$.orig_row <- seq_len(nrow(dat))

# Split, scale, and recombine
dat_scaled <- do.call(rbind, lapply(split(dat, dat$region), function(df_group) {
  num_cols <- names(df_group)[sapply(df_group, is.numeric)]
  df_group[num_cols] <- lapply(df_group[num_cols], function(x) {
    (x - mean(x, na.rm = TRUE)) / sd(x, na.rm = TRUE)
  })  
  df_group
}))

# Restore original order
dat <- dat_scaled[order(dat_scaled$.orig_row), ]

# Remove temporary column
dat$.orig_row <- NULL


covs_full <- " brain_vol + skull_thick + age"

# returns residuals aligned to the rows of dat (NA where the model had NA)
adjust_var <- function(var, dat, covs, rows = rep(TRUE, nrow(dat))) {
  out <- rep(NA_real_, nrow(dat))
  fit <- lm(as.formula(paste(var, "~", covs)),
            data = dat[rows, ], na.action = na.exclude)
  out[rows] <- residuals(fit)
  out
}

myelin_vars  <- c("r1_supra", "r1_gran", "r1_infra",
                  "r2s_supra", "r2s_gran", "r2s_infra",
                  "mt_supra", "mt_gran", "mt_infra")
extra_vars   <- c("tract_corr_v1","tract_corr_v2")

for (v in c(myelin_vars, extra_vars)) {
  dat[[paste0(v, "_adj")]] <- adjust_var(v, dat, covs_full)
}


# ── Helper: serialise a matrix / array safely for JSON ───────────────────────
matrix_to_list <- function(x) {
  if (is.null(x)) return(NULL)
  df <- as.data.frame(x)
  lapply(seq_len(nrow(df)), function(i) as.list(df[i, ]))
}

save_path <- "/data/u_studenova_software/PycharmProjects/structure-ERD/stats"
adapt_delta = 0.99

prior <- c( set_prior("normal(0,1)", class="b"), 
            set_prior("normal(0,1)", class="Intercept"),
            set_prior("student_t(3, 0, 1)", class = "sigma")
)
null_prior <- function(prior) prior[prior$class != "b", ]
response_vars <- c("tract_corr_v1","tract_corr_v2")
for (resp in response_vars) {
  print(resp)
  adj <- paste0(resp, "_adj")
  # build formula dynamically
  fml <- paste("latency ~ ", adj)
  fml0 <- paste("latency ~ 1")
  fml  <- if (inherits(fml,  "formula")) deparse(fml)  else as.character(fml)
  fml0 <- if (inherits(fml0, "formula")) deparse(fml0) else as.character(fml0)
  
  #fit model
  m <- brm(
    formula = fml,
    data = dat,
    family = gaussian(),
    prior = prior,
    warmup = 1000,
    sample_prior = TRUE,
    iter = 4000,
    chains = 4,
    cores = 4,
    control = list(adapt_delta = adapt_delta, max_treedepth = 15),
    save_pars = save_pars(all = TRUE)
  )
  
  m0 <- brm(
    formula = fml0,
    data = dat,
    family = gaussian(),
    prior = null_prior(prior),
    warmup = 1000,
    sample_prior = TRUE,
    iter = 4000,
    chains = 4,
    cores = 4,
    control = list(adapt_delta = adapt_delta, max_treedepth = 15),
    save_pars = save_pars(all = TRUE)
  )
  
  # save model
  saveRDS(m, file = file.path(save_path, paste0("brm_lat_", resp, ".rds")))
  saveRDS(m0, file = file.path(save_path, paste0("brm_0_lat_", resp, ".rds")))
  
  # ── Evaluation ──────────────────────────────────────────────────────────────
  smry    <- summary(m)
  fx      <- fixef(m)
  pi95    <- posterior_interval(m, prob = 0.95)
  m       <- add_criterion(m, criterion = "loo")  # computes & caches log-lik
  loo_res <- m$criteria$loo                        # extract from cached slot
  r2      <- bayes_R2(m)
  bf_10   <- bayes_factor(m, m0)
  
  # Print to console
  print(smry);  print(fx);  print(pi95)
  print(loo_res);  print(r2);  print(bf_10)
  
  # Safe accessor for loo estimates matrix
  loo_est <- if (!is.null(loo_res$estimates)) {
    loo_res$estimates
  } else if (!is.null(loo_res$pointwise)) {
    elpd <- sum(loo_res$pointwise[, "elpd_loo"])
    p    <- sum(loo_res$pointwise[, "p_loo"])
    matrix(
      c(elpd, NA, p, NA, -2 * elpd, NA),
      nrow = 3, ncol = 2,
      dimnames = list(c("elpd_loo", "p_loo", "looic"), c("Estimate", "SE"))
    )
  } else {
    NULL
  }
  
  # ── Collect results ─────────────────────────────────────────────────────────
  results <- list(
    response_variable = resp,
    formula_full      = fml,
    formula_null      = fml0,
    adapt_delta_used  = adapt_delta,
    
    fixed_effects = matrix_to_list(fx),
    
    posterior_interval_95 = matrix_to_list(pi95),
    
    loo = list(
      estimates = matrix_to_list(loo_est),
      p_loo     = if (!is.null(loo_est)) loo_est["p_loo",   "Estimate"] else NA,
      elpd_loo  = if (!is.null(loo_est)) loo_est["elpd_loo","Estimate"] else NA,
      looic     = if (!is.null(loo_est)) loo_est["looic",   "Estimate"] else NA
    ),
    
    bayes_R2 = list(
      Estimate   = mean(r2),
      Q2.5       = quantile(r2, 0.025),
      Q97.5      = quantile(r2, 0.975)
    ),
    
    bayes_factor = list(
      BF10      = as.numeric(bf_10$bf),
      log_BF10  = log(as.numeric(bf_10$bf))
    )
  )
  
  
  # ── Write JSON ───────────────────────────────────────────────────────────────
  json_out <- file.path(save_path, paste0("JBA_lat_results_", resp, ".json"))
  write(toJSON(results, auto_unbox = TRUE, pretty = TRUE), json_out)
  message("Results saved to: ", json_out)
  
  invisible(results)
  
}



#=============================
#=============================
#=============================
# LATENCY JBA
#=============================
#=============================
#=============================

CODE_DIR <- "/data/u_studenova_software/PycharmProjects/structure-ERD"
SUBJ_DIR <- "/data/p_03002/data/bids/"
dat <- read.csv(file.path(CODE_DIR,"stats/parc_native_latency_deepwm.csv"),
                colClasses = c("character","character","character","character","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric"))

# Identify numeric columns
dat$.orig_row <- seq_len(nrow(dat))

# Split, scale, and recombine
dat_scaled <- do.call(rbind, lapply(split(dat, dat$region), function(df_group) {
  num_cols <- names(df_group)[sapply(df_group, is.numeric)]
  df_group[num_cols] <- lapply(df_group[num_cols], function(x) {
    (x - mean(x, na.rm = TRUE)) / sd(x, na.rm = TRUE)
  })  
  df_group
}))

# Restore original order
dat <- dat_scaled[order(dat_scaled$.orig_row), ]

# Remove temporary column
dat$.orig_row <- NULL


covs_full <- " brain_vol + skull_thick + age"

# returns residuals aligned to the rows of dat (NA where the model had NA)
adjust_var <- function(var, dat, covs, rows = rep(TRUE, nrow(dat))) {
  out <- rep(NA_real_, nrow(dat))
  fit <- lm(as.formula(paste(var, "~", covs)),
            data = dat[rows, ], na.action = na.exclude)
  out[rows] <- residuals(fit)
  out
}

myelin_vars  <- c("r1_supra", "r1_gran", "r1_infra",
                  "r2s_supra", "r2s_gran", "r2s_infra",
                  "mt_supra", "mt_gran", "mt_infra")
extra_vars   <- c("tract_corr_v1","tract_corr_v2")

for (v in c(myelin_vars, extra_vars)) {
  dat[[paste0(v, "_adj")]] <- adjust_var(v, dat, covs_full)
}


# ── Helper: serialise a matrix / array safely for JSON ───────────────────────
matrix_to_list <- function(x) {
  if (is.null(x)) return(NULL)
  df <- as.data.frame(x)
  lapply(seq_len(nrow(df)), function(i) as.list(df[i, ]))
}

save_path <- "/data/u_studenova_software/PycharmProjects/structure-ERD/stats"
adapt_delta = 0.99

prior <- c( set_prior("normal(0,1)", class="b"), 
            set_prior("normal(0,1)", class="Intercept"),
            set_prior("student_t(3, 0, 1)", class = "sigma")
)
null_prior <- function(prior) prior[prior$class != "b", ]
response_vars <- c("tract_corr_v1","tract_corr_v2")
for (resp in response_vars) {
  print(resp)
  adj <- paste0(resp, "_adj")
  # build formula dynamically
  fml <- paste("latency ~ ", adj)
  fml0 <- paste("latency ~ 1")
  fml  <- if (inherits(fml,  "formula")) deparse(fml)  else as.character(fml)
  fml0 <- if (inherits(fml0, "formula")) deparse(fml0) else as.character(fml0)
  
  #fit model
  m <- brm(
    formula = fml,
    data = dat,
    family = gaussian(),
    prior = prior,
    warmup = 1000,
    sample_prior = TRUE,
    iter = 4000,
    chains = 4,
    cores = 4,
    control = list(adapt_delta = adapt_delta, max_treedepth = 15),
    save_pars = save_pars(all = TRUE)
  )
  
  m0 <- brm(
    formula = fml0,
    data = dat,
    family = gaussian(),
    prior = null_prior(prior),
    warmup = 1000,
    sample_prior = TRUE,
    iter = 4000,
    chains = 4,
    cores = 4,
    control = list(adapt_delta = adapt_delta, max_treedepth = 15),
    save_pars = save_pars(all = TRUE)
  )
  
  # save model
  saveRDS(m, file = file.path(save_path, paste0("brm_lat_", resp, "_native.rds")))
  saveRDS(m0, file = file.path(save_path, paste0("brm_0_lat_", resp, "_native.rds")))
  
  # ── Evaluation ──────────────────────────────────────────────────────────────
  smry    <- summary(m)
  fx      <- fixef(m)
  pi95    <- posterior_interval(m, prob = 0.95)
  m       <- add_criterion(m, criterion = "loo")  # computes & caches log-lik
  loo_res <- m$criteria$loo                        # extract from cached slot
  r2      <- bayes_R2(m)
  bf_10   <- bayes_factor(m, m0)
  
  # Print to console
  print(smry);  print(fx);  print(pi95)
  print(loo_res);  print(r2);  print(bf_10)
  
  # Safe accessor for loo estimates matrix
  loo_est <- if (!is.null(loo_res$estimates)) {
    loo_res$estimates
  } else if (!is.null(loo_res$pointwise)) {
    elpd <- sum(loo_res$pointwise[, "elpd_loo"])
    p    <- sum(loo_res$pointwise[, "p_loo"])
    matrix(
      c(elpd, NA, p, NA, -2 * elpd, NA),
      nrow = 3, ncol = 2,
      dimnames = list(c("elpd_loo", "p_loo", "looic"), c("Estimate", "SE"))
    )
  } else {
    NULL
  }
  
  # ── Collect results ─────────────────────────────────────────────────────────
  results <- list(
    response_variable = resp,
    formula_full      = fml,
    formula_null      = fml0,
    adapt_delta_used  = adapt_delta,
    
    fixed_effects = matrix_to_list(fx),
    
    posterior_interval_95 = matrix_to_list(pi95),
    
    loo = list(
      estimates = matrix_to_list(loo_est),
      p_loo     = if (!is.null(loo_est)) loo_est["p_loo",   "Estimate"] else NA,
      elpd_loo  = if (!is.null(loo_est)) loo_est["elpd_loo","Estimate"] else NA,
      looic     = if (!is.null(loo_est)) loo_est["looic",   "Estimate"] else NA
    ),
    
    bayes_R2 = list(
      Estimate   = mean(r2),
      Q2.5       = quantile(r2, 0.025),
      Q97.5      = quantile(r2, 0.975)
    ),
    
    bayes_factor = list(
      BF10      = as.numeric(bf_10$bf),
      log_BF10  = log(as.numeric(bf_10$bf))
    )
  )
  
  
  # ── Write JSON ───────────────────────────────────────────────────────────────
  json_out <- file.path(save_path, paste0("native_lat_results_", resp, ".json"))
  write(toJSON(results, auto_unbox = TRUE, pretty = TRUE), json_out)
  message("Results saved to: ", json_out)
  
  invisible(results)
  
}
