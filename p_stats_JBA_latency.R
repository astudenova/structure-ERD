# This script evaluates the relationship between latency and
# cortical microstructural MRI measures using both frequentist and Bayesian
# mixed-effects models.
#
# Workflow
# --------
# 1. Load the region-wise latency and MRI feature dataset
#    (parc_JBA31_latency.csv).
# 2. Standardize all numeric variables separately within MRI field strength
#    groups (3T and 7T) to obtain comparable standardized effect estimates.
# 3. Fit frequentist linear mixed-effects models for each cortical MRI metric.
# 4. Extract fixed-effect estimates, t-statistics, and p-values and save
#    results as JSON files.
# 5. Fit Bayesian equivalents of the mixed-effects models using brms with
#    weakly informative priors.
# 6. Compare each full model against a null model excluding latency using:
#      - Bayes factors (bridge sampling),
#      - Leave-one-out cross-validation (LOO),
#      - Bayesian R²,
#      - Posterior credible intervals.
# 7. Save Bayesian summaries and model-comparison statistics to JSON files
#    for downstream reporting and visualization.



library("lme4")
library(lmerTest)
library(jsonlite)

CODE_DIR <- "/data/u_studenova_software/PycharmProjects/structure-ERD"
SUBJ_DIR <- "/data/p_03002/data/bids/"
dat <- read.csv(file.path(CODE_DIR,"stats/parc_JBA31_latency.csv"),
                colClasses = c("character","character","character","character","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric"))
# Identify numeric columns
dat$.orig_row <- seq_len(nrow(dat))

# Split, scale, and recombine
dat_scaled <- do.call(rbind, lapply(split(dat, dat$field), function(df_group) {
  num_cols <- names(df_group)[sapply(df_group, is.numeric)]
  df_group[num_cols] <- as.data.frame(lapply(df_group[num_cols], function(x) x / sd(x, na.rm = TRUE)))
  df_group
}))

# Restore original order
dat <- dat_scaled[order(dat_scaled$.orig_row), ]

# Remove temporary column
dat$.orig_row <- NULL

response_vars <- c("r1_supra", "r1_gran", "r1_infra",
                   "r2s_supra", "r2s_gran", "r2s_infra",
                   "mt_supra", "mt_gran","mt_infra")

for (response in response_vars) {
  print(response)
  
  formula_str <- paste(response, "~ latency + brain_vol + skull_thick + age + field + (1|region)")
  model <- lmer(as.formula(formula_str), data = dat, REML = FALSE,
                control = lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5)))
  tbl <- coef(summary(model))
  
  # Keep beta, t-value, and p-value (if available)
  results <- data.frame(
    term = rownames(tbl),
    beta = tbl[, "Estimate"],
    t_value = tbl[, "t value"],
    check.names = FALSE
  )
  
  # p-values are available only if lmerTest is loaded
  if ("Pr(>|t|)" %in% colnames(tbl)) {
    results$p_value <- tbl[, "Pr(>|t|)"]
  }
  
  out_file <- file.path(CODE_DIR,"stats",paste0("JBA_lat_", response, ".json"))
  if (!is.null(out_file)) {
    write_json(
      results,
      path = out_file,
      pretty = TRUE,
      auto_unbox = TRUE
    )
  }

}  

#==================================
# BF
#==================================
library(brms)
library("gridExtra")
library(tidyverse)
library(bayestestR)
library(tidybayes)
library(ggdist)
library(bridgesampling)
library(rstan)
library(jsonlite)

# ── Helper: serialise a matrix / array safely for JSON ───────────────────────
matrix_to_list <- function(x) {
  if (is.null(x)) return(NULL)
  df <- as.data.frame(x)
  lapply(seq_len(nrow(df)), function(i) as.list(df[i, ]))
}

save_path <- "/data/u_studenova_software/PycharmProjects/structure-ERD/stats"
adapt_delta = 0.9999
prior_weak <- c( set_prior("normal(0,1)", class="b"), 
                 set_prior("normal(0,5)", class="Intercept"), 
                 set_prior("student_t(3,0,2.5)", class="sd"), 
                 set_prior("student_t(3,0,2.5)", class="sigma") )
prior_tight <- c( set_prior("normal(0,1)", class="b"), 
                  set_prior("normal(0,5)", class="Intercept"), 
                  set_prior("student_t(3,0,1)", class="sd"), 
                  set_prior("student_t(3,0,1)", class="sigma") )

for (resp in response_vars) {
  print(resp)
  # build formula dynamically
  fml <- paste(resp, "~ latency + brain_vol + skull_thick + age + field + (1|region)")
  fml0 <- paste(resp, "~ brain_vol + skull_thick + age + field + (1|region)")
  fml  <- if (inherits(fml,  "formula")) deparse(fml)  else as.character(fml)
  fml0 <- if (inherits(fml0, "formula")) deparse(fml0) else as.character(fml0)
  prior=prior_weak
  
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
    prior = prior,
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
  saveRDS(m0, file = file.path(save_path, paste0("brm_lat0_", resp, ".rds")))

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
    prior_type        = if (identical(prior, prior_tight)) "tight" else "weak",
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