#' Bayesian mixed-effects analysis of cortical and subcortical MRI markers.
#'
#' This script performs Bayesian regression analyses investigating the
#' relationship between alpha-band electrophysiological measures
#' (post-stimulus alpha power and alpha event-related desynchronization, ERD)
#' and MRI-derived markers of cortical microstructure.
#'
#' The workflow:
#'   1. Loads region-level MRI and electrophysiological data.
#'   2. Scales numeric variables separately within 3T and 7T datasets.
#'   3. Computes residualised predictors and MRI measures to remove shared
#'      variance with baseline variables.
#'   4. Fits Bayesian mixed-effects models using brms with random intercepts
#'      for cortical region.
#'   5. Compares full and null models using Bayes factors and leave-one-out
#'      cross-validation (LOO).
#'   6. Extracts fixed-effect estimates, posterior intervals, Bayesian R²,
#'      and model-comparison statistics.
#'   7. Saves fitted models (.rds) and summary results (.json).
#'   8. Performs separate analyses for single-region subcortical structures
#'      (LGN and MGN) using Bayesian linear models without random effects.
#'
#' Outputs:
#'   - Bayesian model objects (.rds)
#'   - JSON summaries containing posterior estimates, LOO metrics,
#'     Bayes factors, and Bayesian R² values

library(brms)
library(jsonlite)
set.seed(1234)

# ── Helper: build formula strings ────────────────────────────────────────────
build_formula <- function(resp, include_alpha_post = FALSE, include_alpha_erd = TRUE) {
  tha_extra   <- if (grepl("tha_myelin$", resp)) " + tha_myelinB1" else ""
  alpha_term  <- if (include_alpha_post) " + alpha_post_res" else if (include_alpha_erd) " + alpha_erd_res" else ""
  paste0(
    resp,
    " ~ alpha_pre", alpha_term, tha_extra,
    " + brain_vol + field + skull_thick + age + (1|region)"
  )
}

# ── Helper: select prior ─────────────────────────────────────────────────────
select_prior <- function(resp, alpha_post = FALSE, alpha_erd = TRUE) {
  if (alpha_post) {
    if (resp %in% c("r1_supra", "mt_infra", "r2s_swm")) prior_tight else prior_weak
  } else if (alpha_erd) {
    if (resp %in% c("r1_supra", "r2s_swm")) prior_tight else prior_weak
  } else {
    prior_weak
  }
}


# ── Helper: select adapt_delta ───────────────────────────────────────────────
select_adapt_delta <- function(resp, default = adapt_delta, alpha_post = FALSE, alpha_erd = TRUE, null_model = FALSE) {
  if (null_model){
    if (resp == "mt_slope") 0.99999 else default
    if (resp == "r2s_swm") 0.999999 else default
    if (resp == "mt_gran") 0.99999999 else default
    if (resp == "mt_supra") 0.999999 else default
    if (resp == "r1_supra") 0.9999999 else default
    if (resp == "r1_supra_res") 0.9999999 else default
    if (resp == "r1_gran_res") 0.9999999 else default
    if (resp == "r1_swm") 0.999999 else default
  }
  else if (alpha_post) {
      if (resp == "r2s_slope") 0.999999 else default
      if (resp == "r1_gran_res") 0.999999 else default
      if (resp == "r1_gran") 0.999999 else default
      if (resp == "r1_supra_res") 0.99999 else default
      if (resp == "r1_infra_res") 0.99999 else default
      if (resp == "r1_supra") 0.99999 else default
      if (resp == "r2s_supra") 0.99999 else default
      if (resp == "r2s_swm") 0.999999 else default
    } 
  else if (alpha_erd) {
      if (resp == "r1_supra") 0.9999999 else default
      if (resp == "r1_gran") 0.99999 else default
      if (resp == "r2s_gran") 0.99999 else default
      if (resp == "r2s_supra") 0.999999 else default
      if (resp == "r1_infra_res") 0.999999 else default
      if (resp == "r1_supra_res") 0.9999 else default
      if (resp == "r2s_swm") 0.999999 else default
      if (resp == "r1_slope") 0.99999 else default
    } 
  else {
      default
    }
}

# ── Helper: fit one brm model ────────────────────────────────────────────────
fit_brm <- function(formula, data, prior, adapt_delta_val) {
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
    control     = list(adapt_delta = adapt_delta_val, max_treedepth = 15),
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
#' @param resp          Name of the response variable (string).
#' @param dat           Data frame (already scaled & residualised).
#' @param save_path     Directory for .rds and .json files.
#' @param prior_list    Named list with elements "weak" and "tight" (brms prior vectors).
#' @param adapt_delta   Default adapt_delta value.
#' @return              A list with all results (also written to JSON).
run_bayesian_analysis <- function(resp, indep, dat, save_path,
                                  adapt_delta  = 0.9999) {
  message("\n", strrep("=", 60))
  message("Running: ", resp)
  message(strrep("=", 60))
  
  # ── Formulas ────────────────────────────────────────────────────────────────
  if (indep=='post'){fml  <- build_formula(resp, include_alpha_post = TRUE, include_alpha_erd = FALSE)}
  else {fml  <- build_formula(resp, include_alpha_post = FALSE, include_alpha_erd = TRUE)}
  fml0 <- build_formula(resp, include_alpha_post = FALSE, include_alpha_erd = FALSE)
  
  # ── Settings ────────────────────────────────────────────────────────────────
  if (indep=='post'){
    prior           <- select_prior(resp, alpha_post = TRUE, alpha_erd = FALSE)
    adapt_delta_val <- select_adapt_delta(resp, default = adapt_delta, alpha_post = TRUE, alpha_erd = FALSE, null_model = FALSE)
    adapt_delta_val_null <- select_adapt_delta(resp, default = adapt_delta, alpha_post = FALSE, alpha_erd = FALSE, null_model = TRUE)
  }
  else {
    prior           <- select_prior(resp, alpha_post = FALSE, alpha_erd = TRUE)
    adapt_delta_val <- select_adapt_delta(resp, default = adapt_delta, alpha_post = FALSE, alpha_erd = TRUE, null_model = FALSE)
    adapt_delta_val_null <- select_adapt_delta(resp, default = adapt_delta, alpha_post = FALSE, alpha_erd = FALSE, null_model = TRUE)
  }
  
  # ── File paths ──────────────────────────────────────────────────────────────
  rds_m   <- file.path(save_path, paste0("brm_", indep, "_", resp, ".rds"))
  rds_m0  <- file.path(save_path, paste0("brm_0_",   resp, ".rds"))
  json_out <- file.path(save_path, paste0("JBA_",indep,"_results_", resp, ".json"))
  
  # ── Fit (or reload) models ──────────────────────────────────────────────────
  m <- fit_brm(fml,  dat, prior, adapt_delta_val)
  saveRDS(m,  rds_m)
  m0 <- fit_brm(fml0, dat, prior, adapt_delta_val_null)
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
    prior_type        = if (identical(prior, prior_tight)) "tight" else "weak",
    adapt_delta_used  = adapt_delta_val,
    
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
dat <- read.csv(file.path(CODE_DIR,"stats/parc_JBA31_subtr.csv"),
                colClasses = c("character","character","character","character","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric","numeric",
                               "numeric","numeric","numeric","numeric","numeric"))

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
r1_infra_res <- lm(r1_infra ~ r1_swm, data=dat)$residuals
dat$r1_infra_res <- r1_infra_res
r1_gran_res <- lm(r1_gran ~ r1_swm, data=dat)$residuals
dat$r1_gran_res <- r1_gran_res
r1_supra_res <- lm(r1_supra ~ r1_swm, data=dat)$residuals
dat$r1_supra_res <- r1_supra_res


# --------------------------------------------------
# test hypotheses about myelin
# --------------------------------------------------
response_vars <- c(
  "r1_supra", "r1_gran", "r1_infra",
  "r2s_supra", "r2s_gran", "r2s_infra",
  "mt_supra", "mt_gran", "mt_infra",
  "r1_slope", 
  "r2s_slope",
  "mt_slope",
  "r1_swm", 
  "r2s_swm",
  "mt_swm",
  "r1_supra_res", 
  "r1_gran_res", 
  "r1_infra_res"
)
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

# ── Run all ──────────────────────────────────────────────────────────────────
all_results <- lapply(response_vars, run_bayesian_analysis,
                      indep      = "post",
                      dat        = dat,
                      save_path  = save_path,
                      adapt_delta = adapt_delta)
names(all_results) <- response_vars

# Optionally save all results in a single combined JSON
write(
  toJSON(all_results, auto_unbox = TRUE, pretty = TRUE),
  file.path(save_path, "results_all.json")
)
message("All results combined in: ", file.path(save_path, "JBA_results_bayes_post.json"))


all_results <- lapply(response_vars, run_bayesian_analysis,
                      indep      = "erd",
                      dat        = dat,
                      save_path  = save_path,
                      adapt_delta = adapt_delta)
names(all_results) <- response_vars

# Optionally save all results in a single combined JSON
write(
  toJSON(all_results, auto_unbox = TRUE, pretty = TRUE),
  file.path(save_path, "JBA_results_bayes_erd.json")
)
message("All results combined in: ", file.path(save_path, "JBA_results_bayes_erd.json"))


# ══════════════════════════════════════════════════════════════════════════════
# LGN / single-region analysis
# ══════════════════════════════════════════════════════════════════════════════

# Simple prior: no random effects, no sd/sigma hyperpriors needed
prior_simple <- c(set_prior("normal(0,1)", class = "b"))

#' Fit and evaluate both the POST and ERD models for a single-region response.
#'
#' Differences from run_bayesian_analysis():
#'   - Data is pre-filtered to one region (e.g. dat[dat$region == "V1_both", ])
#'   - No random intercept (1|region) in the formula
#'   - Uses prior_simple throughout
#'   - Runs two model pairs: "post" (alpha_post_res) and "erd" (alpha_erd_res)
#'   - Saves one JSON per model type: results_lgn_post_<resp>.json / results_lgn_erd_<resp>.json
#'
#' @param resp          Response variable name (string).
#' @param dat_region    Data frame already filtered to the target region.
#' @param save_path     Directory for .rds and .json outputs.
#' @param adapt_delta   adapt_delta value (default 0.9999).
#' @return              Named list with elements "post" and "erd", each holding
#'                      the evaluation results. Also written to JSON.
run_lgn_analysis <- function(resp, dat_region, save_path, adapt_delta = 0.9999) {
  
  message("\n", strrep("=", 60))
  message("LGN analysis: ", resp)
  message(strrep("=", 60))
  
  # Shared null formula (same for both post and erd)
  fml0 <- paste(resp, "~ alpha_pre + brain_vol + skull_thick + age")
  
  # ── Inner helper: fit one lgn model pair and evaluate ──────────────────────
  run_one <- function(model_type) {
    stopifnot(model_type %in% c("post", "erd"))
    
    alpha_term <- if (model_type == "post") "alpha_post_res" else "alpha_erd_res"
    fml        <- paste(resp, "~ alpha_pre +", alpha_term, "+ brain_vol + skull_thick + age")
    
    rds_m    <- file.path(save_path, paste0("brm_", model_type, "_", resp, ".rds"))
    rds_m0   <- file.path(save_path, paste0("brm_0_",   resp, ".rds"))
    json_out <- file.path(save_path, paste0("results_lgn_", model_type, "_", resp, ".json"))
    
    message("\n  [", model_type, "] formula: ", fml)
    
    # Fit or reload full model
    m <- fit_brm(fml, dat_region, prior_simple, adapt_delta)
    saveRDS(m, rds_m)

    # Fit or reload null model (shared across post/erd, only fitted once)
    m0 <- fit_brm(fml0, dat_region, prior_simple, adapt_delta)
    saveRDS(m0, rds_m0)
    
    # Evaluate
    smry    <- summary(m)
    fx      <- fixef(m)
    pi95    <- posterior_interval(m, prob = 0.95)
    m       <- add_criterion(m, criterion = "loo")
    loo_res <- m$criteria$loo
    r2      <- bayes_R2(m)
    bf_10   <- bayes_factor(m, m0)
    
    # Print to console
    print(smry);  print(fx);  print(pi95)
    print(loo_res);  print(r2);  print(bf_10)
    
    # Safe loo extraction (same helper logic as run_bayesian_analysis)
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
    
    results <- list(
      response_variable = resp,
      model_type        = model_type,
      formula_full      = fml,
      formula_null      = fml0,
      alpha_term        = alpha_term,
      adapt_delta_used  = adapt_delta,
      
      fixed_effects         = matrix_to_list(fx),
      posterior_interval_95 = matrix_to_list(pi95),
      
      loo = list(
        estimates = matrix_to_list(loo_est),
        p_loo     = if (!is.null(loo_est)) loo_est["p_loo",    "Estimate"] else NA,
        elpd_loo  = if (!is.null(loo_est)) loo_est["elpd_loo", "Estimate"] else NA,
        looic     = if (!is.null(loo_est)) loo_est["looic",    "Estimate"] else NA
      ),
      
      bayes_R2 = list(
        Estimate = mean(r2),
        Q2.5     = quantile(r2, 0.025),
        Q97.5    = quantile(r2, 0.975)
      ),
      
      bayes_factor = list(
        BF10     = as.numeric(bf_10$bf),
        log_BF10 = log(as.numeric(bf_10$bf))
      )
    )
    
    write(toJSON(results, auto_unbox = TRUE, pretty = TRUE), json_out)
    message("  Results saved to: ", json_out)
    
    results
  }
  
  # Run both model types and return combined results
  out <- list(
    post = run_one("post"),
    erd  = run_one("erd")
  )
  
  # Combined JSON for this response variable
  combined_json <- file.path(save_path, paste0("results_lgn_", resp, ".json"))
  write(toJSON(out, auto_unbox = TRUE, pretty = TRUE), combined_json)
  message("Combined LGN results saved to: ", combined_json)
  
  invisible(out)
}

# ── Run LGN analysis ─────────────────────────────────────────────────────────
dat_lgn    <- dat[dat$region == "V1_both", ]
lgn_resp   <- "lgn_massp"          # extend to a vector if you have more

lgn_results <- lapply(lgn_resp, run_lgn_analysis,
                      dat_region  = dat_lgn,
                      save_path   = save_path,
                      adapt_delta = adapt_delta)
names(lgn_results) <- lgn_resp

# Save all LGN results together
write(
  toJSON(lgn_results, auto_unbox = TRUE, pretty = TRUE),
  file.path(save_path, "JBA_results_lgn_all.json")
)
message("All LGN results combined in: ", file.path(save_path, "JBA_results_lgn_all.json"))

# ── Run LGN analysis ─────────────────────────────────────────────────────────
dat_lgn    <- dat[dat$region == "A1_both", ]
lgn_resp   <- "mgn_massp"          # extend to a vector if you have more

lgn_results <- lapply(lgn_resp, run_lgn_analysis,
                      dat_region  = dat_lgn,
                      save_path   = save_path,
                      adapt_delta = adapt_delta)
names(lgn_results) <- lgn_resp

# Save all LGN results together
write(
  toJSON(lgn_results, auto_unbox = TRUE, pretty = TRUE),
  file.path(save_path, "JBA_results_mgn_all.json")
)
message("All LGN results combined in: ", file.path(save_path, "JBA_results_mgn_all.json"))
