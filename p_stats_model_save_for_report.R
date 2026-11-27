# This script collects the results of the Bayesian
# mixed-effects models and saves it to the file.

library(brms)
library(jsonlite)

# ── Settings ──────────────────────────────────────────────────────────────────
save_path <- "/data/u_studenova_software/PycharmProjects/structure-ERD/stats"

# Parameters of interest for the paper
TARGET_PARAMS <-  c(
  "b_gm_vol_adj","b_cthick_adj",
  "b_r1_supra_adj", "b_r1_gran_adj", "b_r1_infra_adj",
  "b_r2s_supra_adj", "b_r2s_gran_adj", "b_r2s_infra_adj",
  "b_mt_supra_adj", "b_mt_gran_adj", "b_mt_infra_adj",
  "b_r1_slope_adj", "b_r2s_slope_adj", "b_mt_slope_adj",
  "b_r1_swm_adj", "b_r2s_swm_adj", "b_mt_swm_adj", "b_r1_cc_adj", "b_r2s_cc_adj", "b_mt_cc_adj",
  "b_tract_corr_v1_adj","b_tract_corr_v2_adj",
  "b_r1_supra_res_wm_v1_adj", "b_r1_gran_res_wm_v1_adj", "b_r1_infra_res_wm_v1_adj","b_r1_supra_res_wm_v2_adj", "b_r1_gran_res_wm_v2_adj", "b_r1_infra_res_wm_v2_adj",
  "b_r1_supra_res_adj", "b_r1_gran_res_adj",  "b_r1_infra_res_adj","b_r1_supra_res_cc_adj", "b_r1_gran_res_cc_adj",  "b_r1_infra_res_cc_adj",
  "b_tha_massp_adj","b_tha_myelinR1_adj", "b_tha_myelinR2s_adj", "b_tha_myelinMT_adj",
  "b_lgn_massp_adj","b_mgn_massp_adj"
)

# ── Find all relevant .rds files (exclude null models) ───────────────────────
rds_files <- list.files(save_path, pattern = "\\.rds$", full.names = TRUE)
rds_files <- rds_files[!grepl("brm_0_", basename(rds_files))]  # skip null models
message("Found ", length(rds_files), " non-null .rds files")

# ── Helper: extract posterior summary for one parameter ───────────────────────
extract_param <- function(m, param_name) {
  # posterior_summary gives Estimate, Est.Error, Q2.5, Q97.5
  ps <- tryCatch(
    as.data.frame(brms::posterior_summary(m, variable = param_name)),
    error = function(e) NULL
  )
  if (is.null(ps) || nrow(ps) == 0) return(NULL)
  
  # Rhat via fallback vector
  rhat_val <- tryCatch({
    rv <- brms::rhat(m)
    unname(rv[names(rv) == param_name])
  }, error = function(e) NA)
  if (length(rhat_val) == 0) rhat_val <- NA
  
  # ESS from draws
  ess_bulk <- tryCatch({
    drws <- posterior::as_draws_array(m, variable = param_name)
    posterior::ess_bulk(drws)
  }, error = function(e) NA)
  ess_tail <- tryCatch({
    drws <- posterior::as_draws_array(m, variable = param_name)
    posterior::ess_tail(drws)
  }, error = function(e) NA)
  
  # Probability of direction (pd): proportion of posterior on dominant side
  pd <- tryCatch({
    drws_vec <- as.vector(posterior::as_draws_matrix(m, variable = param_name))
    max(mean(drws_vec > 0), mean(drws_vec < 0))
  }, error = function(e) NA)
  
  list(
    Estimate   = round(ps$Estimate,   4),
    Est.Error  = round(ps$Est.Error,  4),
    Q2.5       = round(ps$Q2.5,       4),
    Q97.5      = round(ps$Q97.5,      4),
    Rhat       = round(rhat_val,      4),
    Bulk_ESS   = round(ess_bulk,      0),
    Tail_ESS   = round(ess_tail,      0),
    pd         = round(pd,            4)   # prob of direction (0.5–1.0)
  )
}

# ── Helper: get BF from cached criteria or by loading null model ──────────────
get_bf <- function(m, rds_path) {
  # Try cached first
  bf_cached <- tryCatch(m$criteria$bf, error = function(e) NULL)
  if (!is.null(bf_cached)) return(as.numeric(bf_cached$bf))
  
  # Try loading the matching null model
  null_path <- sub(
    "brm_(post|erd|lat)_",
    "brm_0_\\1_",
    rds_path
  )
  print(null_path)
  
  if (!file.exists(null_path)) {
    return(NA_real_)
  }
  
  m0 <- tryCatch(readRDS(null_path), error = function(e) NULL)
  if (is.null(m0)) return(NA)
  
  bf <- tryCatch(
    as.numeric(bayes_factor(m, m0)$bf),
    error = function(e) NA
  )
  bf
}

# ── Helper: get LOO ELPD ──────────────────────────────────────────────────────
get_loo_elpd <- function(m) {
  loo_res <- tryCatch({
    m <- add_criterion(m, criterion = "loo", overwrite = FALSE)
    m$criteria$loo
  }, error = function(e) NULL)
  if (is.null(loo_res)) return(list(elpd_loo = NA, looic = NA, se_elpd = NA))
  
  est <- loo_res$estimates
  list(
    elpd_loo = round(est["elpd_loo", "Estimate"], 3),
    se_elpd  = round(est["elpd_loo", "SE"],       3),
    looic    = round(est["looic",    "Estimate"],  3)
  )
}

# ── Main extraction function ──────────────────────────────────────────────────
extract_one <- function(path) {
  fname <- basename(path)
  
  # Parse model type and response from filename
  # Expected patterns: brm_post_r1_supra.rds / brm_erd_mt_gran.rds / brm_lgn_lgn_massp.rds
  model_type <- sub("brm_(post|erd|lgn|mgn)_.*\\.rds", "\\1", fname)
  resp       <- sub("brm_(post|erd|lgn|mgn)_(.+)\\.rds", "\\2", fname)
  
  message("  Extracting: ", fname)
  
  m <- tryCatch(readRDS(path), error = function(e) {
    message("  !! Load failed: ", e$message); NULL
  })
  if (is.null(m) || !inherits(m, "brmsfit")) return(NULL)
  if (!isTRUE(tryCatch(brms:::contains_draws(m), error = function(e) FALSE))) {
    message("  !! No draws."); return(NULL)
  }
  
  # Which target params are actually in this model?
  fitted_params <- variables(m)
  present <- TARGET_PARAMS[TARGET_PARAMS %in% fitted_params]
  if (length(present) == 0) {
    message("  -- None of the target parameters found, skipping.")
    return(NULL)
  }
  
  # Extract per-parameter stats
  param_results <- lapply(present, function(p) extract_param(m, p))
  names(param_results) <- present
  
  # Model-level stats
  r2  <- tryCatch({
    r <- brms::bayes_R2(m)
    list(Estimate = round(mean(r), 4),
         Q2.5     = round(quantile(r, 0.025), 4),
         Q97.5    = round(quantile(r, 0.975), 4))
  }, error = function(e) list(Estimate = NA, Q2.5 = NA, Q97.5 = NA))
  
  bf_val  <- get_bf(m, path)
  loo_val <- get_loo_elpd(m)
  
  list(
    file        = fname,
    response    = resp,
    model_type  = model_type,
    parameters  = param_results,
    bayes_R2    = r2,
    BF10        = round(bf_val, 4),
    log_BF10    = round(log(bf_val), 4),
    loo         = loo_val
  )
}

# ── Run extraction ────────────────────────────────────────────────────────────
message("\nExtracting paper values from ", length(rds_files), " models...\n")
all_results <- lapply(rds_files, extract_one)
names(all_results) <- basename(rds_files)

# Drop NULLs (models with none of the target params)
all_results <- Filter(Negate(is.null), all_results)
message("\nExtracted results for ", length(all_results), " models.")

# ── Build flat summary table ──────────────────────────────────────────────────
# One row per model × parameter combination — easy to paste into Excel/R
rows <- do.call(rbind, lapply(all_results, function(res) {
  do.call(rbind, lapply(names(res$parameters), function(param) {
    p <- res$parameters[[param]]
    data.frame(
      file       = res$file,
      response   = res$response,
      model_type = res$model_type,
      parameter  = param,
      Estimate   = p$Estimate,
      Est.Error  = p$Est.Error,
      Q2.5       = p$Q2.5,
      Q97.5      = p$Q97.5,
      CI_excludes_zero = sign(p$Q2.5) == sign(p$Q97.5),
      pd         = p$pd,
      Rhat       = p$Rhat,
      Bulk_ESS   = p$Bulk_ESS,
      Tail_ESS   = p$Tail_ESS,
      R2         = res$bayes_R2$Estimate,
      R2_Q2.5    = res$bayes_R2$Q2.5,
      R2_Q97.5   = res$bayes_R2$Q97.5,
      BF10       = res$BF10,
      log_BF10   = res$log_BF10,
      elpd_loo   = res$loo$elpd_loo,
      se_elpd    = res$loo$se_elpd,
      looic      = res$loo$looic,
      stringsAsFactors = FALSE
    )
  }))
}))
rownames(rows) <- NULL

# ── Save outputs ──────────────────────────────────────────────────────────────
# Full nested JSON (complete details)
json_out <- file.path(save_path, "paper_values_full.json")
write(toJSON(all_results, auto_unbox = TRUE, pretty = TRUE), json_out)
message("Full JSON saved to:  ", json_out)

# Flat CSV (easy for Excel / supplementary tables)
csv_out <- file.path(save_path, "paper_values_table.csv")
write.csv(rows, csv_out, row.names = FALSE)
message("Flat CSV saved to:   ", csv_out)

# ── Print quick overview to console ──────────────────────────────────────────
message("\n", strrep("=", 70))
message("QUICK OVERVIEW — significant effects (95% CI excludes zero)")
message(strrep("=", 70))
sig <- rows[rows$CI_excludes_zero & !is.na(rows$CI_excludes_zero), ]
if (nrow(sig) > 0) {
  print(sig[order(sig$parameter, sig$response),
            c("response","model_type","parameter","Estimate","Q2.5","Q97.5","pd","BF10")],
        row.names = FALSE)
} else {
  message("  No effects with 95% CI excluding zero.")
}