#' Myelin-related measures and alpha activity regression analysis
#'
#' This script investigates associations between myelin-related MRI measures,
#' white matter tract properties, and alpha-band electrophysiological activity.
#'
#' The main analysis examines whether MRI-derived myelin-related measures and
#' tract-correlation metrics are associated with post-stimulation alpha
#' activity and alpha event-related desynchronisation (ERD).
#'
#' A separate latency analysis examines associations between tract-correlation
#' metrics and latency-related measures.
#'
#' The general model structure is:
#'
#' `alpha_outcome_res ~ MRI_predictor_adj + (1|region) + (1|subj)`
#'
#' Main analysis output filenames follow the conventions:
#' - `post_<predictor>.json`
#' - `erd_<predictor>.json`
#'
#' Latency analysis output filenames follow the convention:
#' - `JBA_lat_<predictor>.json`
#'

library(lme4)
library(lmerTest)
library(ggplot2)
library(patchwork)
library(jsonlite)


run_regression <- function(formula_str, dat, out_file = NULL) {
  
  model <- lmer(
    as.formula(formula_str),
    data = dat,
    REML = FALSE,
    control = lmerControl(
      optimizer = "bobyqa",
      optCtrl = list(maxfun = 2e5)
    )
  )
  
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
  
  if (!is.null(out_file)) {
    write_json(
      results,
      path = out_file,
      pretty = TRUE,
      auto_unbox = TRUE
    )
  }
  
  return(list(
    model = model,
    results = results
  ))
}

run_regression_lm <- function(formula_str, dat, out_file = NULL) {
  
  model <- lm(
    as.formula(formula_str),
    data = dat
  )
  
  tbl <- coef(summary(model))
  
  results <- data.frame(
    term = rownames(tbl),
    beta = tbl[, "Estimate"],
    t_value = tbl[, "t value"],
    p_value = tbl[, "Pr(>|t|)"],
    row.names = NULL,
    check.names = FALSE
  )
  
  if (!is.null(out_file)) {
    write_json(
      results,
      path = out_file,
      pretty = TRUE,
      auto_unbox = TRUE
    )
  }
  
  return(list(
    model = model,
    results = results
  ))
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


# --------------------------------------------------
# test hypotheses about myelin
# --------------------------------------------------
response_vars <- c(
  "tract_corr_v1", "tract_corr_v2", 
  "r1_supra_res_wm_v1", "r1_gran_res_wm_v1", "r1_infra_res_wm_v1","r1_supra_res_wm_v2", "r1_gran_res_wm_v2", "r1_infra_res_wm_v2")


for (response in response_vars) {
  cat("\n====", response, "====\n")
  adj <- paste0(response, "_adj")
  
  # --- POST ---
  formula_str <- paste("alpha_post_res ~", adj," + (1|region) + (1|subj)")
  post_file <- file.path(CODE_DIR,"stats",paste0("post_", response, ".json"))
  post_fit <- run_regression(formula_str = formula_str,dat = dat,out_file = post_file)
  print(summary(post_fit$model))
  # --- ERD ---
  formula_str <- paste("alpha_erd_res ~", adj," + (1|region) + (1|subj)")
  erd_file <- file.path(CODE_DIR,"stats",paste0("erd_", response, ".json"))
  erd_fit <- run_regression(formula_str = formula_str,dat = dat,out_file = erd_file)
  print(summary(erd_fit$model))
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


response_vars <- c(
  "tract_corr_v1","tract_corr_v2"
)

for (response in response_vars) {
  cat("\n====", response, "====\n")
  adj <- paste0(response, "_adj")
  
  # --- lat ---
  formula_str <- paste("latency ~ ", adj)
  model <- lm(as.formula(formula_str), data = dat)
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



#=============================
#=============================
#=============================
# LATENCY native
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


response_vars <- c(
  "tract_corr_v1","tract_corr_v2"
)

for (response in response_vars) {
  cat("\n====", response, "====\n")
  adj <- paste0(response, "_adj")
  
  # --- lat ---
  formula_str <- paste("latency ~ ", adj)
  model <- lm(as.formula(formula_str), data = dat)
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
  
  out_file <- file.path(CODE_DIR,"stats",paste0("native_lat_", response, ".json"))
  if (!is.null(out_file)) {
    write_json(
      results,
      path = out_file,
      pretty = TRUE,
      auto_unbox = TRUE
    )
  }
}
