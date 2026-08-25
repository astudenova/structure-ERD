# -----------------------------------------------------------------------------
# Mixed-effects and linear regression analysis of alpha-band dynamics and
# cortical/subcortical microstructural markers.
#
# This script investigates associations between alpha-band activity measures
# (baseline alpha power, post-stimulus alpha power, and alpha event-related
# desynchronization [ERD]) and MRI-derived structural metrics across cortical
# layers, superficial white matter, and subcortical nuclei.
#
# Workflow:
#   1. Load participant-level multimodal MRI and MEG summary measures.
#   2. Standardize numeric variables separately within MRI field strengths
#      (3T and 7T) to reduce scaling differences between datasets.
#   3. Compute residualized predictors and response variables:
#        - alpha_post residualized on alpha_pre
#        - alpha_erd residualized on alpha_pre
#        - layer-specific R1 measures residualized on superficial WM R1
#   4. Fit linear mixed-effects models (LMMs) with random intercepts for
#      cortical region to test relationships between alpha measures and:
#        - Layer-specific R1, R2*, and MTsat metrics
#        - Intracortical microstructural gradients
#        - Superficial white matter measures
#        - Gray matter volume and cortical thickness
#        - Thalamic structural and myelin-sensitive measures
#   5. Fit ordinary linear models (LMs) for LGN and MGN analyses, which are
#      restricted to a single cortical region and therefore do not require
#      random effects.
#   6. Export model coefficients, t-statistics, and p-values to JSON files.
#   7. Generate partial-regression visualizations showing relationships
#      between residualized ERD and MRI-derived measures after adjustment for
#      covariates.
#
#
# Outputs:
#   - JSON files containing model statistics for each response variable.
#   - PDF figures showing partial-regression plots for confirmatory,
#     exploratory, and subcortical analyses.
# -----------------------------------------------------------------------------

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
  "mt_supra", "mt_gran", "mt_infra"
)

for (response in response_vars) {
  cat("\n====", response, "====\n")
  
  # --- POST ---
  formula_str <- paste(response,"~ alpha_pre + alpha_post_res + brain_vol + field + skull_thick + age + (1|region)")
  post_file <- file.path(CODE_DIR,"stats",paste0("post_", response, ".json"))
  post_fit <- run_regression(formula_str=formula_str,dat=dat,out_file=post_file)
  print(summary(post_fit$model))
  
  # --- ERD ---
  formula_str <- paste(response,"~ alpha_pre + alpha_erd_res + brain_vol + field + skull_thick + age + (1|region)")
  erd_file <- file.path(CODE_DIR,"stats",paste0("erd_", response, ".json"))
  erd_fit <- run_regression(formula_str = formula_str,dat = dat,out_file = erd_file)
  print(summary(erd_fit$model))
}

# --------------------------------------------------
# test exploratory hypotheses
# --------------------------------------------------
response_vars <- c("r1_slope", 
                   "r2s_slope",
                   "mt_slope",
                   "r1_swm", 
                   "r2s_swm",
                   "mt_swm",
                   "r1_supra_res", 
                   "r1_gran_res", 
                   "r1_infra_res")

for (response in response_vars) {
  cat("\n====", response, "====\n")
  
  # --- POST ---
  formula_str <- paste(response,"~ alpha_pre + alpha_post_res + brain_vol + field + skull_thick + age + (1|region)")
  post_file <- file.path(CODE_DIR,"stats",paste0("post_", response, ".json"))
  post_fit <- run_regression(formula_str=formula_str,dat=dat,out_file=post_file)
  print(summary(post_fit$model))
  
  # --- ERD ---
  formula_str <- paste(response,"~ alpha_pre + alpha_erd_res + brain_vol + field + skull_thick + age + (1|region)")
  erd_file <- file.path(CODE_DIR,"stats",paste0("erd_", response, ".json"))
  erd_fit <- run_regression(formula_str = formula_str,dat = dat,out_file = erd_file)
  print(summary(erd_fit$model))
}  


# --------------------------------------------------
# test additional hypotheses
# --------------------------------------------------
response_vars <- c("gm_vol", 
                   "cthick")

for (response in response_vars) {
  cat("\n====", response, "====\n")
  
  # --- POST ---
  formula_str <- paste(response,"~ alpha_pre + alpha_post_res + brain_vol + field + skull_thick + age + (1|region)")
  post_file <- file.path(CODE_DIR,"stats",paste0("post_", response, ".json"))
  post_fit <- run_regression(formula_str=formula_str,dat=dat,out_file=post_file)
  print(summary(post_fit$model))
  
  # --- ERD ---
  formula_str <- paste(response,"~ alpha_pre + alpha_erd_res + brain_vol + field + skull_thick + age + (1|region)")
  erd_file <- file.path(CODE_DIR,"stats",paste0("erd_", response, ".json"))
  erd_fit <- run_regression(formula_str = formula_str,dat = dat,out_file = erd_file)
  print(summary(erd_fit$model))
}  

# --------------------------------------------------
# test additional hypotheses about thalamus
# --------------------------------------------------
response_vars <- c("tha_massp","tha_myelinR1","tha_myelinR2s","tha_myelinMT")

for (response in response_vars) {
  print(response)

  
  if (grepl("massp$", response)) {
    formula_str <- paste(response, "~ alpha_pre + alpha_post_res + brain_vol + field + skull_thick + age + (1|region)")
  } else {
    formula_str <- paste(response, "~ alpha_pre + alpha_post_res + tha_myelinB1 + brain_vol + field + skull_thick + age + (1|region)")
  }
  post_file <- file.path(CODE_DIR,"stats",paste0("post_", response, ".json"))
  post_fit <- run_regression(formula_str=formula_str,dat=dat,out_file=post_file)
  print(summary(post_fit$model))
  
  
  if (grepl("massp$", response)) {
    formula_str <- paste(response, "~ alpha_pre + alpha_erd_res + brain_vol + field + skull_thick + age + (1|region)")
  } else {
    formula_str <- paste(response, "~ alpha_pre + alpha_erd_res + tha_myelinB1 + brain_vol + field + skull_thick + age + (1|region)")
  }
  erd_file <- file.path(CODE_DIR,"stats",paste0("erd_", response, ".json"))
  erd_fit <- run_regression(formula_str = formula_str,dat = dat,out_file = erd_file)
  print(summary(erd_fit$model))
}  


# only LGN
dat_lgn <- dat[dat$region=='V1_both',]
response <- "lgn_massp"

formula_str <- paste(response, "~ alpha_pre + alpha_post_res + brain_vol + skull_thick + age")
post_file <- file.path(CODE_DIR,"stats",paste0("post_", response, ".json"))
post_fit <- run_regression_lm(formula_str=formula_str,dat=dat_lgn,out_file=post_file)
print(summary(post_fit$model))


formula_str <- paste(response, "~ alpha_pre + alpha_erd_res + brain_vol + skull_thick + age")
erd_file <- file.path(CODE_DIR,"stats",paste0("erd_", response, ".json"))
erd_fit <- run_regression_lm(formula_str = formula_str,dat = dat_lgn,out_file = erd_file)
print(summary(erd_fit$model))
  

# only MGN
dat_mgn <- dat[dat$region=='A1_both',]
response <- "mgn_massp"

print(response)
formula_str <- paste(response, "~ alpha_pre + alpha_post_res + brain_vol + skull_thick + age")
post_file <- file.path(CODE_DIR,"stats",paste0("post_", response, ".json"))
post_fit <- run_regression_lm(formula_str=formula_str,dat=dat_mgn,out_file=post_file)
print(summary(post_fit$model))

formula_str <- paste(response, "~ alpha_pre + alpha_erd_res + brain_vol + skull_thick + age")
erd_file <- file.path(CODE_DIR,"stats",paste0("erd_", response, ".json"))
erd_fit <- run_regression_lm(formula_str = formula_str,dat = dat_mgn,out_file = erd_file)
print(summary(erd_fit$model))


# ------------------------------------------
# plot
# ------------------------------------------
library(lme4)
library(ggplot2)
library(patchwork)  # for combining plots

# Nice labels for plots
response_vars <- c(
  "r1_supra", "r1_gran", "r1_infra",
  "r2s_supra", "r2s_gran", "r2s_infra",
  "mt_supra", "mt_gran", "mt_infra"
)
response_labels <- c(
  r1_supra  = "R1 Supragranular",
  r1_gran   = "R1 Granular",
  r1_infra  = "R1 Infragranular",
  r2s_supra = "R2* Supragranular",
  r2s_gran  = "R2* Granular",
  r2s_infra = "R2* Infragranular",
  mt_supra  = "MT Supragranular",
  mt_gran   = "MT Granular",
  mt_infra  = "MT Infragranular"
)

plot_list <- list()

for (response in response_vars) {
  
  # ── 1. Full model (your existing model) ──────────────────────────────────
  formula_full <- paste(response, "~ alpha_pre + alpha_erd_res + brain_vol + field + skull_thick + age + (1|region)")
  model_full   <- lmer(as.formula(formula_full), data = dat, REML = FALSE,
                       control = lmerControl(optimizer = "bobyqa",
                                             optCtrl   = list(maxfun = 2e5)))
  
  # ── 2. Residualise the response on everything EXCEPT erd ─────────────
  formula_res_y <- paste(response, "~ alpha_pre + brain_vol + field + skull_thick + age + (1|region)")
  model_res_y   <- lmer(as.formula(formula_res_y), data = dat, REML = FALSE,
                        control = lmerControl(optimizer = "bobyqa",
                                              optCtrl   = list(maxfun = 2e5)))
  resid_y <- residuals(model_res_y)
  
  # ── 3. Residualise erd on the same covariates ────────────────────────
  formula_res_x <- "alpha_erd_res ~ alpha_pre + brain_vol + field + skull_thick + age + (1|region)"
  model_res_x   <- lmer(as.formula(formula_res_x), data = dat, REML = FALSE,
                        control = lmerControl(optimizer = "bobyqa",
                                              optCtrl   = list(maxfun = 2e5)))
  resid_x <- residuals(model_res_x)
  
  # ── 4. Pull the latency coefficient + CI from the full model ─────────────
  coef_tbl <- coef(summary(model_full))
  c_int <- confint(model_full, method = "profile")
  beta      <- coef_tbl["alpha_erd_res", "Estimate"]
  ci_lo     <- c_int["alpha_erd_res", "2.5 %"]
  ci_hi     <- c_int["alpha_erd_res", "97.5 %"]
  t_val     <- coef_tbl["alpha_erd_res", "t value"]
  
  # ── 5. Build plot data ───────────────────────────────────────────────────
  plot_df <- data.frame(
    resid_x = resid_x,
    resid_y = resid_y,
    field   = dat$field          # colour points by field (optional)
  )
  
  label <- sprintf("beta = %.3f [%.3f, %.3f]\nt = %.2f", beta, ci_lo, ci_hi, t_val)
  
  p <- ggplot(plot_df, aes(x = resid_x, y = resid_y)) +
    geom_point(aes(colour = field), alpha = 0.4, size = 4) +
    geom_smooth(aes(colour = field), method = "lm", se = TRUE, linewidth = 1) +
    annotate("text", x = -Inf, y = Inf, label = label,
             hjust = -0.1, vjust = 1.3, size = 3.2, fontface = "italic") +
    labs(
      title   = response_labels[response],
      x       = "ERD (residualised)",
      y       = paste(response_labels[response], "(residualised)"),
      colour  = "Field strength"
    ) +
    scale_colour_manual(
      values = c("3T" = "#440154", "7T" = "#35B779")
    ) +
    theme_classic(base_size = 11) +
    theme(
      legend.position = "bottom",
      legend.title    = element_text(face = "bold")
    )
  
  plot_list[[response]] <- p
}

# ── Combine all 9 plots in a 3 × 3 grid ─────────────────────────────────────
combined <- wrap_plots(plot_list, ncol = 3) +
  plot_layout(guides = "collect") &
  theme(legend.position = "bottom")

ggsave(file.path(CODE_DIR,"plots","JBA_partial_regression_myelin_erd.pdf"), combined,
       width = 12, height = 12, dpi = 300)

#print(combined)


# ----------------------
# Exploratory
#----------------------
# Nice labels for plots
response_vars <- c(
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
response_labels <- c(
  r1_slope  = "R1 Slope",
  r2s_slope   = "R2* Slope",
  mt_slope  = "MTsat Slope",
  r1_swm = "R1 Superficial WM",
  r2s_swm  = "R2* Superficial WM",
  mt_swm = "MTsat Superficial WM",
  r1_supra_res  = "R1 Supra residualised on SWM",
  r1_gran_res   = "R1 Granular residualised on SWM",
  r1_infra_res  = "R1 Infragranular residualised on SWM"
)

plot_list <- list()

for (response in response_vars) {
  
  # ── 1. Full model (your existing model) ──────────────────────────────────
  formula_full <- paste(response, "~ alpha_pre + alpha_erd_res + brain_vol + field + skull_thick + age + (1|region)")
  model_full   <- lmer(as.formula(formula_full), data = dat, REML = FALSE,
                       control = lmerControl(optimizer = "bobyqa",
                                             optCtrl   = list(maxfun = 2e5)))
  
  # ── 2. Residualise the response on everything EXCEPT erd ─────────────
  formula_res_y <- paste(response, "~ alpha_pre + brain_vol + field + skull_thick + age + (1|region)")
  model_res_y   <- lmer(as.formula(formula_res_y), data = dat, REML = FALSE,
                        control = lmerControl(optimizer = "bobyqa",
                                              optCtrl   = list(maxfun = 2e5)))
  resid_y <- residuals(model_res_y)
  
  # ── 3. Residualise erd on the same covariates ────────────────────────
  formula_res_x <- "alpha_erd_res ~ alpha_pre + brain_vol + field + skull_thick + age + (1|region)"
  model_res_x   <- lmer(as.formula(formula_res_x), data = dat, REML = FALSE,
                        control = lmerControl(optimizer = "bobyqa",
                                              optCtrl   = list(maxfun = 2e5)))
  resid_x <- residuals(model_res_x)
  
  # ── 4. Pull the latency coefficient + CI from the full model ─────────────
  coef_tbl <- coef(summary(model_full))
  c_int <- confint(model_full, method = "profile")
  beta      <- coef_tbl["alpha_erd_res", "Estimate"]
  ci_lo     <- c_int["alpha_erd_res", "2.5 %"]
  ci_hi     <- c_int["alpha_erd_res", "97.5 %"]
  t_val     <- coef_tbl["alpha_erd_res", "t value"]
  
  # ── 5. Build plot data ───────────────────────────────────────────────────
  plot_df <- data.frame(
    resid_x = resid_x,
    resid_y = resid_y,
    field   = dat$field          # colour points by field (optional)
  )
  
  label <- sprintf("beta = %.3f [%.3f, %.3f]\nt = %.2f", beta, ci_lo, ci_hi, t_val)
  
  p <- ggplot(plot_df, aes(x = resid_x, y = resid_y)) +
    geom_point(aes(colour = field), alpha = 0.4, size = 4) +
    geom_smooth(aes(colour = field), method = "lm", se = TRUE, linewidth = 1) +
    annotate("text", x = -Inf, y = Inf, label = label,
             hjust = -0.1, vjust = 1.3, size = 3.2, fontface = "italic") +
    labs(
      title   = response_labels[response],
      x       = "ERD (residualised)",
      y       = paste(response_labels[response], "(residualised)"),
      colour  = "Field strength"
    ) +
    scale_colour_manual(
      values = c("3T" = "#440154", "7T" = "#35B779")
    ) +
    theme_classic(base_size = 11) +
    theme(
      legend.position = "bottom",
      legend.title    = element_text(face = "bold")
    )
  
  plot_list[[response]] <- p
}

# ── Combine all 9 plots in a 3 × 3 grid ─────────────────────────────────────
combined <- wrap_plots(plot_list, ncol = 3) +
  plot_layout(guides = "collect") &
  theme(legend.position = "bottom")

ggsave(file.path(CODE_DIR,"plots","JBA_partial_regression_exploratory_erd.pdf"), combined,
       width = 12, height = 12, dpi = 300)

#print(combined)

# -----------------------------
# LGN
# -----------------------------
response_vars <- c(
  "tha_massp",
"lgn_massp",
"mgn_massp"
)
response_labels <- c(
  tha_massp = "Thalamic volume",
  lgn_massp  = "LGN volume",
  mgn_massp   = "MGN volume"
)

plot_list <- list()

for (response in response_vars) {
  
  if (response == "tha_massp"){
    # ── 1. Full model (your existing model) ──────────────────────────────────
    formula_full <- paste(response, "~ alpha_pre + alpha_erd_res + brain_vol + field + skull_thick + age + (1|region)")
    model_full   <- lmer(as.formula(formula_full), data = dat, REML = FALSE,
                         control = lmerControl(optimizer = "bobyqa",
                                               optCtrl   = list(maxfun = 2e5)))
    
    # ── 2. Residualise the response on everything EXCEPT erd ─────────────
    formula_res_y <- paste(response, "~ alpha_pre + brain_vol + field + skull_thick + age + (1|region)")
    model_res_y   <- lmer(as.formula(formula_res_y), data = dat, REML = FALSE,
                          control = lmerControl(optimizer = "bobyqa",
                                                optCtrl   = list(maxfun = 2e5)))
    resid_y <- residuals(model_res_y)
    
    # ── 3. Residualise erd on the same covariates ────────────────────────
    formula_res_x <- "alpha_erd_res ~ alpha_pre + brain_vol + field + skull_thick + age + (1|region)"
    model_res_x   <- lmer(as.formula(formula_res_x), data = dat, REML = FALSE,
                          control = lmerControl(optimizer = "bobyqa",
                                                optCtrl   = list(maxfun = 2e5)))
    resid_x <- residuals(model_res_x)
  }
  else {
    if (response == "lgn_massp"){dat_tmp=dat[dat$region=='V1_both',]} else {dat_tmp=dat[dat$region=='A1_both',]}
    # ── 1. Full model (your existing model) ──────────────────────────────────
    formula_full <- paste(response, "~ alpha_pre + alpha_erd_res + brain_vol + skull_thick + age")
    model_full   <- lm(as.formula(formula_full), data = dat_tmp)
    
    # ── 2. Residualise the response on everything EXCEPT erd ─────────────
    formula_res_y <- paste(response, "~ alpha_pre + brain_vol + skull_thick + age")
    model_res_y   <- lm(as.formula(formula_res_y), data = dat_tmp)
    resid_y <- residuals(model_res_y)
    
    # ── 3. Residualise erd on the same covariates ────────────────────────
    formula_res_x <- "alpha_erd_res ~ alpha_pre + brain_vol + skull_thick + age"
    model_res_x   <- lm(as.formula(formula_res_x), data = dat_tmp)
    resid_x <- residuals(model_res_x)
  }
  
  # ── 4. Pull the latency coefficient + CI from the full model ─────────────
  coef_tbl <- coef(summary(model_full))
  c_int <- confint(model_full)
  beta      <- coef_tbl["alpha_erd_res", "Estimate"]
  ci_lo     <- c_int["alpha_erd_res", "2.5 %"]
  ci_hi     <- c_int["alpha_erd_res", "97.5 %"]
  t_val     <- coef_tbl["alpha_erd_res", "t value"]
  
  # ── 5. Build plot data ───────────────────────────────────────────────────
  if (response == "tha_massp") {
    plot_df <- data.frame(
      resid_x = resid_x,
      resid_y = resid_y,
      field   = dat$field
    )
  } else {
    plot_df <- data.frame(
      resid_x = resid_x,
      resid_y = resid_y,
      field   = dat_tmp$field
    )
  }
  
  label <- sprintf("beta = %.3f [%.3f, %.3f]\nt = %.2f", beta, ci_lo, ci_hi, t_val)
  
  if (response == "tha_massp") {
    p <- ggplot(plot_df, aes(x = resid_x, y = resid_y)) +
      geom_point(aes(colour = field), alpha = 0.4, size = 4) +
      geom_smooth(aes(colour = field), method = "lm", se = TRUE, linewidth = 1)
  } else {
    p <- ggplot(plot_df, aes(x = resid_x, y = resid_y)) +
      geom_point(aes(colour = field), alpha = 0.4, size = 4) +
      geom_smooth(method = "lm", se = TRUE, colour = "#440154", linewidth = 1)
  }
  
  p <- p +
    annotate("text", x = -Inf, y = Inf, label = label,
             hjust = -0.1, vjust = 1.3, size = 3.2, fontface = "italic") +
    labs(
      title  = response_labels[response],
      x      = "ERD (residualised)",
      y      = paste(response_labels[response], "(residualised)"),
      colour = "Field strength"
    ) +
    scale_colour_manual(
      values = c("3T" = "#440154", "7T" = "#35B779")
    ) +
    theme_classic(base_size = 11) +
    theme(
      legend.position = "bottom",
      legend.title    = element_text(face = "bold")
    )
  
  plot_list[[response]] <- p
}

# ── Combine all 9 plots in a 3 × 3 grid ─────────────────────────────────────
combined <- wrap_plots(plot_list, ncol = 3) +
  plot_layout(guides = "collect") &
  theme(legend.position = "bottom")

ggsave(file.path(CODE_DIR,"plots","JBA_partial_regression_subcort_erd.pdf"), combined,
       width = 12, height = 4, dpi = 300)

#print(combined)

