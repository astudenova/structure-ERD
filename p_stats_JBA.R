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
                               "numeric","numeric","numeric","numeric","numeric","numeric","numeric","numeric"))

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
r1_infra_res <- lm(r1_infra ~ r1_cc, data=dat)$residuals
dat$r1_infra_res_cc <- r1_infra_res
r1_gran_res <- lm(r1_gran ~ r1_cc, data=dat)$residuals
dat$r1_gran_res_cc <- r1_gran_res
r1_supra_res <- lm(r1_supra ~ r1_cc, data=dat)$residuals
dat$r1_supra_res_cc <- r1_supra_res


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
                  "r1_swm", "r2s_swm", "mt_swm","r1_cc","r2s_cc","mt_cc",
                  "r1_supra_res", "r1_gran_res", "r1_infra_res","r1_supra_res_cc", "r1_gran_res_cc", "r1_infra_res_cc")
extra_vars   <- c("gm_vol", "cthick")
tha_vol_vars <- "tha_massp"
tha_myel_vars <- c("tha_myelinR1", "tha_myelinR2s", "tha_myelinMT")

for (v in c(myelin_vars, explor_vars, extra_vars, tha_vol_vars)) {
  dat[[paste0(v, "_adj")]] <- adjust_var(v, dat, covs_full)
}
for (v in tha_myel_vars) {
  dat[[paste0(v, "_adj")]] <- adjust_var(v, dat, paste(covs_full, "+ tha_myelinB1"))
}
covs_sub <- "alpha_pre + brain_vol + skull_thick + age"
dat$lgn_massp_adj <- adjust_var("lgn_massp", dat, covs_sub, dat$region == "V1_both")
dat$mgn_massp_adj <- adjust_var("mgn_massp", dat, covs_sub, dat$region == "A1_both")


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
  adj <- paste0(response, "_adj")
  
  # --- POST ---
  formula_str <- paste("alpha_post_res ~", adj," + (1|region) + (1|subj)")
  post_file <- file.path(CODE_DIR,"stats",paste0("post_", response, ".json"))
  post_fit <- run_regression(formula_str=formula_str,dat=dat,out_file=post_file)
  print(summary(post_fit$model))
  
  # --- ERD ---
  formula_str <- paste("alpha_erd_res ~", adj," + (1|region) + (1|subj)")
  erd_file <- file.path(CODE_DIR,"stats",paste0("erd_", response, ".json"))
  erd_fit <- run_regression(formula_str = formula_str,dat = dat,out_file = erd_file)
  print(summary(erd_fit$model))
}

# --------------------------------------------------
# test exploratory hypotheses
# --------------------------------------------------
response_vars <- c("r1_slope", "r2s_slope", "mt_slope",
                   "r1_swm", "r2s_swm", "mt_swm",
                   "r1_supra_res", "r1_gran_res", "r1_infra_res")

for (response in response_vars) {
  cat("\n====", response, "====\n")
  adj <- paste0(response, "_adj")
  
  # --- POST ---
  formula_str <- paste("alpha_post_res ~", adj," + (1|region) + (1|subj)")
  post_file <- file.path(CODE_DIR,"stats",paste0("post_", response, ".json"))
  post_fit <- run_regression(formula_str=formula_str,dat=dat,out_file=post_file)
  print(summary(post_fit$model))
  
  # --- ERD ---
  formula_str <- paste("alpha_erd_res ~", adj," + (1|region) + (1|subj)")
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
  adj <- paste0(response, "_adj")
  # --- POST ---
  formula_str <- paste("alpha_post_res ~", adj," + (1|region) + (1|subj)")
  post_file <- file.path(CODE_DIR,"stats",paste0("post_", response, ".json"))
  post_fit <- run_regression(formula_str=formula_str,dat=dat,out_file=post_file)
  print(summary(post_fit$model))
  
  # --- ERD ---
  formula_str <- paste("alpha_erd_res ~", adj," + (1|region) + (1|subj)")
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
  adj <- paste0(response, "_adj")

  formula_str <- paste("alpha_post_res ~", adj," + (1|region) + (1|subj)")
  post_file <- file.path(CODE_DIR,"stats",paste0("post_", response, ".json"))
  post_fit <- run_regression(formula_str=formula_str,dat=dat,out_file=post_file)
  print(summary(post_fit$model))
  
  formula_str <- paste("alpha_erd_res ~", adj," + (1|region) + (1|subj)")
  erd_file <- file.path(CODE_DIR,"stats",paste0("erd_", response, ".json"))
  erd_fit <- run_regression(formula_str = formula_str,dat = dat,out_file = erd_file)
  print(summary(erd_fit$model))
}  


# only LGN
dat_lgn <- dat[dat$region=='V1_both',]
response <- "lgn_massp"
adj <- paste0(response, "_adj")
formula_str <- paste("alpha_post_res ~", adj)
post_file <- file.path(CODE_DIR,"stats",paste0("post_", response, ".json"))
post_fit <- run_regression_lm(formula_str=formula_str,dat=dat_lgn,out_file=post_file)
print(summary(post_fit$model))


formula_str <- paste("alpha_erd_res ~", adj)
erd_file <- file.path(CODE_DIR,"stats",paste0("erd_", response, ".json"))
erd_fit <- run_regression_lm(formula_str = formula_str,dat = dat_lgn,out_file = erd_file)
print(summary(erd_fit$model))
  

# only MGN
dat_mgn <- dat[dat$region=='A1_both',]
response <- "mgn_massp"
adj <- paste0(response, "_adj")
print(response)
formula_str <- paste("alpha_post_res ~", adj)
post_file <- file.path(CODE_DIR,"stats",paste0("post_", response, ".json"))
post_fit <- run_regression_lm(formula_str=formula_str,dat=dat_mgn,out_file=post_file)
print(summary(post_fit$model))

formula_str <- paste("alpha_erd_res ~", adj)
erd_file <- file.path(CODE_DIR,"stats",paste0("erd_", response, ".json"))
erd_fit <- run_regression_lm(formula_str = formula_str,dat = dat_mgn,out_file = erd_file)
print(summary(erd_fit$model))


# ------------------------------------------
# run post-hoc tests
# ------------------------------------------
response_vars <- c(
  "r1_supra", "r1_gran", "r1_infra",
  "r2s_supra", "r2s_gran", "r2s_infra",
  "mt_supra", "mt_gran", "mt_infra"
)

regions <- c("M1_left","S1_right","V1_both","A1_both")
for (region in regions) {
  dat_reg <- dat[dat$region==region,]


  for (response in response_vars) {
    cat("\n====", response, "====\n")
    adj <- paste0(response, "_adj")
    
    # --- POST ---
    formula_str <- paste("alpha_post_res ~", adj)
    post_file <- file.path(CODE_DIR,"stats",paste0("post_", response, "_",region,".json"))
    post_fit <- run_regression_lm(formula_str = formula_str,dat = dat_reg,out_file = post_file)
    print(summary(post_fit$model))
    
    # --- ERD ---
    formula_str <- paste("alpha_erd_res ~", adj)
    erd_file <- file.path(CODE_DIR,"stats",paste0("erd_", response, "_",region, ".json"))
    erd_fit <- run_regression_lm(formula_str = formula_str,dat = dat_reg,out_file = erd_file)
    print(summary(erd_fit$model))
  }
}


# ------------------------------------------
# plot
# ------------------------------------------
library(lme4)
library(ggplot2)
library(patchwork)  # for combining plots

make_plot <- function(model, xvar, data, title, xlab) {
  mf     <- model.frame(model)
  is_lmm <- inherits(model, "merMod")
  cf     <- if (is_lmm) fixef(model) else coef(model)
  beta   <- unname(cf[xvar])
  icpt   <- unname(cf["(Intercept)"])
  ci     <- if (is_lmm) confint(model, method = "profile") else confint(model)
  t_val  <- coef(summary(model))[xvar, "t value"]
  
  plot_df <- data.frame(
    x     = mf[[xvar]],
    y     = mf[["alpha_erd_res"]],
    region = data[rownames(mf), "region"]
  )
  label <- sprintf("beta = %.3f [%.3f, %.3f]\nt = %.2f",
                   beta, ci[xvar, 1], ci[xvar, 2], t_val)
  
  ggplot(plot_df, aes(x = x, y = y)) +
    geom_point(colour = "grey40", aes(fill = factor(region)), alpha = 0.4, size = 4, shape = 21) +
    geom_abline(intercept = icpt, slope = beta, colour = "grey40", linewidth = 1) +
    annotate("text", x = -Inf, y = Inf, label = label,
             hjust = -0.1, vjust = 1.3, size = 3.2, fontface = "italic") +
    labs(title = title,
         x = paste(xlab, "(residuals)"),
         y = "ERD (residuals)",
         colour = "Region") +
    scale_fill_manual(values = c("A1_both" = "#009E00", "V1_both" = "#56B4E9","S1_right" = "#E69F00", "M1_left" = "#CC79A7")) +
    theme_classic(base_size = 11) +
    theme(legend.position = "bottom",
          legend.title = element_text(face = "bold"))
}

lmm_ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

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
  adj <- paste0(response, "_adj")
  fit <- lmer(as.formula(paste("alpha_erd_res ~", adj, "+ (1|region) + (1|subj)")),
              data = dat, REML = FALSE, control = lmm_ctrl)
  plot_list[[response]] <- make_plot(fit, adj, dat,
                                     response_labels[[response]],
                                     response_labels[[response]])
}
combined <- wrap_plots(plot_list, ncol = 3) +
  plot_layout(guides = "collect") & theme(legend.position = "bottom")
ggsave(file.path(CODE_DIR, "plots", "JBA_partial_regression_myelin_erd.pdf"),
       combined, width = 12, height = 12, dpi = 300)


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
  adj <- paste0(response, "_adj")
  fit <- lmer(as.formula(paste("alpha_erd_res ~", adj, "+ (1|region) + (1|subj)")),
              data = dat, REML = FALSE, control = lmm_ctrl)
  plot_list[[response]] <- make_plot(fit, adj, dat,
                                     response_labels[[response]],
                                     response_labels[[response]])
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
response_vars   <- c("tha_massp", "lgn_massp", "mgn_massp")
response_labels <- c(tha_massp = "Thalamic volume",
                     lgn_massp = "LGN volume", mgn_massp = "MGN volume")
plot_list <- list()
for (response in response_vars) {
  adj <- paste0(response, "_adj")
  if (response == "tha_massp") {
    fit <- lmer(as.formula(paste("alpha_erd_res ~", adj, "+ (1|region) + (1|subj)")),
                data = dat, REML = FALSE, control = lmm_ctrl)
  } else {
    reg <- ifelse(response == "lgn_massp", "V1_both", "A1_both")
    fit <- lm(as.formula(paste("alpha_erd_res ~", adj)), data = dat[dat$region == reg, ])
  }
  plot_list[[response]] <- make_plot(fit, adj, dat,
                                     response_labels[[response]],
                                     response_labels[[response]])
}
combined <- wrap_plots(plot_list, ncol = 3) +
  plot_layout(guides = "collect") & theme(legend.position = "bottom")
ggsave(file.path(CODE_DIR, "plots", "JBA_partial_regression_subcort_erd.pdf"),
       combined, width = 12, height = 4.5, dpi = 300)

#print(combined)

