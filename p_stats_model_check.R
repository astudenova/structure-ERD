library(brms)
library(jsonlite)

# ── Settings ──────────────────────────────────────────────────────────────────
save_path   <- "/data/u_studenova_software/PycharmProjects/structure-ERD/stats"
rhat_thresh <- 1.01   # standard threshold; flag anything above
ess_thresh  <- 400    # minimum bulk/tail ESS; flag anything below

# ── Find all .rds files ───────────────────────────────────────────────────────
rds_files <- list.files(save_path, pattern = "\\.rds$", full.names = TRUE)
message("Found ", length(rds_files), " .rds files in ", save_path)

# ── Per-file convergence check ────────────────────────────────────────────────
check_one <- function(path) {
  fname <- basename(path)
  message("\nChecking: ", fname)
  
  # Load safely
  m <- tryCatch(readRDS(path), error = function(e) {
    message("  !! Could not load: ", e$message)
    return(NULL)
  })
  if (is.null(m) || !inherits(m, "brmsfit")) {
    message("  !! Not a brmsfit object, skipping.")
    return(list(file = fname, status = "load_error", issues = list()))
  }
  
  # Check draws exist
  if (!isTRUE(tryCatch(brms:::contains_draws(m), error = function(e) FALSE))) {
    message("  !! No posterior draws in this model.")
    return(list(file = fname, status = "no_draws", issues = list()))
  }
  
  issues <- list()
  
  # ── Extract summary + detect column names defensively ────────────────────────
  smry <- tryCatch(as.data.frame(posterior_summary(m)), error = function(e) NULL)
  
  # brms versions differ: "Rhat" vs "R_hat", "Bulk_ESS" vs "Bulk ESS" etc.
  find_col <- function(df, candidates) {
    candidates[candidates %in% names(df)][1]  # first match, or NA
  }
  
  rhat_col     <- if (!is.null(smry)) find_col(smry, c("Rhat", "R_hat", "rhat")) else NA
  bulk_ess_col <- if (!is.null(smry)) find_col(smry, c("Bulk_ESS", "Bulk ESS", "bulk_ess")) else NA
  tail_ess_col <- if (!is.null(smry)) find_col(smry, c("Tail_ESS", "Tail ESS", "tail_ess")) else NA
  
  # Fallback: try rhat() which returns a named vector directly
  rhat_vec <- tryCatch(brms::rhat(m), error = function(e) NULL)
  
  # ── Rhat check ───────────────────────────────────────────────────────────────
  if (!is.null(smry) && !is.na(rhat_col)) {
    rhat_vals <- smry[[rhat_col]]
    bad_idx   <- which(!is.na(rhat_vals) & rhat_vals > rhat_thresh)
    if (length(bad_idx) > 0) {
      message("  [RHAT] ", length(bad_idx), " parameter(s) above ", rhat_thresh, ":")
      bad_df <- smry[bad_idx, c("Estimate", rhat_col), drop = FALSE]
      print(bad_df)
      issues$rhat <- lapply(bad_idx, function(i)
        list(parameter = rownames(smry)[i], Estimate = smry$Estimate[i],
             Rhat = smry[[rhat_col]][i]))
    } else {
      message("  [RHAT] All Rhat <= ", rhat_thresh, " ✓")
    }
  } else if (!is.null(rhat_vec)) {
    # fallback to rhat() vector
    bad_idx <- which(!is.na(rhat_vec) & rhat_vec > rhat_thresh)
    if (length(bad_idx) > 0) {
      message("  [RHAT] ", length(bad_idx), " parameter(s) above ", rhat_thresh, ":")
      print(round(rhat_vec[bad_idx], 4))
      issues$rhat <- lapply(bad_idx, function(i)
        list(parameter = names(rhat_vec)[i], Rhat = rhat_vec[i]))
    } else {
      message("  [RHAT] All Rhat <= ", rhat_thresh,
              " (via rhat() fallback; n=", length(rhat_vec), " params) ✓")
    }
  } else {
    message("  [RHAT] Could not extract Rhat — available columns: ",
            paste(names(smry), collapse = ", "))
  }
  
  # ── ESS check ────────────────────────────────────────────────────────────────
  for (ess_col in c(bulk_ess_col, tail_ess_col)) {
    if (is.null(smry) || is.na(ess_col)) next
    bad_idx <- which(!is.na(smry[[ess_col]]) & smry[[ess_col]] < ess_thresh)
    if (length(bad_idx) > 0) {
      message("  [", ess_col, "] ", length(bad_idx), " parameter(s) below ", ess_thresh, ":")
      print(smry[bad_idx, c("Estimate", ess_col), drop = FALSE])
      issues[[gsub(" ", "_", tolower(ess_col))]] <- lapply(bad_idx, function(i)
        list(parameter = rownames(smry)[i], Estimate = smry$Estimate[i],
             ESS = smry[[ess_col]][i], ESS_type = ess_col))
    } else {
      message("  [", ess_col, "] All >= ", ess_thresh, " ✓")
    }
  }
  if (!is.null(smry) && is.na(bulk_ess_col) && is.na(tail_ess_col)) {
    # posterior_summary() has no ESS in this brms version — compute from draws
    message("  [ESS] Not in posterior_summary(); computing from draws directly...")
    ess_result <- tryCatch({
      drws <- as_draws_array(m)
      bulk <- apply(drws, 3, posterior::ess_bulk)
      tail <- apply(drws, 3, posterior::ess_tail)
      
      bad_bulk <- bulk[!is.na(bulk) & bulk < ess_thresh]
      bad_tail <- tail[!is.na(tail) & tail < ess_thresh]
      
      if (length(bad_bulk) > 0) {
        message("  [Bulk_ESS] ", length(bad_bulk), " parameter(s) below ", ess_thresh, ":")
        print(round(bad_bulk, 0))
        issues$bulk_ess <<- lapply(seq_along(bad_bulk), function(i)
          list(parameter = names(bad_bulk)[i], Bulk_ESS = bad_bulk[i]))
      } else {
        message("  [Bulk_ESS] All >= ", ess_thresh, " ✓")
      }
      
      if (length(bad_tail) > 0) {
        message("  [Tail_ESS] ", length(bad_tail), " parameter(s) below ", ess_thresh, ":")
        print(round(bad_tail, 0))
        issues$tail_ess <<- lapply(seq_along(bad_tail), function(i)
          list(parameter = names(bad_tail)[i], Tail_ESS = bad_tail[i]))
      } else {
        message("  [Tail_ESS] All >= ", ess_thresh, " ✓")
      }
    }, error = function(e) {
      message("  [ESS] Could not compute from draws: ", e$message)
    })
  }
  
  # ── Divergences ───────────────────────────────────────────────────────────────
  n_div <- tryCatch({
    np <- nuts_params(m)
    sum(np$Value[np$Parameter == "divergent__"])
  }, error = function(e) NA)
  
  if (!is.na(n_div) && n_div > 0) {
    message("  [DIVERGENCES] ", n_div, " divergent transitions!")
    issues$divergences <- n_div
  } else if (!is.na(n_div)) {
    message("  [DIVERGENCES] 0 ✓")
  }
  
  # ── Pareto-k check + automatic moment matching / reloo ───────────────────────
  loo_res <- tryCatch({
    m <- add_criterion(m, criterion = "loo", overwrite = FALSE)
    m$criteria$loo
  }, error = function(e) NULL)
  
  if (!is.null(loo_res)) {
    pk    <- loo_res$diagnostics$pareto_k
    bad_k <- which(pk > 0.7)
    
    if (length(bad_k) > 0) {
      message("  [PARETO K] ", length(bad_k), " observation(s) with k > 0.7 — ",
              "trying moment matching...")
      
      loo_mm <- tryCatch(
        loo(m, moment_match = TRUE),
        error = function(e) {
          message("  [PARETO K] Moment matching failed: ", e$message); NULL
        }
      )
      
      if (!is.null(loo_mm)) {
        bad_k_mm <- which(loo_mm$diagnostics$pareto_k > 0.7)
        
        if (length(bad_k_mm) < length(bad_k)) {
          message("  [PARETO K] Moment matching improved: ",
                  length(bad_k), " -> ", length(bad_k_mm), " bad obs.")
          loo_res <- loo_mm
          bad_k   <- bad_k_mm
        } else {
          message("  [PARETO K] Moment matching did not help — trying reloo...")
          
          loo_reloo <- tryCatch(
            loo(m, reloo = TRUE, reloo_args = list(chains = 1, iter = 2000)),
            error = function(e) {
              message("  [PARETO K] reloo failed: ", e$message); NULL
            }
          )
          
          if (!is.null(loo_reloo)) {
            bad_k_rl <- which(loo_reloo$diagnostics$pareto_k > 0.7)
            message("  [PARETO K] reloo done: ", length(bad_k_rl), " bad obs remaining.")
            loo_res <- loo_reloo
            bad_k   <- bad_k_rl
          } else {
            message("  [PARETO K] Both fixes failed — reporting moment-matched LOO. ",
                    "Consider switching to family = student().")
            loo_res <- loo_mm
            bad_k   <- bad_k_mm
          }
        }
      }
      
      # Report final state
      if (length(bad_k) > 0) {
        pk_final <- loo_res$diagnostics$pareto_k
        message("  [PARETO K] Final: ", length(bad_k), " obs still > 0.7:")
        message("    obs indices: ", paste(bad_k, collapse = ", "))
        message("    k values:    ", paste(round(pk_final[bad_k], 3), collapse = ", "))
        issues$pareto_k <- list(
          n_bad       = length(bad_k),
          obs_indices = bad_k,
          k_values    = round(pk_final[bad_k], 3),
          loo_method  = if (exists("loo_mm") && !is.null(loo_mm)) "moment_match" else "original"
        )
      } else {
        message("  [PARETO K] All k <= 0.7 after correction ✓")
      }
      
    } else {
      message("  [PARETO K] All k <= 0.7 ✓")
    }
  } else {
    message("  [PARETO K] Could not compute LOO.")
  }
  
  
  status <- if (length(issues) == 0) "ok" else "issues_found"
  list(file = fname, status = status, issues = issues)
}

# ── Run over all files ────────────────────────────────────────────────────────
all_checks <- lapply(rds_files, check_one)
names(all_checks) <- basename(rds_files)

# ── Summary table ─────────────────────────────────────────────────────────────
message("\n", strrep("=", 60))
message("SUMMARY")
message(strrep("=", 60))

flagged <- Filter(function(x) x$status == "issues_found", all_checks)
ok      <- Filter(function(x) x$status == "ok",           all_checks)
errors  <- Filter(function(x) x$status %in% c("load_error","no_draws"), all_checks)

message(sprintf("  OK:           %d / %d", length(ok),      length(all_checks)))
message(sprintf("  Issues found: %d / %d", length(flagged), length(all_checks)))
message(sprintf("  Load errors:  %d / %d", length(errors),  length(all_checks)))

if (length(flagged) > 0) {
  message("\nFiles with convergence issues:")
  for (x in flagged) {
    issue_types <- paste(names(x$issues), collapse = ", ")
    message("  ", x$file, "  [", issue_types, "]")
  }
}

# ── Save full report to JSON ──────────────────────────────────────────────────
json_out <- file.path(save_path, "convergence_report.json")
write(toJSON(all_checks, auto_unbox = TRUE, pretty = TRUE), json_out)
message("\nFull report saved to: ", json_out)